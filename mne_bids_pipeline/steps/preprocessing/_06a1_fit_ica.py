"""Fit ICA.

This fits Independent Component Analysis (ICA) on high-pass filtered raw data,
temporarily creating task-related epochs. The epochs created here are used for
the purpose of fitting ICA only, and will not enter any other processing steps.

Before performing ICA, we reject epochs based on peak-to-peak amplitude above
the 'ica_reject' limits to remove high-amplitude non-biological artifacts
(e.g., voltage or flux spikes).
"""

from types import SimpleNamespace

import autoreject
import mne
import numpy as np
from mne.preprocessing import ICA
from mne_bids import BIDSPath

from mne_bids_pipeline._config_utils import (
    _bids_kwargs,
    _get_ss,
    _get_task_average_epochs_tlims,
    get_eeg_reference,
    get_runs_tasks,
)
from mne_bids_pipeline._import_data import (
    _epochs_kwargs,
    annotations_to_events,
    make_epochs,
)
from mne_bids_pipeline._logging import gen_log_kwargs, logger
from mne_bids_pipeline._opticat import make_saccade_epochs, opticat_augment, _as_raw
from mne_bids_pipeline._parallel import get_parallel_backend, parallel_func
from mne_bids_pipeline._reference import _set_eeg_reference
from mne_bids_pipeline._reject import _get_reject
from mne_bids_pipeline._report import _open_report
from mne_bids_pipeline._run import (
    _prep_out_files,
    _update_for_splits,
    failsafe_run,
    save_logs,
)
from mne_bids_pipeline.typing import InFilesT, OutFilesT


def get_input_fnames_run_ica(
    *,
    cfg: SimpleNamespace,
    subject: str,
    session: str | None,
) -> InFilesT:
    bids_basename = BIDSPath(
        subject=subject,
        session=session,
        acquisition=cfg.acq,
        recording=cfg.rec,
        space=cfg.space,
        datatype=cfg.datatype,
        root=cfg.deriv_root,
        check=False,
        extension=".fif",
    )
    in_files = dict()
    for run, task in cfg.runs_tasks:
        key = f"raw_task-{task}_run-{run}"
        in_files[key] = bids_basename.copy().update(
            run=run, task=task, processing=cfg.processing, suffix="raw"
        )
        _update_for_splits(in_files, key, single=True)
    return in_files


@failsafe_run(
    get_input_fnames=get_input_fnames_run_ica,
)
def run_ica(
    *,
    cfg: SimpleNamespace,
    exec_params: SimpleNamespace,
    subject: str,
    session: str | None,
    in_files: InFilesT,
) -> OutFilesT:
    """Run ICA."""
    import matplotlib.pyplot as plt

    if cfg.ica_use_icalabel:
        # The ICALabel network was trained on extended-Infomax ICA decompositions fit
        # on data flltered between 1 and 100 Hz.
        if cfg.ica_algorithm not in ["picard-extended_infomax", "extended_infomax"]:
            msg = (
                "ICLabel was trained on extended-Infomax decompositions. Labels for "
                f"ICA algorithm '{cfg.ica_algorithm}' may be less reliable."
            )
            logger.warning(**gen_log_kwargs(message=msg))
        if cfg.ica_l_freq != 1.0 or cfg.ica_h_freq != 100.0:
            msg = (
                "ICLabel was trained on data filtered between 1 and 100 Hz. "
                f"ICA fitting is currently using a high-pass filter of {cfg.ica_l_freq} Hz and a low-pass filter of {cfg.ica_h_freq} Hz."
            )
            logger.warning(**gen_log_kwargs(message=msg))
        assert cfg.eeg_reference == "average"

    raw_fnames = [
        in_files.pop(f"raw_task-{task}_run-{run}") for run, task in cfg.runs_tasks
    ]
    out_files = dict()
    bids_basename = (
        raw_fnames[0].copy().update(processing=None, split=None, run=None, task=None)
    )
    out_files["ica"] = bids_basename.copy().update(processing="icafit", suffix="ica")
    out_files["epochs"] = (
        out_files["ica"].copy().update(suffix="epo", processing="icafit")
    )
    del bids_basename

    # Generate a list of raw data paths (i.e., paths of individual runs)
    # we want to create epochs from.

    # Generate a unique event name -> event code mapping that can be used
    # across all runs.
    event_name_to_code_map = annotations_to_events(raw_paths=raw_fnames)

    epochs = None
    sac_epochs_list = []
    # Compute the union of bad channels across all runs/tasks upfront so that
    # mne.concatenate_epochs() doesn't raise due to mismatched info['bads'].
    run_bads = [mne.io.read_info(f)["bads"] for f in raw_fnames]
    all_bads = sorted(set().union(*run_bads))
    if any(sorted(bads) != all_bads for bads in run_bads):
        msg = f"Bad channels differ across runs. Using union ({len(all_bads)})."
        logger.info(**gen_log_kwargs(message=msg))
    del run_bads
    for idx, ((run, task), raw_fname) in enumerate(zip(cfg.runs_tasks, raw_fnames)):
        msg = f"Processing raw data from {raw_fname.basename}"
        logger.info(**gen_log_kwargs(message=msg))
        raw = mne.io.read_raw_fif(raw_fname)
        raw.info["bads"] = all_bads

        picks = raw.get_channel_types(unique=True)
        # if we have M/EEG data but only want to process EEG data, we need to remove
        # the EEG data here to avoid issues with ICA application later.
        # picking just the cfg.datatype will exclude stuff like EOG channels that
        # are needed for analysis.
        if "eeg" not in cfg.datatype and "eeg" in picks:
            picks.remove("eeg")
        raw.pick(picks=picks).load_data()

        # Produce high-pass filtered version of the data for ICA.
        # Sanity check – make sure we're using the correct data!
        if cfg.raw_resample_sfreq is not None:
            assert np.allclose(raw.info["sfreq"], cfg.raw_resample_sfreq)

        if idx == 0:
            # We have to do some gymnastics here to permit for example 128 Hz-sampled
            # data to be used with mne-icalabel, which wants data low-pass filtered
            # at 100 Hz
            h_freq = cfg.ica_h_freq
            nyq = raw.info["sfreq"] / 2.0
            if h_freq is not None and h_freq >= nyq:
                msg = (
                    f"Low-pass filter cutoff {h_freq} Hz is higher "
                    f"than Nyquist {nyq} Hz"
                )
                if cfg.ica_use_icalabel:
                    msg += ", setting to None for compatibility with MNE-ICALabel."
                    logger.warning(**gen_log_kwargs(message=msg))
                    h_freq = None
                else:
                    raise ValueError(msg)
            msg = ""
            if cfg.ica_l_freq is not None and h_freq is not None:
                msg = (
                    f"Applying band-pass filter with {cfg.ica_l_freq}-{h_freq} "
                    "Hz cutoffs"
                )
            elif cfg.ica_l_freq is not None:
                msg = f"Applying high-pass filter with {cfg.ica_l_freq} Hz cutoff"
            elif h_freq is not None:
                msg = f"Applying low-pass filter with {h_freq} Hz cutoff"
            if msg:
                logger.info(**gen_log_kwargs(message=msg))
            del nyq

        if cfg.ica_l_freq is not None or h_freq is not None:
            raw.filter(l_freq=cfg.ica_l_freq, h_freq=h_freq, n_jobs=1)

        # Only keep the subset of the mapping that applies to the current run
        event_id = event_name_to_code_map.copy()
        for event_name in event_id.copy().keys():
            if event_name not in raw.annotations.description:
                del event_id[event_name]

        if idx == 0:
            msg = "Creating task-related epochs …"
            logger.info(**gen_log_kwargs(message=msg))
        these_epochs = make_epochs(
            subject=subject,
            session=session,
            task=cfg.all_tasks[0],
            conditions=cfg.conditions,
            raw=raw,
            event_id=event_id,
            tmin=cfg.epochs_tmin,
            tmax=cfg.epochs_tmax,
            custom_metadata=cfg.epochs_custom_metadata,
            metadata_tmin=cfg.epochs_metadata_tmin,
            metadata_tmax=cfg.epochs_metadata_tmax,
            metadata_keep_first=cfg.epochs_metadata_keep_first,
            metadata_keep_last=cfg.epochs_metadata_keep_last,
            metadata_query=cfg.epochs_metadata_query,
            event_repeated=cfg.event_repeated,
            epochs_decim=cfg.epochs_decim,
            task_is_rest=cfg.task_is_rest,
            rest_epochs_duration=cfg.rest_epochs_duration,
            rest_epochs_overlap=cfg.rest_epochs_overlap,
        )

        these_epochs.load_data()  # Remove reference to raw
        # Optional: Create epochs around saccade onsets for OptiCAT augmentation
        if cfg.ica_opticat:
            sac = make_saccade_epochs(
                raw,
                description=cfg.ica_opticat_saccade_description,
                tmin=cfg.ica_opticat_window[0],
                tmax=cfg.ica_opticat_window[1],
                decim=cfg.epochs_decim,
            )
            if sac is None:
                msg = f"OptiCAT: no '{cfg.ica_opticat_saccade_description}' events "
                f"in {raw_fname.basename}"
                logger.warning(**gen_log_kwargs(message=msg))
            else:
                sac_epochs_list.append(sac)
        del raw  # free memory

        # TODO: This creates epochs for all tasks using tmin/tmax from the first task
        # only. Hopefully that's good enough but it's a bit of a hack...
        if epochs is None:
            epochs = these_epochs
        else:
            epochs = mne.concatenate_epochs([epochs, these_epochs], on_mismatch="warn")

        del these_epochs
    del run
    assert epochs is not None

    _set_eeg_reference(epochs, cfg=cfg, apply=cfg.ica_use_icalabel)

    ar_reject_log = ar_n_interpolate_ = None
    ica_reject = None
    if cfg.ica_reject == "autoreject_local":
        msg = (
            "Using autoreject to find bad epochs for ICA "
            "(no interpolation will be performend)"
        )
        logger.info(**gen_log_kwargs(message=msg))
        ar = autoreject.AutoReject(
            n_interpolate=cfg.autoreject_n_interpolate,
            random_state=cfg.random_state,
            n_jobs=exec_params.n_jobs,
            verbose=False,
        )
        ar.fit(epochs)
        ar_reject_log = ar.get_reject_log(epochs)
        epochs = epochs[~ar_reject_log.bad_epochs]

        n_epochs_before_reject = len(epochs)
        n_epochs_rejected = ar_reject_log.bad_epochs.sum()
        n_epochs_after_reject = n_epochs_before_reject - n_epochs_rejected

        ar_n_interpolate_ = ar.n_interpolate_
        msg = (
            f"autoreject marked {n_epochs_rejected} epochs as bad "
            f"(cross-validated n_interpolate limit: {ar_n_interpolate_})"
        )
        logger.info(**gen_log_kwargs(message=msg))
        del ar
    else:
        # Reject epochs based on peak-to-peak rejection thresholds
        ica_reject = _get_reject(
            subject=subject,
            session=session,
            reject=cfg.ica_reject,
            ch_types=cfg.ch_types,
            param="ica_reject",
        )
        n_epochs_before_reject = len(epochs)
        epochs.drop_bad(reject=ica_reject)
        n_epochs_after_reject = len(epochs)
        n_epochs_rejected = n_epochs_before_reject - n_epochs_after_reject

        msg = (
            f"Removed {n_epochs_rejected} of {n_epochs_before_reject} epochs via PTP "
            f"rejection thresholds: {ica_reject}"
        )
        logger.info(**gen_log_kwargs(message=msg))
        ar = None

    if 0 < n_epochs_after_reject < 0.5 * n_epochs_before_reject:
        msg = (
            "More than 50% of all epochs rejected. Please check the "
            "rejection thresholds."
        )
        logger.warning(**gen_log_kwargs(message=msg))
    elif n_epochs_after_reject == 0:
        rejection_type = (
            cfg.ica_reject if cfg.ica_reject == "autoreject_local" else "PTP-based"
        )
        raise RuntimeError(
            f"No epochs remaining after {rejection_type} rejection. Cannot continue."
        )

    msg = f"Saving {n_epochs_after_reject} ICA epochs to disk."
    logger.info(**gen_log_kwargs(message=msg))
    epochs.save(
        out_files["epochs"],
        overwrite=True,
        split_naming="bids",
        split_size=cfg._epochs_split_size,
    )
    _update_for_splits(out_files, "epochs")

    msg = f"Calculating ICA solution using method: {cfg.ica_algorithm}."
    logger.info(**gen_log_kwargs(message=msg))

    ica_fit_data = epochs
    # Optional: Augment ICA fitting data with saccade epochs for OptiCAT
    if cfg.ica_opticat:
        if not sac_epochs_list:
            raise RuntimeError(
                f"ica_opticat=True, but no {cfg.ica_opticat_saccade_description} annotations"
                f" were found in any run."
                f"Change'ica_opticat_saccade_description' according to your naming."
            )
        else:
            sac = mne.concatenate_epochs(sac_epochs_list, on_mismatch="warn")
            _set_eeg_reference(sac, cfg=cfg, apply=cfg.ica_use_icalabel)
            if ica_reject is not None:  # same PTP thresholds as the task epochs
                sac.drop_bad(reject=ica_reject)
            if cfg.ica_opticat_remove_epochmean:
                sac.apply_baseline((None, None))
            if len(sac) > 0:
                base = epochs.get_data()  # (n_ep, n_ch, n_t)
                base = base.transpose(1, 0, 2).reshape(base.shape[1], -1)
                sac_data = sac.get_data(picks=epochs.ch_names)
                aug = opticat_augment(
                    base, sac_data, ow_factor=cfg.ica_opticat_ow_factor
                )
                ica_fit_data = mne.io.RawArray(aug, epochs.info.copy(), verbose=False)
                msg = (
                    f"OptiCAT: appended {aug.shape[1] - base.shape[1]} samples "
                    f"from {len(sac)} saccade windows (ow_factor="
                    f"{cfg.ica_opticat_ow_factor})."
                )
                logger.info(**gen_log_kwargs(message=msg))
            del sac

    # NEU
    if cfg.ica_algorithm == "jamica":
        try:
            from jamica import fit_ica
        except ImportError as exc:
            raise ImportError(
                "ica_algorithm='jamica' requires the optional package `jamica`."
            ) from exc
        from jamica.backend import HAS_JAX

        if not HAS_JAX:
            msg = (
                "jamica is running without JAX (NumPy fallback), which is much "
                "slower. Install it with: pip install 'jamica[jax]'"
            )
            logger.warning(**gen_log_kwargs(message=msg))
        fit_data = _as_raw(ica_fit_data, ch_types=cfg.ch_types)
        ica = fit_ica(
            fit_data,
            n_components=cfg.ica_n_components,
            max_iter=cfg.ica_max_iterations,
            random_state=cfg.random_state,
            fit_params=cfg.ica_jamica_params,
        )
        res = getattr(ica, "amica_result_", None)
        if res is not None:
            msg = (
                f"AMICA rejected {res.n_rejected_} samples "
                f"({res.n_rejected_ / fit_data.n_times:.1%})."
            )
            logger.info(**gen_log_kwargs(message=msg))
    else: 
        algorithm = cfg.ica_algorithm
        fit_params = None

        if algorithm == "picard":
            fit_params = dict(fastica_it=5)
        elif algorithm == "picard-extended_infomax":
            algorithm = "picard"
            fit_params = dict(ortho=False, extended=True)
        elif algorithm == "extended_infomax":
            algorithm = "infomax"
            fit_params = dict(extended=True)

        ica = ICA(
            method=algorithm,
            random_state=cfg.random_state,
            n_components=cfg.ica_n_components,
            fit_params=fit_params,
            max_iter=cfg.ica_max_iterations,
        )
        # TODO: Check whether `cfg.ch_types` is the best solution since it only 
        # includes eeg/meg channels not e.g. eog
        ica.fit(ica_fit_data, picks=cfg.ch_types, decim=cfg.ica_decim)
    explained_var = (
        ica.pca_explained_variance_[: ica.n_components_].sum()
        / ica.pca_explained_variance_.sum()
    )
    msg = (
        f"Fit {ica.n_components_} components (explaining "
        f"{round(explained_var * 100, 1)}% of the variance) in "
        f"{ica.n_iter_} iterations."
    )
    logger.info(**gen_log_kwargs(message=msg))
    msg = "Saving ICA solution to disk."
    logger.info(**gen_log_kwargs(message=msg))
    ica.save(out_files["ica"], overwrite=True)

    # Add to report
    tags = ("ica", "epochs")
    title = "ICA: epochs for fitting"
    with _open_report(
        cfg=cfg,
        exec_params=exec_params,
        subject=subject,
        session=session,
        task=cfg.all_tasks[0],
    ) as report:
        report.add_epochs(
            epochs=epochs,
            title=title,
            drop_log_ignore=(),
            replace=True,
            tags=tags,
        )
        if cfg.ica_reject == "autoreject_local":
            assert ar_reject_log is not None
            caption = (
                f"Autoreject was run to produce cleaner epochs before fitting ICA. "
                f"{ar_reject_log.bad_epochs.sum()} epochs were rejected because more "
                f"than {ar_n_interpolate_} channels were bad (cross-validated "
                f"n_interpolate limit; excluding globally bad and non-data channels, "
                f"shown in white). Note that none of the blue segments were actually "
                f"interpolated before submitting the data to ICA. This is following "
                f"the recommended approach for ICA described in the the Autoreject "
                f"documentation."
            )
            fig = ar_reject_log.plot(
                orientation="horizontal", aspect="auto", show=False
            )
            report.add_figure(
                fig=fig,
                title="Autoreject cleaning",
                section=title,
                caption=caption,
                tags=tags + ("autoreject",),
                replace=True,
            )
            plt.close(fig)
            del caption
    return _prep_out_files(exec_params=exec_params, out_files=out_files)


def get_config(
    *,
    config: SimpleNamespace,
    subject: str,
    session: str | None = None,
) -> SimpleNamespace:
    # Not necessarily the right thing to do here, but since we can't concat epochs of
    # different lengths, let's use the average tmin/tmax across tasks
    epochs_tmin, epochs_tmax = _get_task_average_epochs_tlims(config=config)
    cfg = SimpleNamespace(
        conditions=config.conditions,
        runs_tasks=get_runs_tasks(
            config=config, subject=subject, session=session, which=("runs",)
        ),
        task_is_rest=config.task_is_rest,
        ica_h_freq=config.ica_h_freq,
        ica_l_freq=config.ica_l_freq,
        ica_algorithm=config.ica_algorithm,
        ica_n_components=config.ica_n_components,
        ica_max_iterations=config.ica_max_iterations,
        ica_decim=config.ica_decim,
        ica_reject=config.ica_reject,
        ica_use_icalabel=config.ica_use_icalabel,
        autoreject_n_interpolate=config.autoreject_n_interpolate,
        random_state=config.random_state,
        ch_types=config.ch_types,
        epochs_decim=config.epochs_decim,
        raw_resample_sfreq=config.raw_resample_sfreq,
        epochs_tmin=epochs_tmin,
        epochs_tmax=epochs_tmax,
        eeg_reference=get_eeg_reference(config),
        eeg_online_reference_channel=config.eeg_online_reference_channel,
        drop_channel_after_rereference=config.drop_channel_after_rereference,
        eeg_template_montage=config.eeg_template_montage,
        processing="eyelink"
        if config.sync_eyelink
        else "filt"
        if config.regress_artifact is None
        else "regress",
        _epochs_split_size=config._epochs_split_size,
        **_epochs_kwargs(config=config),
        **_bids_kwargs(config=config),
        ica_opticat=config.ica_opticat,
        ica_opticat_ow_factor=config.ica_opticat_ow_factor,
        ica_opticat_saccade_description=config.ica_opticat_saccade_description,
        ica_opticat_window=config.ica_opticat_window,
        ica_opticat_remove_epochmean=config.ica_opticat_remove_epochmean,
        ica_jamica_params=config.ica_jamica_params,
    )
    return cfg


def main(*, config: SimpleNamespace) -> None:
    """Run ICA."""
    if config.spatial_filter != "ica":
        logger.info(**gen_log_kwargs(message="SKIP"))
        return

    ss = _get_ss(config=config)
    with get_parallel_backend(config.exec_params):
        parallel, run_func = parallel_func(
            run_ica, exec_params=config.exec_params, n_iter=len(ss)
        )
        logs = parallel(
            run_func(
                cfg=get_config(config=config, subject=subject),
                exec_params=config.exec_params,
                subject=subject,
                session=session,
            )
            for subject, session in ss
        )
    save_logs(config=config, logs=logs)

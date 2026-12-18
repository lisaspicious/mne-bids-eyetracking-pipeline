import json
import os.path
import re
from types import SimpleNamespace

import mne
import numpy as np
import pandas as pd
from mne_bids import BIDSPath
from numpy.polynomial.polynomial import Polynomial

from ..._config_utils import (
    _bids_kwargs,
    _get_ss,
    _get_ssrt,
    get_runs_tasks,
)
from ..._logging import gen_log_kwargs, logger
from ..._parallel import get_parallel_backend, parallel_func
from ..._report import _open_report
from ..._run import _prep_out_files, _update_for_splits, failsafe_run, save_logs


def _is_sync_event(pattern: str, description: str, *, fullmatch: bool) -> bool:
    """Check whether an annotation description is a sync event."""
    if fullmatch:
        return re.fullmatch(pattern, description) is not None
    return re.search(pattern, description) is not None


def _gaussian(x, amplitude, mu, sigma):
    """Gaussian curve used for fitting the cross-correlation peak."""
    return amplitude * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


def _fit_gauss_to_xcorr(lags, corr, half_window):
    """Fit a Gaussian to the peak of the HEOG-ET cross-correlation."""
    from scipy.optimize import curve_fit

    peak_idx = np.argmax(corr)  # upward peak only
    mu0 = lags[peak_idx]  # initial guess for the peak location
    # restrict the fit to a window around the peak
    fit_mask = np.abs(lags - mu0) <= half_window
    base_mask = ~fit_mask
    # estimate the baseline from the lags outside the fit window
    baseline = np.median(corr[base_mask]) if base_mask.any() else 0.0
    p0 = (corr[peak_idx] - baseline, mu0, half_window / 3)
    amplitude, mu, sigma = curve_fit(
        _gaussian, lags[fit_mask], corr[fit_mask] - baseline, p0=p0
    )[0]
    return abs(amplitude), mu, abs(sigma), baseline


def _interp_nans(data):
    """Linearly interpolate NaNs in each row, e.g. blinks in gaze data."""
    out = np.array(data, dtype=float)
    idx = np.arange(out.shape[-1])
    for row in out:
        nan = np.isnan(row)
        if nan.any() and not nan.all():
            row[nan] = np.interp(idx[nan], idx[~nan], row[~nan])
    return out


def _estimate_et_latency(heog, gaze, sfreq, *, max_lag=0.3, h_freq=20.0):
    """Estimate how much the HEOG lags behind the gaze signal (in seconds)."""
    from scipy.signal import correlate

    n = min(len(heog), len(gaze))
    velocities = []
    for signal in (heog[:n], gaze[:n]):
        signal = mne.filter.filter_data(
            np.asarray(signal, dtype=float), sfreq, None, h_freq, verbose="error"
        )
        velocity = np.diff(signal)
        velocities.append((velocity - velocity.mean()) / velocity.std())
    v_heog, v_gaze = velocities
    # positive lag = HEOG later than gaze = eye-tracking data too early
    corr = correlate(v_heog, v_gaze, mode="full", method="fft") / len(v_heog)
    lags = np.arange(-len(v_gaze) + 1, len(v_heog))
    keep = np.abs(lags) <= round(max_lag * sfreq)
    lags, corr = lags[keep], corr[keep]
    best = np.argmax(np.abs(corr))
    return float(lags[best] / sfreq), float(abs(corr[best]))


def _get_fixed_et_latency(cfg, raw_et):
    """Return the fixed eye-tracking latency (in seconds) for this recording."""
    if not isinstance(cfg.sync_et_latency, dict):
        return cfg.sync_et_latency
    et_sfreq = round(raw_et.info["sfreq"])
    if et_sfreq not in cfg.sync_et_latency:
        raise ValueError(
            "No sync_et_latency given for eye-tracking data recorded at "
            f"{et_sfreq} Hz (known: {sorted(cfg.sync_et_latency)})."
        )
    return cfg.sync_et_latency[et_sfreq]


def _estimate_run_latency(cfg, raw, raw_et, sync_times, et_sync_times):
    """Estimate the eye-tracking latency of one run and check its quality."""
    heog_ch, et_ch, bipolar = _check_HEOG_ET_vars(cfg)
    # Work on copies with only HEOG and gaze; the original data are aligned
    # later with the chosen latency.
    if bipolar:
        heog_raw = mne.set_bipolar_reference(
            raw.copy().pick(list(cfg.sync_heog_ch)),
            *cfg.sync_heog_ch,
            ch_name=heog_ch,
        )
    else:
        heog_raw = raw.copy().pick([heog_ch])
    gaze_raw = raw_et.copy().pick(et_ch)
    # bridge blinks (NaN) so they do not show up as huge gaze velocities
    gaze_raw.apply_function(lambda x: _interp_nans(x[np.newaxis])[0], picks="all")
    mne.preprocessing.realign_raw(
        heog_raw, gaze_raw, sync_times, et_sync_times, verbose="error"
    )
    sfreq = heog_raw.info["sfreq"]
    heog = heog_raw.get_data(picks=[heog_ch])[0]
    gaze = np.nanmean(gaze_raw.get_data(picks="all"), axis=0)  # mean of both eyes

    latency, r = _estimate_et_latency(heog, gaze, sfreq)
    half = min(len(heog), len(gaze)) // 2
    latency_1, _ = _estimate_et_latency(heog[:half], gaze[:half], sfreq)
    latency_2, _ = _estimate_et_latency(heog[half:], gaze[half:], sfreq)
    split_diff = abs(latency_1 - latency_2)

    # written as "not ... >=" so that NaN values also fail the checks
    reasons = []
    if not r >= cfg.sync_et_latency_min_r:
        reasons.append(f"r = {r:.2f} < {cfg.sync_et_latency_min_r}")
    if not split_diff <= cfg.sync_et_latency_max_split_diff:
        reasons.append(f"halves differ by {split_diff * 1000:.0f} ms")
    low, high = cfg.sync_et_latency_range
    if not low <= latency <= high:
        reasons.append(
            f"{latency * 1000:.0f} ms outside {low * 1000:.0f}-{high * 1000:.0f} ms"
        )
    return dict(
        latency=latency,
        r=r,
        latency_first_half=latency_1,
        latency_second_half=latency_2,
        split_diff=split_diff,
        passed=not reasons,
        reasons=reasons,
    )


def _get_starttime_anchors(et_fname, raw_et, n_anchors=20):
    """Return EEG and ET anchor times from the StartTime of a BIDS ET sidecar.

    Sample k of the eye-tracking recording lies at StartTime + k / SamplingFrequency
    seconds on the EEG time axis. The returned pairs describe this mapping, so it
    can be applied with ``realign_raw`` like pairs of sync events.
    """
    sidecar_fname = et_fname.copy().update(extension=".json").fpath
    sidecar = json.loads(sidecar_fname.read_text())
    if "StartTime" not in sidecar:
        raise ValueError(
            f"sync_method='starttime' needs StartTime in {sidecar_fname.name}."
        )
    et_times = np.linspace(0, raw_et.times[-1], n_anchors)
    return sidecar["StartTime"] + et_times, et_times, sidecar


def _pair_closest(raw_onsets, et_onsets, *, max_diff):
    """Pair each EEG onset with the closest ET onset (within max_diff seconds)."""
    raw_onsets = np.asarray(raw_onsets, dtype=float)
    et_onsets = np.asarray(et_onsets, dtype=float)
    if not len(raw_onsets) or not len(et_onsets):
        return raw_onsets[:0], et_onsets[:0]
    idx = np.abs(raw_onsets[:, None] - et_onsets[None, :]).argmin(axis=1)
    keep = np.abs(raw_onsets - et_onsets[idx]) <= max_diff
    return raw_onsets[keep], et_onsets[idx][keep]


def _mark_blinks_bad(raw, *, pre, post):
    """Add BAD_blink annotations around eye-tracking blinks.

    Each blink is extended by ``pre``/``post`` seconds. Saccades that overlap
    this window (blink-related saccades of the eye-tracker's event detector)
    are included, again extended by ``post``. Returns the number of blinks.
    """
    ann = raw.annotations
    desc = np.array([str(d).lower() for d in ann.description], dtype=str)
    blink = np.char.endswith(desc, "blink")
    sacc = np.char.endswith(desc, "saccade")
    starts = ann.onset[blink] - pre
    ends = ann.onset[blink] + ann.duration[blink] + post
    sac_on = ann.onset[sacc]
    sac_off = sac_on + ann.duration[sacc]
    for i in range(len(starts)):
        touch = (sac_on <= ends[i]) & (sac_off >= starts[i])
        if touch.any():
            starts[i] = min(starts[i], sac_on[touch].min())
            ends[i] = max(ends[i], sac_off[touch].max() + post)
    if len(starts):
        raw.annotations.append(starts, ends - starts, ["BAD_blink"] * len(starts))
    return len(starts)


def _check_HEOG_ET_vars(cfg):
    # helper function for sorting out heog and et channels
    bipolar = False
    if isinstance(cfg.sync_heog_ch, tuple):
        heog_ch = "bi_HEOG"
        bipolar = True
    else:
        heog_ch = cfg.sync_heog_ch

    if isinstance(cfg.sync_et_ch, tuple):
        et_ch = list(cfg.sync_et_ch)
    else:
        et_ch = [cfg.sync_et_ch]

    return heog_ch, et_ch, bipolar


def _mark_calibration_as_bad(raw, cfg):
    # marks recalibration beginnings and ends as one bad segment
    cur_idx = None
    cur_start_time = 0.0
    last_status = None
    for annot in raw.annotations:
        calib_match = re.match(cfg.sync_calibration_string, annot["description"])
        if not calib_match:
            continue
        calib_status, calib_idx = calib_match.group(1), calib_match.group(2)
        if calib_idx == cur_idx and calib_status == "end":
            duration = annot["onset"] - cur_start_time
            raw.annotations.append(
                cur_start_time, duration, f"BAD_Recalibrate {calib_idx}"
            )
            cur_idx, cur_start_time = None, 0.0
        elif calib_status == "start" and cur_idx is None:
            cur_idx = calib_idx
            cur_start_time = annot["onset"]
        elif calib_status == last_status:
            logger.info(
                **gen_log_kwargs(
                    message=f"Encountered apparent duplicate calibration event ({calib_status}, {calib_idx}) - skipping"
                )
            )
        elif calib_status == "start" and cur_idx is not None:
            raise ValueError(
                f"Annotation {annot['description']} could not be assigned membership"
            )
        last_status = calib_status

    return raw


def _get_bids_et_path(
    *,
    cfg: SimpleNamespace,
    subject: str,
    session: str | None,
    run: str | None,
    task: str | None,
) -> BIDSPath:
    """Return the path of the left-eye BIDS eye-tracking recording (BEP020).

    BIDS eye-tracking data are stored next to the EEG data and share its
    entities, e.g. ``sub-01_task-x_recording-eye1_physio.tsv.gz``.
    """
    return BIDSPath(
        subject=subject,
        session=session,
        task=task,
        run=run,
        acquisition=cfg.acq,
        recording="eye1",
        datatype=cfg.datatype,
        suffix="physio",
        extension=".tsv.gz",
        root=cfg.bids_root,
        check=False,
    )


def get_input_fnames_sync_eyelink(
    *,
    cfg: SimpleNamespace,
    subject: str,
    session: str | None,
    run: str,
    task: str | None,
) -> dict:

    # Get from config file whether `task` is specified in the et file name
    if cfg.et_has_task == True:
        et_task = task
    else:
        et_task = None

    bids_basename = BIDSPath(
        subject=subject,
        session=session,
        run=run,
        task=task,
        acquisition=cfg.acq,
        recording=cfg.rec,
        space=cfg.space,
        datatype=cfg.datatype,
        root=cfg.deriv_root,
        check=False,
        extension=".fif",
    )

    et_bids_basename = BIDSPath(
        subject=subject,
        session=session,
        task=et_task,
        acquisition=cfg.acq,
        recording=cfg.rec,
        datatype="misc",
        root=cfg.bids_root,
        suffix="et",
        check=False,
        extension=".asc",
    )

    in_files = dict()

    key = f"raw_run-{run}"
    in_files[key] = bids_basename.copy().update(processing=cfg.processing, suffix="raw")

    # Prefer BIDS eye-tracking data (BEP020) stored next to the EEG data
    bids_et_path = _get_bids_et_path(
        cfg=cfg, subject=subject, session=session, run=run, task=task
    )
    if os.path.isfile(bids_et_path):
        msg = f"Found BIDS eye-tracking file: {bids_et_path.basename}"
        logger.info(**gen_log_kwargs(message=msg))
        in_files[f"et_run-{run}"] = bids_et_path
        # read_raw_bids also reads the sidecars, the second eye and the
        # physioevents; list them so that the cache notices when they change.
        for recording in ("eye1", "eye2"):
            for suffix in ("physio", "physioevents"):
                for extension in (".tsv.gz", ".json"):
                    path = bids_et_path.copy().update(
                        recording=recording, suffix=suffix, extension=extension
                    )
                    key = f"et_{recording}_{suffix}{extension}_run-{run}"
                    if path != bids_et_path and os.path.isfile(path):
                        in_files[key] = path
        return in_files

    if cfg.et_has_run:
        et_bids_basename.update(run=run)

    # _update_for_splits(in_files, key, single=True) # TODO: Find out if we need to add this or not

    if not os.path.isfile(et_bids_basename):
        logger.info(
            **gen_log_kwargs(
                message=f"Couldn't find {et_bids_basename} file. Trying suffix='physio' before checking .edf."
            )
        )
        et_bids_basename.update(suffix="physio")

        if not os.path.isfile(et_bids_basename):
            logger.info(
                **gen_log_kwargs(
                    message=f"Also couldn't find {et_bids_basename}; checking .edf for suffix='et'."
                )
            )
            et_bids_basename.update(suffix="et", extension=".edf")

            if not os.path.isfile(et_bids_basename):
                logger.error(
                    **gen_log_kwargs(
                        message=f"Also didn't find {et_bids_basename} file, last try, edf with suffix _physio"
                    )
                )
                et_bids_basename.update(suffix="physio")
                if not os.path.isfile(et_bids_basename):
                    logger.error(
                        **gen_log_kwargs(
                            message=f"Also didn't find {et_bids_basename} file, one of both needs to exist for ET sync."
                        )
                    )
                    if cfg.sync_eyelink_missing_et == "raise":
                        raise FileNotFoundError(
                            f"For run {run}, could not find a BIDS eye-tracking "
                            f"file ({bids_et_path.basename}) nor an .asc/.edf "
                            "file. Please double-check the file names."
                        )
                    msg = (
                        f"No eye-tracking file found for run {run}; the EEG "
                        "data will be passed on without eye-tracking channels."
                    )
                    logger.warning(**gen_log_kwargs(message=msg))
                    return in_files

    key = f"et_run-{run}"
    in_files[key] = et_bids_basename

    return in_files


@failsafe_run(
    get_input_fnames=get_input_fnames_sync_eyelink,
)
def sync_eyelink(
    *,
    cfg: SimpleNamespace,
    exec_params: SimpleNamespace,
    subject: str,
    session: str | None,
    run: str,
    task: str | None,
    in_files: dict,
) -> dict:
    """Run Sync for Eyelink."""
    import matplotlib.pyplot as plt
    from scipy.signal import correlate

    raw_fname = in_files.pop(f"raw_run-{run}")
    et_fname = in_files.pop(f"et_run-{run}", None)
    out_files = dict()
    bids_basename = raw_fname.copy().update(
        processing=None, split=None
    )  # TODO: Do we need the `split=None` here?
    out_files["eyelink_eeg"] = bids_basename.copy().update(
        processing="eyelink", suffix="raw"
    )
    del bids_basename

    if et_fname is None:
        # No eye-tracking data for this run (sync_eyelink_missing_et="skip"):
        # pass the EEG data on unchanged, because the following steps read
        # the *_proc-eyelink_raw.fif file.
        msg = "Saving EEG data without eye-tracking channels."
        logger.info(**gen_log_kwargs(message=msg))
        raw = mne.io.read_raw_fif(raw_fname, preload=True)
        raw.save(
            out_files["eyelink_eeg"],
            overwrite=True,
            split_naming="bids",
            split_size=cfg._raw_split_size,
        )
        _update_for_splits(out_files, "eyelink_eeg")
        return _prep_out_files(exec_params=exec_params, out_files=out_files)

    logger.info(
        **gen_log_kwargs(message=f"Found the following eye-tracking files: {et_fname}")
    )

    # Ideally, this would be done in one of the previous steps where all folders are created (in `_01_init_derivatives_dir.py`).
    logger.info(
        **gen_log_kwargs(message="Create `misc` folder for eye-tracking events.")
    )
    out_dir_misc = cfg.deriv_root / f"sub-{subject}"
    if session is not None:
        out_dir_misc /= f"ses-{session}"

    out_dir_misc /= "misc"
    out_dir_misc.mkdir(
        exist_ok=True, parents=True
    )  # TODO: Check whether the parameter settings make sense or if there is a danger that something could be accidentally overwritten

    # The extra events table is only written for EyeLink files; for BIDS
    # eye-tracking data, fixations/saccades/blinks are already available as
    # annotations (from *_physioevents.tsv.gz).
    write_et_events = et_fname.suffix != "physio"
    if write_et_events:
        out_files["eyelink_et_events"] = et_fname.copy().update(
            root=cfg.deriv_root, suffix="et_events", extension=".tsv"
        )

    msg = f"Syncing Eyelink ({et_fname.basename}) and EEG data ({raw_fname.basename})."
    logger.info(**gen_log_kwargs(message=msg))
    raw = mne.io.read_raw_fif(raw_fname, preload=True)

    # Using MNE-BIDS reader for eyetracking data if possible
    if et_fname.suffix == "physio":
        from mne_bids import read_raw_bids

        logger.info(
            **gen_log_kwargs(message="Reading BIDS eye-tracking data using MNE-BIDS.")
        )
        raw_et = read_raw_bids(et_fname, verbose=False)
        # Keep only eye-tracking physioevents; events from the EEG
        # events.tsv (also attached by mne-bids) have no channel names
        keep = [k for k, chs in enumerate(raw_et.annotations.ch_names) if len(chs)]
        raw_et.set_annotations(raw_et.annotations[keep])

        # mne-bids stores the SMI message text in extras; the sync regex matches
        # on descriptions, so use the message text as description
        ann = raw_et.annotations
        raw_et.annotations.description = np.array(
            [
                ex.get("message", d) if d == "message" else d
                for d, ex in zip(ann.description, ann.extras)
            ]
        )
    else:
        et_format = et_fname.extension
        if et_format == ".edf":
            logger.info(
                **gen_log_kwargs(
                    message=f"Converting {et_fname} file to `.asc` using edf2asc."
                )
            )
            import subprocess

            subprocess.run(
                ["edf2asc", et_fname], check=True
            )  # TODO: Still needs to be tested
            et_fname.update(extension=".asc")

        assert et_fname.extension == ".asc", (
            "ET file is neither an `.asc`, `.edf` nor a BIDS `.tsv.gz` file."
        )

        raw_et = mne.io.read_raw_eyelink(
            et_fname, find_overlaps=False
        )  # TODO: Make find_overlaps optional

    # If the user did not specify a regular expression for the eye-tracking sync events, it is assumed that it's
    # identical to the regex for the EEG sync events
    if not cfg.sync_eventtype_regex_et:
        cfg.sync_eventtype_regex_et = cfg.sync_eventtype_regex

    sync_msg = None
    if cfg.sync_method == "starttime":
        if et_fname.suffix != "physio":
            raise ValueError(
                "sync_method='starttime' needs BIDS eye-tracking data "
                "(*_physio.tsv.gz)."
            )
        sync_times, et_sync_times, et_sidecar = _get_starttime_anchors(et_fname, raw_et)
        sync_msg = (
            f"Eye-tracking data aligned via StartTime ({et_sidecar['StartTime']:.3f} s)"
        )
        sync_info = et_sidecar.get("HBNSynchronization")
        if isinstance(sync_info, dict):
            sync_msg += (
                f"; sidecar fit: {sync_info.get('n_anchors')} anchors, "
                f"max residual {sync_info.get('max_residual_seconds', np.nan) * 1000:.1f}"
                f" ms, drift {sync_info.get('drift_ppm', np.nan):.1f} ppm"
            )
        sync_msg += "."
        logger.info(**gen_log_kwargs(message=sync_msg))
    else:
        et_sync_times = [
            annotation["onset"]
            for annotation in raw_et.annotations
            if _is_sync_event(
                cfg.sync_eventtype_regex_et,
                annotation["description"],
                fullmatch=cfg.sync_eventtype_regex_fullmatch,
            )
        ]
        sync_times = [
            annotation["onset"]
            for annotation in raw.annotations
            if _is_sync_event(
                cfg.sync_eventtype_regex,
                annotation["description"],
                fullmatch=cfg.sync_eventtype_regex_fullmatch,
            )
        ]
        assert len(et_sync_times) == len(sync_times), (
            f"Detected eyetracking and EEG sync events were not of equal size ({len(et_sync_times)} vs {len(sync_times)}). Adjust your regular expressions via 'sync_eventtype_regex_et' and 'sync_eventtype_regex' accordingly"
        )
        assert len(sync_times) > 1, (
            f"Not enough distinct sync events for realignment ({len(sync_times)})"
        )  # else realign_raw fails its regression
    # logger.info(**gen_log_kwargs(message=f"{et_sync_times}"))
    # logger.info(**gen_log_kwargs(message=f"{sync_times}"))

    # Choose the eye-tracking latency: the fixed value from the config or,
    # with sync_et_latency_estimate="apply", the estimate for this run if it
    # passes all checks.
    fixed_latency = _get_fixed_et_latency(cfg, raw_et)
    latency = fixed_latency
    latency_msg = None
    if cfg.sync_et_latency_estimate != "off":
        if cfg.sync_heog_ch is None or cfg.sync_et_ch is None:
            msg = "Cannot estimate the eye-tracking latency without HEOG/ET channels."
            logger.warning(**gen_log_kwargs(message=msg))
        else:
            latency_info = _estimate_run_latency(
                cfg, raw, raw_et, sync_times, et_sync_times
            )
            use_estimate = (
                cfg.sync_et_latency_estimate == "apply" and latency_info["passed"]
            )
            if use_estimate:
                latency = latency_info["latency"]
            status = "used" if use_estimate else "not used"
            if latency_info["reasons"]:
                status += f" ({'; '.join(latency_info['reasons'])})"
            latency_msg = (
                "Estimated eye-tracking latency: "
                f"{latency_info['latency'] * 1000:.1f} ms "
                f"(r = {latency_info['r']:.2f}, halves "
                f"{latency_info['latency_first_half'] * 1000:.1f} / "
                f"{latency_info['latency_second_half'] * 1000:.1f} ms), {status}."
            )
            logger.info(**gen_log_kwargs(message=latency_msg))
            # save all values, so the thresholds can be chosen later
            latency_info.update(
                subject=subject,
                session=session,
                task=task,
                run=run,
                mode=cfg.sync_et_latency_estimate,
                fixed_latency=fixed_latency,
                applied_latency=latency,
            )
            out_files["et_latency"] = (
                out_files["eyelink_eeg"]
                .copy()
                .update(suffix="etlatency", extension=".json", check=False)
            )
            with open(out_files["et_latency"].fpath, "w") as fid:
                json.dump(latency_info, fid, indent=2)

    # Check whether the eye-tracking data contains nan values. If yes replace them with zeros.
    if np.isnan(raw_et.get_data()).any():
        # Set all nan values in the eye-tracking data to 0 (to make resampling possible)
        # TODO: Decide whether this is a good approach or whether interpolation (e.g. of blinks) is useful
        # TODO: Decide about setting the values (e.g. for blinks) back to nan after synchronising the signals
        # TODO: Tip: With `mne.preprocessing.annotate_nan` you could get the timings comparatively easy, and then after `realign_raw` put nans on top.
        np.nan_to_num(raw_et._data, copy=False, nan=0.0)
        logger.info(
            **gen_log_kwargs(
                message="The eye-tracking data contained nan values. They were replaced with zeros."
            )
        )

    # mne.preprocessing.eyetracking.interpolate_blinks(raw_et, buffer=(0.05, 0.05), interpolate_gaze=True)

    # realign_raw crops the data; without a measurement date the annotations
    # are not shifted along and end up misaligned or are dropped. Use MNE's
    # default anonymization date (2000-01-01) if none is set.
    if raw.info["meas_date"] is None:
        raw.set_meas_date(946684800)
    raw_et.set_meas_date(raw.info["meas_date"])

    # Align the data. The eye-tracking latency is corrected by shifting the
    # EEG target times, so the eye-tracking data end up `latency` seconds later.
    if latency:
        msg = f"Shifting eye-tracking data by {latency * 1000:.1f} ms."
        logger.info(**gen_log_kwargs(message=msg))
    mne.preprocessing.realign_raw(
        raw,
        raw_et,
        np.asarray(sync_times) + latency,
        et_sync_times,
    )

    # Add ET data to EEG
    raw.add_channels([raw_et], force_update_info=True)

    # Also add ET annotations to EEG
    # first mark et sync event descriptions so we can differentiate them later
    # TODO: For now all ET events will be marked with ET and added to the EEG annotations, maybe later filter for certain events only
    raw_et.annotations.description = np.array(
        list(map(lambda desc: "ET_" + desc, raw_et.annotations.description))
    )

    raw.set_annotations(
        mne.annotations._combine_annotations(
            raw.annotations,
            raw_et.annotations,
            0,
            raw.first_samp,
            raw_et.first_samp,
            raw.info["sfreq"],
        )
    )
    if cfg.remove_blink_saccades:
        n_blinks = _mark_blinks_bad(
            raw, pre=cfg.blink_buffer[0], post=cfg.blink_buffer[1]
        )
        msg = f"Marked {n_blinks} eye-tracking blinks (incl. buffer) as BAD_blink."
        logger.info(**gen_log_kwargs(message=msg))

    # the following code requires mne 1.11 - but there is a bug in reading eyelink-asc files so we can't use it
    # shift = (raw.first_samp - raw_et.first_samp) / raw.info["sfreq"]

    # et_shifted = mne.Annotations(
    #    onset=raw_et.annotations.onset + shift, # shift ET annotations to match EEG
    #    orig_time=raw.annotations.orig_time, # match orig_time to raw EEG
    #    duration=raw_et.annotations.duration,
    #    description=raw_et.annotations.description,
    #    ch_names=raw_et.annotations.ch_names,
    #    extras=raw_et.annotations.extras
    # )

    # raw.set_annotations(raw.annotations + et_shifted)

    msg = "Saving synced data to disk."
    logger.info(**gen_log_kwargs(message=msg))
    raw.save(
        out_files["eyelink_eeg"],
        overwrite=True,
        split_naming="bids",  # TODO: Find out if we need to add this or not
        split_size=cfg._raw_split_size,  # ???
    )
    # no idea what the split stuff is...
    _update_for_splits(
        out_files, "eyelink_eeg"
    )  # TODO: Find out if we need to add this or not

    if write_et_events:
        # Extract and concatenate eye-tracking event data frames
        et_dfs = raw_et._raw_extras[0]["dfs"]
        df_list = []  # List to collect extracted data frames before concatenation

        # Extract fixations, saccades and blinks data frames
        for df_name, trial_type in zip(
            ["fixations", "saccades", "blinks"], ["fixation", "saccade", "blink"]
        ):
            df = et_dfs[df_name]
            df["trial_type"] = trial_type
            df_list.append(df)

        et_combined_df = pd.concat(df_list, ignore_index=True)
        et_combined_df.rename(columns={"time": "onset"}, inplace=True)
        et_combined_df.sort_values(by="onset", inplace=True, ignore_index=True)
        et_combined_df = et_combined_df[  # Adapt column order
            [
                "onset",  # needs to be first (BIDS convention)
                "duration",
                "end_time",
                "trial_type",
                "eye",
                "fix_avg_x",
                "fix_avg_y",
                "fix_avg_pupil_size",
                "sacc_start_x",
                "sacc_start_y",
                "sacc_end_x",
                "sacc_end_y",
                "sacc_visual_angle",
                "peak_velocity",
            ]
        ]

        # Synchronize eye-tracking events with EEG data

        # Recalculate regression coefficients (because the realign_raw function does not output them)
        # Code snippet from `mne.preprocessing.realign_raw` function:
        # https://github.com/mne-tools/mne-python/blob/b44c46ae7f9b6ffc5318b5d64f12906c1f2d875c/mne/preprocessing/realign.py#L69-L71
        poly = Polynomial.fit(x=et_sync_times, y=sync_times, deg=1)
        converted = poly.convert(domain=(-1, 1))
        [zero_ord, first_ord] = converted.coef
        # print(zero_ord, first_ord)

        # Synchronize time stamps of ET events
        et_combined_df["onset"] = et_combined_df["onset"] * first_ord + zero_ord
        et_combined_df["end_time"] = et_combined_df["end_time"] * first_ord + zero_ord
        # TODO: To be super correct, we would need to recalculate duration column as well - but typically the slope is so close to "1" that this would typically result in <1ms differences

        msg = "Saving synced eye-tracking events to disk."
        logger.info(**gen_log_kwargs(message=msg))
        et_combined_df.to_csv(out_files["eyelink_et_events"], sep="\t", index=False)

    # Add to report
    fig, axes = plt.subplots(2, 2, figsize=(19.2, 19.2))
    msg = "Adding figure to report."
    logger.info(**gen_log_kwargs(message=msg))
    tags = ("sync", "eyelink")
    title = "Synchronize Eyelink"
    caption = (
        "The `realign_raw` function from MNE was used to align an Eyelink `asc` file to the M/EEG file."
        "The Eyelink-data was added as annotations and appended as new channels."
    )
    if latency:
        caption += f"\nThe eye-tracking data were shifted by {latency * 1000:.1f} ms."
    if latency_msg is not None:
        caption += f"\n{latency_msg}"
    if sync_msg is not None:
        caption += f"\n{sync_msg}"
    if cfg.sync_heog_ch is None or cfg.sync_et_ch is None:
        # we need both an HEOG channel and ET channel specified to do cross-correlation
        msg = "HEOG and/or ET channel not specified; cannot produce cross-correlation for report."
        logger.info(**gen_log_kwargs(message=msg))
        caption += "\nHEOG and/or eye tracking channels were not specified and no cross-correlation was performed."
        axes[0, 0].text(
            0.5,
            0.5,
            "HEOG/ET cross-correlation unavailable",
            fontsize=34,
            horizontalalignment="center",
            verticalalignment="center",
            transform=axes[0, 0].transAxes,
        )
        axes[0, 0].axis("off")
    else:
        # return _prep_out_files(exec_params=exec_params, out_files=out_files)
        # calculate cross correlation of HEOG with ET
        heog_ch, et_ch, bipolar = _check_HEOG_ET_vars(cfg)
        if bipolar:
            # create bipolar HEOG
            raw = mne.set_bipolar_reference(
                raw, *cfg.sync_heog_ch, ch_name=heog_ch, drop_refs=False
            )
        raw.filter(
            l_freq=cfg.sync_heog_highpass, h_freq=cfg.sync_heog_lowpass, picks=heog_ch
        )  # get rid of drift and high freq noise
        _mark_calibration_as_bad(raw, cfg)
        # extract HEOG and ET as arrays
        heog_array = raw.get_data(picks=[heog_ch], reject_by_annotation="omit")
        et_array = raw.get_data(picks=et_ch, reject_by_annotation="omit")
        if len(et_array) > 1:
            et_array = et_array.mean(axis=0, keepdims=True)
        # cross correlate them
        corr = correlate(heog_array[0], et_array[0], mode="same") / heog_array.shape[1]
        # plot cross correlation
        # figure out how much we plot
        midpoint = len(corr) // 2
        plot_samps = (
            (-cfg.sync_plot_samps, cfg.sync_plot_samps)
            if isinstance(cfg.sync_plot_samps, int)
            else cfg.sync_plot_samps
        )
        if isinstance(plot_samps, tuple):
            x_range = np.arange(plot_samps[0], plot_samps[1])
            y_range = np.arange(midpoint + plot_samps[0], midpoint + plot_samps[1])
        else:  # None
            y_range = np.arange(len(corr))
            x_range = y_range - midpoint
        # plot
        axes[0, 0].plot(x_range, corr[y_range], color="black")
        axes[0, 0].axvline(linestyle="--", alpha=0.3)
        axes[0, 0].set_title("Cross correlation HEOG and ET")
        axes[0, 0].set_xlabel("Samples")
        axes[0, 0].set_ylabel("X correlation")
        # calculate delay
        delay_idx = abs(corr).argmax() - midpoint
        delay_time = delay_idx * (raw.times[1] - raw.times[0])
        caption += f"\nThere was an estimated synchronisation delay of {delay_idx} samples ({delay_time:.3f} seconds.)"

        # Gaussian fit to the cross-correlation peak (diagnostic only)
        if cfg.sync_gauss_window is not None:
            try:
                amplitude, mu, sigma, baseline = _fit_gauss_to_xcorr(
                    x_range, corr[y_range], cfg.sync_gauss_window
                )
            except (RuntimeError, ValueError) as err:
                msg = f"Gaussian fit of the HEOG-ET cross-correlation failed: {err}"
                logger.warning(**gen_log_kwargs(message=msg))
            else:
                axes[0, 0].plot(
                    x_range,
                    _gaussian(x_range, amplitude, mu, sigma) + baseline,
                    linestyle="--",
                    linewidth=2,
                    color="tab:red",
                )
                caption += (
                    "\nEstimated synchronisation delay (Gaussian peak) = "
                    f"{mu:.1f} samples ({mu / raw.info['sfreq']:.3f} seconds)."
                )

    # regression between synced events
    # we assume here that these annotations are sequential pairs of the same event in raw and et. otherwise this will break
    raw_onsets = [
        annot["onset"]
        for annot in raw.annotations
        if not annot["description"].startswith("ET_")
        and _is_sync_event(
            cfg.sync_eventtype_regex,
            annot["description"],
            fullmatch=cfg.sync_eventtype_regex_fullmatch,
        )
    ]
    et_onsets = [
        annot["onset"]
        for annot in raw.annotations
        if annot["description"].startswith("ET_")
        and _is_sync_event(
            cfg.sync_eventtype_regex_et,
            annot["description"][3:],  # strip the "ET_" prefix
            fullmatch=cfg.sync_eventtype_regex_fullmatch,
        )
    ]

    if cfg.sync_method == "starttime":
        # counts may differ; pair each EEG sync event with the closest ET one
        raw_onsets, et_onsets = _pair_closest(raw_onsets, et_onsets, max_diff=0.2)
    elif len(raw_onsets) != len(et_onsets):
        raise ValueError(
            f"Lengths of raw {len(raw_onsets)} and ET {len(et_onsets)} onsets do not match."
        )
    if len(raw_onsets) >= 2:
        # regress and plot
        coef = np.polyfit(raw_onsets, et_onsets, 1)
        preds = np.poly1d(coef)(raw_onsets)
        resids = et_onsets - preds
        axes[0, 1].plot(raw_onsets, et_onsets, "o", alpha=0.3, color="black")
        axes[0, 1].plot(raw_onsets, preds, "--k")
        axes[0, 1].set_title("Regression")
        axes[0, 1].set_xlabel("Raw onsets (seconds)")
        axes[0, 1].set_ylabel("ET onsets (seconds)")
        # residuals
        axes[1, 0].plot(np.arange(len(resids)), resids, "o", alpha=0.3, color="black")
        axes[1, 0].axhline(linestyle="--")
        axes[1, 0].set_title("Residuals")
        axes[1, 0].set_ylabel("Residual (seconds)")
        axes[1, 0].set_xlabel("Samples")
        # histogram of distances between events in time
        axes[1, 1].hist(
            np.array(raw_onsets) - np.array(et_onsets),
            bins=11,
            range=(-5, 5),
            color="black",
        )
        axes[1, 1].set_title("Raw - ET event onset distances histogram")
        axes[1, 1].set_xlabel("milliseconds")
    # this doesn't seem to help, though it should...
    fig.tight_layout()

    with _open_report(
        cfg=cfg,
        exec_params=exec_params,
        subject=subject,
        session=session,
        run=run,
        task=task,
    ) as report:
        caption = caption
        report.add_figure(
            fig=fig,
            title="Eyelink data",
            section=title,
            caption=caption,
            tags=tags[1],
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
    # logger.info(**gen_log_kwargs(message=f"config {config}"))

    cfg = SimpleNamespace(
        runs_tasks=get_runs_tasks(
            config=config, subject=subject, session=session, which=("runs",)
        ),
        remove_blink_saccades=config.remove_blink_saccades,
        blink_buffer=config.blink_buffer,
        et_has_run=config.et_has_run,
        et_has_task=config.et_has_task,
        sync_eventtype_regex=config.sync_eventtype_regex,
        sync_eventtype_regex_et=config.sync_eventtype_regex_et,
        sync_eventtype_regex_fullmatch=config.sync_eventtype_regex_fullmatch,
        sync_eyelink_missing_et=config.sync_eyelink_missing_et,
        sync_method=config.sync_method,
        sync_et_latency=config.sync_et_latency,
        sync_et_latency_estimate=config.sync_et_latency_estimate,
        sync_et_latency_min_r=config.sync_et_latency_min_r,
        sync_et_latency_max_split_diff=config.sync_et_latency_max_split_diff,
        sync_et_latency_range=config.sync_et_latency_range,
        sync_heog_ch=config.sync_heog_ch,
        sync_et_ch=config.sync_et_ch,
        sync_heog_highpass=config.sync_heog_highpass,
        sync_heog_lowpass=config.sync_heog_lowpass,
        sync_plot_samps=config.sync_plot_samps,
        sync_gauss_window=config.sync_gauss_window,
        sync_calibration_string=config.sync_calibration_string,
        processing="filt" if config.regress_artifact is None else "regress",
        _raw_split_size=config._raw_split_size,
        **_bids_kwargs(config=config),
    )
    return cfg


def main(*, config: SimpleNamespace) -> None:
    """Sync Eyelink."""
    if not config.sync_eyelink:
        msg = "Skipping, sync_eyelink is set to False …"
        logger.info(**gen_log_kwargs(message=msg, emoji="skip"))
        return

    ssrt = _get_ssrt(config=config)
    with get_parallel_backend(config.exec_params):
        parallel, run_func = parallel_func(
            sync_eyelink,
            exec_params=config.exec_params,
            n_iter=len(_get_ss(config=config)),
        )
        logs = parallel(
            run_func(
                cfg=get_config(config=config, subject=subject),
                exec_params=config.exec_params,
                subject=subject,
                session=session,
                run=run,
                task=task,
            )
            for subject, session, run, task in ssrt
        )
    save_logs(config=config, logs=logs)

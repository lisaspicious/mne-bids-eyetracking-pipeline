"""Helpers for eye-tracking-informed ICA (OptiCAT)."""

import mne
import numpy as np



def make_saccade_epochs(
    raw: mne.io.BaseRaw,
    *,
    description: str,
    tmin: float,
    tmax: float,
    decim: int,
) -> mne.Epochs | None:
    """Create epochs around saccade onsets; None if there are no saccades."""
    if description not in raw.annotations.description:
        return None
    events, event_id = mne.events_from_annotations(
        raw, event_id={description: 1}, verbose=False
    )
    if len(events) == 0:
        return None

    # keep only the first event per sample; independet of 
    # the global "event_repeated" which belongs to the task epochs
    _, first = np.unique(events[:, 0], return_index=True)
    events = events[np.sort(first)]

    return mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        decim=decim,  # must match the task epochs (same sfreq)
        preload=True,
        verbose=False,
    )


def opticat_augment(
    data: np.ndarray, saccade_data: np.ndarray, *, ow_factor: float
) -> np.ndarray:
    """Append repeated saccade windows to continuous data.

    data: (n_channels, n_times); saccade_data: (n_windows, n_channels, n_win_times).
    The appended length is ``ow_factor * data.shape[1]`` samples.
    """
    sac = np.concatenate(list(saccade_data), axis=1)
    target = int(round(ow_factor * data.shape[1]))
    if target == 0:
        return data
    reps = int(np.ceil(target / sac.shape[1]))
    sac = np.tile(sac, (1, reps))[:, :target]
    return np.concatenate([data, sac], axis=1)

# TODO: entscheiden ob in separate Datei, da für Jamica
def _as_raw(inst, *, ch_types):
    """Return continuous EEG data (good channels only) for fitters needing Raw."""
    if isinstance(inst, mne.io.BaseRaw):
        raw = inst.copy()
    else:
        data = inst.get_data()
        data = data.transpose(1, 0, 2).reshape(data.shape[1], -1)
        raw = mne.io.RawArray(data, inst.info.copy(), verbose=False)
    return raw.pick(ch_types, exclude="bads")

"""Helpers for eye-tracking-informed ICA (OptiCAT)."""

import mne
import numpy as np

# NEU komplett 

def make_saccade_epochs(
    raw: mne.io.BaseRaw,
    *,
    description: str,
    tmin: float,
    tmax: float,
    decim: int,
    event_repeated="error"
) -> mne.Epochs | None:
    """Create epochs around saccade onsets; None if there are no saccades."""
    if description not in raw.annotations.description:
        return None
    events, event_id = mne.events_from_annotations(
        raw, event_id={description: 1}, verbose=False
    )
    if len(events) == 0:
        return None

    # --- temporärer Test ---
    u, c = np.unique(events[:, 0], return_counts=True)
    print(f"{len(events)} events, {(c > 1).sum()} duplicated samples")
    # -----------------------
    
    return mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        decim=decim,  # must match the task epochs (same sfreq)
        event_repeated=event_repeated, 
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
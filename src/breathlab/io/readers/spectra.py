"""Shared import rules of the readers that yield the signal kind ``spectra``.

Rules (DESIGN §4.1): MS1 scans that hold no peak are removed and not counted; peaks
below the intensity cut-off are dropped *before* the TIC is formed; a scan emptied by
the cut-off keeps its number (``spec_id``) but contributes no rows, so the time axis is
not shifted.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

TIC_CUTOFF_DEFAULT = 50.0  # absolute intensity; a choice without a source
COLUMNS = ["spec_id", "time", "tic", "mz", "intensity", "intensity_norm"]


def spectra_table(
    scans: Iterable[tuple[float, np.ndarray, np.ndarray]], cutoff: float
) -> tuple[pd.DataFrame, int]:
    """Peak table of MS1 scans given as (minutes, m/z, intensity), and the number of
    scans counted. An empty table means no peak reached the cut-off."""
    spec_ids, times, tics, mzs, ints = [], [], [], [], []
    spec_id = -1  # counts non-empty MS1 scans (instrument scan IDs are not usable)
    for minutes, mz, intensity in scans:
        if len(mz) == 0 or len(intensity) == 0:
            continue  # empty after centroiding: removed, not counted
        spec_id += 1
        keep = intensity >= cutoff
        if not keep.any():
            continue  # emptied by the cut-off: keeps its number, no rows
        kept_mz, kept_i = mz[keep], intensity[keep]
        n = len(kept_i)
        spec_ids.append(np.full(n, spec_id))
        times.append(np.full(n, float(minutes)))
        tics.append(np.full(n, float(kept_i.sum())))
        mzs.append(kept_mz)
        ints.append(kept_i)
    if not spec_ids:
        return pd.DataFrame(columns=COLUMNS), spec_id + 1
    tic = np.concatenate(tics)
    intensity_all = np.concatenate(ints)
    signal = pd.DataFrame(
        {
            "spec_id": np.concatenate(spec_ids).astype(np.int64),
            "time": np.concatenate(times),
            "tic": tic,
            "mz": np.concatenate(mzs),
            "intensity": intensity_all,
            "intensity_norm": intensity_all / tic,
        }
    )
    return signal, spec_id + 1

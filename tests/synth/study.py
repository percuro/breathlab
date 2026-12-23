"""Synthetic study folders with every known file-name quirk (made-up IDs only)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from synth.mzml import write_mzml
from synth.nos import write_nos

# name -> header start time; all IDs are invented
STUDY_FILES: dict[str, datetime] = {
    "A/20240312-1015_abc12-A_T0_SN12345.nos": datetime(2024, 3, 12, 10, 15),  # standard
    "A/120324-1030_abc12-b_T0_SN12345.nos": datetime(2024, 3, 12, 10, 30),  # DDMMYY, 'b'
    "20240313-0900_xyz7-A_SN12345.nos": datetime(2024, 3, 13, 9, 0),  # no timepoint
    "B/20240314-0900_xyz7-A_T1.nos": datetime(2024, 3, 14, 9, 0),  # no device token
    "B/20290315-0900_qq3-A_T0_SN12345.nos": datetime(2024, 3, 15, 9, 0),  # year typo
    "B/20240315-1000_qq3-A_T0_rerun_SN12345.nos": datetime(2024, 3, 15, 10, 0),  # re-run
}
STUDY_STRAY = ("sample_broken.nos", "notes.txt")


def make_nos_study(root: Path) -> Path:
    for index, (name, start) in enumerate(STUDY_FILES.items()):
        write_nos(root / name, start=start, seed=index, version="2.3")
    for name in STUDY_STRAY:
        (root / name).write_text("not a measurement", encoding="utf-8")
    return root


# name -> (start, n_scans)
MS_FILES: dict[str, tuple[str, int]] = {
    "pos/pos_ab12_20240312.mzML": ("2024-03-12T10:00:00", 60),
    "pos/pos_ab12_direct_20240312.mzML": ("2024-03-12T11:00:00", 60),
    "neg/neg_ab12_20240312.mzML": ("2024-03-12T12:00:00", 60),
    "pos/pos_cd34_bag_20240313-Sample 1.mzML": ("2024-03-13T09:00:00", 60),
    "pos/pos_cd34_bag_20240313-Sample 2.mzML": ("2024-03-13T09:30:00", 60),
    "pos/pos_ef56x_20240314.mzML": ("2024-03-15T09:00:00", 60),  # header date != name date
    "pos/excluded/pos_cd34_bag_20240313-TuneSampleID.mzML": ("2024-03-13T08:00:00", 60),
}


def make_ms_study(root: Path) -> Path:
    for index, (name, (start, n_scans)) in enumerate(MS_FILES.items()):
        write_mzml(root / name, start=start, n_scans=n_scans, breath=(20, 45), seed=index)
    return root

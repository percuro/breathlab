"""Descriptive GC-MS annotation against an MSP library (dev log M28). Synthetic data
and an invented library only."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from test_gcms import ALKANE_RT, MARKER, PEAK, config, study

from breathlab.annotate import cosine, read_msp

LIBRARY = """Name: Compound A
Comments: invented; RI=886
Num Peaks: 2
43 999; 58 500

Name: Compound B
RI: 988
Num Peaks: 2
71 999
85 400

Name: Decoy
Num Peaks: 3
57 999; 71 600; 85 350
"""


def write_library(tmp_path: Path) -> Path:
    path = tmp_path / "library.msp"
    path.write_text(LIBRARY, encoding="utf-8")
    return path


def test_msp_entries_and_retention_indices(tmp_path: Path) -> None:
    entries = read_msp(write_library(tmp_path))
    assert [e.name for e in entries] == ["Compound A", "Compound B", "Decoy"]
    assert [e.ri for e in entries] == [886.0, 988.0, None]
    assert entries[1].mz.tolist() == [71.0, 85.0] and entries[2].intensity.tolist()[1] == 600


def test_cosine_similarity() -> None:
    a = pd.Series({43.0: 1.0, 58.0: 0.5})
    assert cosine(a, a * 3, 30, 200) == pytest.approx(1.0)
    assert cosine(a, pd.Series({57.0: 1.0}), 30, 200) == 0.0
    assert cosine(a, pd.Series({43.0: 1.0, 20.0: 5.0}), 30, 200) == pytest.approx(1 / 1.25**0.5)


def test_targeted_windows_get_their_compounds(tmp_path: Path, write_config) -> None:
    from breathlab.runner import execute_run

    root = study(tmp_path, n=4)
    positions = tmp_path / "positions.csv"
    pd.DataFrame(
        {
            "name": ["peak43", "marker71"],
            "mz": [43, 71],
            "centre": [PEAK.rt_s, MARKER.rt_s],
            "half_width": [6.0, 6.0],
        }
    ).to_csv(positions, index=False)
    library = write_library(tmp_path)
    steps = f"""    - {{id: measurements, step: ingest.measurements}}
    - {{id: signals, step: ingest.signals}}
    - {{id: select, step: gcms.select}}
    - {{id: crop, step: gcms.crop, params: {{rt_min: 90}}}}
    - {{id: bin, step: gcms.bin}}
    - {{id: baseline, step: gcms.baseline, params: {{lam: 1.0e6, p: 0.001}}}}
    - {{id: targets, step: gcms.targeted, params: {{positions: {positions}}}}}
    - {{id: annotate, step: explain.annotate, params: {{library: {library}}}}}"""
    outcome = execute_run(write_config(config(root, steps)))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    table = pd.read_csv(next(outcome.run.shareable.rglob("annotation.csv")))
    best = table[table["rank"] == 1].set_index("feature")
    assert best.loc["peak43", "candidate"] == "Compound A" and best.loc["peak43", "score"] > 0.95
    assert best.loc["marker71", "candidate"] == "Compound B"
    assert best.loc["marker71", "score"] > 0.9  # weighted: the two cases with the marker
    assert set(table["level"]) == {"putatively annotated (MSI level 2)"}
    assert len(ALKANE_RT) == 4  # shared fixture of the GC-MS tests


def test_top_features_of_the_importance_table(tmp_path: Path, write_config) -> None:
    from breathlab.runner import execute_run

    root = study(tmp_path, n=8)
    library = write_library(tmp_path)
    steps = f"""    - {{id: crop, params: {{rt_min: 90, mz_min: 35, mz_max: 120}}}}
    - {{id: baseline, params: {{lam: 1.0e6, p: 0.001}}}}
    - {{id: grid, params: {{start: 90, end: 660, width: 30, mz_min: 35, mz_max: 120}}}}
    - {{id: data, params: {{contrast: case_vs_control}}}}
    - id: annotate
      step: explain.annotate
      after: importance
      params: {{library: {library}, top: 3, importance: importance}}"""
    text = config(root, steps, "  use: [template:standard_gcms, template:smoke]")
    outcome = execute_run(write_config(text))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "annotation: 3 feature(s), 3 library spectra" in log
    report = "".join(p.read_text(encoding="utf-8") for p in outcome.run.shareable.rglob("*.html"))
    assert "Library candidates (GC-MS)" in report
    assert "chosen by model importance" in report

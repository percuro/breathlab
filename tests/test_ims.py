"""GC-IMS raw data (dev log M21): the .mea reader, the per-run steps and the feature
steps. Synthetic runs only (``tests/synth/ims.py``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synth.ims import Analyte, simulate, volume, write_mea

from breathlab.io.detect import detect
from breathlab.io.readers import IMS, ReaderError, get_reader
from breathlab.io.readers.mea import ims_matrix
from breathlab.preprocess import ims

A1 = Analyte(80.0, 3.0, 1.25, 0.06, 3000.0)
A2 = Analyte(140.0, 3.0, 1.45, 0.06, 2000.0)


def _read(path: Path):
    return get_reader("gas_mea")().read(path)


def test_mea_is_detected_and_read(tmp_path: Path) -> None:
    run = simulate([A1])
    path = write_mea(tmp_path / "r.mea", run)
    found = detect(path)
    assert found.reader == "gas_mea" and found.confidence == 1.0
    result = _read(path)
    rt, drift, values = ims_matrix(result.signal)
    assert get_reader("gas_mea").kind == IMS
    assert np.allclose(rt, run.rt_s) and np.allclose(drift, run.drift_ms)
    assert np.array_equal(values, run.values)
    assert result.header["acquired_at"].isoformat() == "2024-03-12T09:15:00"
    assert result.header["drift_unit"] == "ms" and result.warnings == []


def test_mea_refusals(tmp_path: Path) -> None:
    run = simulate([])
    path = write_mea(tmp_path / "r.mea", run)
    data = path.read_bytes()
    (tmp_path / "short.mea").write_bytes(data[:-10])
    with pytest.raises(ReaderError, match="shorter than its header"):
        _read(tmp_path / "short.mea")
    (tmp_path / "nohead.mea").write_bytes(b"Program = x\n\x00" + b"\x01\x00" * 4)
    with pytest.raises(ReaderError, match=r"not a G\.A\.S\. \.mea file"):
        _read(tmp_path / "nohead.mea")


def test_rip_relative_axis_and_crop(tmp_path: Path) -> None:
    frame = _read(write_mea(tmp_path / "r.mea", simulate([A1], rip_ms=6.0))).signal
    out, rip = ims.rip_relative(frame, 1)
    assert rip == pytest.approx(6.0, abs=0.02)  # one drift step is 0.02 ms
    _rt, drift, _v = ims_matrix(out)
    assert drift[np.argmax(ims_matrix(out)[2][0])] == pytest.approx(1.0)
    cropped = ims.crop(out, 50.0, 200.0, 1.1, 1.6)
    rt, drift, _v = ims_matrix(cropped)
    assert rt.min() >= 50 and rt.max() <= 200 and drift.min() >= 1.1 and drift.max() <= 1.6


def test_grid_and_window_volumes_equal_the_true_peak_volume(tmp_path: Path) -> None:
    frame = _read(write_mea(tmp_path / "r.mea", simulate([A1, A2]))).signal
    rel, rip = ims.rip_relative(frame, 1)
    no_rip = ims.crop(frame, None, None, 6.6, None)  # analytes only (ms axis)
    vol = ims.window_volumes(
        no_rip,
        np.array([80.0, 140.0]),
        np.array([15.0, 15.0]),
        np.array([1.25 * rip, 1.45 * rip]),
        np.array([0.4, 0.4]),
    )
    assert vol == pytest.approx([volume(A1), volume(A2)], rel=0.01)
    grid = ims.grid_volumes(
        no_rip, np.array([60.0, 100.0, 120.0, 160.0]), np.array([7.0, 8.0, 9.5])
    )
    assert grid[0, 0] == pytest.approx(volume(A1), rel=0.01)  # 80 s, 7.5 ms
    assert grid[2, 1] == pytest.approx(volume(A2), rel=0.01)  # 140 s, 8.7 ms
    assert grid[1].sum() < 0.01 * volume(A2)
    assert rel.shape == frame.shape


def test_smoothing_keeps_the_volume_and_lowers_the_noise(tmp_path: Path) -> None:
    frame = _read(write_mea(tmp_path / "r.mea", simulate([A1], noise=50.0))).signal
    smooth = ims.smooth(frame, 9, 2, "both")
    before = ims_matrix(frame)[2][:, :100].std()  # drift region before the RIP: noise only
    after = ims_matrix(smooth)[2][:, :100].std()
    assert after < 0.6 * before
    window = (np.array([80.0]), np.array([15.0]), np.array([7.5]), np.array([0.4]))
    assert ims.window_volumes(smooth, *window)[0] == pytest.approx(
        ims.window_volumes(frame, *window)[0], rel=0.02
    )


def test_alignment_to_a_moved_reference(tmp_path: Path) -> None:
    reference = _read(write_mea(tmp_path / "ref.mea", simulate([A1, A2]))).signal
    moved = _read(write_mea(tmp_path / "m.mea", simulate([A1, A2], shift_s=5.0))).signal
    target = ims.summed(reference, 6.6, 12.0)
    aligned, info = ims.align(moved, target, 6.6, 12.0, 2)
    assert info["shift"] > 3.0
    assert info["after"] > max(info["before"], 0.99)
    rt, drift, values = ims_matrix(aligned)
    col = int(np.argmin(np.abs(drift - 1.25 * 6.0)))
    assert rt[int(np.argmax(values[:, col]))] == pytest.approx(80.0, abs=1.0)  # ~1.5 spectra


# --- whole runs --------------------------------------------------------------------------
MARKER = Analyte(110.0, 3.0, 1.35, 0.06, 2500.0)


def study(tmp_path: Path, n: int = 12) -> Path:
    import pandas as pd

    root = tmp_path / "data"
    labels = []
    for i in range(n):
        case = i % 2 == 0
        run = simulate([A1, A2, *([MARKER] if case else [])], noise=20.0, seed=i)
        write_mea(root / f"P{i:03d}.mea", run)
        labels.append({"Sample": f"P{i:03d}", "Group": "case" if case else "control"})
    pd.DataFrame(labels).to_csv(tmp_path / "labels.csv", index=False)
    return root


def config(root: Path, steps: str, use: str = "") -> str:
    return f"""
name: ims
sources:
  - id: ims
    root: {root}
    reader: gas_mea
    include: "**/*.mea"
    layouts: ["**/{{subject_id}}.mea"]
    constants: {{modality: gcims}}
tables:
  - question: q
    path: {root.parent / "labels.csv"}
    key: {{subject_id: Sample}}
    labels: {{group: Group}}
cohorts:
  q: {{auto_from: group}}
contrasts:
  - {{name: case_vs_control, case: [q.case], control: [q.control], role: headline}}
pipeline:
{use}
  steps:
{steps}
"""


def test_standard_gcims_template_runs_end_to_end(tmp_path: Path, write_config) -> None:
    from breathlab.runner import execute_run

    root = study(tmp_path)
    steps = """    - {id: crop, params: {dt_min: 1.1, dt_max: 1.6}}
    - {id: smooth, params: {window: 7, order: 2}}
    - {id: grid, params: {rt_start: 40, rt_end: 200, rt_width: 20, dt_start: 1.1,
        dt_end: 1.6, dt_width: 0.05}}
    - {id: data, params: {contrast: case_vs_control}}"""
    text = config(root, steps, "  use: [template:standard_gcims, template:smoke]")
    outcome = execute_run(write_config(text))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "GC-IMS runs selected: 12" in log
    assert "GC-IMS RIP position: median 6.000 ms" in log
    assert "GC-IMS grid: 12 runs x 80 cells (8 x 10)" in log
    report = "".join(p.read_text(encoding="utf-8") for p in outcome.run.shareable.rglob("*.html"))
    assert "GC-IMS raw data, each run on its own" in report


def test_ims_order_rules(tmp_path: Path, write_config) -> None:
    from breathlab.runner import execute_run

    root = study(tmp_path, n=2)
    head = """    - {id: measurements, step: ingest.measurements}
    - {id: signals, step: ingest.signals}
    - {id: select, step: ims.select}"""
    steps = (
        head
        + "\n    - {id: crop, step: ims.crop, params: {rt_min: 10}}\n"
        + ("    - {id: rip, step: ims.rip_relative}")
    )
    outcome = execute_run(write_config(config(root, steps)))
    assert outcome.state == "failed"
    message = (outcome.run.private / "errors" / f"{outcome.error_id}.txt").read_text(
        encoding="utf-8"
    )
    assert "put it before ims.crop" in message

"""Unit and step tests of MS / eNose preprocessing (M4), synthetic data only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from synth.mzml import write_mzml
from synth.nos import write_nos

from breathlab.io.readers import get_reader
from breathlab.preprocess import normalise as norm
from breathlab.preprocess.enose import EnoseParams, curve_features, curve_values
from breathlab.preprocess.ms.features import FeatureParams, bin_index, feature_name, run_features
from breathlab.preprocess.ms.window import (
    WindowParams,
    breath_scans,
    detect_window,
    full_trace,
    window_from_detection,
)
from breathlab.runner import execute_run


def trace(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"spec_id": range(len(values)), "tic": values})


def test_detect_window_on_step_trace() -> None:
    rng = np.random.default_rng(0)
    tic = (
        list(rng.normal(100, 5, 120))
        + list(rng.normal(1000, 20, 80))
        + list(rng.normal(100, 5, 60))
    )
    w = detect_window(trace(tic), WindowParams())
    assert w["start_found"] and w["start_scan"] == 120
    assert w["end_found"] and w["end_scan"] == 200


def test_no_start_on_flat_trace_and_sparse_background() -> None:
    rng = np.random.default_rng(1)
    assert not detect_window(trace(list(rng.normal(100, 5, 300))), WindowParams())["start_found"]
    # sparse background: the empty scans (TIC 0) must not pull the threshold to 0
    noise = rng.normal(50, 5, 400)
    sparse = [0.0 if i % 3 else noise[i] for i in range(120)] + list(rng.normal(52, 5, 100))
    w = detect_window(trace(sparse), WindowParams())
    assert w["baseline_threshold"] > 50 and not w["start_found"]
    # known weakness: constant background -> MAD 0 -> any rise starts
    constant = [50.0] * 120 + [51.0] * 100
    w = detect_window(trace(constant), WindowParams())
    assert w["baseline_mad"] == 0 and w["start_found"]


def test_manual_start_and_window_modes() -> None:
    tic = [100.0] * 120 + [1000.0] * 80 + [100.0] * 60
    w = detect_window(trace(tic), WindowParams(), start=130)
    assert w["start_scan"] == 130 and w["start_found"]
    fixed = window_from_detection(w, WindowParams(window_length=36), last_scan=259)
    assert (fixed["start_scan"], fixed["end_scan"], fixed["background_end"]) == (142, 177, 130)
    variable = window_from_detection(w, WindowParams(mode="variable"), last_scan=259)
    assert variable["end_scan"] == w["end_scan"]
    late = window_from_detection({**w, "start_scan": 250}, WindowParams(), last_scan=259)
    assert late["past_last_scan"] > 0


def test_breath_scans_min_run() -> None:
    tic = [100.0] * 100 + [900.0] + [100.0] * 5 + [900.0] * 4 + [100.0] * 10
    assert breath_scans(trace(tic), WindowParams()) == [100, 106, 107, 108, 109]
    assert breath_scans(trace(tic), WindowParams(), min_run=3) == [106, 107, 108, 109]


def test_bin_index_and_names() -> None:
    mz = pd.Series([100.04, 100.06, 100.15, 99.999])
    assert list(bin_index(mz, 0.1)) == [100.0, 100.0, 100.1, 99.9]
    assert list(bin_index(mz, 0.25)) == [100.0, 100.0, 100.0, 99.75]
    assert np.allclose(bin_index(pd.Series([0.95]), 0.3), [0.9])
    assert feature_name(100.0, 0.1) == "mz_100.0" and feature_name(100.0, 1.0) == "mz_100"


@pytest.mark.parametrize("width", [0.01, 0.02])
def test_bin_index_puts_an_edge_into_its_own_bin(width: float) -> None:
    n = round(1 / width)
    k = np.arange(20 * n, 500 * n + 1)
    assert np.array_equal(bin_index(pd.Series(k * width), width).to_numpy(), k / n)


def test_run_features_semantics() -> None:
    # scans 0-9 background (bin 50 at 10), 10-13 measurement; bin 60 only in 2 of 4 scans
    rows = []
    for s in range(10):
        rows.append({"spec_id": s, "mz": 50.01, "intensity": 10.0})
    for s in range(10, 14):
        rows.append({"spec_id": s, "mz": 50.01, "intensity": 30.0})
        if s < 12:
            rows.append({"spec_id": s, "mz": 60.02, "intensity": 8.0})
    peaks = pd.DataFrame(rows)
    peaks["tic"] = peaks.groupby("spec_id")["intensity"].transform("sum")
    peaks["intensity_norm"] = peaks["intensity"] / peaks["tic"]
    window = {"start_scan": 10, "end_scan": 13, "background_end": 10, "background_start": 0}
    absolute = run_features(peaks, window, FeatureParams(value="intensity", baseline_scans=10))
    assert absolute[50.0] == pytest.approx(30 - 10)  # background subtracted
    assert absolute[60.0] == pytest.approx(2 * 8 / 4)  # implicit zeros in 2 of 4 scans
    raw = run_features(peaks, window, FeatureParams(value="intensity", background="none"))
    assert raw[50.0] == pytest.approx(30)
    median = run_features(
        peaks, window, FeatureParams(value="intensity", meas_agg="median", background="none")
    )
    assert median[60.0] == pytest.approx(8)  # median over detected scans only
    # empty measurement scan (emptied by the cutoff) changes only the corrected divisor
    window2 = {"start_scan": 10, "end_scan": 14, "background_end": 10, "background_start": 0}
    extended = pd.concat(
        [
            peaks,
            pd.DataFrame(
                [{"spec_id": 20, "mz": 1.0, "intensity": 0.1, "tic": 0.1, "intensity_norm": 1.0}]
            ),
        ]
    )
    legacy = run_features(
        extended, window2, FeatureParams(value="intensity", divisor="legacy", background="none")
    )
    positions = run_features(
        extended, window2, FeatureParams(value="intensity", divisor="positions", background="none")
    )
    assert legacy[50.0] == pytest.approx(120 / 4) and positions[50.0] == pytest.approx(120 / 5)
    clipped = run_features(
        peaks.assign(intensity=np.where(peaks["spec_id"] < 10, 50.0, peaks["intensity"])),
        window,
        FeatureParams(value="intensity"),
    )
    assert clipped[50.0] == 0.0


def test_total_and_pqn() -> None:
    reference = np.array([1.0, 2.0, 3.0, 0.0, 4.0])
    X = pd.DataFrame([reference * k for k in (1.0, 2.0, 0.5)], index=["a", "b", "c"])
    total = norm.total_normalise(X)
    assert np.allclose(total.sum(axis=1), 1.0)
    assert norm.total_normalise(pd.DataFrame([[0.0, 0.0]])).iloc[0].tolist() == [0.0, 0.0]
    # pure dilution: PQN without the integral step recovers the factors 1, 2, 0.5
    out, factors, _ = norm.pqn(X, integral_first=False)
    assert np.allclose(factors, [1.0, 2.0, 0.5])
    assert np.allclose(out.to_numpy(), np.tile(reference, (3, 1)))
    _, factors, _ = norm.pqn(X, integral_first=True)
    assert np.allclose(factors, 1.0)  # integral normalisation already removed the dilution


def test_in_fold_transformers_fit_on_training_rows_only() -> None:
    train = np.array([[1.0, 0.0, 5.0], [2.0, 0.0, 0.0], [3.0, 1.0, 0.0]])
    test = np.array([[1.0, 9.0, 9.0]])
    flt = norm.PrevalenceFilter(min_frac=0.5).fit(train)
    assert flt.get_support().tolist() == [True, False, False]
    assert flt.transform(test).tolist() == [[1.0]]
    with pytest.raises(ValueError, match="removed every feature"):
        norm.PrevalenceFilter(min_frac=1.0).fit(np.zeros((3, 2)))
    pqn = norm.PQNTransformer(integral_first=False).fit(train)
    assert np.allclose(pqn.reference_, np.median(train, axis=0))
    pipe = Pipeline([("prev", norm.PrevalenceFilter(0.5)), ("pqn", norm.PQNTransformer())])
    assert pipe.fit(train).transform(test).shape == (1, 1)


def test_pqn_in_the_fold_is_a_step_of_its_own() -> None:
    from pydantic import ValidationError

    from breathlab.pipeline.registry import get_step

    cls = get_step("features.pqn_in_fold")
    built = cls(cls.Params(integral_first=False)).build()
    assert isinstance(built, norm.PQNTransformer) and built.integral_first is False
    with pytest.raises(ValidationError):  # 'method' was accepted and ignored before
        cls.Params(method="total")


def test_enose_curve_features() -> None:
    t = np.arange(0, 60)
    rows = []
    for sensor, amp in (("W1C", 0.5), ("W5S", -0.2)):
        values = np.where(t == 0, 1.0, 1 + amp * (1 - np.exp(-t / 5.0)))
        rows += [
            {"t_s": int(ti), "sensor": sensor, "value": v, "zero_point": ti == 0}
            for ti, v in zip(t, values, strict=True)
        ]
    signal = pd.DataFrame(rows)
    feats = curve_features(
        signal,
        EnoseParams(
            features=("peak", "time_to_peak", "window_mean", "auc", "rise_slope", "end"),
            window=(40, 59),
            rise=(1, 10),
        ),
    )
    assert feats["W1C_peak"] == pytest.approx(0.5 * (1 - np.exp(-59 / 5)))
    assert feats["W5S_peak"] < 0  # signed deviation
    assert feats["W1C_time_to_peak"] == 59
    expected_auc = np.trapezoid(0.5 * (1 - np.exp(-t[1:] / 5.0)), t[1:])
    assert feats["W1C_auc"] == pytest.approx(expected_auc)  # zero point excluded
    assert feats["W1C_rise_slope"] > 0 and feats["W5S_rise_slope"] < 0
    assert feats["W1C_window_mean"] == pytest.approx(
        np.mean(1 + 0.5 * (1 - np.exp(-t[40:60] / 5.0)))
    )
    default = curve_features(signal, EnoseParams())
    assert sorted({n.split("_", 1)[1] for n in default.index}) == [
        "auc",
        "end",
        "peak",
        "time_to_peak",
    ]
    subset = curve_features(signal, EnoseParams(sensors=("W5S",)))
    assert all(name.startswith("W5S_") for name in subset.index)
    raw = curve_values(signal)
    assert len(raw) == 2 * 59 and "W5S_t1" in raw.index and "W5S_t0" not in raw.index
    assert raw["W1C_t59"] == pytest.approx(1 + 0.5 * (1 - np.exp(-59 / 5)))
    assert len(curve_values(signal, include_zero_point=True)) == 2 * 60


def make_ms_runs(root: Path) -> Path:
    names = [
        "pos/pos_ab12_20240312.mzML",
        "pos/pos_cd34_20240313.mzML",
        "pos/pos_ef56_20240314.mzML",
        "pos/pos_gh78_direct_20240315.mzML",
        "neg/neg_ab12_20240312.mzML",
    ]
    for i, name in enumerate(names):
        write_mzml(
            root / name,
            n_scans=260,
            breath=(110, 200),
            seed=i,
            start=f"2024-03-{12 + i % 4:02d}T10:00:00",
        )
    write_mzml(
        root / "pos/pos_ij90_20240316.mzML",
        n_scans=260,
        breath=(0, 0),
        seed=9,
        start="2024-03-16T10:00:00",
        signal_scale=0.0,
    )
    return root


MS_PIPELINE = """
pipeline:
  steps:
    - {id: measurements, step: ingest.measurements}
    - {id: signals, step: ingest.signals}
    - {id: select, step: ms.select, params: {modality: ms_pos}}
    - {id: windows, step: ms.windows}
    - {id: bin, step: ms.bin}
    - {id: aggregate, step: ms.aggregate}
    - {id: background, step: ms.background}
    - {id: prevalence, step: features.prevalence_filter, params: {min_frac: 0.5}}
    - {id: normalise, step: features.normalise, params: {method: pqn}}
"""


def test_ms_preprocessing_pipeline(tmp_path: Path, write_config) -> None:
    root = make_ms_runs(tmp_path / "ms")
    manual = tmp_path / "windows.csv"
    manual.write_text(
        "measurement_id,start_scan,end_scan,exclude\ncd34_bag_ms_pos,,,1\n", encoding="utf-8"
    )
    text = (
        f"use: preset:example_mzml\nsources:\n  - {{id: ms, root: {root}}}\nmanual: {{windows: {manual}}}\n"
        + MS_PIPELINE
    )
    outcome = execute_run(write_config(text))
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    run = outcome.run
    summary = json.loads(
        (run.shareable / "windows" / "windows_summary.json").read_text(encoding="utf-8")
    )
    assert summary["runs"] == 5  # pos only
    assert summary["status"] == {"ok": 3, "excluded": 1, "no_start": 1}
    assert summary["manual"] == 1
    assert summary["zero_mad_background"] == 0
    windows = pd.read_csv(run.private / "nodes" / "windows" / "windows.csv", index_col=0)
    assert windows.loc["gh78_direct_ms_pos", "mode"] == "breaths"
    features = json.loads(
        (run.shareable / "aggregate" / "features_summary.json").read_text(encoding="utf-8")
    )
    assert features["rows"] == 3 and features["features"] > 10
    assert features["history"][0] == "ms runs: bin(0.1 Da) (intensity)"
    log = (run.logs / "run.log").read_text(encoding="utf-8")
    assert "background subtracted;" in log
    assert "prevalence filter (>= 0.50)" in log and "PQN dilution factors" in log


def test_ms_steps_need_modality_when_mixed(tmp_path: Path, write_config) -> None:
    root = make_ms_runs(tmp_path / "ms")
    text = (
        f"use: preset:example_mzml\nsources:\n  - {{id: ms, root: {root}}}\n"
        + MS_PIPELINE.replace(", params: {modality: ms_pos}}", "}")
    )
    outcome = execute_run(write_config(text))
    assert outcome.state == "failed"
    message = (outcome.run.private / "errors" / f"{outcome.error_id}.txt").read_text(
        encoding="utf-8"
    )
    assert "set the step parameter 'modality'" in message


def test_enose_pipeline_with_replicate_aggregation(tmp_path: Path, write_config) -> None:
    root = tmp_path / "study"
    for i, subject in enumerate(["s1", "s2", "s3"]):
        for rep in "AB":
            write_nos(
                root / f"20240312-10{i}{0 if rep == 'A' else 5}_{subject}-{rep}_T0_SN12345.nos",
                seed=10 * i + (rep == "B"),
            )
    text = f"""
use: preset:example_nos
sources:
  - {{id: enose, root: {root}}}
pipeline:
  steps:
    - {{id: measurements, step: ingest.measurements}}
    - {{id: signals, step: ingest.signals}}
    - {{id: features, step: enose.features, params: {{features: [peak, auc], sensors: [W1C, W5S]}}}}
    - {{id: replicates, step: features.aggregate}}
"""
    outcome = execute_run(write_config(text))
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert "enose features: 6 measurements x 4 features" in log
    assert "6 -> 3 rows; rows per group size: {'2': 3}" in log


def test_aggregation_must_keep_subject(tmp_path: Path, write_config) -> None:
    root = tmp_path / "study"
    write_nos(root / "20240312-1000_s1-A_T0_SN12345.nos")
    text = f"""
use: preset:example_nos
sources: [{{id: enose, root: {root}}}]
pipeline:
  steps:
    - {{id: m, step: ingest.measurements}}
    - {{id: s, step: ingest.signals}}
    - {{id: f, step: enose.features}}
    - {{id: a, step: features.aggregate, params: {{by: [timepoint]}}}}
"""
    outcome = execute_run(write_config(text))
    assert outcome.state == "failed"


def test_unknown_enose_feature_rejected(write_config) -> None:
    from breathlab.config import load_config
    from breathlab.runner import check_all

    loaded = load_config(
        write_config(
            "pipeline: {steps: [{id: f, step: enose.features, params: {features: [bogus]}}]}\n"
        )
    )
    _, problems = check_all(loaded)
    assert any("unknown eNose features" in str(p) for p in problems)
    loaded = load_config(
        write_config(
            "pipeline: {steps: [{id: f, step: enose.features, params: {features: [window_mean]}}]}\n",
            "w.yaml",
        )
    )
    _, problems = check_all(loaded)
    assert any("window_mean needs 'window" in str(p) for p in problems)


def test_reader_signal_matches_synthetic_breath(tmp_path: Path) -> None:
    path = write_mzml(tmp_path / "r.mzML", n_scans=260, breath=(110, 200))
    peaks = get_reader("mzml")().read(path).signal  # type: ignore[misc]
    w = detect_window(full_trace(peaks), WindowParams())
    assert w["start_found"] and 105 <= w["start_scan"] <= 115


@pytest.mark.parametrize(
    ("template", "preset", "source"),
    [
        ("ms_preprocessing", "example_mzml", "ms"),
        ("ms_preprocessing_legacy", "example_mzml", "ms"),
        ("ms_preprocessing_absolute", "example_mzml", "ms"),
        ("enose_preprocessing", "example_nos", "enose"),
        ("enose_features", "example_nos", "enose"),
    ],
)
def test_templates_compile(
    template: str, preset: str, source: str, tmp_path: Path, write_config
) -> None:
    from breathlab.config import load_config
    from breathlab.runner import check_all

    text = f"use: preset:{preset}\nsources: [{{id: {source}, root: {tmp_path}}}]\npipeline: {{use: 'template:{template}'}}\n"
    loaded = load_config(write_config(text))
    _, problems = check_all(loaded)
    assert not [p for p in problems if p.severity == "error"], problems
    ids = [s.id for s in loaded.config.pipeline.steps]
    if template.endswith("legacy"):
        aggregate = next(s for s in loaded.config.pipeline.steps if s.id == "aggregate")
        assert aggregate.params["divisor"] == "legacy"
    if template.endswith("absolute"):
        assert "scan_normalise" not in ids and ids[-1] == "normalise"


def test_step_order_rules(tmp_path: Path, write_config) -> None:
    """Scan normalisation after binning and aggregation without binning are refused."""
    root = make_ms_runs(tmp_path / "ms")
    base = f"use: preset:example_mzml\nsources:\n  - {{id: ms, root: {root}}}\n"
    bin_line = "    - {id: bin, step: ms.bin}\n"
    wrong_order = MS_PIPELINE.replace(
        bin_line, bin_line + "    - {id: norm, step: ms.scan_normalise}\n"
    )
    out = execute_run(write_config(base + wrong_order, "a.yaml"))
    assert out.state == "failed"
    assert "before m/z binning" in (out.run.private / "errors" / f"{out.error_id}.txt").read_text(
        encoding="utf-8"
    )
    out = execute_run(write_config(base + MS_PIPELINE.replace(bin_line, ""), "b.yaml"))
    assert "needs binned runs" in (out.run.private / "errors" / f"{out.error_id}.txt").read_text(
        encoding="utf-8"
    )


def test_enose_raw_curve_default_and_selection(tmp_path: Path, write_config) -> None:
    root = tmp_path / "study"
    for i, subject in enumerate(["s1", "s2"]):
        write_nos(root / f"20240312-100{i}_{subject}-A_T0_SN12345.nos", seed=i)
    text = f"""
use: preset:example_nos
sources: [{{id: enose, root: {root}}}]
pipeline:
  use: template:enose_preprocessing
  steps:
    - {{id: select, step: features.select, after: curve,
       params: {{include: {{sensor: [W1C, W5S, W1W], t: {{min: 1, max: 30}}}}}}}}
"""
    outcome = execute_run(write_config(text))
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert "enose curve: 2 measurements x 590 values (10 sensors x 59 seconds)" in log
    assert "feature selection (a priori): 590 -> 90 features" in log


def test_feature_select_rules() -> None:
    from breathlab.features import FeatureSet
    from breathlab.pipeline.step import StepContext
    from breathlab.preprocess.steps import FeatureSelect, FeatureSelectParams, PreprocessError

    X = pd.DataFrame([[1.0, 2.0, 3.0]], columns=["mz_40.0", "mz_100.0", "mz_250.0"], index=["r"])
    info = pd.DataFrame({"kind": "ms_bin", "mz": [40.0, 100.0, 250.0]}, index=X.columns)
    rows = pd.DataFrame({"subject_id": ["s"]}, index=["r"])
    fs = FeatureSet(X, rows, info)
    ctx = StepContext(node_id="sel", seed=0)

    def select(**params):
        step = FeatureSelect(FeatureSelectParams(**params))
        return list(step.run({"features": fs}, ctx)["features"].X.columns)

    assert select(include={"mz": {"min": 50, "max": 300}}) == ["mz_100.0", "mz_250.0"]
    assert select(exclude={"mz": {"max": 50}}) == ["mz_100.0", "mz_250.0"]
    assert select(include={"mz": [40.0]}) == ["mz_40.0"]
    with pytest.raises(PreprocessError, match="no feature property 'sensor'"):
        select(include={"sensor": ["W1C"]})
    with pytest.raises(PreprocessError, match="no feature left"):
        select(include={"mz": {"min": 1000}})
    with pytest.raises(ValueError, match="only 'min' and/or 'max'"):
        FeatureSelectParams(include={"mz": {"from": 1}})


def test_enose_curve_asks_for_mixed_lengths(tmp_path: Path, write_config) -> None:
    """60 s and 120 s recordings: nothing is cut silently; each option does what it says."""
    root = tmp_path / "study"
    write_nos(root / "20240312-1000_s1-A_T0_SN12345.nos", seed=1)
    write_nos(root / "20240312-1001_s2-A_T0_SN12345.nos", seed=2, n_rows=120)
    write_nos(root / "20240312-1002_s3-A_T0_SN12345.nos", seed=3, n_rows=120)
    base = f"""
use: preset:example_nos
sources: [{{id: enose, root: {root}}}]
pipeline:
  use: template:enose_preprocessing
"""

    def run(params: str = "") -> tuple[str, str]:
        text = base + (f"  steps:\n    - {{id: curve, params: {{{params}}}}}\n" if params else "")
        outcome = execute_run(write_config(text))
        return outcome.state, (outcome.run.logs / "run.log").read_text(encoding="utf-8")

    state, log = run()
    assert state == "failed"
    assert "recording lengths differ: 59 s x1, 119 s x2 files" in log
    assert "choose how to handle it" in log

    state, log = run("t_max: 59")  # every file covers 1-59: nothing to ask
    assert state == "done" and "3 measurements x 590 values" in log

    state, log = run("seconds: common")
    assert state == "done", log
    assert "kept the 59 seconds every file has (t 1-59)" in log
    assert "3 measurements x 590 values (10 sensors x 59 seconds)" in log

    state, log = run("seconds: drop_incomplete, t_max: 100")
    assert state == "done", log
    assert "left out 1 of 3 files" in log and "(lengths of the left-out files: 59 s x1)" in log
    assert "2 measurements x 1000 values (10 sensors x 100 seconds)" in log

    state, log = run("seconds: all, t_min: 10, t_max: 100, sensors: [W1C, W5S]")
    assert state == "done", log
    assert "3 measurements x 182 values (2 sensors x 91 seconds)" in log
    assert "missing values (seconds: all)" in log


def test_recording_lengths_per_group(tmp_path: Path) -> None:
    from breathlab.planning.comparison import apply_folder_comparison
    from breathlab.planning.project import ProjectState
    from breathlab.planning.projects import create_project
    from breathlab.preprocess.steps import recording_lengths

    root = tmp_path / "data"
    write_nos(root / "A" / "20240312-1000_s1-A_T0_SN12345.nos", seed=1)
    write_nos(root / "A" / "20240312-1001_s2-A_T0_SN12345.nos", seed=2, n_rows=120)
    write_nos(root / "B" / "20240312-1002_s3-A_T0_SN12345.nos", seed=3)
    state = ProjectState(create_project("enose_generic", tmp_path / "p" / "config.yaml", "x", root))
    state.set_value("use", "preset:example_nos")  # synthetic file names
    apply_folder_comparison(
        state,
        [{"name": "A", "folders": [str(root / "A")]}, {"name": "B", "folders": [str(root / "B")]}],
    )
    result = recording_lengths(state.loaded.config)
    assert result["all"] == {59: 2, 119: 1}
    assert result["groups"] == {"A": {59: 1, 119: 1}, "B": {59: 1}}


def test_enose_features_ask_for_mixed_lengths(tmp_path: Path, write_config) -> None:
    """Summary features over different lengths are not comparable: ask, or use one window."""
    root = tmp_path / "study"
    write_nos(root / "20240312-1000_s1-A_T0_SN12345.nos", seed=1)
    write_nos(root / "20240312-1001_s2-A_T0_SN12345.nos", seed=2, n_rows=120)
    base = f"""
use: preset:example_nos
sources: [{{id: enose, root: {root}}}]
pipeline:
  use: template:enose_features
"""

    def run(params: str = ""):
        text = base + (
            f"  steps:\n    - {{id: features, params: {{{params}}}}}\n" if params else ""
        )
        outcome = execute_run(write_config(text))
        return outcome, (outcome.run.logs / "run.log").read_text(encoding="utf-8")

    outcome, log = run()
    assert outcome.state == "failed" and "recording lengths differ: 59 s x1, 119 s x1 files" in log
    outcome, log = run("seconds: common")
    assert outcome.state == "done", log
    assert "used seconds up to 59" in log
    outcome, log = run("seconds: drop_incomplete, t_max: 100")
    assert outcome.state == "done", log
    assert "left out 1 of 2 files shorter than 100 s" in log
    outcome, log = run("t_max: 40")  # both files cover 1-40: nothing to ask
    assert outcome.state == "done", log


def test_enose_feature_window_and_names() -> None:
    from breathlab.preprocess.steps import clip_seconds, last_second, split_feature_name

    assert split_feature_name("W1C_time_to_peak") == ("W1C", "time_to_peak")
    assert split_feature_name("W5S_auc") == ("W5S", "auc")
    t = np.arange(0, 120)
    signal = pd.DataFrame({"t_s": t, "sensor": "W1C", "value": 1 + t / 100, "zero_point": t == 0})
    assert last_second(signal) == 119
    clipped = clip_seconds(signal, None, 59)
    assert last_second(clipped) == 59 and bool(clipped["zero_point"].iloc[0])
    params = EnoseParams(features=("auc", "end", "time_to_peak"))
    feats = curve_features(clipped, params)
    assert feats["W1C_end"] == pytest.approx(1.59) and feats["W1C_time_to_peak"] == 59

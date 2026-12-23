"""Data overview steps (dev log U9 part C) on a synthetic study with two
devices in their own folders, case and control folders under each, the same person
IDs on both devices, replicates a and b. Synthetic data only."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synth.nos import write_nos

from breathlab.runner import execute_run

GROUPS = {  # folder -> (device, first day, response)
    "AIRSENSE/CA": ("AIRSENSE", datetime(2024, 3, 1, 9), 0.8),
    "AIRSENSE/CO": ("AIRSENSE", datetime(2024, 3, 1, 9), 0.4),
    "DEVB/DA": ("DEVB", datetime(2024, 6, 1, 9), 0.8),  # measured later
    "DEVB/DO": ("DEVB", datetime(2024, 3, 1, 14), 0.4),  # same days, afternoon
}
SUBJECTS = 6
SECRETS = ("P_1", "P_10", "p_1a", "P_9")


def make_study(root: Path) -> Path:
    for g, (folder, (device, first, response)) in enumerate(GROUPS.items()):
        case = folder.endswith(("CA", "DA"))
        for s in range(SUBJECTS):
            subject = (0 if case else 50) + s + 1  # same IDs on both devices
            for r, rep in enumerate("ab"):
                start = first + timedelta(days=s, minutes=10 * r)
                write_nos(
                    root / folder / f"P_{subject}{rep}_T0_{start:%Y%m%d_%H%M}.nos",
                    device="DEVB" if device == "DEVB" else "AIRSENSE",
                    device_info=("111" if device == "AIRSENSE" else "222") + " V1.0",
                    start=start,
                    seed=100 * g + 10 * s + r,
                    response=response,
                )
    return root


def config_text(root: Path, pipeline: str) -> str:
    cohorts = "\n".join(
        f"    {name}:\n      folders: [{root / folder}]"
        for name, folder in (
            ("DEVA_asthma", "AIRSENSE/CA"),
            ("DEVA_ctrl", "AIRSENSE/CO"),
            ("DEVB_asthma", "DEVB/DA"),
            ("DEVB_ctrl", "DEVB/DO"),
        )
    )
    return f"""
name: overview
project: {{name: synth}}
sources:
- id: enose
  root: {root}
  reader: nos
  include: ['**/*.nos']
  constants: {{modality: enose}}
  from_header: [acquired_at, device_id, firmware]
  names:
    subject_id: '[A-Za-z]+_\\d+'
    replicate: '[ab]'
    replicate_required: true
    timepoint: '[Tt]\\d+'
measurement_id: '{{subject_id}}_{{replicate}}_{{timepoint}}_{{modality}}_{{device_id}}'
fields:
  subject_id: {{transform: [upper]}}
  replicate: {{transform: [lower]}}
cohorts:
  compare:
    members: all
{cohorts}
contrasts:
- {{name: DEVA, case: [compare.DEVA_asthma], control: [compare.DEVA_ctrl], role: headline}}
- {{name: DEVB, case: [compare.DEVB_asthma], control: [compare.DEVB_ctrl], role: headline}}
pipeline:
{pipeline}
"""


@pytest.fixture
def overview_run(tmp_path: Path, write_config):
    root = make_study(tmp_path / "data")
    config = write_config(config_text(root, "  use: template:describe_data"))
    outcome = execute_run(config)
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    return outcome.run


def test_describe_data_template_runs_and_reports(overview_run) -> None:
    run = overview_run
    log = (run.logs / "run.log").read_text(encoding="utf-8")
    assert "data set (persons/measurements): DEVA_asthma 6/12, DEVA_ctrl 6/12" in log
    assert "sensor baselines: 10 sensors, 48 measurements with R0" in log
    report = next(run.shareable.glob("*/report.html")).read_text(encoding="utf-8")
    for title in (
        "Data set: cohorts of compare",
        "Measurements per month: cohorts of compare",
        "Sensor curves: cohorts of compare",
        "Sensor baselines: cohorts of compare",
        "Measurement dates: cohorts of compare",
        "Drift of the response: cohorts of compare",
        "Structure of the curves: cohorts of compare",
        "Correlation between sensors: cohorts of compare",
        "Data quality of the recordings",
    ):
        assert title in report
    for name in (
        "dates.png",
        "curves.png",
        "curves.csv",
        "baseline_time.png",
        "drift_device.png",
        "drift_cohort.png",
        "structure_month.png",
        "structure_cohort.png",
    ):
        assert list(run.shareable.glob(f"*/{name}")), name
    shareable = (
        log
        + report
        + "".join(
            p.read_text(encoding="utf-8")
            for p in run.shareable.rglob("*")
            if p.suffix in (".csv", ".json")
        )
    )
    for secret in SECRETS:
        assert secret not in shareable


def test_dataset_table_shows_period_and_devices(overview_run) -> None:
    tables = json.loads(
        (next(overview_run.shareable.glob("*/results.json"))).read_text(encoding="utf-8")
    )
    assert tables  # the report's facts exist
    frame = pd.read_csv(next(overview_run.shareable.glob("*/curves.csv")))
    assert set(frame["cohort"]) == {"DEVA_asthma", "DEVA_ctrl", "DEVB_asthma", "DEVB_ctrl"}
    assert (frame["persons"] == SUBJECTS).all()  # persons, not measurements
    # the case cohorts were made with the stronger response: visible in the medians
    last = frame[frame["t"] == frame["t"].max()].groupby("cohort")["median"].mean()
    assert last["DEVA_asthma"] > last["DEVA_ctrl"] and last["DEVB_asthma"] > last["DEVB_ctrl"]


def test_person_means_weigh_every_person_once() -> None:
    from breathlab.ml.data import CohortData
    from breathlab.qc.overview import person_means

    index = pd.Index([f"r{i}" for i in range(5)])
    X = pd.DataFrame({"W1C_t1": [1.0, 3.0, 10.0, 5.0, 7.0]}, index=index)
    data = CohortData(
        X=X,
        cohort=pd.Series(["a", "a", "a", "b", "b"], index=index),
        groups=pd.Series(["p1", "p1", "p2", "p1", "p3"], index=index),  # p1 in a and b
        rows=pd.DataFrame(index=index),
        question="q",
    )
    means, cohort = person_means(X, data)
    by = dict(zip(zip(cohort, means["W1C_t1"], strict=True), [1] * 4, strict=True))
    assert set(by) == {("a", 2.0), ("a", 10.0), ("b", 5.0), ("b", 7.0)}
    assert np.median(means.loc[(cohort == "a").to_numpy(), "W1C_t1"]) == 6.0  # not 3.0


def test_overview_says_why_instead_of_stopping_the_run(tmp_path: Path, write_config) -> None:
    root = make_study(tmp_path / "data")
    text = config_text(root, "  use: template:describe_data")
    text = text.replace(
        "cohorts:\n  compare:",
        "cohorts:\n  other:\n    members: all\n"
        f"    x:\n      folders: [{root / 'DEVB'}]\n  compare:",
    )
    outcome = execute_run(write_config(text))
    assert outcome.state == "done"
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert "Data set: not computed (2 research questions have cohorts; set 'question'" in log


def test_results_json_holds_the_data_section(overview_run) -> None:
    from breathlab.report.summary import read_section

    data = read_section(overview_run.path, "data")
    assert data is not None and data["question"] == "compare"
    assert [r["cohort"] for r in data["cohorts"]] == [
        "DEVA_asthma",
        "DEVA_ctrl",
        "DEVB_asthma",
        "DEVB_ctrl",
    ]
    assert data["cohorts"][2]["first"] == "2024-06"  # the cohort measured later
    assert [f["kind"] for f in data["figures"]] == [
        "data_drift_all",
        "data_structure_all",
        "data_dates",
        "data_curves",
        "data_baseline_time",
        "data_drift_groups",
        "data_structure_groups",
    ]
    assert data["last_second"] == 59
    assert [(r["device"], r["recordings"]) for r in data["quality"]] == [("111", 24), ("222", 24)]
    assert all(r["with a gap"] == 0 and r["non-finite values"] == 0 for r in data["quality"])


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_results_page_shows_the_data_overview(overview_run) -> None:
    from nicegui.testing import user_simulation

    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("What the data hold, per group - before any model", retries=50)
        await user.should_see("persons in DEVB_asthma")
        await user.should_see("12 measurements · 2024-06 to 2024-06")
        await user.should_see("recordings on 111")
        for kind in ("data_drift_all", "data_structure_all"):  # without groups: shown
            await user.should_see(marker=kind)
        await user.should_not_see(marker="data_dates")  # by group: only on request
        user.find(marker="data-by-group").click()
        for kind in ("data_dates", "data_curves", "data_baseline_time", "data_drift_groups"):
            await user.should_see(marker=kind, retries=20)


ANALYSIS = """  use: template:standard_enose
  steps:
  - {id: curve, params: {seconds: drop_incomplete, t_max: 50}}
  - {id: replicates, step: features.pick_replicate, params: {which: first}, before: data}
  - {id: data, params: {contrast: DEVA}}"""


def test_overview_variant_keeps_reading_and_drops_the_model(tmp_path: Path, write_config) -> None:
    import yaml

    from breathlab.config import load_config
    from breathlab.jobs.variants import for_overview

    root = make_study(tmp_path / "data")
    resolved = load_config(write_config(config_text(root, ANALYSIS))).resolved
    variant = for_overview(resolved)
    steps = {s["id"]: s for s in variant["pipeline"]["steps"]}
    assert steps["curve"]["params"] == {"seconds": "drop_incomplete", "t_max": 50}
    assert "replicates" not in steps and "data" not in steps and "cv" not in steps
    assert list(steps)[-7:] == [
        "overview",
        "overview_curves",
        "overview_sensors",
        "overview_drift",
        "overview_structure",
        "overview_quality",
        "report",
    ]
    assert variant["name"].endswith("_data")
    assert resolved["pipeline"]["steps"] != variant["pipeline"]["steps"]  # a copy
    outcome = execute_run(write_config(yaml.safe_dump(variant), "variant.yaml"))
    assert outcome.state == "done"
    curves = pd.read_csv(next(outcome.run.shareable.glob("*/curves.csv")))
    assert curves["t"].max() == 50  # the project's curve settings were used


def test_overview_variant_needs_a_plan_that_reads_files() -> None:
    from breathlab.jobs.variants import for_overview

    with pytest.raises(ValueError, match="reads no files"):
        for_overview({"name": "x", "pipeline": {"steps": []}})


@pytest.mark.anyio
async def test_check_page_starts_the_data_overview(tmp_path: Path, write_config) -> None:
    from nicegui import ui
    from nicegui.testing import user_simulation

    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    root = make_study(tmp_path / "data")
    path = write_config(config_text(root, ANALYSIS))
    ctx = Ctx(ProjectState(path))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        user.find(kind=ui.button, marker="overview").click()
        await user.should_see("Data overview started (job 1).", retries=200)
    job = JobQueue(paths.jobs_db()).get(1)
    assert job.name.endswith("_data") and job.state.value == "queued"


ONE_PER_OCCASION = """  use: [template:standard_enose, template:smoke]
  steps:
  - {id: replicates, step: features.pick_replicate, params: {which: first}, before: data}
  - {id: data, params: {contrast: DEVB}}"""


def test_the_second_device_keeps_its_rows_with_one_measurement_per_occasion(
    tmp_path: Path, write_config
) -> None:
    """Two device folders with the same person IDs and
    no sample_type; 'first per occasion' kept the DEVA file of every person and the DEVB
    comparison failed. The device is part of the occasion now (dev log U9 B)."""
    root = make_study(tmp_path / "data")
    outcome = execute_run(write_config(config_text(root, ONE_PER_OCCASION)))
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "pick replicate first: 48 -> 24 rows, 0 occasion(s) left out" in log
    assert "data set DEVB (independent, headline): 6 case / 6 control rows" in log


def test_the_same_device_number_on_both_folders_stops_at_the_import(
    tmp_path: Path, write_config
) -> None:
    """Without a different device number the measurement IDs of both folders are equal:
    the import already stops (the same measurement in two compared groups)."""
    root = make_study(tmp_path / "data")
    for path in (root / "DEVB").rglob("*.nos"):  # the DEVB files now carry the DEVA number
        path.write_bytes(path.read_bytes().replace(b"DeviceInfo=222", b"DeviceInfo=111"))
    outcome = execute_run(write_config(config_text(root, ONE_PER_OCCASION)))
    assert outcome.state == "failed"
    errors = "".join(
        p.read_text(encoding="utf-8") for p in outcome.run.private.rglob("errors/*.txt")
    )
    assert "duplicate_across_groups" in errors


def no_device_numbers(root: Path, pipeline: str) -> str:
    """The study's config without device numbers: the DEVA and the DEVB file of a person
    differ only by folder (and acquisition time, which keeps their IDs apart)."""
    text = config_text(root, pipeline)
    text = text.replace(
        "from_header: [acquired_at, device_id, firmware]", "from_header: [acquired_at]"
    )
    return text.replace(
        "measurement_id: '{subject_id}_{replicate}_{timepoint}_{modality}_{device_id}'",
        "measurement_id: '{subject_id}_{replicate}_{timepoint}_{modality}_{acquired_at}'",
    )


def test_constants_can_name_a_folder_level(tmp_path: Path, write_config) -> None:
    from breathlab.config import load_config
    from breathlab.metadata import build_measurements

    root = make_study(tmp_path / "data")
    text = no_device_numbers(root, "  use: template:describe_data").replace(
        "constants: {modality: enose}", "constants: {modality: enose, sample_type: '{folder1}'}"
    )
    table = build_measurements(load_config(write_config(text)).config, hash_files=False).table
    assert sorted(table["sample_type"].unique()) == ["AIRSENSE", "DEVB"]


def test_folders_the_occasions_cannot_tell_apart_are_found_and_fixed(
    tmp_path: Path, write_config
) -> None:
    import yaml

    from breathlab.config import load_config
    from breathlab.metadata import build_measurements
    from breathlab.metadata.occasions import folder_occasions, separate_by_folder

    root = make_study(tmp_path / "data")
    path = write_config(no_device_numbers(root, ONE_PER_OCCASION))
    config = load_config(path).config
    info = folder_occasions(build_measurements(config, hash_files=False).table, config)
    assert info == {"mixed": 12, "total": 12, "level": 1, "values": ["AIRSENSE", "DEVB"]}
    failed = execute_run(path)
    assert failed.state == "failed"  # 'first per occasion' would drop one device
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    separate_by_folder(raw, 1, "device_id", config.measurement_id)
    assert raw["sources"][0]["constants"]["device_id"] == "{folder1}"
    assert raw["measurement_id"].endswith("_{device_id}")
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    fixed = load_config(path).config
    assert folder_occasions(build_measurements(fixed, hash_files=False).table, fixed) is None
    outcome = execute_run(path)
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    assert outcome.state == "done", log
    assert "data set DEVB (independent, headline): 6 case / 6 control rows" in log


@pytest.mark.anyio
async def test_the_comparison_card_asks_what_tells_the_folders_apart(
    tmp_path: Path, write_config
) -> None:
    from nicegui import ui
    from nicegui.testing import user_simulation

    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    root = make_study(tmp_path / "data")
    path = write_config(no_device_numbers(root, ONE_PER_OCCASION))
    state = ProjectState(path)
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/")
        await user.should_see("What tells these folders apart?", retries=300)
        await user.should_see("AIRSENSE, DEVB")
        user.find(kind=ui.button, marker="occasions-sample-type").click()
        await user.should_not_see("What tells these folders apart?", retries=300)
    assert state.raw["sources"][0]["constants"]["sample_type"] == "{folder1}"


def test_curves_without_groups_are_per_device(overview_run) -> None:
    from breathlab.ui.views import curve_series

    blind = pd.read_csv(next(overview_run.shareable.glob("*/curves_all.csv")))
    assert "cohort" not in blind.columns  # no group information
    assert blind.groupby("device")["persons"].first().to_dict() == {111: 12, 222: 12}
    series = curve_series(blind, "W1C", "device")
    assert [s["name"] for s in series] == ["111 (12)"] * 3 + ["222 (12)"] * 3
    assert [s["lineStyle"]["type"] for s in series[:3]] == ["solid", "dashed", "dashed"]


@pytest.mark.anyio
async def test_the_curve_explorer_starts_without_groups(overview_run) -> None:
    from nicegui import ui
    from nicegui.testing import user_simulation

    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see(marker="curve-chart-all", retries=50)
        await user.should_not_see("belong inside the cross-validation")
        user.find(kind=ui.toggle, marker="curve-view").elements.pop().set_value("groups")
        await user.should_see(marker="curve-chart-groups", retries=20)
        await user.should_see("belong inside the cross-validation", retries=20)


def _table(run, title: str) -> pd.DataFrame:
    folder = next(run.shareable.glob("*/tables"))
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    return pd.read_csv(folder / next(t["file"] for t in index if t["title"].startswith(title)))


def test_drift_is_per_device_and_shows_the_later_cohort(overview_run) -> None:
    frame = _table(overview_run, "Drift of the response").set_index("quantity")
    assert list(frame.columns) == ["111", "222"]  # devices never pooled
    rho, n = frame.at["total signal", "222"].split(" ")
    assert n == f"({2 * SUBJECTS})"  # persons per cohort, replicates averaged
    # on the DEVB device the stronger-responding cohort was measured three months later
    assert float(rho) > 0.5


def test_structure_is_per_device_with_flags_as_counts(overview_run) -> None:
    frame = _table(overview_run, "Structure of the curves")
    assert frame[["device", "persons"]].values.tolist() == [[111, 12], [222, 12]]
    assert (frame["outlier flags"] >= 0).all()
    assert not list(overview_run.shareable.rglob("outliers.csv"))  # names: private only
    corr = _table(overview_run, "Correlation between sensors")
    assert len(corr) == 2 * 10 and (corr["W1C"][corr["sensor"] == "W1C"] == 1).all()


def test_recording_quality_counts_exact_defects() -> None:
    from breathlab.qc.overview import recording_quality

    def recording(times, values, sensor="W1C"):
        return pd.DataFrame({"t_s": times, "sensor": sensor, "value": values, "zero_point": False})

    t = np.arange(1, 11, dtype=float)
    clean = pd.concat([recording(t, 1 + t / 10), recording(t, 1 - t / 20, "W2S")])
    found = recording_quality(clean)
    assert found == {"last_second": 10.0, "gap": False, "constant": [], "non_finite": False}
    gap = recording(np.delete(t, 4), 1 + np.delete(t, 4) / 10)
    assert recording_quality(gap)["gap"]
    dead = pd.concat([recording(t, 1 + t / 10), recording(t, np.full(10, 1.0), "W2S")])
    assert recording_quality(dead)["constant"] == ["W2S"]
    broken = recording(t, np.r_[1 + t[:9] / 10, np.nan])
    assert recording_quality(broken)["non_finite"]
    zero = pd.DataFrame({"t_s": [0.0], "sensor": "W1C", "value": [1.0], "zero_point": True})
    assert recording_quality(pd.concat([zero, recording(t, 1 + t / 10)]))["last_second"] == 10

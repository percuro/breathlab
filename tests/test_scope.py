"""Only the compared folders are read; duplicates count only there (synthetic files)."""

from datetime import datetime
from pathlib import Path

import pytest
from conftest import settle_plan
from nicegui import ui
from nicegui.testing import user_simulation
from synth.nos import write_nos

from breathlab.cohort import assign_cohorts
from breathlab.metadata import build_measurements
from breathlab.metadata.measurements import OUTSIDE
from breathlab.metadata.naming import NameRule, apply_names
from breathlab.planning.comparison import apply_folder_comparison
from breathlab.planning.project import ProjectState
from breathlab.planning.projects import create_project
from breathlab.preflight import length_question_open, preflight
from breathlab.ui.app import Ctx, create_root

RULE = NameRule(r"[A-Za-z]+_\d+", "[ab]", True, r"[Tt]\d+")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def nos(path: Path, seed: int, minute: int = 0, n_rows: int = 60, **kwargs) -> None:
    write_nos(
        path,
        start=datetime(2024, 3, 12, 10, minute),
        seed=seed,
        n_rows=n_rows,
        version="2.3",
        **kwargs,
    )


DEVB = {"device": "DEVB", "device_info": "67890 V2.0"}  # own device number in the header


def make_study(root: Path) -> Path:
    """CA (cases) and CO (controls) are compared; GA and a second device hold the same
    persons again (other questions) - they must not matter."""
    for i in range(1, 4):
        for rep in "ab":
            nos(root / "AIR" / "CA" / f"P_{i:03d}{rep}_1.nos", seed=i * 10 + (rep == "b"))
            nos(root / "AIR" / "CO" / f"P_{i + 10:03d}{rep}_1.nos", seed=i * 20 + (rep == "b"))
    # the same persons in another question: identical copies and new recordings
    (root / "AIR" / "GA").mkdir(parents=True)
    (root / "AIR" / "GA" / "P_001a_1.nos").write_bytes(
        (root / "AIR" / "CA" / "P_001a_1.nos").read_bytes()
    )
    nos(root / "AIR" / "GA" / "P_002a_1.nos", seed=99, minute=30)
    nos(root / "DEVB" / "X" / "P_001a_1.nos", seed=98)
    return root


def project(tmp_path: Path, root: Path) -> ProjectState:
    path = create_project("enose_generic", tmp_path / "p" / "config.yaml", "x", root)
    state = ProjectState(path)
    apply_names(state, "enose", RULE, "upper", keep_latest=False)
    apply_folder_comparison(
        state,
        [
            {"name": "asthma", "folders": [str(root / "AIR" / "CA")]},
            {"name": "ctrl", "folders": [str(root / "AIR" / "CO")]},
        ],
    )
    state.set_step_params("curve", {"seconds": "common"})
    assert state.ok, state.problems
    return state


def test_only_compared_folders_are_read(tmp_path: Path) -> None:
    state = project(tmp_path, make_study(tmp_path / "data"))
    config = state.loaded.config
    # the device number from the file header is part of the measurement ID
    assert config.measurement_id.endswith("_{device_id}")
    m = build_measurements(config)
    files = m.files.set_index("file")
    outside = files[files["reason"] == OUTSIDE]
    assert len(outside) == 3  # GA (2) and DEVB (1): counted, never opened
    assert len(m.table) == 12 and m.errors.empty
    assert m.summary()["sources"]["enose"]["excluded_by_reason"] == {OUTSIDE: 3}
    cohorts = assign_cohorts(m, config)
    assert cohorts.errors.empty
    assert preflight(config) == []
    # read: all -> the copies elsewhere are read again (and are duplicates there)
    state.set_value("read", "all")
    m_all = build_measurements(state.loaded.config)
    assert len(m_all.files[m_all.files["status"] == "included"]) == 15
    assert set(m_all.issues["kind"]) >= {"duplicate_id"}


def test_identical_copy_inside_a_group_is_kept_once(tmp_path: Path) -> None:
    root = make_study(tmp_path / "data")
    copy = root / "AIR" / "CA" / "sub" / "P_001a_1.nos"
    copy.parent.mkdir()
    copy.write_bytes((root / "AIR" / "CA" / "P_001a_1.nos").read_bytes())
    config = project(tmp_path, root).loaded.config
    assert config.resolve.duplicates == "error"
    m = build_measurements(config)
    assert m.errors.empty and len(m.table) == 12
    assert list(m.issues["kind"]) == ["identical_copy"]


def test_same_measurement_in_both_groups_stops(tmp_path: Path) -> None:
    root = make_study(tmp_path / "data")
    (root / "AIR" / "CO" / "P_001a_1.nos").write_bytes(
        (root / "AIR" / "CA" / "P_001a_1.nos").read_bytes()
    )
    config = project(tmp_path, root).loaded.config
    m = build_measurements(config)
    assert set(m.errors["kind"]) == {"duplicate_across_groups"}
    findings = preflight(config)
    assert [(f.stage, f.values["n"]) for f in findings] == [("question", 2)]


def test_real_repeat_recording_needs_a_choice(tmp_path: Path) -> None:
    root = make_study(tmp_path / "data")
    nos(root / "AIR" / "CA" / "P_001a_2.nos", seed=77, minute=40)  # new recording
    state = project(tmp_path, root)
    findings = preflight(state.loaded.config)
    assert [(f.stage, f.values["kind"]) for f in findings] == [("data", "duplicate_id")]
    apply_names(state, "enose", RULE, "upper", keep_latest=True)
    assert preflight(state.loaded.config) == []


def test_open_length_question_is_found_before_the_run(tmp_path: Path) -> None:
    root = make_study(tmp_path / "data")
    nos(root / "AIR" / "CO" / "P_011a_1.nos", seed=5, n_rows=50)  # shorter recording
    state = project(tmp_path, root)
    state.set_step_params("curve", {})
    config = state.loaded.config
    assert length_question_open(config)
    assert [f.stage for f in preflight(config)] == ["plan"]


@pytest.mark.anyio
async def test_run_page_checks_before_starting(tmp_path: Path) -> None:
    root = make_study(tmp_path / "data")
    (root / "AIR" / "CO" / "P_001a_1.nos").write_bytes(
        (root / "AIR" / "CA" / "P_001a_1.nos").read_bytes()
    )
    state = project(tmp_path, root)
    settle_plan(state)
    state.save()
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/plan")
        await user.should_see("Ready to start.", retries=300)
        user.find(kind=ui.button, content="Start analysis").click()
        await user.should_see("Not started: please fix first", retries=100)
        await user.should_see("the same measurement lies in more than one compared group")
    assert not ctx.cache.get("last_jobs")


@pytest.mark.anyio
async def test_keep_latest_switch_saves_at_once_after_preflight(tmp_path: Path) -> None:
    """Preflight says 'duplicate ID' -> Data page: the pair is listed although the two
    files lie in different subfolders of one group, and the switch saves at once (the
    reading itself is saved already, so there is no save button)."""
    root = make_study(tmp_path / "data")
    nos(root / "AIR" / "CO" / "later" / "P_011a_2.nos", seed=77, minute=40)
    state = project(tmp_path, root)
    state.save()
    assert [f.values["kind"] for f in preflight(state.loaded.config)] == ["duplicate_id"]
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        user.find(marker="change-data").click()
        await user.should_see("recorded more than once in a compared group", retries=100)
        await user.should_see("Saved")
        user.find(kind=ui.switch).click()
        await user.should_see("Saved", retries=20)
    assert ctx.state.loaded.config.resolve.duplicates == "keep_latest"
    assert preflight(ctx.state.loaded.config) == []


def two_comparisons(state: ProjectState, root: Path) -> None:
    """AIR: CA vs CO (existing), DEVB: DA vs DO - the same persons on a second device."""
    for i in range(1, 3):
        nos(root / "DEVB" / "DA" / f"P_{i:03d}a_1.nos", seed=300 + i, **DEVB)
        nos(root / "DEVB" / "DO" / f"P_{i + 10:03d}a_1.nos", seed=400 + i, **DEVB)
    cohorts = dict(state.raw["cohorts"])
    cohorts["compare"] = {
        **cohorts["compare"],
        "devb_asthma": {"folders": [str(root / "DEVB" / "DA")]},
        "devb_ctrl": {"folders": [str(root / "DEVB" / "DO")]},
    }
    state.raw["cohorts"] = cohorts
    contrasts = [
        *state.raw["contrasts"],
        {
            "name": "devb",
            "case": ["compare.devb_asthma"],
            "control": ["compare.devb_ctrl"],
            "role": "headline",
        },
    ]
    state.set_value("contrasts", contrasts)
    assert state.ok, state.problems


def test_added_comparison_reads_its_folders_again(tmp_path: Path, breathlab_home: Path) -> None:
    """The measurement table depends on the compared folders: a cached table from a run
    with one comparison must not be reused when a second comparison is added (job 7)."""
    from breathlab.config import load_config
    from breathlab.runner import execute_run

    root = make_study(tmp_path / "data")
    state = project(tmp_path, root)
    state.set_value(
        "pipeline",
        {
            "steps": [
                {"id": "measurements", "step": "ingest.measurements"},
                {"id": "cohorts", "step": "cohort.assign"},
            ]
        },
    )
    state.save()
    first = execute_run(load_config(state.path))
    assert first.run.read_status()["state"] == "done"
    two_comparisons(state, root)
    state.save()
    second = execute_run(load_config(state.path))
    status = second.run.read_status()
    assert status["nodes"]["measurements"]["state"] == "done"  # not "cached"
    assert status["state"] == "done"
    log = (second.run.path / "logs" / "run.log").read_text(encoding="utf-8")
    assert "contrast devb (headline, binary, independent): case 2 (2 subj.) vs control 2" in log


def test_empty_comparison_is_named_before_the_run(tmp_path: Path) -> None:
    root = make_study(tmp_path / "data")
    state = project(tmp_path, root)
    two_comparisons(state, root)
    for path in (root / "DEVB" / "DO").iterdir():
        path.unlink()
    findings = preflight(state.loaded.config)
    assert [(f.stage, f.values.get("name")) for f in findings] == [("question", "devb")]
    assert "Comparison {name}" in findings[0].text


def test_one_run_per_comparison_and_shared_persons_note(tmp_path: Path) -> None:
    from breathlab.config import config_from_resolved
    from breathlab.jobs.variants import analysed_contrasts, default_choice, for_contrast
    from breathlab.report.summary import render, shared_subjects

    root = make_study(tmp_path / "data")
    state = project(tmp_path, root)
    two_comparisons(state, root)
    resolved = state.loaded.resolved
    assert analysed_contrasts(resolved) == ["asthma_vs_ctrl"]
    assert default_choice(resolved["contrasts"], ["asthma_vs_ctrl"]) == ["asthma_vs_ctrl", "devb"]
    variant = for_contrast(resolved, "devb")
    assert analysed_contrasts(variant) == ["devb"] and variant["name"].endswith("_devb")
    assert analysed_contrasts(resolved) == ["asthma_vs_ctrl"]  # original untouched
    with pytest.raises(ValueError, match="unknown comparison"):
        for_contrast(resolved, "nope")
    config = config_from_resolved(variant, base_dir=state.base_dir).config
    m = build_measurements(config)
    notes = [render(n) for n in shared_subjects(config, assign_cohorts(m, config))]
    # P_001, P_002 (DA) and P_011, P_012 (DO) are also in the AIR comparison
    assert notes == [
        "4 of 4 persons of comparison devb also appear in comparison asthma_vs_ctrl (analysed "
        "in its own run): the two results are not independent."
    ]


@pytest.mark.anyio
async def test_run_page_starts_one_job_per_comparison(tmp_path: Path, breathlab_home: Path) -> None:
    import json

    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.jobs.variants import analysed_contrasts

    root = make_study(tmp_path / "data")
    state = project(tmp_path, root)
    two_comparisons(state, root)
    settle_plan(state)
    state.save()
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/plan")
        await user.should_see("Ready to start.", retries=300)
        await user.should_see("Which comparisons?")
        await user.should_see("devb (main comparison)")
        user.find(kind=ui.button, content="Start analysis").click()
        await user.should_see("Analysis started", retries=100)
    ids = ctx.cache["last_jobs"]
    assert len(ids) == 2
    queue = JobQueue(paths.jobs_db())
    used = [analysed_contrasts(json.loads(queue.get(i).config_json)) for i in ids]
    assert sorted(used) == [["asthma_vs_ctrl"], ["devb"]]

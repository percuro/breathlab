"""New analysis from a folder, the Data screen and the Plan screen (dev log R5;
synthetic data)."""

from datetime import datetime
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing import user_simulation
from synth.nos import write_nos

from breathlab.io.detect import survey
from breathlab.metadata.naming import NameRule, apply_names
from breathlab.planning.comparison import (
    apply_folder_comparison,
    chosen_timepoints,
    propose_groups,
    set_timepoints,
)
from breathlab.planning.project import ProjectState
from breathlab.planning.projects import create_project
from breathlab.ui.app import Ctx, create_root
from breathlab.ui.journey import card_states
from breathlab.ui.start import (
    count_types,
    facts_groups,
    facts_names,
    found_by_kind,
    main_reader,
    plan_sentence,
    project_name,
    project_target,
    recent_projects,
    remember_project,
    unknown_formats,
)

RULE = NameRule(r"[A-Za-z]+_\d+", "[ab]", True, r"[Tt]\d+")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def nos(path: Path, seed: int, minute: int = 0) -> None:
    write_nos(path, start=datetime(2024, 3, 12, 10, minute), seed=seed, n_rows=60, version="2.3")


def timepoint_study(root: Path, timepoints: tuple[str, ...] = ("T0", "T1")) -> Path:
    """Patients (3 persons) at T0 and T1, controls (2 persons) at T0 only."""
    for i in range(1, 4):
        for tp_index, tp in enumerate(timepoints):
            for rep in "ab":
                nos(
                    root / "patients" / f"P_{i:03d}{rep}_{tp}.nos",
                    seed=100 * i + 10 * tp_index + (rep == "b"),
                    minute=tp_index * 10 + (rep == "b"),
                )
    for i in range(11, 13):
        for rep in "ab":
            nos(root / "controls" / f"P_{i:03d}{rep}_{timepoints[0]}.nos", seed=i + (rep == "b"))
    return root


def project(tmp_path: Path, root: Path) -> ProjectState:
    path = create_project("enose_generic", tmp_path / "p" / "config.yaml", "x", root)
    state = ProjectState(path)
    apply_names(state, "enose", RULE, "upper", keep_latest=False)
    apply_folder_comparison(
        state,
        [
            {"name": "patients", "folders": [str(root / "patients")]},
            {"name": "controls", "folders": [str(root / "controls")]},
        ],
    )
    state.set_step_params("curve", {"seconds": "common"})
    assert state.ok, state.problems
    return state


# --- New analysis ------------------------------------------------------------------------
def test_data_type_and_name_from_the_folder(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "My Study (2024)")
    (root / "notes.txt").write_text("x", encoding="utf-8")
    (root / "extra.MZML").write_text(
        "x", encoding="utf-8"
    )  # a damaged file still belongs to its reader
    groups = survey(root)
    counts = count_types(groups)
    assert counts == {"nos": 16, "mzml": 1}
    assert unknown_formats(groups) == (1, [".txt"])  # could be learned; not used
    assert main_reader(counts) == "nos" and main_reader({}) is None
    # counted per signal kind with the extensions actually found (not a fixed '.nos')
    assert found_by_kind(groups) == {"channels": (16, [".nos"]), "spectra": (1, [".mzml"])}
    assert project_name(root) == "My_Study__2024"
    assert survey(tmp_path / "missing") == [] and count_types([]) == {}


def test_project_target_opens_same_data_and_never_overwrites(tmp_path: Path) -> None:
    where, data, other = tmp_path / "studies", tmp_path / "d1", tmp_path / "d2"
    data.mkdir()
    other.mkdir()
    target, existed = project_target(where, "study", data)
    assert target == where / "study" / "config.yaml" and not existed
    create_project("enose_generic", target, "study", data)
    assert project_target(where, "study", data) == (target, True)
    assert project_target(where, "study", other) == (where / "study_2" / "config.yaml", False)


def test_recent_projects(tmp_path: Path, breathlab_home: Path) -> None:
    first = create_project(
        "enose_generic", breathlab_home / "studies" / "a" / "config.yaml", "a", tmp_path
    )
    second = create_project("enose_generic", tmp_path / "elsewhere" / "config.yaml", "b", tmp_path)
    assert recent_projects() == [first.resolve()]  # default location, never opened
    remember_project(second)
    remember_project(first)
    assert recent_projects() == [first.resolve(), second.resolve()]
    second.unlink()
    assert recent_projects() == [first.resolve()]


def test_groups_are_proposed_only_for_two_subfolders(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data" / "only")  # one folder above the two groups
    groups = propose_groups(tmp_path / "data", ["*.nos"])
    assert [g["name"] for g in groups] == ["controls", "patients"]
    assert groups[0]["folders"] == [str((root / "controls").resolve())]
    nos(root / "third" / "P_099a_T0.nos", seed=1)
    assert propose_groups(tmp_path / "data", ["*.nos"]) is None  # three: no guess
    assert propose_groups(root / "third", ["*.nos"]) is None  # files, no subfolders


# --- Check & start -----------------------------------------------------------------------
def test_timepoints_are_asked_and_scope_the_comparison(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    config = state.loaded.config
    names = facts_names(config)["enose"]
    assert names["files"] == 16 and names["subjects"] == 5
    assert names["timepoints"] == ["T0", "T1"] and names["replicates"] == ["a", "b"]
    groups = facts_groups(config)
    assert groups["timepoints"] == {"T0": [3, 2], "T1": [3, 0]}
    assert (groups["case_subjects"], groups["case_measurements"]) == (3, 12)
    assert groups["reference"] == {}  # no QC, blank or room-air samples here
    assert card_states(state, {})["question"] == "ready"  # timepoints: a decision of the plan
    set_timepoints(state, ["T0"])
    assert chosen_timepoints(state.raw) == ["T0"] and state.ok, state.problems
    groups = facts_groups(state.loaded.config)
    assert (groups["case_subjects"], groups["case_measurements"]) == (3, 6)
    assert groups["timepoints"] == {"T0": [3, 2], "T1": [3, 0]}  # before the scope
    sentence = plan_sentence(state, {"groups": groups})
    assert "group patients (3 persons)" in sentence and "group controls (2 persons)" in sentence
    assert "Only timepoint T0 is used." in sentence


def test_changing_the_groups_keeps_the_timepoint_answer(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    set_timepoints(state, ["T0"])
    apply_folder_comparison(
        state,
        [
            {"name": "sick", "folders": [str(root / "patients")]},
            {"name": "healthy", "folders": [str(root / "controls")]},
        ],
    )
    assert [c["name"] for c in state.raw["contrasts"]] == ["sick_vs_healthy"]  # old one gone
    assert chosen_timepoints(state.raw) == ["T0"] and state.ok, state.problems


@pytest.mark.anyio
async def test_new_analysis_needs_only_the_folder(tmp_path: Path, breathlab_home: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    ctx = Ctx(ProjectState())
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        await user.should_see("New analysis")
        for stage in ("Data", "Plan", "Run", "Results", "Expert area"):
            await user.should_see(stage)
        user.find(marker="Folder").type(str(root))
        await user.should_see("16 eNose files (.nos)", retries=100)
        user.find(marker="continue").click()
        await user.should_see("Did breathlab understand your data?", retries=100)
        await user.should_see("Files")
        await user.should_see("Comparison")
        await user.should_see("Proposal from the subfolders", retries=100)
        await user.should_see(marker="profile-line", retries=200)
    assert ctx.state.path == breathlab_home / "studies" / "data" / "config.yaml"
    # nothing of the analysis is chosen silently: the template of the kind of data only
    assert ctx.state.raw["pipeline"] == {"use": "template:standard_enose"}
    assert "decisions" not in ctx.state.raw
    assert recent_projects() == [ctx.state.path]


@pytest.mark.anyio
async def test_the_plan_asks_before_it_starts(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    state.save()
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/plan")
        await user.should_see("Which timepoints are compared?", retries=300)
        await user.should_see("How should the data be used?")
        await user.should_see("Values without a published source")
        user.find(kind=ui.button, content="Start analysis").click()
        await user.should_see("Please settle the open points first.", retries=50)
        user.find(marker="option-T0").click()
        await user.should_see("Answer: T0", retries=200)
        # the model of the template is what a run would use: said, and an open point
        await user.should_see("Not taken yet: the project still uses Random forest.")
        user.find(marker="take-proposals").click()
        await user.should_see("proposal(s) taken.", retries=100)
        await user.should_not_see(marker="held-model")
    assert not ctx.cache.get("last_jobs")
    assert chosen_timepoints(state.raw) == ["T0"]
    assert state.raw["decisions"]["model"] == {"value": "enet", "by": "proposal"}
    assert state.raw["decisions"]["outer_k"]["value"] == 2  # two persons in the smaller group


@pytest.mark.anyio
async def test_an_answer_about_the_design_reads_the_files_again(tmp_path: Path) -> None:
    """Code review 2026-12-04: the page kept the profile read before the answer, so the
    answer read "independent" and the design check went on stopping the start."""
    root = timepoint_study(tmp_path / "data")
    for name in ("P_001a_T0.nos", "P_001b_T0.nos"):  # a person on both sides
        nos(root / "controls" / name, seed=3)
    state = project(tmp_path, root)
    state.save()
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/plan")
        await user.should_see("How do the persons relate to the groups?", retries=300)
        await user.should_see("but it is set as independent groups")
        user.find(marker="option-paired").click()
        await user.should_see("Answer: Paired: each person once under each condition", retries=300)
        await user.should_not_see("but it is set as independent groups")
        await user.should_not_see(marker="reading-again")
    assert state.raw["contrasts"][0]["design"] == "paired"


@pytest.mark.anyio
async def test_no_start_while_the_files_cannot_be_read(
    tmp_path: Path, breathlab_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Code review 2026-12-04: with the profile missing no decision about the data and no
    check was left, so Start went through. It reads the files again and stays put."""
    import asyncio

    from conftest import settle_plan

    from breathlab.ui import plan_page

    state = project(tmp_path, timepoint_study(tmp_path / "data", timepoints=("T0",)))
    settle_plan(state)
    state.save()
    calls = []

    def unreadable(config: object) -> dict:
        calls.append(1)
        raise OSError("a file that cannot be read")

    monkeypatch.setattr(plan_page, "read_facts", unreadable)
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/plan")
        await user.should_see("Could not read the files (OSError).", retries=300)
        user.find(marker="submit").click()
        for _ in range(100):  # Start tries the files once more
            if len(calls) >= 2:
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.5)
        await user.should_see("Could not read the files (OSError).")
    assert len(calls) == 2 and not ctx.cache.get("last_jobs")


@pytest.mark.anyio
async def test_the_open_points_are_listed_by_name(tmp_path: Path) -> None:
    """The note at the top names every open point and jumps to it (asked by the user:
    "7 points to settle", but where?) - only after Start was clicked once while points
    were open (asked by the user, dev log R11)."""
    root = timepoint_study(tmp_path / "data", timepoints=("T0",))
    state = project(tmp_path, root)
    state.save()
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/plan")
        await user.should_see("How thorough?", retries=300)
        await user.should_not_see("point(s) to settle before the start.")
        user.find(marker="submit").click()
        await user.should_see("point(s) to settle before the start.", retries=300)
        listing = user.find(marker="open-points").elements.pop()
        names = [b.text for b in listing.descendants() if isinstance(b, ui.button)]
        assert "How should the data be used?" in names and "How thorough?" in names
        assert "Value without a source: eval.permutation: n" in names
        assert not [
            e for e in listing.descendants() if any(m.startswith("unshown-") for m in e._markers)
        ]
        count = int(user.find(content="point(s) to settle").elements.pop().text.split()[0])
        assert count == len(names)
        user.find(content="How thorough?", kind=ui.button).click()  # jumps (JS in a browser)


@pytest.mark.anyio
async def test_old_addresses_lead_to_their_new_place(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    state.save()
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/pipeline")
        await user.should_see("Steps and graph", retries=100)
        await user.should_see("Changes here are deviations from the proposal", retries=50)
        await user.open("/check")
        await user.should_see("Is this the right analysis?", retries=100)


def test_run_again_and_copy(tmp_path: Path) -> None:
    import yaml

    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.ui.views import run_again, run_settings_differ

    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    state.save()
    ctx = Ctx(state)
    run_dir = tmp_path / "runs" / "20240101_x"
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(state.loaded.resolved), encoding="utf-8")
    assert not run_settings_differ(ctx, run_dir)
    job = run_again(ctx, run_dir)
    assert JobQueue(paths.jobs_db()).get(job).state.value == "queued"
    assert ctx.cache["last_jobs"] == [job]
    set_timepoints(state, ["T0"])
    assert run_settings_differ(ctx, run_dir)


@pytest.mark.anyio
async def test_files_card_confirms_the_reading_inline(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    path = create_project("enose_generic", tmp_path / "p" / "config.yaml", "x", root)
    ctx = Ctx(ProjectState(path))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        await user.should_see("Not confirmed yet", retries=100)
        await user.should_see("0 of 2 ready", retries=100)
        user.find(marker="change-data").click()
        await user.should_see("Use this reading", retries=200)
        user.find(kind=ui.button, content="Use this reading").click()
        await user.should_see("File names saved", retries=50)
        await user.should_see("16 files · 5 persons · repeat a/b · timepoints T0, T1", retries=200)
        await user.should_not_see("Use this reading")  # the card closed
    assert ctx.state.raw["sources"][0]["names"]["timepoint"]


@pytest.mark.anyio
async def test_check_page_shows_the_data_check(tmp_path: Path) -> None:
    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    state.save()
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        await user.should_see("Data check", retries=200)
        await user.should_see("Precision with these group sizes")
        await user.should_see("With 3 and 2 persons, an AUC of 0.80", retries=50)
    health = ctx.cache["facts"]["health"]
    assert health["persons"] == {"case": 3, "control": 2}
    assert set(health["separation"]) >= {"device", "date"}


@pytest.mark.anyio
async def test_the_plan_can_be_locked_on_the_plan_screen(tmp_path: Path) -> None:
    from breathlab.plan import plan_versions

    root = timepoint_study(tmp_path / "data")
    state = project(tmp_path, root)
    state.save()
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/plan")
        await user.should_see("Plan not locked (optional)", retries=100)
        user.find(marker="lock-plan").click()
        await user.should_see("Lock the analysis plan?")
        user.find(kind=ui.button, content="Lock now").click()
        await user.should_see("Plan locked: version 1", retries=50)
    assert [v["version"] for v in plan_versions(state.path)] == [1]


@pytest.mark.anyio
async def test_the_first_start_greets_once(breathlab_home: Path) -> None:
    from breathlab import i18n

    assert i18n.first_start()
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/")
        await user.should_see("Welcome to breathlab")
        await user.should_see(str(breathlab_home))  # where projects and runs are kept
        user.find(marker="welcome-done").click()
        await user.should_not_see("Welcome to breathlab", retries=20)
    assert not i18n.first_start()
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/")
        await user.should_see("New analysis")
        await user.should_not_see("Welcome to breathlab")


def test_the_desktop_entry_starts_jobs_through_itself_when_frozen(monkeypatch) -> None:
    import sys

    from breathlab import app

    assert app.job_command()[1:] == ["-m", "breathlab.jobs.execute"]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert app.job_command() == [sys.executable, app.JOB_FLAG]


def length_study(root: Path) -> Path:
    """Two groups, two repeats; recordings of 59 and 60 seconds (as in the user's
    report of 2026-11-30)."""
    for group, base in (("patients", 0), ("controls", 50)):
        for i in range(1, 5):
            for rep in "ab":
                write_nos(
                    root / group / f"P_{base + i:03d}{rep}_T0.nos",
                    start=datetime(2024, 3, 12, 10, i),
                    seed=base + i + (rep == "b"),
                    n_rows=59 if (i + (rep == "b")) % 2 else 60,
                    version="2.3",
                )
    return root


def test_a_recorded_length_answer_is_shown_as_its_choice() -> None:
    from breathlab.planning.proposal import length_choice

    counts = {59: 132, 60: 87}
    assert length_choice({"seconds": "common"}, counts) == "common"
    assert length_choice({"seconds": "drop_incomplete", "t_max": 59}, counts) == "typical"
    assert (
        length_choice({"seconds": "drop_incomplete", "t_min": 1, "t_max": 50}, counts) == "custom"
    )
    assert length_choice(None, counts) is None


@pytest.mark.anyio
async def test_the_plan_shows_everything_after_the_lengths_were_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page ended after the lengths: the record holds the curve parameters (a dict),
    and the cards looked it up among their choices (2026-11-30)."""
    from breathlab.planning import build
    from breathlab.planning.analysis import curve_params
    from breathlab.planning.proposal import propose
    from breathlab.ui.plan_page import read_facts

    state = project(tmp_path, length_study(tmp_path / "data"))
    state.set_step_params("curve", {"seconds": "ask"})
    facts = read_facts(state.config)
    counts = facts["lengths"]["all"]
    decisions = propose(state, facts["profile"], facts["lengths"])
    build.apply(state, {"lengths": curve_params("typical", counts)}, decisions)
    assert isinstance(state.raw["decisions"]["lengths"]["value"], dict)
    state.save()
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/plan")
        await user.should_see(
            "The most common length; shorter recordings are left out", retries=300
        )
        await user.should_see("How thorough?")
        await user.should_see("Values without a published source")
        await user.should_see("Checks before the start")

    # a part that fails says so, and the parts after it are still shown
    import breathlab.ui.sensitivity_view as sensitivity_view

    def broken(_ctx: object) -> None:
        raise RuntimeError("broken on purpose")

    monkeypatch.setattr(sensitivity_view, "variants_form", broken)
    async with user_simulation(root=create_root(Ctx(state))) as user:
        await user.open("/plan")
        await user.should_see("This part could not be shown", retries=300)
        await user.should_see("Checks before the start")

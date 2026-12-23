"""UI (M7): project state logic and pages in NiceGUI's user simulation (synthetic data)."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from nicegui import ui
from nicegui.testing import user_simulation
from synth.nos import write_nos

from breathlab.planning.project import ProjectState
from breathlab.ui.app import Ctx, create_root
from breathlab.ui.cohorts_page import write_manual_cohort
from breathlab.ui.forms import clean_params, field_kind
from breathlab.ui.views import write_manual_window


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def study(root: Path, n: int = 8) -> Path:
    rows = ["ID,Diagnose,Alter"]
    for i in range(n):
        for rep in "AB":
            write_nos(
                root
                / "raw"
                / f"20240312-{1000 + 2 * i + (rep == 'B'):04d}_s{i}-{rep}_T0_SN12345.nos",
                seed=10 * i + (rep == "B"),
                response=0.9 if i % 2 == 0 else 0.5,
            )
        rows.append(f"s{i},{'ASTHMA' if i % 2 == 0 else 'Kontrolle'},{50 + i}")
    (root / "q01.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


def config_file(root: Path) -> Path:
    path = root / "run.yaml"
    path.write_text(
        f"""name: ui
use: preset:example_nos
sources: [{{id: enose, root: {root / "raw"}}}]
tables:
  - {{question: q01, path: {root / "q01.csv"}, key: {{subject_id: ID}}, covariates: {{age: Alter}}, labels: {{diagnosis: Diagnose}}}}
cohorts:
  q01: {{asthma: {{where: {{diagnosis: ASTHMA}}}}, control: {{where: {{diagnosis: Kontrolle}}}}}}
contrasts:
  - {{name: asthma, case: [q01.asthma], control: [q01.control], role: headline}}
pipeline:
  use: template:standard_enose
  steps:
    - {{id: data, params: {{contrast: asthma}}}}
""",
        encoding="utf-8",
    )
    return path


# --- state ------------------------------------------------------------------------------
def test_state_load_validate_and_save(tmp_path: Path) -> None:
    path = config_file(study(tmp_path))
    state = ProjectState(path)
    assert state.ok, state.problems
    assert state.uses_template() and "cv" in state.step_ids()
    state.set_step_params("cv", {"outer_repeats": 2})
    raw_steps = state.raw["pipeline"]["steps"]
    assert {"id": "cv", "params": {"outer_repeats": 2}} in raw_steps  # override, template kept
    assert state.uses_template() and state.ok
    state.set_step_params("rf", {"n_estimators": 50}, parent="cv")
    assert state.step_config("rf")["params"] == {"n_estimators": 50}
    state.save()
    reloaded = ProjectState(path)
    assert reloaded.step_config("cv")["params"]["outer_repeats"] == 2


def test_state_structural_edits_expand_template(tmp_path: Path) -> None:
    state = ProjectState(config_file(study(tmp_path)))
    new = state.add_step("features.select", after="curve")
    assert not state.uses_template() and state.notice
    ids = [s["id"] for s in state.resolved_steps()]
    assert ids[ids.index("curve") + 1] == new == "select"
    state.move_step(new, 1)
    ids = [s["id"] for s in state.resolved_steps()]
    assert ids[ids.index("curve") + 2] == "select"
    state.remove_step(new)
    assert "select" not in state.step_ids()
    child = state.add_step("model.scale", parent="cv")
    state.move_step(child, -1, parent="cv")
    assert [c["id"] for c in state.step_config("cv")["steps"]] == ["scale", "rf"]
    assert state.ok, state.problems


def test_state_sections_and_errors(tmp_path: Path) -> None:
    state = ProjectState(config_file(study(tmp_path)))
    state.upsert_item("sources", "enose", {"layouts": ["{subject_id}.nos"]})
    assert state.loaded.config.sources[0].layouts == ["{subject_id}.nos"]  # overrides the preset
    assert state.loaded.config.sources[0].reader == "nos"  # rest still from the preset
    state.upsert_item("tables", "q01", {"key": {"subject_id": "Nope"}}, key="question")
    assert state.ok  # column existence is a run-time issue
    state.set_value("contrasts", [{"name": "x", "case": ["q01.asthma"], "control": ["q01.nope"]}])
    assert not state.ok and any("unknown cohort" in str(p) for p in state.errors)
    with pytest.raises(Exception, match="YAML"):
        state.set_yaml_text("a: [1,")
    state.set_yaml_text("name: other\n")
    assert state.loaded.config.name == "other"


def test_form_helpers() -> None:
    from breathlab.ml.steps import NestedCVParams
    from breathlab.preprocess.steps import EnoseFeatureParams

    fields = NestedCVParams.model_fields
    assert field_kind(fields["grouping"]) == "choice"
    assert field_kind(fields["outer_k"]) == "int"
    assert field_kind(fields["primary"]) == "bool"
    assert field_kind(fields["max_candidates"]) == "int"
    assert field_kind(EnoseFeatureParams.model_fields["features"]) == "list_str"
    assert clean_params(NestedCVParams, {"outer_k": 5, "outer_repeats": 3}) == {"outer_repeats": 3}


def test_manual_files(tmp_path: Path) -> None:
    path = tmp_path / "w.csv"
    write_manual_window(path, "m1", start_scan=120)
    write_manual_window(path, "m1", end_scan=200)
    write_manual_window(path, "m2", exclude=1)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert frame.set_index("measurement_id").loc["m1", ["start_scan", "end_scan"]].tolist() == [
        "120",
        "200",
    ]
    write_manual_window(path, "m1", start_scan=None, end_scan=None)
    assert "m1" not in pd.read_csv(path, dtype=str)["measurement_id"].tolist()
    cohorts = tmp_path / "c.csv"
    write_manual_cohort(cohorts, "m1", "q01", "asthma", "checked")
    write_manual_cohort(cohorts, "m1", "q01", "control", "corrected")
    assert pd.read_csv(cohorts)["cohort"].tolist() == ["control"]


# --- pages (simulated browser) ----------------------------------------------------------
@pytest.mark.anyio
async def test_pages_render(tmp_path: Path) -> None:
    ctx = Ctx(ProjectState(config_file(study(tmp_path))))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/expert/yaml")
        await user.should_see("Summary")
        await user.should_see("Pipeline steps")
        for path, text in [
            ("/expert/sources", "source enose"),
            ("/expert/comparisons", "question q01"),
            ("/expert", "enose.curve"),
            ("/expert/signals", "Load measurements"),
            ("/run", "Queued and finished runs"),
            ("/results", "No results yet"),
        ]:
            await user.open(path)
            await user.should_see(text)


@pytest.mark.anyio
async def test_source_format_field_offers_described_formats(tmp_path: Path) -> None:
    """M11 part F: ``reader: nos`` is a shipped description; the format field of a source
    shows it and every other known format (it once listed coded readers only)."""
    ctx = Ctx(ProjectState(config_file(study(tmp_path))))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/expert/sources")
        await user.should_see("source enose")
        field = next(s for s in user.find(kind=ui.select).elements if s.value == "nos")
        assert {"nos", "mzml", "mzxml"} <= set(field.options)


@pytest.mark.anyio
async def test_pipeline_page_edits_and_files_preview(tmp_path: Path) -> None:
    ctx = Ctx(ProjectState(config_file(study(tmp_path))))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/expert")
        user.find(marker="step-cv").click()
        await user.should_see("Repeated, subject-grouped nested CV", retries=200)
        user.find(ui.number).elements.pop()  # forms rendered
        await user.open("/expert/sources")
        user.find(kind=ui.button, content="Preview").click()
        await user.should_see("16 measurements, 8 subjects", retries=200)
        await user.open("/expert/comparisons")
        user.find(kind=ui.button, marker="check").click()
        await user.should_see("asthma: 8 (4 subj.)", retries=200)


@pytest.mark.anyio
async def test_runs_submit_and_results(tmp_path: Path, write_config) -> None:
    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.runner import execute_run

    root = study(tmp_path)
    path = config_file(root)
    text = path.read_text(encoding="utf-8").replace(
        "use: template:standard_enose", "use: [template:standard_enose, template:smoke]"
    )
    path.write_text(text, encoding="utf-8")
    outcome = execute_run(path)
    assert outcome.state == "done"
    ctx = Ctx(ProjectState(path))
    async with user_simulation(root=create_root(ctx)) as user:
        from breathlab.ui.views import submit_job

        job = submit_job(ctx, None)  # the Plan screen starts it after its checks
        ctx.cache["last_jobs"] = [job]
        await user.open("/run")
        await user.should_see("Current analysis", retries=100)
        assert JobQueue(paths.jobs_db()).get(job).state.value == "queued"
        await user.open("/results")
        user.find(ui.select).elements.pop().set_value(outcome.run.name)
        await user.should_see("Open the report in a new tab", retries=200)
        await user.should_see("Discrimination", retries=200)
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["name"] == "ui"


# --- project templates and form pages ---------------------------------------------------
def test_create_project_from_template(tmp_path: Path) -> None:
    from breathlab.planning.projects import TEMPLATES, create_project

    data = study(tmp_path)
    path = create_project(
        "enose_generic", tmp_path / "proj" / "config.yaml", "My study", data / "raw"
    )
    state = ProjectState(path)
    assert state.loaded is not None
    config = state.loaded.config
    assert config.project.name == "My study" and config.name == "My_study"
    assert str(config.sources[0].root) == str(data / "raw")
    assert any("contrast" in str(p) for p in state.errors)  # contrast still to choose
    with pytest.raises(FileExistsError):
        create_project("enose_generic", path, "x", None)
    for name in TEMPLATES:
        create_project(name, tmp_path / name / "c.yaml", name, data / "raw")
        assert ProjectState(tmp_path / name / "c.yaml").loaded is not None


@pytest.mark.anyio
async def test_project_and_cohort_forms(tmp_path: Path) -> None:
    data = study(tmp_path)
    ctx = Ctx(ProjectState())
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")  # creating a project lives on the Start tab only
        await user.should_see("New analysis")
        user.find(kind=ui.input, marker="Folder with the measurement files").type(str(data / "raw"))
        user.find(kind=ui.input, marker="Where to keep the project").clear().type(
            str(tmp_path / "studies")
        )
        user.find(marker="continue").click()
        assert ctx.state.path == (tmp_path / "studies" / "raw" / "config.yaml").resolve()
        ctx.state.upsert_item(
            "tables",
            "q01",
            {
                "path": str(data / "q01.csv"),
                "key": {"subject_id": "ID"},
                "labels": {"diagnosis": "Diagnose"},
            },
            key="question",
        )
        await user.open("/expert/comparisons")
        await user.should_see("question q01: q01.csv")
        await user.should_see("ID column")
        await user.should_see("Cohorts per question")
        await user.should_see("3 Comparisons")


def test_form_kinds_for_lists_ranges_and_selection() -> None:
    from breathlab.preprocess.steps import EnoseFeatureParams, FeatureSelectParams

    fields = EnoseFeatureParams.model_fields
    assert field_kind(fields["features"]) == "list_str"
    assert field_kind(fields["sensors"]) == "list_str"
    assert field_kind(fields["window"]) == "range"
    assert field_kind(FeatureSelectParams.model_fields["include"]) == "selection"


@pytest.mark.anyio
async def test_selection_editor_in_pipeline_page(tmp_path: Path) -> None:
    state = ProjectState(config_file(study(tmp_path)))
    state.add_step("features.select", after="curve")
    state.set_step_params("select", {"include": {"sensor": ["W1C"], "t": {"min": 1, "max": 20}}})
    ctx = Ctx(state)
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/expert")
        user.find(marker="step-select").click()
        await user.should_see("Add rule", retries=50)
        await user.should_see("is one of")
    assert state.step_config("select")["params"]["include"]["t"] == {"min": 1, "max": 20}


# --- setup guide ------------------------------------------------------------------------
def test_guide_logic_end_to_end(tmp_path: Path) -> None:
    """Create project -> folder groups -> analysis choice -> queued job."""
    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.planning.analysis import set_analysis
    from breathlab.planning.comparison import apply_folder_comparison
    from breathlab.planning.projects import create_project
    from breathlab.ui.guide import analysis_choices
    from breathlab.ui.views import submit_job

    data = study(tmp_path)
    for i, path in enumerate(sorted((data / "raw").glob("*.nos"))):
        target = data / "raw" / ("sick" if i % 4 < 2 else "healthy") / path.name
        target.parent.mkdir(exist_ok=True)
        path.rename(target)
    ctx = Ctx(
        ProjectState(
            create_project("enose_generic", tmp_path / "p" / "config.yaml", "guided", data / "raw")
        )
    )
    ctx.state.set_value(
        "use", "preset:example_nos"
    )  # the synthetic file names (instead of the builder)
    apply_folder_comparison(
        ctx.state,
        [
            {"name": "sick", "folders": [str(data / "raw" / "sick")]},
            {"name": "healthy", "folders": [str(data / "raw" / "healthy")]},
        ],
    )
    assert set(analysis_choices("channels")) == {"curve", "features"} and set(
        analysis_choices("spectra")
    ) == {"ms", "ms_absolute", "ms_legacy"}
    contrast = set_analysis(ctx.state, "features", quick=True)
    assert contrast == "sick_vs_healthy" and ctx.state.ok, ctx.state.problems
    assert ctx.state.raw["pipeline"]["use"] == [
        "template:enose_features",
        "template:analysis",
        "template:smoke",
    ]
    job_id = submit_job(ctx)
    assert JobQueue(paths.jobs_db()).get(job_id).name == "guided"


@pytest.mark.anyio
async def test_guide_is_the_start_page(tmp_path: Path) -> None:
    ctx = Ctx(ProjectState())
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        for text in ("Did breathlab understand your data?", "New analysis", "Checks"):
            await user.should_see(text)
        for stage in ("Data", "Plan", "Run", "Results", "Expert area"):
            await user.should_see(stage)  # journey rail and the expert area
        await user.should_not_see("Steps and graph")  # the tabs of the expert area


def test_failure_summary_from_shareable_log(tmp_path: Path) -> None:
    from breathlab.ui.guide import failure_summary

    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "run.log").write_text(
        "2026-11-19 21:53:22 INFO    step measurements (ingest.measurements): running\n"
        "2026-11-19 21:53:36 INFO    measurements: 5 included from 7 files (3 subjects)\n"
        "2026-11-19 21:53:36 INFO      issues error:unreadable: 2\n"
        "2026-11-19 21:53:36 ERROR   error 1234: MetadataError (message and traceback only in /x/private/errors/1234.txt)\n",
        encoding="utf-8",
    )
    lines = failure_summary(tmp_path)
    assert lines == [
        "INFO    measurements: 5 included from 7 files (3 subjects)",
        "INFO      issues error:unreadable: 2",
        "ERROR   error 1234: MetadataError",
    ]


def test_length_answers() -> None:
    from breathlab.planning.analysis import curve_params

    assert curve_params(None, {59: 300}) == {} and curve_params("common", {59: 300}) == {}
    counts = {50: 1, 59: 389, 60: 210, 120: 2}
    assert curve_params(None, counts) == {}  # no choice -> the run would stop and ask
    assert curve_params("common", counts) == {"seconds": "common"}
    assert curve_params("typical", counts) == {"seconds": "drop_incomplete", "t_max": 59}
    assert curve_params("custom", counts, 5, 40) == {
        "seconds": "drop_incomplete",
        "t_min": 5,
        "t_max": 40,
    }


@pytest.mark.anyio
async def test_graph_editor_events_edit_the_yaml(tmp_path: Path, breathlab_home: Path) -> None:
    """M8: canvas events go through the compiler; rejected edits leave the YAML alone."""
    from breathlab.ui.flow import PipelineFlow

    path = tmp_path / "demo.yaml"
    path.write_text("name: demo\npipeline: {use: template:demo}\n", encoding="utf-8")
    ctx = Ctx(ProjectState(path))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/expert")
        view = next(t for t in user.find(ui.toggle).elements if "graph" in t.options)
        view.set_value("graph")
        canvas = user.find(kind=PipelineFlow)
        graph = next(iter(canvas.elements)).props["graph"]
        assert {n["id"] for n in graph["nodes"]} >= {"data", "cv", "model"}

        def sources(target: str, name: str) -> list[str]:
            node = ctx.state.pipeline.node(target)
            return [e.source for e in node.inputs[name]]

        connect = {"source": "data", "output": "features", "target": "filter", "input": "features"}
        canvas.trigger("connect", connect)
        assert sources("filter", "features") == ["data"]
        assert "use" not in ctx.state.raw["pipeline"]  # expanded into a step list

        bad = {"source": "filter", "output": "features", "target": "log", "input": "features"}
        before = yaml.safe_dump(ctx.state.raw)
        canvas.trigger("connect", bad)
        await user.should_see("Not connected: stage order")
        assert yaml.safe_dump(ctx.state.raw) == before

        canvas.trigger("drop", {"step": "demo.standardise", "block": None})
        await user.should_see("Drop this step into a CV block")
        canvas.trigger("drop", {"step": "demo.standardise", "block": "cv"})
        assert [c.id for c in ctx.state.pipeline.node("cv").children] == [
            "scale",
            "standardise",
            "model",
        ]
        assert ctx.state.ok

        canvas.trigger("select", {"id": "standardise"})
        await user.should_see("demo.standardise")

        canvas.trigger(
            "edge",
            {
                "source": "means",
                "output": "table",
                "target": "report",
                "input": "tables",
                "removable": True,
            },
        )
        user.find(kind=ui.button, content="Remove connection").click()
        assert sources("report", "tables") == ["summary"]


def test_live_status_of_the_running_job(tmp_path: Path, breathlab_home: Path) -> None:
    import json

    from breathlab import paths
    from breathlab.jobs import JobQueue, JobState
    from breathlab.runs import RunDir
    from breathlab.ui.pipeline_editor import live_status

    path = tmp_path / "demo.yaml"
    path.write_text("name: demo\npipeline: {use: template:demo}\n", encoding="utf-8")
    state = ProjectState(path)
    assert live_status(state) == (None, {})  # no job database yet
    queue = JobQueue(paths.jobs_db())
    other = queue.submit(name="other", project="p", user="u", resolved_config={}, base_dir=tmp_path)
    job = queue.submit(name="demo", project="p", user="u", resolved_config={}, base_dir=tmp_path)
    assert other and live_status(state) == (job, {})  # queued: no states yet
    run = RunDir(tmp_path / "run")
    run.status_file.parent.mkdir(parents=True, exist_ok=True)
    run.status_file.write_text(
        json.dumps({"nodes": {"data": {"state": "running"}}}), encoding="utf-8"
    )
    queue.set_run_dir(job, run.path)
    assert live_status(state) == (job, {"data": "running"})
    queue.finish(job, JobState.DONE)
    assert live_status(state) == (None, {})


def test_saved_templates_in_the_menu(tmp_path: Path, breathlab_home: Path) -> None:
    from breathlab.config.loader import saved_templates_dir
    from breathlab.ui.pipeline_editor import save_template, template_items

    path = tmp_path / "demo.yaml"
    path.write_text("name: demo\npipeline: {use: template:demo}\n", encoding="utf-8")
    state = ProjectState(path)
    saved = save_template(state.resolved_steps(), saved_templates_dir(), "mine")
    used: list[Any] = []
    items = template_items(["demo"], used.append, used.append)
    items["mine (saved)"]()
    assert used == [saved]
    state.use_template_file(saved)
    assert state.ok and state.raw["pipeline"] == {"use": "template:mine"}  # by name
    elsewhere = tmp_path / "other" / "mine.yaml"
    elsewhere.parent.mkdir()
    elsewhere.write_text(saved.read_text(encoding="utf-8"), encoding="utf-8")
    state.use_template_file(elsewhere)
    assert state.ok and state.raw["pipeline"] == {"use": str(elsewhere)}
    assert next(s["id"] for s in state.resolved_steps()) == "data"


@pytest.mark.parametrize(
    ("choice", "step"),
    [("mean", "features.aggregate"), ("one", "features.pick_replicate"), ("occasion", None)],
)
def test_guide_replicate_choice(tmp_path: Path, choice: str, step: str | None) -> None:
    from breathlab.planning.analysis import current_replicates, has_replicates, set_analysis

    state = ProjectState(config_file(study(tmp_path)))
    assert has_replicates(state)
    set_analysis(state, "curve", quick=True, replicates=choice)
    assert state.ok, state.errors
    assert current_replicates(state) == choice
    names = [n.step_name for n in state.pipeline.nodes]
    if step is None:
        assert "features.aggregate" not in names and "features.pick_replicate" not in names
    else:
        node = state.pipeline.node("replicates")
        assert node.step_name == step
        assert names.index(step) < names.index("model.dataset")
        assert names.index("qc.replicates") < names.index(step)  # agreement sees the repeats
        data_source = state.pipeline.node("data").inputs["features"][0].source
        assert data_source == "replicates"


# --- job life cycle in the UI (dev log M12) --------------------------------------------


def test_idle_watch_ends_only_after_a_tab_was_open() -> None:
    from breathlab.ui.app import IdleWatch

    watch = IdleWatch(60)
    assert not watch.check(0, 0.0) and not watch.check(0, 500.0)  # never opened: keep running
    assert not watch.check(1, 501.0)
    assert not watch.check(0, 502.0) and not watch.check(0, 561.0)
    assert not watch.check(1, 561.5)  # a reload connects again: the clock starts anew
    assert not watch.check(0, 562.0) and not watch.check(0, 621.0)
    assert watch.check(0, 622.0)


def test_jobs_of_this_instance_are_bound_until_set_to_keep_running(
    tmp_path: Path, breathlab_home: Path
) -> None:
    from breathlab import paths
    from breathlab.jobs import JobQueue, instance_id
    from breathlab.ui.app import bound_jobs
    from breathlab.ui.views import _enqueue

    assert bound_jobs() == []
    queue = JobQueue(paths.jobs_db())
    mine = _enqueue({}, name="mine", project="p", base_dir=tmp_path, source=None)
    queue.submit(name="cli", project="p", user="u", resolved_config={}, base_dir=tmp_path)
    assert queue.get(mine).origin == instance_id()  # type: ignore[union-attr]
    assert [j.id for j in bound_jobs()] == [mine]
    queue.set_detached(mine, "u", True)
    assert bound_jobs() == []


@pytest.mark.anyio
async def test_job_card_keeps_running_and_continues(tmp_path: Path, breathlab_home: Path) -> None:
    from breathlab import paths
    from breathlab.jobs import JobQueue, JobState
    from breathlab.ui.guide import job_progress

    queue = JobQueue(paths.jobs_db())
    waiting = queue.submit(name="a", project="p", user="u", resolved_config={}, base_dir=tmp_path)
    stopped = queue.submit(name="b", project="p", user="u", resolved_config={}, base_dir=tmp_path)
    queue.claim_next("gone")  # 'waiting' runs ...
    queue.finish(waiting, JobState.DONE)
    queue.claim_next("gone")  # ... then 'stopped', which breathlab's closing interrupted
    queue.request_stop(stopped, "closed")
    queue.finish(stopped, JobState.CANCELLED)
    assert queue.get(stopped).state == JobState.INTERRUPTED  # type: ignore[union-attr]
    queued = queue.submit(name="c", project="p", user="u", resolved_config={}, base_dir=tmp_path)
    ctx = Ctx(ProjectState())
    jobs = [stopped, queued]

    def root() -> None:
        job_progress(ctx, jobs)

    async with user_simulation(root=root) as user:
        await user.open("/")
        await user.should_see("Stopped because breathlab was closed.")
        await user.should_see("Keep running after closing")
        user.find(marker=f"keep-{queued}").click()
        assert queue.get(queued).detached  # type: ignore[union-attr]
        user.find(marker=f"continue-{stopped}").click()
        await user.should_see("Analysis continued")
        new = queue.list(limit=1)[0]
        assert new.resumed_from == stopped and new.state == JobState.QUEUED
        assert jobs[-1] == new.id and ctx.cache["last_jobs"] == jobs


@pytest.mark.anyio
async def test_quit_asks_what_happens_to_bound_jobs(tmp_path: Path, breathlab_home: Path) -> None:
    from breathlab import paths
    from breathlab.jobs import JobQueue
    from breathlab.ui.views import _enqueue

    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/")
        user.find(marker="quit").click()
        await user.should_see("No analysis is running.")
        user.find(kind=ui.button, content="Stay").click()
        job = _enqueue({}, name="mine", project="p", base_dir=tmp_path, source=None)
        user.find(marker="quit").click()
        await user.should_see("1 analysis(es) are running or waiting.")
        await user.should_see("Stop them and quit")
        await user.should_see("Keep them running and quit")
        assert not JobQueue(paths.jobs_db()).get(job).detached  # type: ignore[union-attr]

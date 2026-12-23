"""Folder levels as fields and folder-based cohorts (synthetic AIRSENSE / DEVB tree). The
dialog that wrote the folder fields is gone (dev log R5); the layouts are stated in the
config, as in the expert area's YAML."""

from pathlib import Path

import pytest
from nicegui.testing import user_simulation
from synth.nos import write_nos

from breathlab.cohort import assign_cohorts
from breathlab.metadata import build_measurements
from breathlab.planning.project import ProjectState
from breathlab.ui.app import Ctx, create_root
from breathlab.ui.cohorts_page import measurement_values

STUDY = (
    "{acquired_at:\\d{8}|\\d{6}}-{_hhmm:\\d{4}}_{subject_id}-{replicate}"
    "[_{timepoint}][_{rerun}]_SN{device_id}.nos"
)


def folder_fields(state: ProjectState, combined: bool = True) -> None:
    """Folder levels device / group as fields (as the former dialog wrote them)."""
    constants = {"modality": "enose", **({"folder": "{device}/{group}"} if combined else {})}
    state.upsert_item(
        "sources", "enose", {"layouts": ["{device}/{group}/**/" + STUDY], "constants": constants}
    )
    folder = {"pattern": "[^/]+", "description": "folder name"}
    names = ("device", "group", "folder") if combined else ("device", "group")
    state.set_value("fields", {name: dict(folder) for name in names})
    state.set_value(
        "measurement_id",
        "{subject_id}_{replicate}_{timepoint}_{modality}_{device_id}_{device}_{group}",
    )


TREE = {
    ("AIRSENSE", "GA"): "2.3",
    ("AIRSENSE", "GB"): "2.3",
    ("DEVB", "HA"): "2.1",
    ("DEVB", "HB"): "2.1",
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def make_tree(root: Path) -> Path:
    subject = 0
    for (device, group), version in TREE.items():
        for _ in range(3):
            for rep in "AB":
                name = f"20240312-{1000 + subject:04d}_s{subject}-{rep}_T0_SN12345.nos"
                write_nos(
                    root / device / group / name,
                    version=version,
                    device="DEVB" if device == "DEVB" else "AIRSENSE",
                    seed=subject,
                )
            subject += 1
    (root / "config.yaml").write_text(
        "use: preset:example_nos\nsources: [{id: enose, root: .}]\npipeline: {steps: [{id: m, step: ingest.measurements}]}\n",
        encoding="utf-8",
    )
    return root


def test_folder_cohorts_within_and_across_devices(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    state = ProjectState(root / "config.yaml")
    folder_fields(state)
    assert state.ok, state.problems
    source = state.loaded.config.sources[0]
    assert source.layouts[0].startswith("{device}/{group}/**/{acquired_at")
    assert state.loaded.config.measurement_id.endswith("_{device}_{group}")
    m = build_measurements(state.loaded.config, hash_files=False)
    assert len(m.table) == 24 and m.errors.empty
    assert set(m.table["folder"]) == {"AIRSENSE/GA", "AIRSENSE/GB", "DEVB/HA", "DEVB/HB"}
    state.set_value(
        "cohorts",
        {
            "folders": {
                "members": "all",
                "first": {"where": {"folder": ["AIRSENSE/GA", "DEVB/HA"]}},
                "second": {"where": {"folder": ["AIRSENSE/GB", "DEVB/HB"]}},
                "as_only": {"where": {"group": "GA"}},
            }
        },
    )
    assert state.ok  # overlapping rules are valid statically ...
    overlap = assign_cohorts(m, state.loaded.config)
    assert overlap.errors["kind"].value_counts().to_dict() == {
        "ambiguous": 6
    }  # ... but stop at assignment
    state.set_value(
        "cohorts",
        {
            "folders": {
                "members": "all",
                "first": {"where": {"folder": ["AIRSENSE/GA", "DEVB/HA"]}},
                "second": {"where": {"folder": ["AIRSENSE/GB", "DEVB/HB"]}},
            },
            "airsense": {
                "members": "all",
                "as": {"where": {"group": "GA"}},
                "bs": {"where": {"group": "GB"}},
            },
        },
    )
    state.set_value(
        "contrasts",
        [
            {"name": "across_devices", "case": ["folders.first"], "control": ["folders.second"]},
            {"name": "as_vs_bs", "case": ["airsense.as"], "control": ["airsense.bs"]},
        ],
    )
    # DEVB files are in no 'airsense' cohort: fine for members: all (excluded, not an error)
    assert state.ok, state.problems
    cohorts = assign_cohorts(m, state.loaded.config)
    assert cohorts.errors.empty, cohorts.issues
    summary = cohorts.summary()["contrasts"]
    assert (
        summary["across_devices"]["case_subjects"] == 6
        and summary["across_devices"]["control_subjects"] == 6
    )
    assert (
        summary["as_vs_bs"]["case_measurements"] == 6
        and summary["as_vs_bs"]["control_measurements"] == 6
    )
    values = measurement_values(state.loaded.config)
    assert values["device"] == ["AIRSENSE", "DEVB"] and "DEVB/HB" in values["folder"]


def test_same_subject_in_two_folders_stays_two_measurements(tmp_path: Path) -> None:
    root = tmp_path
    for device in ("AIRSENSE", "DEVB"):
        write_nos(root / device / "GA" / "20240312-1000_s1-A_T0_SN12345.nos", seed=1)
    (root / "config.yaml").write_text(
        "use: preset:example_nos\nsources: [{id: enose, root: .}]\n", encoding="utf-8"
    )
    state = ProjectState(root / "config.yaml")
    assert (
        len(build_measurements(state.loaded.config, hash_files=False).table) == 1
    )  # without folders: one dropped
    folder_fields(state, combined=False)
    m = build_measurements(state.loaded.config, hash_files=False)
    assert len(m.table) == 2 and set(m.table["device"]) == {"AIRSENSE", "DEVB"}


def test_compare_folders_simple_flow(tmp_path: Path) -> None:
    """Pick folders per group -> cohorts, contrast and analysis contrast set up."""
    from breathlab.planning.comparison import apply_folder_comparison, folder_groups

    root = make_tree(tmp_path)
    (root / "config.yaml").write_text(
        "use: preset:example_nos\nsources: [{id: enose, root: .}]\npipeline: {use: template:standard_enose}\n",
        encoding="utf-8",
    )
    state = ProjectState(root / "config.yaml")
    contrast = apply_folder_comparison(
        state,
        [
            {"name": "A", "folders": [str(root / "AIRSENSE" / "GA"), str(root / "DEVB" / "HA")]},
            {"name": "B", "folders": [str(root / "AIRSENSE" / "GB")]},
        ],
    )
    assert contrast == "A_vs_B"
    assert state.ok, state.problems
    assert state.step_config("data")["params"]["contrast"] == "A_vs_B"
    assert [g["name"] for g in folder_groups(state)] == ["A", "B"]
    m = build_measurements(state.loaded.config, hash_files=False)
    cohorts = assign_cohorts(m, state.loaded.config)
    assert cohorts.errors.empty
    sizes = cohorts.summary()["contrasts"]["A_vs_B"]
    assert (
        sizes["case_measurements"] == 12 and sizes["control_measurements"] == 6
    )  # DEVB/HB not used
    # a parent folder includes its subfolders
    apply_folder_comparison(
        state,
        [
            {"name": "air", "folders": [str(root / "AIRSENSE")]},
            {"name": "devb", "folders": [str(root / "DEVB")]},
        ],
    )
    cohorts = assign_cohorts(m, state.loaded.config)
    assert cohorts.summary()["contrasts"]["air_vs_devb"]["case_measurements"] == 12
    # the old comparison named groups that are gone: it is removed, not left broken
    assert [c["name"] for c in state.raw["contrasts"]] == ["air_vs_devb"]
    assert state.ok, state.problems
    with pytest.raises(ValueError, match="two groups"):
        apply_folder_comparison(
            state, [{"name": "x", "folders": []}, {"name": "y", "folders": ["/"]}]
        )


@pytest.mark.anyio
async def test_question_stage_starts_with_compare_folders(tmp_path: Path) -> None:
    root = make_tree(tmp_path)
    ctx = Ctx(ProjectState(root / "config.yaml"))
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        await user.should_see("Proposal from the subfolders", retries=200)
        user.find(marker="change-question").click()
        await user.should_see("Compare folders", retries=100)
        await user.should_see("Add folder")
        await user.should_see("Create comparison")


def test_group_diagnostics_explain_empty_groups(tmp_path: Path) -> None:
    from breathlab.planning.comparison import apply_folder_comparison
    from breathlab.ui.cohorts_page import group_diagnostics

    root = make_tree(tmp_path)
    (root / "AIRSENSE" / "GX").mkdir()
    (root / "AIRSENSE" / "GX" / "notes_s1.nos").write_text(
        "x", encoding="utf-8"
    )  # does not match the file-name pattern
    # same subject numbers in another folder (numbering restarted)
    write_nos(
        root / "DEVB" / "GC" / "20240312-1000_s0-A_T0_SN12345.nos",
        version="2.1",
        device="DEVB",
        seed=1,
    )
    state = ProjectState(root / "config.yaml")
    apply_folder_comparison(
        state,
        [
            {"name": "a", "folders": [str(root / "AIRSENSE" / "GA")]},
            {"name": "x", "folders": [str(root / "AIRSENSE" / "GX"), str(root / "DEVB" / "GC")]},
        ],
    )
    m = build_measurements(state.loaded.config, hash_files=False)
    lines = group_diagnostics(state.loaded.config, m)
    # s0 also in DEVB/GC (numbering restarted): the same measurement ID in both compared
    # groups stops the run instead of silently dropping one of the files (2026-11-23)
    assert set(m.errors["kind"]) == {"duplicate_across_groups"}
    assert any(
        line.startswith("a: 6 measurement files in the chosen folder(s), 6 used") for line in lines
    )
    assert any(
        line.startswith("x: 2 measurement files") and "no layout matched (1)" in line
        for line in lines
    )
    joined = " ".join(lines)
    assert "subject ID(s) occur in both groups" in joined
    assert "s0" not in joined  # counts only


def test_subject_scope_folder_separates_restarted_numbering(tmp_path: Path) -> None:
    from breathlab.planning.comparison import apply_folder_comparison
    from breathlab.ui.cohorts_page import group_diagnostics

    root = make_tree(tmp_path)
    write_nos(
        root / "DEVB" / "GC" / "20240312-1000_s0-A_T0_SN12345.nos",
        version="2.1",
        device="DEVB",
        seed=1,
    )
    state = ProjectState(root / "config.yaml")
    state.upsert_item("sources", "enose", {"subject_scope": "folder"})
    apply_folder_comparison(
        state,
        [
            {"name": "a", "folders": [str(root / "AIRSENSE" / "GA")]},
            {"name": "c", "folders": [str(root / "DEVB" / "GC")]},
        ],
    )
    m = build_measurements(state.loaded.config, hash_files=False)
    # only the compared folders are read (GA: 6, GC: 1); the other 18 files are counted
    assert len(m.table) == 7 and "superseded" not in set(m.issues["kind"])
    assert (m.files["reason"] == "outside the compared folders").sum() == 18
    assert "AIRSENSE/GA/s0" in set(m.table["subject_id"]) and "DEVB/GC/s0" in set(
        m.table["subject_id"]
    )
    lines = group_diagnostics(state.loaded.config, m)
    assert not any("occur in both groups" in line for line in lines)
    cohorts = assign_cohorts(m, state.loaded.config)
    assert cohorts.errors.empty


def test_name_shapes_mask_ids(tmp_path: Path) -> None:
    from breathlab.metadata.shapes import name_shape, top_shapes

    assert name_shape("20240312-1015_s12-A_T0_SN12345.nos") == "99999999-9999_a99-A_A9_AA99999.nos"
    assert name_shape("patient-7_rerun.NOS") == "aaaaaaa-9_rerun.NOS"
    assert top_shapes(["x/s1-A_1.nos", "s2-A_2.nos", "other.nos"]) == [
        ("a9-A_9.nos", 2),
        ("aaaaa.nos", 1),
    ]
    root = make_tree(tmp_path)
    write_nos(root / "AIRSENSE" / "CO" / "20240312-1000_s99-A_T0_SN12345.nos", seed=3)
    (root / "AIRSENSE" / "CO" / "Messung_s98.nos").write_text("x", encoding="utf-8")
    state = ProjectState(root / "config.yaml")
    m = build_measurements(state.loaded.config, hash_files=False)
    assert "s99" in set(m.table["subject_id"])
    shapes = m.summary()["unmatched_name_shapes"]
    assert shapes == {"Aaaaaaa_a99.nos": 1}

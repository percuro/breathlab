"""Feature tables in the guided path (dev log U11 B3). Synthetic tables only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from nicegui.testing import user_simulation

from breathlab.planning.analysis import TABLE, is_table_project
from breathlab.planning.project import ProjectState
from breathlab.planning.projects import create_project
from breathlab.ui.app import Ctx, create_root
from breathlab.ui.feature_table import columns_of, confirmed, entry, preview, sheets_of, table_files
from breathlab.ui.journey import card_states

SECRET = "P_0042"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def write_table(path: Path, n: int = 12, features: int = 5) -> Path:
    """Samples as rows: a sample column, a text column that is no feature, numbers."""
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        rng.uniform(1, 100, (n, features)), columns=[f"mz_{100 + i}" for i in range(features)]
    )
    frame.insert(0, "note", "ok")
    frame.insert(0, "sample", [SECRET] + [f"P_{i:04d}" for i in range(1, n)])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".xlsx":
        with pd.ExcelWriter(path) as writer:
            frame.to_excel(writer, sheet_name="intro", index=False)
            frame.to_excel(writer, sheet_name="features", index=False)
    else:
        frame.to_csv(path, index=False)
    return path


def test_table_files_are_found_and_hidden_folders_skipped(tmp_path: Path) -> None:
    write_table(tmp_path / "a" / "peaks.csv")
    write_table(tmp_path / "b.xlsx")
    write_table(tmp_path / ".cache" / "old.csv")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert [p.relative_to(tmp_path).as_posix() for p in table_files(tmp_path)] == [
        "a/peaks.csv",
        "b.xlsx",
    ]


def test_reading_is_confirmed_only_with_its_id_column(tmp_path: Path) -> None:
    path = write_table(tmp_path / "peaks.csv")
    proposal = entry(path)
    assert proposal == {"id": "features", "path": str(path)}
    assert not confirmed(proposal)
    saved = entry(path, "rows", "sample")
    assert saved["sample_id"] == "sample" and confirmed(saved)
    assert entry(path, "columns", "feature")["feature_id"] == "feature"
    assert confirmed(entry(tmp_path / "x.mztab"))  # fixed layout: nothing to ask


def test_preview_counts_samples_and_features_without_names(tmp_path: Path) -> None:
    path = write_table(tmp_path / "peaks.csv")
    features = [f"mz_{100 + i}" for i in range(5)]
    assert columns_of(entry(path)) == ["sample", "note", *features]
    found = preview(entry(path, "rows", "sample"))
    assert found == {
        "samples": 12,
        "features": 5,
        "examples": ["mz_100", "mz_101", "mz_102", "mz_103", "mz_104"],
        "missing": 0,
    }
    assert SECRET not in repr(found)
    wrong = preview(entry(path, "rows", "missing_column"))
    assert "error" in wrong and SECRET not in wrong["error"]


def test_sheets_of_an_xlsx_table(tmp_path: Path) -> None:
    path = write_table(tmp_path / "peaks.xlsx")
    assert sheets_of(path) == ["intro", "features"]
    assert preview(entry(path, "rows", "sample", "features"))["samples"] == 12
    assert sheets_of(tmp_path / "peaks.csv") == []


def test_a_table_project_has_its_own_kind_and_files_state(tmp_path: Path) -> None:
    from breathlab.planning.analysis import kind_of
    from breathlab.ui.guide import analysis_choices

    path = write_table(tmp_path / "data" / "peaks.csv")
    state = ProjectState(
        create_project("table_generic", tmp_path / "p" / "config.yaml", "t", path.parent)
    )
    state.set_value("feature_tables", [entry(path)])
    assert is_table_project(state.config) and kind_of(state) == TABLE
    assert analysis_choices(TABLE)["table"][1] == ["template:standard_table"]
    assert card_states(state)["data"] == "open"  # proposal only
    state.set_value("feature_tables", [entry(path, "rows", "sample")])
    assert card_states(state)["data"] == "ready"


@pytest.mark.anyio
async def test_new_analysis_from_a_folder_with_a_table(
    tmp_path: Path, breathlab_home: Path
) -> None:
    root = tmp_path / "data"
    write_table(root / "peaks.csv")
    ctx = Ctx(ProjectState())
    async with user_simulation(root=create_root(ctx)) as user:
        await user.open("/")
        user.find(marker="Folder").type(str(root))
        await user.should_see("1 table file(s) (.csv)", retries=100)
        user.find(marker="continue").click()
        await user.should_see("Did breathlab understand your data?", retries=100)
        await user.should_see("Table peaks.csv: not confirmed yet", retries=100)
        user.find(marker="change-data").click()
        await user.should_see(marker="table-preview", retries=100)
        await user.should_see("12 samples x 5 features", retries=50)
        await user.should_not_see(SECRET)
        user.find(marker="table-save").click()
        await user.should_see("Table peaks.csv: 12 samples x 5 features", retries=100)
        user.find(marker="change-question").click()
        await user.should_see(marker="table-groups", retries=50)
    raw = ctx.state.raw
    assert raw["feature_tables"] == [
        {"id": "features", "path": str(root / "peaks.csv"), "sample_id": "sample"}
    ]
    assert raw["pipeline"] == {"use": "template:standard_table"}  # nothing chosen yet
    assert card_states(ctx.state)["data"] == "ready"


def test_table_project_template_is_offered() -> None:
    from breathlab.planning.projects import TEMPLATES

    assert "table_generic" in TEMPLATES

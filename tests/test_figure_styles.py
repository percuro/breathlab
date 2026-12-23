"""Figure styles and stored drawing data (dev log M29). Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from breathlab.report import figdata
from breathlab.report.figures import DRAW
from breathlab.report.style import (
    DEFAULT_LOOK,
    PALETTE,
    PRESETS,
    FigureStyle,
    Look,
    check_style_name,
)

SECRET = "SUBJ-4711"  # stands in for a sample ID in an index


def figure_inputs() -> dict[str, dict]:
    """Fixed synthetic inputs of every figure kind."""
    rng = np.random.default_rng(1)
    y = np.array([0, 1] * 15)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, 30), 0, 1)
    labels = pd.Series(np.where(y == 1, "case", "control"), index=[SECRET] * 30)
    flagged = np.zeros(30, bool)
    flagged[0] = True
    dates = pd.Series(pd.date_range("2025-01-01", periods=30, freq="3D"))
    t = np.round(np.arange(0.05, 0.95, 0.1), 3)
    summary = pd.DataFrame(
        [
            {"cohort": c, "sensor": s, "t": k, "q1": k - 1, "median": k, "q3": k + 1}
            for s in ("S1", "S2")
            for c in ("case", "control")
            for k in range(5)
        ]
    )
    frame = pd.DataFrame(
        {
            "date": list(dates) * 2,
            "sensor": ["S1"] * 30 + ["S2"] * 30,
            "value": rng.uniform(1, 100, 60),
            "cohort": list(labels) * 2,
        }
    )
    scores = rng.normal(size=(30, 2))
    return {
        "roc": {
            "folds": [{"y_true": y[i::3], "y_prob": p[i::3]} for i in range(3)],
            "oof": pd.DataFrame({"y_true": y, "oof_prob": p}),
        },
        "calibration": {
            "curve": pd.DataFrame(
                {"mean_predicted": [0.2, 0.5, 0.8], "observed_rate": [0.1, 0.5, 0.9]}
            )
        },
        "permutation": {"null": rng.uniform(0.3, 0.7, 50), "observed": 0.8, "p": 0.02},
        "pca": {
            "scores": scores,
            "variance": np.array([0.4, 0.2]),
            "labels": labels,
            "levels": ["case", "control"],
            "flagged": flagged,
            "legend": "group",
        },
        "decision_curve": {
            "curve": pd.DataFrame(
                {
                    "threshold": t,
                    "net_benefit_model": 0.4 - 0.4 * t,
                    "net_benefit_treat_all": 0.5 - 0.6 * t,
                    "net_benefit_treat_none": 0 * t,
                }
            )
        },
        "bland_altman": {
            "first": rng.normal(10, 1, 20),
            "second": rng.normal(10, 1, 20),
            "limits": {"bias": 0.1, "loa_low": -2.0, "loa_high": 2.2},
            "levels": ["a", "b"],
        },
        "dates": {"dates": dates, "cohort": labels, "levels": ["case", "control"]},
        "curves": {"summary": summary, "levels": ["case", "control"], "unit": "G/G0"},
        "sensor_time": {"frame": frame, "levels": ["case", "control"], "unit": "R0", "log": False},
        "pca_panels": {
            "panels": [
                ("A", scores[:15], np.array([0.4, 0.2]), labels[:15].to_numpy(), flagged[:15]),
                ("B", scores[15:], np.array([0.5, 0.1]), labels[15:].to_numpy(), flagged[15:]),
            ]
        },
        "rsd": {"rsd": rng.uniform(1, 60, 40), "limit": 30.0},
    }


def test_every_drawing_function_has_inputs_here() -> None:
    assert set(figure_inputs()) == set(DRAW)


# --- the style --------------------------------------------------------------------
def test_the_default_style_is_the_report_look_drawn_so_far() -> None:
    look = FigureStyle().look()
    assert look == DEFAULT_LOOK
    rc = look.rc()
    # the constants of report/figures.py before M29
    assert (rc["font.size"], rc["axes.labelsize"], rc["axes.titlesize"]) == (12, 13, 13)
    assert (rc["legend.fontsize"], rc["lines.linewidth"]) == (10, 2.0)
    assert look.rc(small=True)["font.size"] == 10
    assert (look.dpi, look.formats, look.colours) == (150, ("png",), PALETTE)
    assert look.figsize(5.5, 5) == (5.5, 5)
    assert (look.lw(1.2), look.s(40), look.fs(10)) == (1.2, 40, 10)


def test_fields_override_the_preset() -> None:
    paper = FigureStyle(preset="paper").look()
    assert (paper.font_size, paper.dpi, paper.formats) == (8.0, 600, ("png", "pdf"))
    own = FigureStyle(preset="paper", font_size=9, line_width=2, dpi=300, formats=["svg"]).look()
    assert (own.font_size, own.dpi, own.formats) == (9, 300, ("svg",))
    assert own.line_width == pytest.approx(2 * PRESETS["paper"].line_width)
    assert own.fs(12) == 9 and own.lw(1) == pytest.approx(1.0)


def test_size_by_scale_or_mm() -> None:
    assert Look(scale=2).figsize(5, 4) == (10, 8)
    w, h = Look(width_mm=127).figsize(5, 4)  # 127 mm = 5 in: aspect kept
    assert (w, h) == pytest.approx((5, 4))
    w, h = Look(height_mm=50.8).figsize(5, 4)
    assert (w, h) == pytest.approx((2.5, 2))
    assert Look(width_mm=25.4, height_mm=50.8, scale=3).figsize(5, 4) == pytest.approx((1, 2))


def test_palettes_and_own_colours() -> None:
    assert FigureStyle(palette="grey").look().color(0) == "0.0"
    own = FigureStyle(palette=["red", "#00ff00"]).look()
    assert [own.color(i) for i in range(3)] == ["red", "#00ff00", "red"]
    # colour and marker pairs stay distinct when the colours repeat
    assert own.marker(0) != own.marker(2)
    with pytest.raises(ValidationError, match="not a colour"):
        FigureStyle(palette=["red", "nocolour"])
    with pytest.raises(ValidationError):
        FigureStyle(palette=[])
    with pytest.raises(ValidationError):
        FigureStyle(font_size=200)
    with pytest.raises(ValidationError):
        FigureStyle(formats=["gif"])


@pytest.mark.parametrize("name", ["paper", "Poster_2026", "a-b"])
def test_style_names(name: str) -> None:
    assert check_style_name(name) == name


@pytest.mark.parametrize("name", ["original", "Original", "../x", "a/b", "", ".hidden", "a b"])
def test_bad_style_names(name: str) -> None:
    with pytest.raises(ValueError):
        check_style_name(name)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_every_kind_draws_in_every_preset(tmp_path: Path, preset: str) -> None:
    look = FigureStyle(preset=preset, formats=["png", "svg", "pdf"], grid=True, dpi=60).look()
    for kind, data in figure_inputs().items():
        path = tmp_path / f"{kind}.png"
        DRAW[kind](**data, path=path, title=f"{kind} title", look=look)
        for suffix in (".png", ".svg", ".pdf"):
            assert path.with_suffix(suffix).stat().st_size > 0, (kind, suffix)


# --- the drawing data -------------------------------------------------------------
def _ctx(run: Path, node: str, style: FigureStyle | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        workdir=run / "private" / "nodes" / node,
        shareable_dir=run / "shareable" / node,
        config=SimpleNamespace(figures=style or FigureStyle()),
    )


@pytest.mark.parametrize("kind", sorted(DRAW))
def test_drawing_data_round_trip_draws_the_same_figure(tmp_path: Path, kind: str) -> None:
    import matplotlib.image as image

    ctx = _ctx(tmp_path, "node")
    ctx.shareable_dir.mkdir(parents=True)
    path = ctx.shareable_dir / f"{kind}.png"
    figdata.make(ctx, kind, path, "Title", **figure_inputs()[kind])
    item = figdata.stored(ctx.workdir / "figures" / kind)
    assert item is not None and (item.draw, item.title, item.file) == (
        kind,
        "Title",
        f"node/{kind}.png",
    )
    again = tmp_path / "again.png"
    item.draw_to(again, DEFAULT_LOOK)
    assert np.array_equal(image.imread(path), image.imread(again))


def test_drawing_data_is_private_without_pickle_or_ids(tmp_path: Path) -> None:
    ctx = _ctx(tmp_path, "pca")
    ctx.shareable_dir.mkdir(parents=True)
    figdata.make(ctx, "pca", ctx.shareable_dir / "pca.png", "PCA", **figure_inputs()["pca"])
    figdata.make(
        ctx, "pca_panels", ctx.shareable_dir / "panels.png", "P", **figure_inputs()["pca_panels"]
    )
    assert sorted(p.name for p in ctx.shareable_dir.iterdir()) == ["panels.png", "pca.png"]
    for folder in (ctx.workdir / "figures").iterdir():
        with np.load(folder / "arrays.npz", allow_pickle=False) as npz:  # no objects
            assert all(npz[k].dtype != object for k in npz.files)
        for file in folder.iterdir():  # the index (sample IDs) is not stored
            assert SECRET.encode() not in file.read_bytes(), file.name


def test_unknown_kinds_and_values_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown figure kind"):
        figdata.store(tmp_path / "x", "pie", "t", "n/x.png", {})
    with pytest.raises(TypeError, match="cannot store"):
        figdata.store(tmp_path / "y", "rsd", "t", "n/y.png", {"rsd": object()})


def test_a_newer_format_is_not_read(tmp_path: Path) -> None:
    folder = tmp_path / "f"
    figdata.store(folder, "rsd", "t", "n/f.png", figure_inputs()["rsd"])
    meta = json.loads((folder / "figure.json").read_text(encoding="utf-8"))
    meta["format_version"] = 99
    (folder / "figure.json").write_text(json.dumps(meta), encoding="utf-8")
    assert figdata.stored(folder) is None
    assert figdata.stored(tmp_path / "missing") is None


def test_a_cached_figure_is_drawn_into_the_new_run_in_its_style(tmp_path: Path) -> None:
    import matplotlib.image as image

    from breathlab.results import FigureRef

    first = _ctx(tmp_path / "run1", "auc")
    first.shareable_dir.mkdir(parents=True)
    path = first.shareable_dir / "roc.png"
    figdata.make(first, "roc", path, "ROC", **figure_inputs()["roc"])
    value = FigureRef("auc", "ROC", str(path), {"kind": "roc"})
    entry = tmp_path / "cache"
    entry.mkdir()
    figdata.keep_in_cache(value, entry, "figure")
    assert (entry / "figure.png").is_file() and (entry / "figure.figure").is_dir()

    second = _ctx(tmp_path / "run2", "auc", FigureStyle(preset="poster"))
    restored = figdata.restore_from_cache(value, entry, "figure", second)
    target = second.shareable_dir / "roc.png"
    assert restored.path == str(target) and restored.title == "ROC"
    assert image.imread(target).shape != image.imread(path).shape  # poster: larger
    item = figdata.stored(second.workdir / "figures" / "roc")
    assert item is not None and item.file == "auc/roc.png"


def test_a_cache_entry_made_before_m29_keeps_the_earlier_figure(tmp_path: Path) -> None:
    from breathlab.results import FigureRef

    value = FigureRef("auc", "ROC", str(tmp_path / "old" / "roc.png"), {})
    ctx = _ctx(tmp_path / "run", "auc")
    assert figdata.restore_from_cache(value, tmp_path, "figure", ctx) is value


# --- a finished run: restyle, CLI, report, cache ----------------------------------
@pytest.fixture(scope="module")
def styled_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A run of the data overview (figures and report), synthetic data."""
    from test_overview import config_text, make_study

    from breathlab.runner import execute_run

    root = tmp_path_factory.mktemp("styles")
    config = root / "run.yaml"
    config.write_text(
        config_text(make_study(root / "data"), "  use: template:describe_data")
        + f"output: {{root: {root / 'runs'}}}\n",
        encoding="utf-8",
    )
    outcome = execute_run(config)
    assert outcome.state == "done", (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    return outcome.run.path


def _hashes(folder: Path) -> dict[str, str]:
    import hashlib

    return {
        str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def test_restyle_adds_a_style_folder_and_changes_nothing_else(styled_run: Path) -> None:
    from typer.testing import CliRunner

    from breathlab.cli import app
    from breathlab.report.restyle import figures_of, read_style, styles_of

    before = _hashes(styled_run / "shareable")
    manifest = (styled_run / "manifest.json").read_bytes()
    figures = figures_of(styled_run)
    assert len(figures) >= 5
    result = CliRunner().invoke(
        app,
        [
            "figures",
            "restyle",
            str(styled_run),
            "--name",
            "paper",
            "--preset",
            "paper",
            "--font-size",
            "9",
            "--format",
            "svg",
            "--dpi",
            "60",
            "--report",
        ],
    )
    assert result.exit_code == 0, result.output
    folder = styled_run / "figures" / "paper"
    for item in figures:
        assert (folder / item.file).is_file() and (folder / item.file).with_suffix(".svg").is_file()
    meta = read_style(styled_run, "paper")
    assert meta["style"]["preset"] == "paper" and meta["style"]["font_size"] == 9
    assert {r["file"] for r in meta["figures"]} == {i.file for i in figures}
    assert styles_of(styled_run) == ["paper"]
    assert _hashes(styled_run / "shareable") == before  # the run stays as it was
    assert (styled_run / "manifest.json").read_bytes() == manifest

    # the report of the style carries the style's figures, nothing else changed
    import base64

    original = next((styled_run / "shareable").glob("*/report.html")).read_text(encoding="utf-8")
    styled = (folder / "report.html").read_text(encoding="utf-8")
    for item in figures:
        new = base64.b64encode((folder / item.file).read_bytes()).decode()
        assert new in styled and new not in original
    assert styled.count("<img") == original.count("<img")

    listed = CliRunner().invoke(app, ["figures", "list", str(styled_run)])
    assert listed.exit_code == 0 and "styles: paper" in listed.output
    assert "cannot be drawn again" not in listed.output


def test_restyle_again_replaces_the_style_and_refuses_bad_input(styled_run: Path) -> None:
    from typer.testing import CliRunner

    from breathlab.cli import app
    from breathlab.report.restyle import RestyleError, preview, restyle

    out = restyle(styled_run, "grey", FigureStyle(palette="grey", dpi=60))
    first = out.drawn[0]
    out = restyle(styled_run, "grey", FigureStyle(palette="grey", dpi=60, formats=["pdf"]))
    assert (out.folder / first).with_suffix(".pdf").is_file()
    with pytest.raises(RestyleError, match="reserved"):
        restyle(styled_run, "original", FigureStyle())
    bad = CliRunner().invoke(
        app, ["figures", "restyle", str(styled_run), "--name", "x", "--dpi", "5"]
    )
    assert bad.exit_code == 2 and "dpi" in bad.output
    png = preview(styled_run, first, FigureStyle(preset="poster", formats=["pdf"]))
    assert png.startswith(b"\x89PNG")


def test_a_run_from_the_cache_draws_its_own_figures_in_its_style(tmp_path: Path) -> None:
    """Both runs in this test: the cache lives in the test's own BREATHLAB_HOME."""
    import matplotlib.image as image
    from test_overview import config_text, make_study

    from breathlab.report.restyle import figures_of
    from breathlab.runner import execute_run

    text = config_text(make_study(tmp_path / "data"), "  use: template:describe_data")
    first = execute_run(_write(tmp_path / "first.yaml", text))
    again = execute_run(_write(tmp_path / "again.yaml", text + "figures: {preset: slide}\n"))
    assert first.state == again.state == "done"
    status = again.run.status_file.read_text(encoding="utf-8")
    assert '"cached"' in status
    figures = figures_of(again.run.path)
    assert {i.file for i in figures} == {i.file for i in figures_of(first.run.path)}
    for item in figures:
        png = again.run.path / "shareable" / item.file
        old = first.run.path / "shareable" / item.file
        assert image.imread(png).shape != image.imread(old).shape, item.file  # slide: larger
    results = next(again.run.path.glob("shareable/*/results.json")).read_text(encoding="utf-8")
    assert str(first.run.path) not in results  # no figure of the earlier run
    # what a cached step wrote next to its outputs is in the new run too (dev log R2)
    for area in ("shareable", "private/nodes"):
        wrote = {
            p.relative_to(first.run.path)
            for p in (first.run.path / area).rglob("*")
            if p.is_file() and p.suffix in (".csv", ".json", ".parquet")
        }
        assert wrote, area
        missing = sorted(str(p) for p in wrote if not (again.run.path / p).is_file())
        assert not missing, missing
    assert list((again.run.path / "shareable").glob("*/curves.csv"))  # the curve explorer


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path

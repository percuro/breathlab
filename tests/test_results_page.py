"""Results page in three floors (U2): headline, evidence, key figures, details (synthetic)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from nicegui.testing import user_simulation

from breathlab import paths
from breathlab.planning.project import ProjectState
from breathlab.qc.health import WARN_DEVICE
from breathlab.report.summary import build_summary
from breathlab.ui.app import Ctx, create_root, shareable_file
from breathlab.ui.sections import interval_text

# smallest valid PNG (1x1 transparent)
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
    "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
)
CONTRAST = "patients_vs_controls"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def summary(root: Path) -> dict:
    def facts(**values):
        return SimpleNamespace(facts=values)

    model = {"contrast": CONTRAST, "model": "Logistic", "primary": True}
    tables = [
        facts(
            kind="dataset",
            contrast=CONTRAST,
            role="headline",
            case_subjects=12,
            control_subjects=10,
            case_rows=24,
            control_rows=20,
        ),
        facts(
            kind="discrimination",
            value=0.81,
            ci_low=0.72,
            ci_high=0.89,
            level=0.95,
            n_boot=2000,
            independent=False,
            **model,
        ),
        facts(
            kind="classification",
            measures={"sensitivity": {"estimate": 0.75, "ci_low": 0.5, "ci_high": 0.9}},
            ci_method="subject bootstrap",
            **model,
        ),
        facts(kind="permutation", p=0.0099, n=100, mode="fixed", unit="subject", **model),
        facts(kind="permanova", contrast=CONTRAST, r2=0.12, p=0.001, dispersion_p=0.4),
        facts(
            kind="replicates",
            form="agreement",
            occasions=22,
            features=40,
            icc_median=0.81,
            icc_q1=0.7,
            icc_q3=0.9,
            bands={"poor": 0.05, "moderate": 0.2, "good": 0.5, "excellent": 0.25},
        ),
    ]
    figure = SimpleNamespace(
        title="ROC", path=str(root / "eval" / "roc.png"), facts={"kind": "roc", **model}
    )
    pca = SimpleNamespace(
        title="PCA by group",
        path=str(root / "pca" / "pca_group.png"),
        facts={"kind": "pca", "contrast": CONTRAST, "colour": "group"},
    )
    config = SimpleNamespace(
        contrasts=[SimpleNamespace(name=CONTRAST, case=["c.patients"], control=["c.controls"])]
    )
    out = build_summary(tables, [figure, pca], config, shareable_root=root)
    out["comparisons"][0]["health"] = {
        "separation": {"device": 1.0},
        "warnings": [[WARN_DEVICE, {"case": "patients", "control": "controls", "value": "1.00"}]],
        "precision": [],
        "devices": [{"value": "A", "case": 12, "control": 0}],
        "months": [],
    }
    return out


def fake_run(name: str, with_summary: bool = True) -> Path:
    run = paths.runs_dir() / name
    share = run / "shareable"
    (share / "report" / "tables").mkdir(parents=True)
    (share / "eval").mkdir()
    (share / "eval" / "roc.png").write_bytes(PNG)
    (share / "pca").mkdir()
    (share / "pca" / "pca_group.png").write_bytes(PNG)
    (share / "report" / "report.html").write_text("<html></html>", encoding="utf-8")
    (share / "report" / "tables" / "00_discrimination.csv").write_text(
        "estimate,value\nauc,0.81\n", encoding="utf-8"
    )
    index = [{"file": "00_discrimination.csv", "title": "Discrimination", "notes": ""}]
    (share / "report" / "tables" / "index.json").write_text(json.dumps(index), encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({"state": "done", "seed": 1}), encoding="utf-8")
    if with_summary:
        (share / "report" / "results.json").write_text(json.dumps(summary(share)), encoding="utf-8")
    return run


@pytest.mark.anyio
async def test_results_show_the_three_floors() -> None:
    fake_run("20240101_000000_study")
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("patients vs controls", retries=50)
        await user.should_see(
            "In persons the model never saw, breath separated patients from controls: "
            "AUC 0.81 (95 % CI 0.72 to 0.89)."
        )
        await user.should_see("A random measurement from patients")  # 2 rows per person
        await user.should_see("1 warning from the checks")  # fixed-mode permutation test
        await user.should_see("its p-value is approximate")
        await user.should_see(
            "Of 100 measurements from patients, about 75 are sorted correctly (50 to 90)."
        )
        await user.should_see("patients: 12 persons (24 measurements)")
        await user.should_see(marker="figure-roc")
        await user.should_see("Details: all tables")
        await user.should_see("Data check")
        await user.should_see("The device alone separates patients from controls (separation 1.00)")
        await user.should_see("Structure of the data")
        await user.should_see("Share between the groups (R2)")
        await user.should_see("p = 0.001")
        await user.should_see(marker="figure-pca-group")
        await user.should_see("Repeat measurements")
        await user.should_see("ICC, median over the features")
        await user.should_see("features excellent")


@pytest.mark.anyio
async def test_an_older_run_without_summary_shows_its_tables() -> None:
    fake_run("20230101_000000_old", with_summary=False)
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("This run has no summary (older version)", retries=50)
        await user.should_see("Details: all tables")
        await user.should_not_see("warnings from the checks")


def test_figure_files_stay_inside_the_run() -> None:
    run = fake_run("20240101_000000_study")
    root = paths.runs_dir()
    assert shareable_file(root, run.name, "eval/roc.png") == (run / "shareable/eval/roc.png")
    assert shareable_file(root, run.name, "../manifest.json") is None
    assert shareable_file(root, "..", "home/x") is None
    assert shareable_file(root, run.name, "eval/missing.png") is None


@pytest.mark.anyio
async def test_compare_two_runs_in_the_results() -> None:
    fake_run("20240101_000000_study")
    fake_run("20240102_000000_study")
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("Compare with ...", retries=50)
        user.find(marker="compare").click()
        await user.should_see("Compare runs", retries=50)
        await user.should_see("No setting differs.")  # fake runs have no config
        await user.should_see("Results")


# --- run-wide sections of the additional analyses (dev log U8 part D) --------------------
EXTRA_FACTS = [
    {"kind": "qc_samples", "qc": 4, "median_rsd": 12.5, "median_d_ratio": 30.0, "few_qc": True},
    {"kind": "qc_drift", "few_qc": False, "features_left_out": 2},
    {
        "kind": "room_air",
        "pairs": 20,
        "on_breath": 35,
        "rows": [{"quantity": "pairs", "value": 20.0}, {"quantity": "action", "value": "flag"}],
    },
    {
        "kind": "model_comparison",
        "comparisons": [
            {
                "contrast": CONTRAST,
                "primary_model": "Random forest",
                "model": "Elastic net",
                "comparable": True,
                "auc_difference": 0.03,
                "ci_low": -0.05,
                "ci_high": 0.1,
            }
        ],
    },
    {
        "kind": "net_benefit_difference",
        "rows": [
            {
                "model": "Breath + clinical",
                "primary_model": "Clinical baseline",
                "threshold": 0.3,
                "difference": 0.021,
                "ci_low": -0.01,
                "ci_high": 0.05,
            }
        ],
    },
    {"kind": "adjusted", "contrast": CONTRAST, "features": 40, "significant": 3},
    {"kind": "selection", "stability": 0.42, "stability_low": 0.3, "stability_high": 0.55},
    {"kind": "balance", "fields": ["device_id"], "fully_confounded": ["device_id"]},
]


def test_run_sections_collect_the_additional_analyses() -> None:
    from breathlab.report.summary import run_sections

    sections = run_sections(EXTRA_FACTS)
    assert set(sections["quality"]) == {"qc_samples", "qc_drift", "room_air"}
    further = sections["further"]
    assert further["model_comparison"][0]["model"] == "Elastic net"
    assert further["screens"] == {
        "adjusted": {"contrast": CONTRAST, "features": 40, "significant": 3}
    }
    assert run_sections([]) == {"quality": None, "further": None}
    figure = SimpleNamespace(facts={"kind": "qc_rsd"}, title="RSD", path="/r/qcs/qc_rsd.png")
    with_figure = run_sections(EXTRA_FACTS, [figure], Path("/r"))
    assert with_figure["quality"]["figures"] == [
        {"kind": "qc_rsd", "title": "RSD", "path": "qcs/qc_rsd.png"}
    ]


@pytest.mark.anyio
async def test_results_show_quality_and_further_analyses() -> None:
    from breathlab.report.summary import run_sections

    run = fake_run("20240102_000000_study")
    path = run / "shareable" / "report" / "results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(run_sections(EXTRA_FACTS))
    path.write_text(json.dumps(data), encoding="utf-8")
    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/results")
        await user.should_see("Quality control", retries=50)
        await user.should_see("not validated for breath")  # follow-up no. 19
        await user.should_see("median RSD of the features in the QC samples")
        await user.should_see("Fewer QC samples than recommended")
        await user.should_see("features that come from breath")
        await user.should_see(marker="room-air-table")
        await user.should_see("Further analyses")
        await user.should_see(
            "Elastic net vs Random forest: AUC difference 0.03 (95 % CI -0.05 to 0.10)"
        )
        await user.should_see("Breath + clinical vs Clinical baseline at risk 0.30")
        await user.should_see("3 of 40")
        await user.should_see("stability of the selected features")
        await user.should_see("Fully confounded with the groups: device_id")


def test_interval_text_names_the_level_and_a_missing_interval() -> None:
    assert interval_text(0.9, 0.7, 0.9) == "90 % CI 0.70 to 0.90"
    assert interval_text(None, 0.7, None) == "95 % CI 0.70 to ?"  # a run before 0.3.0
    assert interval_text(0.95, None, float("nan")) == "no interval"

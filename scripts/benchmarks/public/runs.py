"""Whole runs of breathlab on public data sets, compared with R and scikit-learn.

    uv run python scripts/benchmarks/public/runs.py prepare    # tables and configurations
    (reference_cv.py, then reference_runs.R compute the targets from the same tables)
    uv run python scripts/benchmarks/public/runs.py run        # breathlab, every project
    uv run python scripts/benchmarks/public/runs.py compare    # the table of results
    uv run python scripts/benchmarks/public/runs.py falsify    # counter-check

Every project is a feature table with a configuration as a user would write it; nothing
in breathlab is called except the run itself. The targets come from the same CSV files.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks
import compare
from checks import CLOSED, ITERATIVE, Tolerance

RUNS = checks.DATA / "runs"


def person(i: int) -> str:
    return f"S{i + 1:03d}"


# --- the projects -----------------------------------------------------------------------
def write(
    name: str,
    features: pd.DataFrame,
    labels: pd.DataFrame,
    contrasts: list[dict[str, Any]],
    steps: list[dict[str, Any]],
    names: dict[str, str] | None = None,
    covariates: dict[str, str] | None = None,
    use: tuple[str, ...] = ("template:standard_table",),
    cohorts: dict[str, Any] | None = None,
    **more: Any,
) -> None:
    """``features``: column Sample and the features. ``labels``: columns Person, Group and
    the covariates."""
    folder = RUNS / name
    folder.mkdir(parents=True, exist_ok=True)
    features.to_csv(folder / "features.csv", index=False)
    labels.to_csv(folder / "labels.csv", index=False)
    config = {
        "name": name,
        "feature_tables": [
            {
                "id": "table",
                "path": str(folder / "features.csv"),
                "names": names or {"subject_id": r"S\d+"},
                "constants": {"modality": "gcms"},
            }
        ],
        "tables": [
            {
                "question": "q",
                "path": str(folder / "labels.csv"),
                "key": {"subject_id": "Person"},
                "labels": {"group": "Group"},
                "covariates": covariates or {},
            }
        ],
        "cohorts": cohorts or {"q": {"auto_from": "group"}},
        "contrasts": contrasts,
        "measurement_id": "_".join(f"{{{k}}}" for k in (names or {"subject_id": ""})),
        "output": {"root": str(folder / "out")},
        "pipeline": {"use": list(use), "steps": steps},
        **more,
    }
    (folder / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def sacurine() -> None:
    """Urine metabolites of 183 adults: women against men."""
    d = checks.table("sacurine")
    X = 10 ** d.drop(columns=["male", "age", "bmi"])  # the file holds log10 intensities
    X.columns = [f"m{i:03d}" for i in range(X.shape[1])]
    X.insert(0, "Sample", [person(i) for i in range(len(d))])
    labels = pd.DataFrame(
        {
            "Person": X["Sample"],
            "Group": np.where(d["male"] == 1, "male", "female"),
            "age": d["age"],
            "bmi": d["bmi"],
        }
    )
    every = {"show": X.shape[1]}
    link = {"features": "table", "cohorts": "cohorts"}
    write(
        "sacurine",
        X,
        labels,
        [
            {"name": "sex", "case": ["q.male"], "control": ["q.female"], "role": "headline"},
            {"name": "by_age", "outcome": "continuous", "value": "age",
             "members": ["q.male", "q.female"], "role": "descriptive"},
        ],
        [
            {"id": "data", "params": {"contrast": "sex"}},
            {"id": "univariate", "params": {"parametric": True, **every}},
            {"id": "adjusted", "step": "explain.adjusted", "after": "univariate",
             "inputs": {"data": "data"}, "params": {"covariates": ["age", "bmi"], **every}},
            {"id": "with_age", "step": "explain.correlation", "after": "adjusted",
             "inputs": link, "params": {"contrast": "by_age", "covariates": ["bmi"], **every}},
        ],
        covariates={"age": "age", "bmi": "bmi"},
        use=("template:standard_table", "template:smoke"),
    )  # fmt: skip


def sacurine_constant() -> None:
    """The same with one feature that never varies: the other features' results must stay."""
    d = checks.table("sacurine")
    X = 10 ** d.drop(columns=["male", "age", "bmi"])
    X.columns = [f"m{i:03d}" for i in range(X.shape[1])]
    X["constant"] = 1000.0
    labels = pd.DataFrame({"Group": np.where(d["male"] == 1, "male", "female"),
                           "age": d["age"], "bmi": d["bmi"]})  # fmt: skip
    X.insert(0, "Sample", [person(i) for i in range(len(d))])
    labels.insert(0, "Person", X["Sample"])
    write(
        "sacurine_constant", X, labels, [SEX],
        [
            *ANALYSIS,
            {"id": "adjusted", "step": "explain.adjusted", "inputs": {"data": "data"},
             "params": {"covariates": ["age", "bmi"], "show": X.shape[1]}},
            {"id": "report", "step": "report.html"},
        ],
        covariates={"age": "age", "bmi": "bmi"}, use=TABLE,
    )  # fmt: skip


SEX = {"name": "sex", "case": ["q.male"], "control": ["q.female"], "role": "headline"}
TABLE = ("template:table_features",)
ANALYSIS = [
    {"id": "cohorts", "step": "cohort.assign"},
    {"id": "data", "step": "model.dataset", "params": {"contrast": "sex"}},
]


def analysis(contrast: str) -> list[dict[str, Any]]:
    return [ANALYSIS[0], {**ANALYSIS[1], "params": {"contrast": contrast}}]


REPORT = {"id": "report", "step": "report.html"}


def golub() -> None:
    """Gene expression of 38 leukaemia patients (values with negative sign: no log). With the
    plain interval of Cliff's delta; ``sacurine`` has the default (logit scale)."""
    d = checks.table("golub")
    X = d.drop(columns="class")
    X.insert(0, "Sample", [person(i) for i in range(len(d))])
    labels = pd.DataFrame({"Person": X["Sample"], "Group": np.where(d["class"] == 1, "aml", "all")})
    every = {"show": X.shape[1]}
    write(
        "golub", X, labels,
        [{"name": "type", "case": ["q.aml"], "control": ["q.all"], "role": "headline"}],
        [
            *analysis("type"),
            {"id": "pca", "step": "describe.pca"},
            {"id": "permanova", "step": "describe.permanova"},
            {"id": "univariate", "step": "explain.univariate",
             "params": {"parametric": True, "interval": "wald", **every}},
            REPORT,
        ],
        use=TABLE,
    )  # fmt: skip


def khan() -> None:
    """Four tumour types of childhood (63 training and 20 test samples together)."""
    d = checks.table("khan").copy()
    keep = d.drop(columns=["class", "part"])
    X = pd.DataFrame(np.exp(keep.to_numpy()), columns=keep.columns)  # the file holds logs
    X.insert(0, "Sample", [person(i) for i in range(len(d))])
    names = np.array(["", "ews", "bl", "nb", "rms"])
    labels = pd.DataFrame({"Person": X["Sample"], "Group": names[d["class"].to_numpy(int)]})
    write(
        "khan", X, labels,
        [{"name": "tumour", "outcome": "multiclass", "role": "headline",
          "classes": {c: [f"q.{c}"] for c in ("bl", "ews", "nb", "rms")}}],
        [
            *analysis("tumour"),
            cv("cv", "Discriminant analysis", {"id": "lda", "step": "model.lda"}, primary=True,
               outer_repeats=1),
            {"id": "auc", "step": "eval.auc"},
            {"id": "classification", "step": "eval.classification"},
            {"id": "kruskal", "step": "explain.kruskal", "params": {"show": 2308},
             "inputs": {"features": "table", "cohorts": "cohorts"}},
            REPORT,
        ],
        use=TABLE,
    )  # fmt: skip


def cv(
    id: str, label: str, model: dict[str, Any], primary: bool = False, **more: Any
) -> dict[str, Any]:
    """Logarithm, scaling and one model in the nested cross-validation."""
    return {
        "id": id,
        "step": "model.nested_cv",
        "params": {"label": label, "primary": primary, "outer_k": 5, "outer_repeats": 4,
                   "inner_k": 5, "n_jobs": 1, **more},
        "steps": [{"id": f"{id}_log", "step": "model.log"},
                  {"id": f"{id}_scale", "step": "model.scale"}, model],
    }  # fmt: skip


def orthodont() -> None:
    """A dental distance of 27 children at 8, 10, 12 and 14 years: group x time."""
    d = checks.table("Orthodont")
    children = list(dict.fromkeys(d["Subject"]))
    who = d["Subject"].map({c: person(i) for i, c in enumerate(children)})
    frame = pd.DataFrame(
        {"Sample": who + "_T" + d["age"].astype(int).astype(str).str.zfill(2),
         "distance": d["distance"], "squared": d["distance"] ** 2,
         "reversed": d["distance"].to_numpy()[::-1]}
    )  # fmt: skip
    labels = pd.DataFrame({"Person": who, "Group": d["Sex"].str.lower()}).drop_duplicates()
    write(
        "orthodont", frame, labels,
        [{**SEX, "design": "repeated"}],
        [*analysis("sex"), {"id": "mixed", "step": "explain.mixed", "inputs": {"data": "data"}},
         REPORT],
        names={"subject_id": r"S\d+", "timepoint": r"T\d+"}, use=TABLE,
    )  # fmt: skip


CONDITIONS = {"c": {"members": "all", "auto_from": "timepoint"}}


def sleepstudy() -> None:
    """Reaction times of 18 drivers: days 5 to 9 without sleep against days 0 to 4."""
    d = checks.table("sleepstudy")
    drivers = list(dict.fromkeys(d["Subject"]))
    who = d["Subject"].map({c: person(i) for i, c in enumerate(drivers)})
    late = np.where(d["Days"] >= 5, "late", "early")
    frame = pd.DataFrame(
        {"Sample": who + (d["Days"] % 5).map(dict(enumerate("abcde"))) + "_" + late,
         "reaction": d["Reaction"],
         "reversed": d["Reaction"].to_numpy()[::-1]}
    )  # fmt: skip
    write(
        "sleepstudy", frame, pd.DataFrame({"Person": who, "Group": "driver"}).drop_duplicates(),
        [{"name": "sleep", "case": ["c.late"], "control": ["c.early"], "design": "paired",
          "role": "headline"}],
        [
            *analysis("sleep"),
            {"id": "mixed", "step": "explain.mixed", "inputs": {"data": "data"}},
            {"id": "within", "step": "explain.within", "params": {"contrast": "sleep"},
             "inputs": {"features": "table", "cohorts": "cohorts"}},
            REPORT,
        ],
        names={"subject_id": r"S\d+", "replicate": "[a-e]", "timepoint": "early|late"},
        use=TABLE, cohorts=CONDITIONS,
    )  # fmt: skip


def two_classes(
    name: str, X: pd.DataFrame, group: np.ndarray, case: str, control: str, **auc: Any
) -> None:
    """Four models with one nested cross-validation each, evaluation of the first. ``auc``:
    parameters of ``eval.auc``."""
    X = X.copy()
    X.insert(0, "Sample", [person(i) for i in range(len(X))])
    labels = pd.DataFrame({"Person": X["Sample"], "Group": group})
    forest = {"id": "rf", "step": "model.rf", "params": {"n_estimators": 200, "grid": RF_GRID}}
    svm = {"id": "svm", "step": "model.svm", "params": {"grid": SVM_GRID}}
    enet = {"id": "enet", "step": "model.enet", "params": {"grid": ENET_GRID}}
    write(
        name, X, labels,
        [{"name": "diagnosis", "case": [f"q.{case}"], "control": [f"q.{control}"],
          "role": "headline"}],
        [
            *analysis("diagnosis"),
            cv("cv", "Discriminant analysis", {"id": "lda", "step": "model.lda"}, primary=True),
            {"id": "auc", "step": "eval.auc", "params": auc},
            {"id": "classification", "step": "eval.classification"},
            {"id": "calibration", "step": "eval.calibration"},
            {"id": "decision", "step": "eval.decision_curve"},
            {**cv("cv_rf", "Random forest", forest), "after": "decision"},
            {**cv("cv_svm", "Support vector machine", svm), "after": "cv_rf"},
            {**cv("cv_enet", "Elastic net", enet), "after": "cv_svm"},
            {"id": "compare", "step": "compare.models", "after": "cv_enet"},
            REPORT,
        ],
        use=TABLE,
    )  # fmt: skip


RF_GRID = {"max_features": ["sqrt", 0.33]}
SVM_GRID = {"C": [1.0, 10.0], "gamma": [0.01, 0.1]}
ENET_GRID = {"C": [0.1, 1.0], "l1_ratio": [0.5]}


def wdbc() -> None:
    """Breast tumours, 569 patients, 30 shape features: malignant against benign."""
    d = pd.read_csv(checks.DATA / "uci-wdbc" / "wdbc.data", header=None)
    X = d.iloc[:, 2:].set_axis([f"f{i:02d}" for i in range(30)], axis=1)
    two_classes("wdbc", X, np.where(d[1] == "M", "malignant", "benign"), "malignant", "benign")


def sonar() -> None:
    """Sonar returns, 208 objects, 60 frequency bands: metal cylinder against rock. With the
    plain DeLong interval; the other runs have the default (logit scale)."""
    d = pd.read_csv(checks.DATA / "uci-sonar" / "sonar.all-data", header=None)
    X = d.iloc[:, :60].set_axis([f"f{i:02d}" for i in range(60)], axis=1)
    group = np.where(d[60] == "M", "metal", "rock")
    two_classes("sonar", X, group, "metal", "rock", interval="wald")


def gasoline() -> None:
    """Near-infrared spectra of 60 gasolines, octane number (partial least squares)."""
    d = checks.table("gasoline")
    X = d.drop(columns="octane")
    X.columns = [f"w{c.split()[0]}" for c in X.columns]
    X.insert(0, "Sample", [person(i) for i in range(len(d))])
    labels = pd.DataFrame({"Person": X["Sample"], "Group": "fuel", "octane": d["octane"]})
    model = {"id": "pls", "step": "model.pls_regression"}
    chain = cv("cv", "Partial least squares", model, primary=True)
    chain["steps"] = [model]  # the values have both signs; the model scales
    write(
        "gasoline", X, labels,
        [{"name": "octane", "outcome": "continuous", "value": "octane", "members": ["q.fuel"],
          "role": "headline"}],
        [*analysis("octane"), chain, {"id": "regression", "step": "eval.regression"}, REPORT],
        covariates={"octane": "octane"}, use=TABLE,
    )  # fmt: skip


def gas_drift_table(batches: tuple[int, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ethanol (1) and ethylene (2) of the UCI set, every measurement an own unit; the
    steady-state response of the 16 sensors (every eighth value)."""
    rows = []
    for b in batches:
        text = (checks.DATA / "uci-gas-drift" / "Dataset" / f"batch{b}.dat").read_text()
        for i, line in enumerate(text.splitlines()):
            gas, *values = line.split()
            if gas.split(";")[0] in ("1", "2"):
                x = [float(v.split(":")[1]) for v in values][::8]
                rows.append([f"S{b:02d}{i:04d}", gas.split(";")[0], *x])
    frame = pd.DataFrame(rows, columns=["Sample", "gas", *[f"s{k:02d}" for k in range(16)]])
    gas = frame["gas"].map({"1": "ethanol", "2": "ethylene"})
    labels = pd.DataFrame(
        {"Person": frame["Sample"], "Group": gas, "batch": "b" + frame["Sample"].str[1:3]}
    )
    return frame.drop(columns="gas"), labels


GASES = {"name": "gas", "case": ["q.ethanol"], "control": ["q.ethylene"], "role": "headline"}


def gas_drift() -> None:
    """Model from the first two months, plus leaving out every batch in turn."""
    X, labels = gas_drift_table((1, 2, 3))
    lda = {"id": "lda", "step": "model.lda"}
    write(
        "gas_drift", X, labels, [GASES],
        [
            *analysis("gas"),
            cv("cv", "Discriminant analysis", lda, primary=True, outer_repeats=1),
            {"id": "auc", "step": "eval.auc", "params": {"n_boot": 200}},
            {"id": "batches", "step": "eval.internal_external", "after": "cv",
             "params": {"field": "batch", "n_boot": 200}},
            {"id": "freeze", "step": "model.freeze", "after": "cv"},
            REPORT,
        ],
        covariates={"batch": "batch"}, use=TABLE,
    )  # fmt: skip


def gas_drift_later() -> None:
    """The frozen model of ``gas_drift`` on the later batches 4 and 5."""
    book = json.loads((RUNS / "runs.json").read_text(encoding="utf-8"))
    X, labels = gas_drift_table((4, 5))
    model = {"model": book["gas_drift"]["path"]}
    write(
        "gas_drift_later", X, labels, [GASES], [], covariates={"batch": "batch"}, validation=model
    )
    path = RUNS / "gas_drift_later" / "config.yaml"  # the frozen model brings its pipeline
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    del config["pipeline"]
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


PROJECTS = {
    f.__name__: f
    for f in (sacurine, sacurine_constant, golub, khan, orthodont, sleepstudy, wdbc, sonar,
              gasoline, gas_drift)
}  # fmt: skip
SECOND = {"gas_drift_later": gas_drift_later}  # needs the run of another project


# --- running ----------------------------------------------------------------------------
def execute(name: str) -> tuple[str, str, str]:
    from breathlab.runner import execute_run

    outcome = execute_run(RUNS / name / "config.yaml")
    return name, outcome.state, str(outcome.run.path)


def run(names: list[str]) -> int:
    book = RUNS / "runs.json"
    done = json.loads(book.read_text(encoding="utf-8")) if book.exists() else {}
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # read when the workers import numpy
        os.environ[key] = "2"
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        for name, state, path in pool.map(execute, names):
            print(f"{name}: {state}")
            done[name] = {"state": state, "path": path}
    book.write_text(json.dumps(done, indent=1) + "\n", encoding="utf-8")
    return int(any(done[n]["state"] != "done" for n in names))


# --- comparing --------------------------------------------------------------------------
SAME = Tolerance("absolute", 1e-8)  # the same splits, seeds and estimators
SKLEARN = "scikit-learn, own nested cross-validation (reference_cv.py)"
TABLES = "shareable/report/tables/"
Part = tuple[str, str, str, list[str], Tolerance, str, str, str]


def scores(project: str, step: str, label: str) -> Part:
    return (project, f"oof_{step}", f"private/nodes/{step}/oof_scores.csv", ["row_id"], SAME,
            f"nested cross-validation, {label}: prediction of every person",
            "model.nested_cv", SKLEARN)  # fmt: skip


def evaluated(project: str, scale: str) -> list[Part]:
    """The tables that both two-class projects have."""
    return [
        scores(project, "cv", "discriminant analysis"),
        scores(project, "cv_rf", "random forest"),
        scores(project, "cv_svm", "support vector machine"),
        scores(project, "cv_enet", "elastic net"),
        (project, "discrimination", TABLES + "01_*", ["estimate", "method"], CLOSED,
         f"pooled AUC with DeLong interval, {scale}", "eval.auc", "R pROC"),
        (project, "classification", TABLES + "02_*", ["measure"], CLOSED,
         "sensitivity, specificity, predictive values, likelihood ratios with intervals",
         "eval.classification", "R prop.test (Wilson), formula of Simel 1991"),
        (project, "calibration", TABLES + "03_*", ["measure"], ITERATIVE,
         "calibration intercept and slope, Brier score", "eval.calibration", "R glm"),
        (project, "decision", TABLES + "04_*", ["threshold"], CLOSED,
         "net benefit", "eval.decision_curve", "R dcurves"),
        (project, "compare", TABLES + "05_*", ["model"], CLOSED,
         "paired DeLong test, McNemar mid-p", "compare.models", "R pROC, pbinom"),
    ]  # fmt: skip


UNIVARIATE = "Mann-Whitney U, Cliff's delta, Welch's t, Hedges' g, BH"
PARTS: list[Part] = [
    ("sacurine", "characteristics", TABLES + "01_*", ["variable"], CLOSED,
     "group comparison of covariates", "describe.groups", "R wilcox.test, pROC"),
    ("sacurine", "pca", TABLES + "03_*", ["component"], CLOSED,
     "principal components", "describe.pca", "R prcomp"),
    ("sacurine", "permanova", TABLES + "05_*", ["test"], CLOSED,
     "PERMANOVA and PERMDISP", "describe.permanova", "R vegan"),
    ("sacurine", "univariate", "shareable/univariate/univariate.csv", ["feature"], CLOSED,
     UNIVARIATE, "explain.univariate", "R wilcox.test, t.test, pROC, p.adjust"),
    ("sacurine", "shifts", "shareable/univariate/univariate.csv", ["feature"], CLOSED,
     "Hodges-Lehmann shift with interval (features without ties)", "explain.univariate",
     "R wilcox.test(exact = TRUE)"),
    ("sacurine", "adjusted", "shareable/adjusted/adjusted.csv", ["feature"], ITERATIVE,
     "moderated t-test adjusted for age and BMI", "explain.adjusted", "R limma"),
    ("sacurine_constant", "adjusted", "shareable/adjusted/adjusted.csv", ["feature"], ITERATIVE,
     "the same with one constant feature in the table", "explain.adjusted", "R limma"),
    ("sacurine", "with_age", "shareable/with_age/correlation.csv", ["feature"], CLOSED,
     "Spearman correlation with interval, partial correlation", "explain.correlation",
     "R cor.test, formula of Bonett & Wright 2000"),
    ("golub", "pca", TABLES + "01_*", ["component"], CLOSED,
     "principal components", "describe.pca", "R prcomp"),
    ("golub", "permanova", TABLES + "03_*", ["test"], CLOSED,
     "PERMANOVA and PERMDISP", "describe.permanova", "R vegan"),
    ("golub", "univariate", "shareable/univariate/univariate.csv", ["feature"], CLOSED,
     UNIVARIATE, "explain.univariate", "R wilcox.test, t.test, pROC, p.adjust"),
    ("golub", "shifts", "shareable/univariate/univariate.csv", ["feature"], CLOSED,
     "Hodges-Lehmann shift with interval (features without ties)", "explain.univariate",
     "R wilcox.test(exact = TRUE)"),
    scores("khan", "cv", "discriminant analysis, four classes"),
    ("khan", "discrimination", TABLES + "01_*", ["estimate"], CLOSED,
     "AUC of Hand & Till", "eval.auc", "R pROC multiclass.roc"),
    ("khan", "classification", TABLES + "02_*", ["measure"], CLOSED,
     "sensitivity and precision per class", "eval.classification", "R prop.test"),
    ("khan", "kruskal", "shareable/kruskal/kruskal.csv", ["feature"], CLOSED,
     "Kruskal-Wallis test, epsilon squared, BH", "explain.kruskal", "R kruskal.test"),
    ("khan", "dunn", TABLES + "05_*", ["feature", "group_a", "group_b"], CLOSED,
     "Dunn's test with Holm", "explain.kruskal", "R, formula of Dunn 1964 with ties"),
    ("orthodont", "mixed", "shareable/mixed/mixed_time.csv", ["feature"], ITERATIVE,
     "mixed model group x time, Satterthwaite", "explain.mixed", "R lmerTest"),
    ("sleepstudy", "mixed", "shareable/mixed/mixed.csv", ["feature"], ITERATIVE,
     "mixed model of two conditions, Satterthwaite", "explain.mixed", "R lmerTest"),
    ("sleepstudy", "within", "shareable/within/within.csv", ["feature"], CLOSED,
     "paired Wilcoxon test with Hodges-Lehmann interval", "explain.within",
     "R wilcox.test(exact = TRUE)"),
    *evaluated("wdbc", "logit scale"),
    *evaluated("sonar", "plain"),
    scores("gasoline", "cv", "partial least squares"),
    ("gasoline", "regression", TABLES + "01_*", ["measure"], CLOSED,
     "R2, RMSE, MAE, calibration of a predicted value", "eval.regression", "R lm"),
    scores("gas_drift", "cv", "discriminant analysis"),
    ("gas_drift", "discrimination", TABLES + "03_*", ["estimate", "method"], CLOSED,
     "pooled AUC with DeLong interval, logit scale", "eval.auc", "R pROC"),
    ("gas_drift", "batches", TABLES + "02_*", ["cluster"], ITERATIVE,
     "every batch left out in turn", "eval.internal_external",
     "scikit-learn (reference_cv.py), R pROC, glm"),
    ("gas_drift_later", "predictions", "private/nodes/apply/predictions.csv", ["row_id"], SAME,
     "frozen model applied to later data", "model.freeze, model.apply", SKLEARN),
    ("gas_drift_later", "validation", TABLES + "01_*", ["estimate"], ITERATIVE,
     "AUC, calibration-in-the-large, O/E, Brier score", "eval.validation", "R pROC, glm"),
    ("gas_drift_later", "classification", TABLES + "02_*", ["measure"], CLOSED,
     "classification at the frozen threshold", "eval.validation", "R prop.test, Simel 1991"),
]  # fmt: skip

RENAMED = {
    ("sacurine", "pca"): {"explained variance (%)": "explained"},
    ("golub", "pca"): {"explained variance (%)": "explained"},
    ("sacurine", "permanova"): {"mean distance to centroid, male": "distance_case",
                                "mean distance to centroid, female": "distance_control"},
    ("golub", "permanova"): {"mean distance to centroid, aml": "distance_case",
                             "mean distance to centroid, all": "distance_control"},
}  # fmt: skip
WHOLE = {
    "univariate",
    "adjusted",
    "with_age",
    "kruskal",
    "dunn",
    "mixed",
    "within",
    "decision",
    "batches",
    "predictions",
}  # tables whose rows have to be the same on both sides
DATASETS = {
    "sacurine": "sacurine (ropls), 183 urine samples",
    "sacurine_constant": "sacurine with a constant feature",
    "golub": "Golub leukaemia (multtest), 38 patients",
    "khan": "Khan tumours (ISLR2), 83 samples",
    "orthodont": "Orthodont (nlme), 27 children",
    "sleepstudy": "sleepstudy (lme4), 18 drivers",
    "wdbc": "UCI breast cancer Wisconsin, 569 patients",
    "sonar": "UCI sonar, 208 objects",
    "gasoline": "gasoline (pls), 60 spectra",
    "gas_drift": "UCI gas sensor drift, batches 1 to 3",
    "gas_drift_later": "UCI gas sensor drift, batches 4 and 5",
}


def one_part(part: Part, book: dict[str, Any]) -> tuple[checks.Check, dict[str, Any], Any]:
    project, name, pattern, key, tolerance, method, function, reference = part
    (path,) = Path(book[project]["path"]).glob(pattern)
    ours = pd.read_csv(path).rename(columns=RENAMED.get((project, name), {}))
    want = pd.read_csv(RUNS / "reference" / f"{project}__{name}.csv")
    if name == "compare":  # the first row of breathlab is the primary model itself
        folds = pd.concat(
            pd.read_csv(RUNS / "reference" / f"{project}__folds_{i}.csv").assign(model=m)
            for i, m in (("cv_rf", "Random forest"), ("cv_svm", "Support vector machine"),
                         ("cv_enet", "Elastic net"))
        )  # fmt: skip
        want = want.merge(folds, on="model", validate="1:1")
    if not key[0].startswith("row"):
        ours = ours.drop_duplicates(key)  # validation: AUC with bootstrap, then with DeLong
    if key == ["threshold"]:
        ours["threshold"], want["threshold"] = (
            ours["threshold"].round(9),
            want["threshold"].round(9),
        )
    if (name in WHOLE or name.startswith("oof")) and len(ours) != len(want):
        print(f"  {project}.{name}: {len(ours)} rows in breathlab, {len(want)} expected")
    both = want.merge(
        ours, on=key, how="left", suffixes=("", "|ours"), validate="1:1", indicator=True
    )
    if (both["_merge"] != "both").any():
        raise SystemExit(
            f"{project}.{name}: rows missing in breathlab: {both[key].iloc[0].tolist()}"
        )
    numbers = [c for c in want.columns if c not in key and f"{c}|ours" in both.columns]
    item = checks.Check(f"{project}.{name}", "whole run", method, function, DATASETS[project],
                        "computed", reference, tolerance, dict, ())  # fmt: skip
    return (
        item,
        {c: both[f"{c}|ours"].to_numpy(float) for c in numbers},
        {c: both[c].to_numpy(float) for c in numbers},
    )


def pairs() -> list[tuple[checks.Check, dict[str, Any], dict[str, Any]]]:
    book = json.loads((RUNS / "runs.json").read_text(encoding="utf-8"))
    return [one_part(part, book) for part in PARTS]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=["prepare", "run", "compare", "falsify"])
    parser.add_argument("names", nargs="*", default=list(PROJECTS))
    args = parser.parse_args()
    if args.action == "prepare":
        for name in args.names:
            {**PROJECTS, **SECOND}[name]()
        return 0
    if args.action == "compare":
        rows = [r for item, got, want in pairs() for r in compare.rows_of(item, got, want)]
        return compare.report(rows, checks.DATA / "results" / "results_runs.csv")
    if args.action == "falsify":
        return compare.falsify([(item, got) for item, got, _want in pairs()])
    return run(args.names)


if __name__ == "__main__":
    sys.exit(main())

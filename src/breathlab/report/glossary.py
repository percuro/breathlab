"""Glossary (dev log M25 B): the words of the guided path in plain language, shared by
the help page and the documentation (M26). English source texts; the UI translates them.

Every entry names the EXPLAIN keys (``report/explain.py``) whose "?" it belongs to and
related terms. Sources are only citations breathlab already uses for that method.
"""

from __future__ import annotations

from dataclasses import dataclass

from breathlab.annotate import LEVELS
from breathlab.references import cite


@dataclass(frozen=True)
class Term:
    key: str
    term: str
    text: str
    explains: tuple[str, ...] = ()  # EXPLAIN keys whose "?" links here
    related: tuple[str, ...] = ()  # keys of other terms
    source: str = ""


TERMS: tuple[Term, ...] = (
    Term(
        "auc",
        "AUC",
        "Area under the ROC curve: the chance that a randomly chosen case scores higher than "
        "a randomly chosen control. 0.5 is chance, 1 is perfect separation.",
        ("auc", "auc_ci", "mean_fold_auc", "roc_figure"),
        ("confidence_interval", "nested_cv"),
        cite("hanley1982"),
    ),
    Term(
        "confidence_interval",
        "Confidence interval",
        "The range of values that fit the data at the chosen level (usually 95 %). A wide "
        "interval means that few persons were measured.",
        ("auc_ci",),
        ("bootstrap",),
    ),
    Term(
        "bootstrap",
        "Bootstrap",
        "Drawing the persons again with replacement many times and recomputing the number "
        "each time; the spread of the results gives the interval. All measurements of a "
        "person are drawn together.",
        ("auc_ci",),
        ("confidence_interval",),
    ),
    Term(
        "nested_cv",
        "Nested cross-validation",
        "Honest testing on persons a model never saw: the persons are split into parts; "
        "each part is predicted by a model trained on the others (outer folds), and the "
        "model's own settings are chosen inside the training part only (inner folds).",
        ("auc", "mean_fold_auc"),
        ("grouped_cv", "fold", "leakage"),
        cite("varma2006"),
    ),
    Term(
        "fold",
        "Fold",
        "One part of the persons in a cross-validation. Outer folds test, inner folds tune.",
        (),
        ("nested_cv",),
    ),
    Term(
        "grouped_cv",
        "Grouped by person",
        "All measurements of one person stay on the same side of a split, so a model is "
        "never tested on a person whose other measurements it was trained on.",
        (),
        ("nested_cv", "occasion"),
    ),
    Term(
        "occasion",
        "Measurement occasion",
        "One sampling of one person at one time on one device. Its repeat measurements "
        "(replicates) count once in the evaluation.",
        (),
        ("replicate", "grouped_cv"),
    ),
    Term(
        "replicate",
        "Replicate",
        "A repeat measurement of the same occasion. Replicates are not independent persons.",
        ("replicates",),
        ("occasion",),
    ),
    Term(
        "leakage",
        "Leakage",
        "Information from the test persons reaching the model, e.g. a feature chosen with "
        "all persons before the split. It makes results look better than they are; "
        "breathlab fits every step that uses the groups inside the training part only.",
        (),
        ("nested_cv",),
    ),
    Term(
        "permutation_test",
        "Permutation test",
        "The group labels are shuffled many times and the whole analysis is repeated; the "
        "p-value is the share of shuffles that reach the observed AUC.",
        ("permutation", "permutation_figure"),
        ("p_value",),
        cite("ojala2010"),
    ),
    Term(
        "p_value",
        "p-value",
        "How often a result at least this strong appears by chance alone. A small p does "
        "not say how large or useful a difference is, and p > 0.05 does not show that "
        "there is no difference.",
        ("permutation",),
        ("permutation_test",),
    ),
    Term(
        "threshold",
        "Decision threshold",
        "The score above which a person is called a case. Sensitivity and specificity "
        "depend on it; the AUC does not.",
        ("sensitivity", "specificity"),
        ("sensitivity", "specificity"),
        cite("bossuyt2015"),
    ),
    Term(
        "sensitivity",
        "Sensitivity",
        "The share of cases the test finds.",
        ("sensitivity",),
        ("specificity", "threshold"),
        cite("bossuyt2015"),
    ),
    Term(
        "specificity",
        "Specificity",
        "The share of controls the test correctly calls controls.",
        ("specificity",),
        ("sensitivity", "threshold"),
        cite("bossuyt2015"),
    ),
    Term(
        "ppv",
        "Positive and negative predictive value",
        "Of the persons the test calls cases, the share that are cases (PPV); of those it "
        "calls controls, the share that are controls (NPV). Both depend on how common the "
        "condition is.",
        ("ppv_npv",),
        ("sensitivity", "specificity"),
    ),
    Term(
        "calibration",
        "Calibration",
        "Whether the predicted risks match how often the condition really occurs: of 100 "
        "persons with a predicted risk of 30 %, about 30 should be cases.",
        ("calibration", "calibration_figure"),
        ("brier",),
        cite("vancalster2019"),
    ),
    Term(
        "brier",
        "Brier score",
        "The mean squared difference between predicted risk and outcome (0 or 1); smaller "
        "is better.",
        ("brier",),
        ("calibration",),
        cite("brier1950"),
    ),
    Term(
        "elastic_net",
        "Elastic net",
        "A logistic regression whose coefficients are shrunk towards zero, so that with few "
        "persons and many features it stays stable. The primary model of new projects.",
        (),
        ("random_forest", "nested_cv"),
        cite("zou2005"),
    ),
    Term(
        "random_forest",
        "Random forest",
        "Many decision trees, each on a random part of the data; their votes give the score.",
        (),
        ("elastic_net",),
    ),
    Term(
        "frozen_model",
        "Frozen model",
        "The final model, fitted once on all development persons with the procedure the "
        "cross-validation tested, and saved unchanged for validation on new data.",
        (),
        ("external_validation",),
    ),
    Term(
        "external_validation",
        "External validation",
        "Testing a frozen model on data from another site, device or period. A held-out "
        "part of the same data is a split validation, not an external one.",
        ("internal_external",),
        ("frozen_model", "internal_external"),
    ),
    Term(
        "internal_external",
        "Internal-external validation",
        "Leaving out one site, device or batch in turn, training on the rest and testing "
        "on the left-out one.",
        ("internal_external",),
        ("external_validation",),
    ),
    Term(
        "pre_specification",
        "Pre-specified plan",
        "The analysis written down (and locked) before the first full run, so that the "
        "primary result was not chosen after seeing several.",
        (),
        ("sensitivity_analysis",),
    ),
    Term(
        "sensitivity_analysis",
        "Sensitivity analysis",
        "The analysis repeated with other reasonable choices (a bin width, a threshold) to "
        "see how much the result depends on them. The primary analysis stays the result.",
        (),
        ("pre_specification",),
    ),
    Term(
        "pqn",
        "PQN",
        "Probabilistic quotient normalisation: every sample is divided by its typical ratio "
        "to a reference profile, to remove differences in overall concentration.",
        (),
        ("prevalence_filter",),
        cite("dieterle2006"),
    ),
    Term(
        "prevalence_filter",
        "Prevalence filter",
        "Features that are present in too few samples are left out before the model.",
        (),
        ("pqn",),
    ),
    Term(
        "pca",
        "PCA",
        "Principal component analysis: a picture of the samples in two directions that show "
        "most of their variation. It shows structure, not a test.",
        ("pca_figure",),
        ("permanova",),
    ),
    Term(
        "permanova",
        "PERMANOVA",
        "A permutation test of whether the groups differ in their whole profile; R2 is the "
        "share of the variation between the groups.",
        ("permanova",),
        ("pca", "permutation_test"),
        cite("anderson2001"),
    ),
    Term(
        "qc_sample",
        "QC sample",
        "A pooled or reference sample measured repeatedly with the study. Its spread (RSD) "
        "shows how precisely each feature is measured. The usual limits are metabolomics "
        "conventions, not validated for breath.",
        ("qc_precision", "qc_rsd_figure", "qc_pca_figure", "qc_drift"),
        ("room_air",),
        cite("broadhurst2018"),
    ),
    Term(
        "room_air",
        "Room air",
        "Samples of the air the person breathed in. A feature that is as high in room air "
        "as in breath may not come from the body.",
        ("room_air",),
        ("qc_sample",),
    ),
    Term(
        "retention_index",
        "Retention index",
        "A GC retention time expressed relative to a series of alkanes, so that runs on "
        "different days or columns can be compared.",
        (),
        ("annotation",),
        cite("vandendool1963"),
    ),
    Term(
        "annotation",
        "Putative annotation",
        "A library compound whose spectrum resembles a feature's (MSI level 2). It is a "
        "candidate, not an identification; only a reference standard identifies a compound.",
        (),
        ("retention_index",),
        cite(LEVELS),
    ),
    Term(
        "synthetic",
        "Synthetic demo data",
        "Data made by breathlab to try the program. The numbers say nothing about breath.",
        (),
        (),
    ),
)
BY_KEY = {t.key: t for t in TERMS}


def terms_for(explain_key: str) -> list[Term]:
    """The glossary terms a "?" of ``explain_key`` links to."""
    return [t for t in TERMS if explain_key in t.explains]


def search(text: str) -> list[Term]:
    """Terms whose name or text holds every word of ``text`` (case-insensitive), A-Z."""
    words = [w for w in text.lower().split() if w]
    found = [t for t in TERMS if all(w in f"{t.term} {t.text}".lower() for w in words)]
    return sorted(found, key=lambda t: t.term.lower())

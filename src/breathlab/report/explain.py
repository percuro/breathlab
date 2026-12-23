"""Explain layer (docs/CONCEPT.md §5.2): one registry of plain explanations for the key
numbers and figures, shared by the HTML report and the UI so both use the same words.

Every entry answers three questions: **what** it means (plain language), **how** it was
computed (method; ``{placeholders}`` are this run's parameters, see ``how_params``) and
the **source**. English is the source text; the UI translates it with its catalogs.
Citations marked [unverified] have not been checked against the source yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from breathlab.references import cite


@dataclass(frozen=True)
class Explanation:
    what: str
    how: str
    source: str = ""


EXPLAIN: dict[str, Explanation] = {
    "auc": Explanation(
        "How well the score separates the two groups: 0.5 is chance, 1 is perfect. It is "
        "the chance that a randomly chosen case scores higher than a randomly chosen control.",
        "Pooled out-of-fold scores of the nested cross-validation: every measurement is "
        "scored by a model that never saw it; with grouping by person, the model also never "
        "saw the other measurements of that person.",
        cite("hanley1982"),
    ),
    "auc_ci": Explanation(
        "The range of AUC values that fit the data at the chosen confidence level. A wide "
        "range means few persons.",
        "Bootstrap over persons ({n_boot} resamples): all measurements of a person are drawn "
        "together. The fitted models are treated as fixed, so the range is likely too narrow.",
        cite("bates2024"),
    ),
    "mean_fold_auc": Explanation(
        "Average AUC of the single cross-validation folds; its spread shows how much the "
        "result depends on the split.",
        "The SD over folds is not a confidence interval: the folds share training data. With "
        "few persons the pooled AUC can lie below this mean: pooling the scores of all folds "
        "is biased downwards, the mean of the fold AUCs is the less biased estimate.",
        f"{cite('bates2024')}; {cite('parker2007')}",
    ),
    "sensitivity": Explanation(
        "Share of the case group that the model calls a case.",
        "At the threshold chosen inside each training fold; one call per measurement "
        "(majority over repeats). Confidence interval: {ci_method}.",
        cite("wilson1927"),
    ),
    "specificity": Explanation(
        "Share of the control group that the model calls a control.",
        "At the threshold chosen inside each training fold; one call per measurement "
        "(majority over repeats). Confidence interval: {ci_method}.",
        cite("wilson1927"),
    ),
    "ppv_npv": Explanation(
        "Share of 'case' calls that are right (PPV) and of 'control' calls that are right "
        "(NPV). Both depend on how common the case group is: here its share in this data "
        "set, not in a real population.",
        "Counts at the tuned threshold, with the same confidence intervals as sensitivity.",
        cite("wilson1927"),
    ),
    "calibration": Explanation(
        "Whether predicted probabilities match how often cases really occur: intercept 0 "
        "and slope 1 are ideal; a slope below 1 means the predictions are too extreme.",
        "Logistic recalibration of the out-of-fold probabilities.",
        cite("vancalster2019"),
    ),
    "brier": Explanation(
        "Mean squared difference between predicted probability and outcome (0 is perfect). "
        "Compare it with the reference: always predicting the case share.",
        "Computed on the out-of-fold probabilities.",
        cite("brier1950"),
    ),
    "permutation": Explanation(
        "How often an AUC this high appears when the group labels carry no information. A "
        "small p means chance alone is an unlikely explanation; it says nothing about how "
        "large or useful the difference is.",
        "Labels shuffled {n} times (mode {mode}, unit: {unit}); p = (1 + shuffles at least "
        "as high as observed) / ({n} + 1).",
        cite("ojala2010"),
    ),
    "roc_figure": Explanation(
        "Each point is one threshold: the share of cases found (up) against the share of "
        "controls wrongly called cases (right). The diagonal is chance.",
        "Mean curve over the outer folds with a band of 1 SD, and the pooled out-of-fold curve.",
        cite("hanley1982"),
    ),
    "calibration_figure": Explanation(
        "Predicted probability (right) against the observed share of cases (up). Points on "
        "the diagonal are well calibrated.",
        "Out-of-fold probabilities in bins.",
        cite("vancalster2019"),
    ),
    "permutation_figure": Explanation(
        "Bars: AUCs with shuffled labels, i.e. what chance produces. Line: the observed AUC.",
        "Mean fold AUC of every shuffle.",
        cite("ojala2010"),
    ),
    "icon_array": Explanation(
        "Out of 100 from each group: how many the model sorts into the right group.",
        "Sensitivity and specificity at the tuned threshold, rounded to whole numbers out of 100.",
        cite("galesic2009"),
    ),
    "evidence": Explanation(
        "Built only from the checks of this run (how the p-value was computed, shared "
        "persons, device, date, total signal, drift of the score over time), never from the "
        "size of the AUC. 'No warnings' does not mean the result is good, only that no "
        "known problem was found.",
        "Every warning names the check it comes from.",
        "breathlab design (docs/CONCEPT.md §5.3)",
    ),
    "data_dates_figure": Explanation(
        "When each cohort was measured: one point per measurement. Cohorts measured in "
        "different periods can differ by the instrument's drift rather than the breath.",
        "Acquisition time from the file header (or the file name), one row per cohort.",
        cite("marco2012"),
    ),
    "data_curves_figure": Explanation(
        "What the sensor curves look like: one panel per sensor, one line per cohort "
        "(the typical person) with a band holding the middle half of the persons.",
        "G/G0 per sensor and second; a person's replicates averaged, then median and "
        "quartiles over the persons of each cohort. Descriptive, no tests.",
        cite("lazic2010"),
    ),
    "data_baseline_time_figure": Explanation(
        "The sensors' resting value (R0) before each breath, over the measurement dates. "
        "R0 does not depend on the breath: a trend or a jump points to sensor drift, "
        "ageing or a sensor change.",
        "Baseline resistance from the file header per measurement, log scale, one colour "
        "per cohort.",
        cite("marco2012"),
    ),
    "data_drift_all_figure": Explanation(
        "Does the response change over the measurement dates? One panel per sensor (value "
        "at the last second used) and one for the total signal, one colour per device; "
        "the groups are not shown. A trend within one device points to drift.",
        "G/G0 per measurement against the acquisition date; Spearman rho per device in the "
        "table (a size, not a test).",
        cite("marco2012"),
    ),
    "data_drift_groups_figure": Explanation(
        "The same values as 'Response over time', one colour per group: a group measured "
        "in another period can differ by drift rather than breath.",
        "G/G0 per measurement against the acquisition date, coloured by cohort.",
        cite("marco2012"),
    ),
    "data_structure_all_figure": Explanation(
        "Each point is one person (repeats averaged), placed along the two directions in "
        "which the curves vary most, one panel per device; colour = month of measurement. "
        "Points that order by month point to drift. A ring marks an unusual person.",
        "Standardised G/G0 values, principal component analysis per device; unusual = "
        "robust Mahalanobis distance on the two components above the chi-squared 0.975 "
        "quantile. Nothing is removed.",
        cite("rousseeuw1990"),
    ),
    "data_structure_groups_figure": Explanation(
        "The same components as 'Structure of the curves', one colour per group. The "
        "groups were not used to find the components.",
        "Principal component analysis per device, coloured by cohort.",
        cite("leek2010"),
    ),
    "qc_pca_figure": Explanation(
        "All samples placed along the two directions in which the features vary most, "
        "one colour per sample type. QC samples are repeated measurements of the same "
        "material: they should lie close together and in the middle of the study samples. "
        "A wide or drifting QC cloud means the measurement itself varies.",
        "log(x + eps) when no value is negative, standardised features, principal "
        "component analysis of study, QC, blank and room-air samples; features with a "
        "missing value left out. No labels used.",
        cite("broadhurst2018"),
    ),
    "qc_rsd_figure": Explanation(
        "How precisely each feature is measured: its relative standard deviation in the "
        "QC samples. The dashed line is the acceptance value quoted for metabolomics; it "
        "is not validated for breath.",
        "RSD = SD / mean (or 1.4826 x MAD / median) of every feature in the QC samples; "
        "one bar = number of features.",
        cite("broadhurst2018"),
    ),
    "pca_figure": Explanation(
        "Each point is one measurement, placed along the two directions in which all "
        "features vary most; the groups are not used to find them. Points that cluster by "
        "device or month point to a technical effect. A ring marks an unusual measurement.",
        "log(x + eps) and standardised features, principal component analysis; unusual = "
        "robust Mahalanobis distance on the leading components above a chi-squared "
        "quantile (default 0.975). Nothing is removed.",
        cite("rousseeuw1990"),
    ),
    "permanova": Explanation(
        "Whether the two groups differ in their overall breath profile, all features at "
        "once. R2 is the share of the differences between persons that lies between the "
        "groups (0 to 1). The spread test asks whether one group varies more than the "
        "other: a difference in spread alone can also make the profile test small.",
        "PERMANOVA (pseudo-F, permutation p-value) and PERMDISP (distances to the group "
        "centre) on the distances between persons, one row per person; descriptive, never "
        "used by the model.",
        cite("anderson2001"),
    ),
    "replicates": Explanation(
        "How well repeat measurements of the same occasion agree, feature by feature: 1 "
        "means identical, below 0.5 poor, 0.9 and above excellent. The breath is only as "
        "readable as the device repeats it.",
        "Intraclass correlation per feature (ICC(2,1) absolute agreement by default), "
        "median and quartiles over the features; bands after Koo & Li 2016 applied to the "
        "point estimates. Bland-Altman plot of the total signal for two repeats; per "
        "feature, a paired t-test of the difference between the repeats (Benjamini-Hochberg "
        "over the features) counts features with a systematic offset, which would cancel in "
        "the total signal when sensors drift in opposite directions.",
        cite("koo2016"),
    ),
    "separation": Explanation(
        "How well this property alone (device, measurement date or recording length) "
        "tells the groups apart: 0.5 means not at all, 1 means completely. Above 0.6 the "
        "model may learn the property instead of the breath.",
        "max(AUC, 1 - AUC) of the property per person (device: the case share of its "
        "device; date: the mean measurement day; length: per recording). Descriptive, "
        "computed on all compared persons; it never feeds the model.",
        "flag 0.6 (heuristic, no source)",
    ),
    "precision": Explanation(
        "How precise an AUC can be with these group sizes, before any analysis: the "
        "narrower the interval, the more the result will say.",
        "Approximate 95 % CI for an assumed AUC (Hanley-McNeil standard error), counting "
        "one measurement per person. The interval of the real analysis can be wider.",
        cite("hanley1982"),
    ),
    # run-wide sections of the results page (dev log U8 part D)
    "qc_precision": Explanation(
        "How reproducibly each feature is measured in the QC samples (RSD) and how its "
        "technical spread compares with the spread between the study samples (D-ratio).",
        "RSD = SD / mean of the QC samples; D-ratio = SD of the QC samples / SD of the "
        "study samples. Acceptance values from biofluid metabolomics (RSD < 20-30 %, "
        "D-ratio < 50 %), not validated for breath.",
        cite("broadhurst2018"),
    ),
    "qc_drift": Explanation(
        "Signal drift over the measurement order within each batch, removed with the QC "
        "samples measured in between.",
        "LOESS curve through the QC values over the injection order, degree and span by "
        "leave-one-out cross-validation; every value divided by the curve (QC-RLSC).",
        cite("dunn2011"),
    ),
    "room_air": Explanation(
        "Which features come from the breath and not from the air breathed in.",
        "Breath against its paired room-air sample: above room air by k standard "
        "deviations in a share of the pairs, a paired test, or an AUC; room air is never "
        "subtracted.",
        f"{cite('arulvasan2024', 'criteria adapted, see the methods')}; {cite('schulz2025')}",
    ),
    "model_comparison": Explanation(
        "Whether another model separates the groups better or worse than the reference "
        "model, on the same persons.",
        "Difference of the pooled out-of-fold AUCs with a paired bootstrap over persons; "
        "an interval that includes 0 means no clear difference.",
        cite("bates2024"),
    ),
    "net_benefit": Explanation(
        "Whether using the model would help decisions at a risk threshold, compared with "
        "the reference model: positive means more benefit.",
        "Net benefit = true positives / n - false positives / n x t / (1 - t) at "
        "threshold t, difference with a paired bootstrap over persons.",
        cite("vickers2006"),
    ),
    "screens": Explanation(
        "How many single features differ (or correlate), each tested on its own. "
        "Descriptive: the model never uses these tests.",
        "One test per feature with a multiple-testing correction; counts below the chosen level.",
    ),
    "selection": Explanation(
        "How stable the set of features is that the model uses across the outer folds: "
        "0 = no better than random, 1 = the same features every time.",
        "Nogueira's stability index over the outer fits, with a 95 % interval.",
        cite("nogueira2018"),
    ),
    "internal_external": Explanation(
        "How the model does on a whole site, device or batch it was not trained on.",
        "Each cluster is left out in turn; the model is fitted on the rest and tested on "
        "it. The spread over the clusters shows how much the result depends on where "
        "it was measured.",
        cite("royston2004"),
    ),
    "balance": Explanation(
        "Whether a device, batch or site is used mostly by one group - then its effect "
        "cannot be told apart from the group's.",
        "Counts per group and level; a field is fully confounded when every level holds "
        "one group only.",
        cite("nygaard2016"),
    ),
    "flow": Explanation(
        "How many files, measurements and persons remain after each step, and why some "
        "were left out.",
        "Counts only, no IDs.",
        cite("bossuyt2015"),
    ),
}

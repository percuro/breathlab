# Validation on public data

Does breathlab compute what its methods promise? Here its results on openly available
data sets are compared with certified or published numbers and with other software. State:
breathlab 0.2.0, 2026-12-23. Only public data were used. A script writes the tables from the
results (section 8); no result in them was typed by hand.

This report covers comparisons with public data and simulations. It is not a list of all
known faults: a review of the code at the same time found further points in less common
situations, which are not listed here. What was not compared is named in section 6.2.

## 1. Result

<!-- begin summary -->
| Level | Comparisons | Agree | Deviate |
|---|---|---|---|
| Single functions against a target | 86 | 73 | 13 |
| Numbers of whole runs | 46 | 44 | 2 |
| Simulations | 29 | 28 | 1 |

20 of the 86 targets of single functions are certified (15) or published (5); the others were computed with R or with own code that uses nothing of breathlab. 49 of the 93 registered steps are covered, 38 of them without a limitation in section 5.
<!-- end summary -->

- **Group comparisons, associations, repeated measurements, evaluation of models**: the
  numbers agree with R, in most cases to 12 digits.
- **Nested cross-validation**: the prediction for every single person agrees with a second
  program written independently, for five kinds of models on five data sets. A leak between
  training and test data was not found.
- **Eleven limitations** were found; section 5 describes each with its size and says who is
  affected. These matter most for reported results: the moderated t-test when the table
  holds a constant feature (5.4), shrunken centroids with groups of unequal size (5.5), the
  DeLong interval in small groups (5.10) and missing intervals for more than two classes
  and for continuous outcomes (5.11).

## 2. How it was checked

### 2.1 Three levels

1. **Single functions**: a function of breathlab gets the data of a published example or of
   an R package; its numbers are compared with the target.
2. **Whole runs**: a public table goes in as a file with a configuration as a user would
   write it; the numbers in the result tables of the run are compared.
3. **Simulations**: a formula can be computed exactly and still be the wrong one. With
   drawn data the truth is known: a test at 5 % may reject in 5 % of the cases without an
   effect, and a 95 % interval has to contain the true value in 95 %.

### 2.2 Targets

| Kind | Meaning |
|---|---|
| certified | computed by NIST with many digits for testing software |
| published | printed in an article, a manual or the tests of another program |
| computed | calculated for this comparison with R or with own code that uses nothing of breathlab |

A computed target is weaker evidence than a certified one: both programs could share a
misunderstanding. Two cases are to be read with this in mind. The cross-validation is
compared with a second program that uses the same estimators of scikit-learn; this checks
the order of the work (split, logarithm and scaling learned on the training part, inner
search, refit, threshold), not the estimators themselves. The areas and bins of GC-MS and
MS files are compared with own code written from the definition in the documentation.

### 2.3 Rules fixed before the comparison

| Target | Accepted as agreement |
|---|---|
| certified | at least 6 digits (log relative error) |
| published, rounded | equal at the printed digits |
| computed, closed formula | relative deviation up to 1e-6 |
| computed, iterative method | relative deviation up to 0.001 |
| predictions of single persons | absolute deviation up to 1e-8 |
| random (permutations, simulations) | within the range of the random error, computed beforehand |

A deviation below 1e-12 in absolute terms always counts as agreement, because numbers near
zero have no meaningful relative deviation. This matters for one value: a p-value of the
sleepstudy run is 1.2211e-20 in R and 1.2192e-20 in breathlab (0.15 %).

"Largest deviation" in the tables is relative for relative rules. For probabilities near
zero it can be large without any practical meaning; section 5 then gives the numbers.

### 2.4 Changes after a first look

Targets and rules were committed before the comparison. Later changes, all of them:

- *RSD of MTBLS79*: the rule was changed from relative 1e-6 to "equal at two decimals"; the
  R package rounds its result.
- *sacurine*: the values were logarithmised twice in the preparation of the input; removed.
- *Partial correlation in the sacurine run*: the R script did not rank the covariate, which
  a partial Spearman correlation requires; the R script was corrected.
- *netCDF files of faahKO*: the first own decoding cut the scans at a stored count that is
  wrong in these files (5.9); corrected.
- *Added after first results, to find the cause of a deviation*: PlantGrowth, Dyestuff plus
  100000, SmLs07 and SmLs08 as stored in double precision.
- *Added for more coverage*, target always committed first: Pontius, Filip, the areas and
  bins of GC-MS and MS files, the published retention indices, the documented GC-MS file.

No deviation was removed by widening a rule.

### 2.5 Counter-check

A comparison that cannot fail proves nothing. Every target was moved by a little more than
its accepted deviation; every one of these changes was noticed (267 of 267 for the single
functions, 199 of 199 for the whole runs). In the simulations a leak was built in twice on
purpose; the AUC rose from 0.5 to 0.92 and 0.99.

## 3. Single functions

The last column names the limitation in section 5 when a result deviates.

### 3.1 Group differences

<!-- begin functions: Group differences -->
| Method | Data | Target | Values | Largest deviation | Accepted | Result |
|---|---|---|---|---|---|---|
| One-way ANOVA F through PERMANOVA | NIST SiRstv (resistivity of silicon, 5 x 5) | certified: NIST StRD, certified values | 2 | 13.1 digits | at least 6 digits | agrees |
| One-way ANOVA F through PERMANOVA | NIST AtmWtAg (atomic weight of silver, 2 x 24) | certified: NIST StRD, certified values | 2 | 10.2 digits | at least 6 digits | agrees |
| One-way ANOVA F through PERMANOVA | NIST SmLs01 (simulated, 9 x 21) | certified: NIST StRD, certified values | 2 | 15.0 digits | at least 6 digits | agrees |
| One-way ANOVA F through PERMANOVA | NIST SmLs02 (simulated, 9 x 201) | certified: NIST StRD, certified values | 2 | 15.0 digits | at least 6 digits | agrees |
| One-way ANOVA F through PERMANOVA | NIST SmLs04 (simulated, 9 x 21, 7 constant digits) | certified: NIST StRD, certified values | 2 | 10.4 digits | at least 6 digits | agrees |
| One-way ANOVA F through PERMANOVA | NIST SmLs05 (simulated, 9 x 201, 7 constant digits) | certified: NIST StRD, certified values | 2 | 10.2 digits | at least 6 digits | agrees |
| One-way ANOVA F through PERMANOVA | NIST SmLs07 (simulated, 9 x 21, 13 constant digits) | certified: NIST StRD, certified values | 2 | 4.4 digits | at least 6 digits | **deviates**, 5.1 |
| One-way ANOVA F through PERMANOVA | NIST SmLs08 (simulated, 9 x 201, 13 constant digits) | certified: NIST StRD, certified values | 2 | 4.2 digits | at least 6 digits | **deviates**, 5.1 |
| One-way ANOVA F through PERMANOVA | NIST SmLs07 as stored in double precision | computed: exact fractions of the stored numbers | 2 | 15.0 digits | at least 6 digits | agrees |
| One-way ANOVA F through PERMANOVA | NIST SmLs08 as stored in double precision | computed: exact fractions of the stored numbers | 2 | 15.0 digits | at least 6 digits | agrees |
| Least squares with covariates | NIST Norris (ozone monitors, 36 rows) | certified: NIST StRD, certified values | 2 | 14.0 digits | at least 6 digits | agrees |
| Least squares with covariates | NIST Longley (employment, 16 rows, 6 collinear terms) | certified: NIST StRD, certified values | 12 | 8.5 digits | at least 6 digits | agrees |
| Least squares with covariates | NIST Wampler1 (polynomial of degree 5) | certified: NIST StRD, certified values | 10 | 9.1 digits | at least 6 digits | agrees |
| Least squares with covariates | NIST Pontius (load cells, polynomial of degree 2) | certified: NIST StRD, certified values | 4 | 10.0 digits | at least 6 digits | agrees |
| Least squares with covariates | NIST Filip (polynomial of degree 10, numerically hard) | certified: NIST StRD, certified values | 20 | no value | at least 6 digits | **deviates**, 5.2 |
| PERMANOVA and PERMDISP, braycurtis | vegan dune meadow, 20 sites, 30 species | computed: R vegan adonis2, betadisper(type = "centroid") | 23 | < 1e-12 | relative 1e-06 | agrees |
| PERMANOVA and PERMDISP, euclidean | vegan dune meadow, 20 sites, 30 species | computed: R vegan adonis2, betadisper(type = "centroid") | 23 | < 1e-12 | relative 1e-06 | agrees |
| PERMANOVA and PERMDISP, braycurtis | vegan lichen pastures, 24 sites | computed: R vegan adonis2, betadisper(type = "centroid") | 27 | < 1e-12 | relative 1e-06 | agrees |
| PERMANOVA permutation p-value | vegan dune meadow, 20 sites | computed: R vegan adonis2, 9999 permutations | 1 | 8.0e-04 | absolute 0.003 | agrees |
| Hodges-Lehmann shift with its interval | Hollander & Wolfe, permeability (10 and 5 values) | computed: R wilcox.test (exact interval) | 3 | < 1e-12 | relative 1e-06 | agrees |
| Hodges-Lehmann shift with its interval | PlantGrowth, control and treatment 2 (10 and 10 plants) | computed: R wilcox.test (exact interval) | 3 | 5.0e-01 | relative 1e-06 | **deviates**, 5.3 |
| Mann-Whitney U with ties | airquality, ozone in May and August | computed: R wilcox.test(exact = FALSE) | 2 | < 1e-12 | relative 1e-06 | agrees |
| Kruskal-Wallis test | airquality, ozone in five months | computed: R kruskal.test | 3 | < 1e-12 | relative 1e-06 | agrees |
| Dunn's test, Holm-adjusted | airquality, ozone in five months (10 pairs) | computed: R dunn.test | 30 | < 1e-12 | relative 1e-06 | agrees |
| Welch's t-test and Hedges' g | Student's sleep data (10 and 10) | computed: R t.test; g by hand | 2 | < 1e-12 | relative 1e-06 | agrees |
| Chi-squared test and Cramér's V | HairEyeColor (592 students) | computed: R chisq.test(correct = FALSE) | 2 | < 1e-12 | relative 1e-06 | agrees |
| Fisher's exact test | Fisher, convictions of twins (30 persons) | computed: R fisher.test | 1 | < 1e-12 | relative 1e-06 | agrees |
| Moderated t-test | Golub leukaemia (38 patients, 3051 genes) | computed: R limma lmFit, eBayes | 109 | < 1e-12 | relative 1e-06 | agrees |
| Moderated t-test, twelve features | Golub leukaemia, first 12 genes | computed: R limma lmFit, eBayes | 15 | < 1e-12 | relative 1e-06 | agrees |
| Moderated t-test, one constant feature | Golub leukaemia plus one constant column | computed: R limma lmFit, eBayes | 2 | 6.8e-01 | relative 1e-06 | **deviates**, 5.4 |
| Moderated t-test with two covariates | sacurine (183 persons, 109 urinary metabolites): sex, adjusted for age and BMI | computed: R limma lmFit, eBayes | 69 | < 1e-12 | relative 1e-06 | agrees |
| Mann-Whitney U of all features, BH-adjusted | sacurine (183 persons, 109 urinary metabolites): sex | computed: R wilcox.test(exact = FALSE), p.adjust | 219 | < 1e-12 | relative 1e-06 | agrees |
<!-- end functions: Group differences -->

### 3.2 Associations

<!-- begin functions: Associations -->
| Method | Data | Target | Values | Largest deviation | Accepted | Result |
|---|---|---|---|---|---|---|
| Spearman's rho, partial Spearman | airquality, ozone and temperature (111 days) | computed: R cor.test; partial: residuals of the ranks | 4 | < 1e-12 | relative 1e-06 | agrees |
| Interval of Spearman's rho (Bonett & Wright) | example of statpsych ci.spear | published: statpsych, printed example (rho given with 7 digits) | 2 | 2.7e-08 | equal at 6 decimals | agrees |
| Spearman's rho of all features | sacurine (183 persons, 109 urinary metabolites): age | computed: R cor.test(exact = FALSE) | 218 | < 1e-12 | relative 1e-06 | agrees |
<!-- end functions: Associations -->

### 3.3 Repeated measurements

<!-- begin functions: Repeated measurements -->
| Method | Data | Target | Values | Largest deviation | Accepted | Result |
|---|---|---|---|---|---|---|
| Mixed model, random intercept | lme4 sleepstudy (18 persons, 180 rows) | computed: R lmerTest (REML, Satterthwaite) | 6 | 1.3e-06 | relative 0.001 | agrees |
| Mixed model, unbalanced | lme4 sleepstudy, every seventh row left out | computed: R lmerTest (REML, Satterthwaite) | 6 | 2.3e-06 | relative 0.001 | agrees |
| Mixed model, intercept only | lme4 Dyestuff (6 batches x 5) | computed: R lmerTest (REML, Satterthwaite) | 6 | 3.0e-03 | relative 0.001 | **deviates**, 5.6 |
| Mixed model, intercept only | lme4 Dyestuff2 (6 batches x 5, variance between batches 0) | computed: R lmerTest (REML, Satterthwaite) | 6 | 2.0e-11 | relative 0.001 | agrees |
| Mixed model, values far from zero | lme4 Dyestuff plus 100000 (standard error, variances and df do not change) | computed: R lmerTest (REML, Satterthwaite) | 4 | 3.4e-01 | relative 0.001 | **deviates**, 5.6 |
| Time course: group x time | nlme Orthodont (27 children, 4 ages) | computed: R lmerTest contest | 12 | 2.9e-05 | relative 0.001 | agrees |
| Time course, unbalanced | nlme Orthodont, every ninth row left out | computed: R lmerTest contest | 12 | 3.4e-05 | relative 0.001 | agrees |
| Paired Hodges-Lehmann shift | Hollander & Wolfe, depression scale (9 patients) | computed: R wilcox.test (exact interval) | 3 | < 1e-12 | relative 1e-06 | agrees |
| Wilcoxon signed-rank test | Hollander & Wolfe, depression scale (9 patients) | computed: R wilcox.test (exact) | 1 | < 1e-12 | relative 1e-06 | agrees |
| Friedman test with Kendall's W | Hollander & Wolfe, rounding first base (22 runners) | computed: R friedman.test | 2 | < 1e-12 | relative 1e-06 | agrees |
<!-- end functions: Repeated measurements -->

### 3.4 Prediction models and their evaluation

<!-- begin functions: Prediction models -->
| Method | Data | Target | Values | Largest deviation | Accepted | Result |
|---|---|---|---|---|---|---|
| R², slope and mean error of a regression | NIST Norris (ozone monitors, 36 rows) | certified: NIST StRD, certified values | 3 | 13.7 digits | at least 6 digits | agrees |
| AUC with the DeLong interval | pROC aSAH (113 patients, outcome after haemorrhage), s100b | computed: R pROC (DeLong) | 4 | < 1e-12 | relative 1e-06 | agrees |
| AUC with the DeLong interval | pROC aSAH (113 patients, outcome after haemorrhage), ndka | computed: R pROC (DeLong) | 4 | < 1e-12 | relative 1e-06 | agrees |
| AUC with the DeLong interval | pROC aSAH (113 patients, outcome after haemorrhage), wfns | computed: R pROC (DeLong) | 4 | < 1e-12 | relative 1e-06 | agrees |
| Comparison of two AUCs on the same persons | pROC aSAH (113 patients, outcome after haemorrhage), s100b and wfns | computed: R pROC roc.test (DeLong, paired) | 3 | < 1e-12 | relative 1e-06 | agrees |
| AUC for several classes (Hand & Till) | iris (150 flowers, 3 species), LDA leave-one-out | computed: R pROC multiclass.roc | 1 | < 1e-12 | relative 1e-06 | agrees |
| McNemar's test, mid-p | Agresti, approval ratings (1600 persons) | computed: R pbinom, dbinom | 1 | < 1e-12 | relative 1e-06 | agrees |
| Likelihood ratios with intervals | epiR epi.tests (Scott et al. 2008, 1586 persons) | published: epiR, printed example | 5 | 3.7e-03 | equal at 2 decimals | agrees |
| Nearest shrunken centroids | Khan tumours (63 + 20 samples, 2308 genes), threshold at quantile 0 | computed: R pamr | 83 | < 1e-12 | relative 1e-06 | agrees |
| Nearest shrunken centroids | Khan tumours (63 + 20 samples, 2308 genes), threshold at quantile 0.5 | computed: R pamr | 83 | 6.1e+01 | relative 1e-06 | **deviates**, 5.5 |
| Nearest shrunken centroids | Khan tumours (63 + 20 samples, 2308 genes), threshold at quantile 0.9 | computed: R pamr | 83 | 6.6e+01 | relative 1e-06 | **deviates**, 5.5 |
| Nearest shrunken centroids | Khan tumours (63 + 20 samples, 2308 genes), threshold at quantile 0.99 | computed: R pamr | 83 | 5.7e+01 | relative 1e-06 | **deviates**, 5.5 |
| PLS regression, 1 to 5 components | gasoline (60 NIR spectra, octane number) | computed: R pls plsr(scale = TRUE) | 15 | < 1e-12 | relative 1e-06 | agrees |
| PLS regression, 1 to 5 components | yarn (28 NIR spectra, density) | computed: R pls plsr(scale = TRUE) | 12 | < 1e-12 | relative 1e-06 | agrees |
| Decision curve | dcurves df_binary (750 patients) | computed: R dcurves dca | 14 | < 1e-12 | relative 1e-06 | agrees |
| Calibration and Brier score | dcurves df_binary (750 patients) | computed: R glm | 3 | < 1e-12 | relative 0.001 | agrees |
| Stability of the selected features | 12 selections of 40 features (random) | computed: R stabm stabilityNogueira | 1 | < 1e-12 | relative 1e-06 | agrees |
<!-- end functions: Prediction models -->

### 3.5 Quality control

<!-- begin functions: Quality control -->
| Method | Data | Target | Values | Largest deviation | Accepted | Result |
|---|---|---|---|---|---|---|
| Relative standard deviation of QC samples | NIST Lottery (218 numbers) | certified: NIST StRD, certified values | 1 | 15.0 digits | at least 6 digits | agrees |
| Intraclass correlation | Shrout & Fleiss (1979), 6 targets, 4 judges | published: Shrout & Fleiss 1979, table 4 | 2 | 4.8e-03 | equal at 2 decimals | agrees |
| Intraclass correlation with its interval | Shrout & Fleiss (1979), 6 targets, 4 judges | computed: R irr icc | 6 | < 1e-12 | relative 1e-06 | agrees |
| RSD of the QC samples, missing values left out | MTBLS79 (172 runs, 38 QC, 2488 features) | computed: R pmp filter_peaks_by_rsd (gives two decimals) | 51 | 5.0e-03 | equal at 2 decimals | agrees |
<!-- end functions: Quality control -->

### 3.6 Preprocessing

<!-- begin functions: Preprocessing -->
| Method | Data | Target | Values | Largest deviation | Accepted | Result |
|---|---|---|---|---|---|---|
| Probabilistic quotient normalisation | MTBLS79, features without missing values | computed: R pmp pqn_normalisation (reference: QC samples) | 173 | < 1e-12 | relative 1e-06 | agrees |
| Linear retention index | five alkanes, five peaks (made up) | computed: R MetaboCoreUtils indexRtime | 5 | < 1e-12 | relative 1e-06 | agrees |
| Linear retention index | RIAssigner: 30 alkanes, two peak tables of GC-MS runs | published: RIAssigner 0.6.1, expected values of its tests | 330 | < 1e-12 | relative 1e-06 | agrees |
| Asymmetric least squares baseline | ptw gaschrom (gas chromatogram, 5000 points) | computed: R ptw asysm | 50 | 2.2e-06 | relative 0.001 | agrees |
| Alignment of two runs by parametric time warping | ptw gaschrom, runs 1 and 16 | computed: R ptw (correlation of the two runs before and after) | 2 | 6.0e-02 | absolute 0.02 | **deviates**, 5.8 |
| GC-MS areas per time cell and nominal mass | PyMassSpec gc01_0812_066.cdf | computed: own computation from the definition (reference_readers.py) | 84 | < 1e-12 | relative 1e-06 | agrees |
| GC-MS areas of target windows | PyMassSpec gc01_0812_066.cdf | computed: own computation from the definition (reference_readers.py) | 3 | < 1e-12 | relative 1e-06 | agrees |
| MS bins: scan normalisation, mean of the window minus background | msdata MM14.mzML | computed: own computation from the definition (reference_readers.py) | 177 | < 1e-12 | relative 1e-06 | agrees |
<!-- end functions: Preprocessing -->

### 3.7 Reading files

<!-- begin functions: Reading files -->
| Method | Data | Target | Values | Largest deviation | Accepted | Result |
|---|---|---|---|---|---|---|
| mzML, chromatogram | msdata MM14.mzML | computed: own decoding of the file (reference_readers.py) | 63 | < 1e-12 | relative 1e-06 | agrees |
| mzML, spectra | msdata MM14.mzML | computed: own decoding of the file (reference_readers.py) | 4 | < 1e-12 | relative 1e-06 | agrees |
| mzML, chromatogram | msdata extracted.mzML | computed: own decoding of the file (reference_readers.py) | 57 | < 1e-12 | relative 1e-06 | agrees |
| mzML, spectra | msdata extracted.mzML | computed: own decoding of the file (reference_readers.py) | 4 | < 1e-12 | relative 1e-06 | agrees |
| mzML, chromatogram | msdata HAM004_641fE_14-11-07--Exp1.extracted.mzML | computed: own decoding of the file (reference_readers.py) | 8 | < 1e-12 | relative 1e-06 | agrees |
| mzML, spectra | msdata HAM004_641fE_14-11-07--Exp1.extracted.mzML | computed: own decoding of the file (reference_readers.py) | 4 | < 1e-12 | relative 1e-06 | agrees |
| mzML, chromatogram | msdata CEMS_10ppm.mzML | computed: own decoding of the file (reference_readers.py) | 48 | < 1e-12 | relative 1e-06 | agrees |
| mzML, spectra | msdata CEMS_10ppm.mzML | computed: own decoding of the file (reference_readers.py) | 4 | < 1e-12 | relative 1e-06 | agrees |
| ANDI-MS netCDF | PyMassSpec gc01_0812_066.cdf | computed: own decoding of the file (reference_readers.py) | 48 | < 1e-12 | relative 1e-06 | agrees |
| ANDI-MS netCDF | faahKO ko15.CDF | computed: own decoding of the file (reference_readers.py) | 49 | no value | relative 1e-06 | **deviates**, 5.9 |
| ANDI-MS netCDF | faahKO wt15.CDF | computed: own decoding of the file (reference_readers.py) | 49 | no value | relative 1e-06 | **deviates**, 5.9 |
| ANDI-MS netCDF | PyMassSpec gc01_0812_066.cdf | published: PyMassSpec documentation, Reading ANDI GC-MS data | 38 | < 1e-12 | equal at 3 decimals | agrees |
<!-- end functions: Reading files -->

## 4. Whole runs and simulations

### 4.1 Whole runs

Every row compares all numbers of one result table with the target; "Values" says how many.

<!-- begin runs -->
| Data | Step | Numbers | Computed for comparison with | Values | Largest deviation | Accepted | Result |
|---|---|---|---|---|---|---|---|
| sacurine (ropls), 183 urine samples | `describe.groups` | group comparison of covariates | R wilcox.test, pROC | 6 | < 1e-12 | relative 1e-06 | agrees |
| sacurine (ropls), 183 urine samples | `describe.pca` | principal components | R prcomp | 2 | < 1e-12 | relative 1e-06 | agrees |
| sacurine (ropls), 183 urine samples | `describe.permanova` | PERMANOVA and PERMDISP | R vegan | 8 | < 1e-12 | relative 1e-06 | agrees |
| sacurine (ropls), 183 urine samples | `explain.univariate` | Mann-Whitney U, Cliff's delta, Welch's t, Hedges' g, BH | R wilcox.test, t.test, pROC, p.adjust | 1417 | < 1e-12 | relative 1e-06 | agrees |
| sacurine (ropls), 183 urine samples | `explain.univariate` | Hodges-Lehmann shift with interval (features without ties) | R wilcox.test(exact = TRUE) | 327 | < 1e-12 | relative 1e-06 | agrees |
| sacurine (ropls), 183 urine samples | `explain.adjusted` | moderated t-test adjusted for age and BMI | R limma | 763 | < 1e-12 | relative 0.001 | agrees |
| sacurine with a constant feature | `explain.adjusted` | the same with one constant feature in the table | R limma | 770 | 2.5e+01 | relative 0.001 | **deviates**, 5.4 |
| sacurine (ropls), 183 urine samples | `explain.correlation` | Spearman correlation with interval, partial correlation | R cor.test, formula of Bonett & Wright 2000 | 872 | < 1e-12 | relative 1e-06 | agrees |
| Golub leukaemia (multtest), 38 patients | `describe.pca` | principal components | R prcomp | 2 | 2.3e-11 | relative 1e-06 | agrees |
| Golub leukaemia (multtest), 38 patients | `describe.permanova` | PERMANOVA and PERMDISP | R vegan | 8 | < 1e-12 | relative 1e-06 | agrees |
| Golub leukaemia (multtest), 38 patients | `explain.univariate` | Mann-Whitney U, Cliff's delta, Welch's t, Hedges' g, BH | R wilcox.test, t.test, pROC, p.adjust | 39663 | < 1e-12 | relative 1e-06 | agrees |
| Golub leukaemia (multtest), 38 patients | `explain.univariate` | Hodges-Lehmann shift with interval (features without ties) | R wilcox.test(exact = TRUE) | 9117 | < 1e-12 | relative 1e-06 | agrees |
| Khan tumours (ISLR2), 83 samples | `model.nested_cv` | nested cross-validation, discriminant analysis, four classes: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 415 | < 1e-12 | absolute 1e-08 | agrees |
| Khan tumours (ISLR2), 83 samples | `eval.auc` | AUC of Hand & Till | R pROC multiclass.roc | 1 | < 1e-12 | relative 1e-06 | agrees |
| Khan tumours (ISLR2), 83 samples | `eval.classification` | sensitivity and precision per class | R prop.test | 40 | < 1e-12 | relative 1e-06 | agrees |
| Khan tumours (ISLR2), 83 samples | `explain.kruskal` | Kruskal-Wallis test, epsilon squared, BH | R kruskal.test | 18464 | < 1e-12 | relative 1e-06 | agrees |
| Khan tumours (ISLR2), 83 samples | `explain.kruskal` | Dunn's test with Holm | R, formula of Dunn 1964 with ties | 21654 | < 1e-12 | relative 1e-06 | agrees |
| Orthodont (nlme), 27 children | `explain.mixed` | mixed model group x time, Satterthwaite | R lmerTest | 51 | 5.9e-04 | relative 0.001 | agrees |
| sleepstudy (lme4), 18 drivers | `explain.mixed` | mixed model of two conditions, Satterthwaite | R lmerTest | 16 | 1.5e-04 | relative 0.001 | agrees |
| sleepstudy (lme4), 18 drivers | `explain.within` | paired Wilcoxon test with Hodges-Lehmann interval | R wilcox.test(exact = TRUE) | 14 | < 1e-12 | relative 1e-06 | agrees |
| UCI breast cancer Wisconsin, 569 patients | `model.nested_cv` | nested cross-validation, discriminant analysis: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 1138 | < 1e-12 | absolute 1e-08 | agrees |
| UCI breast cancer Wisconsin, 569 patients | `model.nested_cv` | nested cross-validation, random forest: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 1138 | < 1e-12 | absolute 1e-08 | agrees |
| UCI breast cancer Wisconsin, 569 patients | `model.nested_cv` | nested cross-validation, support vector machine: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 1138 | < 1e-12 | absolute 1e-08 | agrees |
| UCI breast cancer Wisconsin, 569 patients | `model.nested_cv` | nested cross-validation, elastic net: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 1138 | < 1e-12 | absolute 1e-08 | agrees |
| UCI breast cancer Wisconsin, 569 patients | `eval.auc` | pooled AUC with DeLong interval | R pROC | 3 | < 1e-12 | relative 1e-06 | agrees |
| UCI breast cancer Wisconsin, 569 patients | `eval.classification` | sensitivity, specificity, predictive values, likelihood ratios with intervals | R prop.test (Wilson), formula of Simel 1991 | 35 | < 1e-12 | relative 1e-06 | agrees |
| UCI breast cancer Wisconsin, 569 patients | `eval.calibration` | calibration intercept and slope, Brier score | R glm | 3 | 8.4e-10 | relative 0.001 | agrees |
| UCI breast cancer Wisconsin, 569 patients | `eval.decision_curve` | net benefit | R dcurves | 38 | < 1e-12 | relative 1e-06 | agrees |
| UCI breast cancer Wisconsin, 569 patients | `compare.models` | paired DeLong test, McNemar mid-p | R pROC, pbinom | 24 | 2.1e-01 | relative 1e-06 | **deviates**, 5.7 |
| UCI sonar, 208 objects | `model.nested_cv` | nested cross-validation, discriminant analysis: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 416 | < 1e-12 | absolute 1e-08 | agrees |
| UCI sonar, 208 objects | `model.nested_cv` | nested cross-validation, random forest: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 416 | < 1e-12 | absolute 1e-08 | agrees |
| UCI sonar, 208 objects | `model.nested_cv` | nested cross-validation, support vector machine: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 416 | < 1e-12 | absolute 1e-08 | agrees |
| UCI sonar, 208 objects | `model.nested_cv` | nested cross-validation, elastic net: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 416 | < 1e-12 | absolute 1e-08 | agrees |
| UCI sonar, 208 objects | `eval.auc` | pooled AUC with DeLong interval | R pROC | 3 | < 1e-12 | relative 1e-06 | agrees |
| UCI sonar, 208 objects | `eval.classification` | sensitivity, specificity, predictive values, likelihood ratios with intervals | R prop.test (Wilson), formula of Simel 1991 | 35 | < 1e-12 | relative 1e-06 | agrees |
| UCI sonar, 208 objects | `eval.calibration` | calibration intercept and slope, Brier score | R glm | 3 | < 1e-12 | relative 0.001 | agrees |
| UCI sonar, 208 objects | `eval.decision_curve` | net benefit | R dcurves | 38 | < 1e-12 | relative 1e-06 | agrees |
| UCI sonar, 208 objects | `compare.models` | paired DeLong test, McNemar mid-p | R pROC, pbinom | 24 | < 1e-12 | relative 1e-06 | agrees |
| gasoline (pls), 60 spectra | `model.nested_cv` | nested cross-validation, partial least squares: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 120 | < 1e-12 | absolute 1e-08 | agrees |
| gasoline (pls), 60 spectra | `eval.regression` | R2, RMSE, MAE, calibration of a predicted value | R lm | 5 | < 1e-12 | relative 1e-06 | agrees |
| UCI gas sensor drift, batches 1 to 3 | `model.nested_cv` | nested cross-validation, discriminant analysis: prediction of every person | scikit-learn, own nested cross-validation (reference_cv.py) | 3082 | < 1e-12 | absolute 1e-08 | agrees |
| UCI gas sensor drift, batches 1 to 3 | `eval.auc` | pooled AUC with DeLong interval | R pROC | 3 | < 1e-12 | relative 1e-06 | agrees |
| UCI gas sensor drift, batches 1 to 3 | `eval.internal_external` | every batch left out in turn | scikit-learn (reference_cv.py), R pROC, glm | 24 | 1.8e-08 | relative 0.001 | agrees |
| UCI gas sensor drift, batches 4 and 5 | `model.freeze`, `model.apply` | frozen model applied to later data | scikit-learn, own nested cross-validation (reference_cv.py) | 350 | < 1e-12 | absolute 1e-08 | agrees |
| UCI gas sensor drift, batches 4 and 5 | `eval.validation` | AUC, calibration-in-the-large, O/E, Brier score | R pROC, glm | 5 | < 1e-12 | relative 0.001 | agrees |
| UCI gas sensor drift, batches 4 and 5 | `eval.validation` | classification at the frozen threshold | R prop.test, Simel 1991 | 25 | < 1e-12 | relative 1e-06 | agrees |
<!-- end runs -->

### 4.2 Simulations

"Observed" is the share of false positive results of a test, the share of 95 % intervals
that miss the true value, or a mean AUC. "Expected" was fixed before the run: for tests and
intervals 4.5 % to 5.5 % (the strict criterion of Bradley 1978), widened by the 99.9 % range
of the simulation error. Rank and permutation tests may reject less often in small samples;
for them only the upper limit counts.

<!-- begin simulations -->
| Method | Setting | Repetitions | Observed | Expected | Result |
|---|---|---|---|---|---|
| Mann-Whitney U | 12 and 20 persons | 10000 | 4.7 % | at most 6.3 % | as expected |
| Welch's t-test | 15 and 30 persons, SD 3 : 1 | 10000 | 4.5 % | 3.8 % to 6.3 % | as expected |
| Kruskal-Wallis | 4 groups of 10 | 10000 | 4.6 % | at most 6.3 % | as expected |
| paired Wilcoxon | 15 persons | 10000 | 4.8 % | at most 6.3 % | as expected |
| Friedman | 15 persons, 3 conditions | 10000 | 4.4 % | at most 6.3 % | as expected |
| Spearman correlation | 30 persons | 10000 | 5.0 % | 3.8 % to 6.3 % | as expected |
| partial Spearman correlation | 30 persons, a covariate behind both variables | 10000 | 5.8 % | 3.8 % to 6.3 % | as expected |
| moderated t-test with a covariate | 8 and 8 persons, variances drawn per feature | 10000 | 4.9 % | 3.8 % to 6.3 % | as expected |
| mixed model, two groups | 10 and 10 persons, 1 to 4 measurements each | 2992 | 5.0 % | 3.3 % to 6.9 % | as expected |
| mixed model, group x time | 10 and 10 persons, 4 time points, 10 % missing | 2992 | 5.2 % | 3.3 % to 6.9 % | as expected |
| PERMANOVA | 12 and 12 persons, 99 permutations | 4000 | 5.2 % | 3.4 % to 6.7 % | as expected |
| PERMDISP | 20 and 20 persons, 99 permutations | 4000 | 4.7 % | 3.4 % to 6.7 % | as expected |
| paired DeLong test | 50 and 50 persons, two equally good scores | 10000 | 5.2 % | 3.8 % to 6.3 % | as expected |
| McNemar mid-p | 100 persons, 40 % discordant | 10000 | 5.0 % | 3.8 % to 6.3 % | as expected |
| DeLong interval of the AUC | 40 and 40 persons, AUC 0.8 | 10000 | 6.9 % | 3.8 % to 6.3 % | **outside**, 5.10 |
| person bootstrap interval of the AUC | 40 and 40 persons with 2 rows each, AUC 0.8, 400 resamples | 4000 | 5.3 % | 3.4 % to 6.7 % | as expected |
| Hodges-Lehmann interval | 10 and 10 persons | 40000 | 5.4 % | 4.2 % to 5.9 % | as expected |
| Hodges-Lehmann interval | 5 and 5 persons | 40000 | 5.5 % | 4.2 % to 5.9 % | as expected |
| Hodges-Lehmann interval, paired | 12 persons | 40000 | 5.2 % | 4.2 % to 5.9 % | as expected |
| interval of Hedges' g | 15 and 25 persons, d = 0.8 | 10000 | 5.1 % | 3.8 % to 6.3 % | as expected |
| interval of Spearman's rho | 40 persons, rho = 0.58 | 10000 | 4.3 % | 3.8 % to 6.3 % | as expected |
| interval of the ICC, consistency | 20 persons, 3 replicates | 10000 | 4.9 % | 3.8 % to 6.3 % | as expected |
| interval of the ICC, agreement | 20 persons, 3 replicates | 10000 | 4.6 % | 3.8 % to 6.3 % | as expected |
| nested cross-validation, sonar with exchanged labels | 208 objects, 60 features, discriminant analysis | 240 | 0.50 | 0.48 to 0.52 | as expected |
| feature selection inside the folds | 40 persons, 2000 features of noise | 160 | 0.51 | 0.45 to 0.55 | as expected |
| replicates of a person stay on one side of the split | 40 persons with 4 nearly equal rows, labels without information | 240 | 0.49 | 0.46 to 0.54 | as expected |
| permutation test of the whole procedure | 60 sonar objects, exchanged labels, 19 permutations | 320 | 4.4 % | 0.7 % to 9.7 % | as expected |
| rows of a person declared as different persons | as above, without the grouping | 80 | 0.92 | at least 0.70 | as expected |
| features chosen with all labels before the split | 40 persons, the best 20 of 2000 features of noise | 80 | 0.99 | at least 0.70 | as expected |
<!-- end simulations -->

## 5. Limitations found

Each point says what was observed, how large it is and who is affected.

### 5.1 PERMANOVA: numbers that differ only in the 14th digit

NIST SmLs07 and SmLs08 have 13 constant leading digits (values like 1000000000000.4). Such
numbers cannot be stored exactly in double precision. breathlab gives F = 21.0008 instead
of 21 and 201.0130 instead of 201. Measured against the exact result for the *stored*
numbers it agrees to 15 digits. No measurement in practice is affected.

### 5.2 Least squares: a polynomial of degree 10 is refused

NIST Filip is made to be numerically hard. breathlab stops with the message that the
covariates are collinear and gives no number. `lm` in R drops one of the terms with its
default settings. Affected would be a model whose covariates nearly determine each other;
the message then says so. The other linear problems (Norris, Pontius, Longley, Wampler1)
agree to at least 8 digits.

### 5.3 Hodges-Lehmann shift: the interval is slightly too narrow for some group sizes

The interval uses a normal approximation for its rank. For 87 of the 378 combinations of
4 to 30 persons per group the rank is one too high, and the interval ends one pairwise
difference too early. PlantGrowth (10 and 10 plants): -0.98 to 0.04 instead of -1.00 to
0.04. The smallest exact coverage is 94.3 % instead of at least 95 %. Within persons the
same happens for 7 numbers of persons between 5 and 50 (6, 8, 12, 16, 17, 21, 22; smallest
coverage 93.8 %, with 6 persons). The shift itself and the p-values agree with R.

### 5.4 Moderated t-test: a constant feature changes the results of all others

The method estimates a common variance from all features. A feature with the same value in
every sample has a variance of zero, apart from rounding, and pulls this estimate down.
limma protects itself against this case, breathlab does not. Golub data plus one constant
feature: 1.72 instead of 5.33 prior degrees of freedom. Run on sacurine plus one constant
feature: p-values of the other features change by up to 15 %, for example 0.0544 instead of
0.0536. Without a constant feature all numbers agree with limma. Affected: `explain.adjusted`
with moderation on a table with a feature that never varies, for example one below the
detection limit throughout and filled with a fixed value.

### 5.5 Shrunken centroids: classes of unequal size are shrunken differently

The factor for the size of a class is sqrt(1/n_k + 1/n) in breathlab and sqrt(1/n_k - 1/n)
in the R package pamr. With classes of equal size this only rescales the threshold, which
is tuned anyway. With unequal classes it shifts the balance: large classes are shrunken more
strongly. Khan data at three thresholds: 2030 instead of 2004, 636 instead of 604 and 86
instead of 84 genes are kept; at the highest threshold breathlab makes 0 errors in 20 test
samples and pamr 1. Without shrinkage the predictions are identical. Affected: `model.nsc`
with groups of clearly unequal size. The performance estimate of the cross-validation stays
valid, because it describes the model as it is computed.

### 5.6 Mixed models: degrees of freedom drift when the mean is large against the spread

The degrees of freedom are found with numerical derivatives; these lose digits when all
values lie far from zero. Dyestuff (mean 1528, exact degrees of freedom 5): the p-value
differs by 0.3 %. Dyestuff plus 100000: 6.68 instead of 5 degrees of freedom. Estimates,
standard errors and variance components are not affected. Affected: `explain.mixed` when the
standard deviation is less than about one percent of the mean. The usual logarithmised
values with a spread of 0.3 or more are not affected noticeably.

### 5.7 Decision threshold: with tied scores not always the best one

The default rule takes a threshold that finds at least 90 % of the cases with as few false
alarms as possible. When several persons have the same score, breathlab can miss a better
threshold. Run on the breast cancer data: with the random forest one of 569 persons is
classified differently than with the best threshold (McNemar p 0.52 instead of 0.66).
Affected: scores with few different values and random forests. AUC, calibration and net
benefit do not depend on the threshold.

### 5.8 Alignment of chromatograms: the optimum is not always found

Parametric time warping searches the best shift step by step and can stop too early. Run 16
of the ptw example: the correlation with the first run is 0.896 after the alignment, ptw
reaches 0.956. Affected: `gcms.align` and `ims.align` (the same function) with a curved
shift between runs. Compare the total ion chromatograms before and after the alignment.

### 5.9 netCDF files with wrong counts are refused

Two shortened files of the package faahKO still hold the number of points per scan of the
original files. breathlab trusts these numbers and refuses the files with a message. If such
wrong numbers do not point beyond the end of the file, points are read more than once without
a message (seen in a file made for this purpose). Complete files, such as the GC-MS run of
PyMassSpec, are read correctly.

### 5.10 DeLong interval of the AUC: too narrow for small groups

With 40 cases, 40 controls and an AUC of 0.8 the 95 % interval misses the true value in
6.9 % of the cases. The computation is right (it agrees with pROC to 12 digits); this is a
property of the method. A further simulation shows where it matters. "Logit scale" is the
same variance used for log(AUC / (1 - AUC)); breathlab does not offer this interval.

<!-- begin auc interval -->
| Cases and controls | True AUC | DeLong misses | on the logit scale |
|---|---|---|---|
| 15 and 15 | 0.7 | 7.5 % | 3.8 % |
| 15 and 15 | 0.8 | 9.0 % | 4.1 % |
| 15 and 15 | 0.9 | 13.6 % | 4.1 % |
| 20 and 20 | 0.7 | 6.6 % | 4.3 % |
| 20 and 20 | 0.8 | 8.3 % | 4.2 % |
| 20 and 20 | 0.9 | 11.1 % | 4.8 % |
| 40 and 40 | 0.7 | 6.0 % | 4.6 % |
| 40 and 40 | 0.8 | 6.4 % | 4.4 % |
| 40 and 40 | 0.9 | 7.9 % | 4.6 % |
| 100 and 100 | 0.7 | 4.9 % | 4.5 % |
| 100 and 100 | 0.8 | 5.6 % | 4.9 % |
| 100 and 100 | 0.9 | 5.9 % | 4.6 % |
| 250 and 250 | 0.7 | 5.1 % | 4.8 % |
| 250 and 250 | 0.8 | 5.0 % | 4.7 % |
| 250 and 250 | 0.9 | 5.5 % | 5.1 % |
<!-- end auc interval -->

The interval of Cliff's delta is the DeLong interval on another scale. The bootstrap over
persons, which breathlab reports beside the DeLong interval, missed the true value in 5.3 %
(40 and 40 persons with two rows each).

### 5.11 No bootstrap intervals beyond two classes

For three or more classes (`eval.auc`) and for continuous outcomes (`eval.regression`) the
intervals of the bootstrap over persons stay empty. The estimates themselves agree with R.
The cause is a check that accepts only resamples with exactly two different outcome values.
A continuous outcome with only three different values can therefore get an interval that
rests on a small and biased part of the resamples; it should not be used.

## 6. Evidence per step

### 6.1 Covered steps

The numbers count the comparisons that support a step. A comparison can support several
steps. "Covered" means the numbers named above, not every option of the step.

<!-- begin steps -->
| Step | Whole runs | Single functions | Simulations | Remarks |
|---|---|---|---|---|
| `compare.models` | 2 | 2 | 2 | limitation 5.7 |
| `describe.groups` | 1 | 2 | - |  |
| `describe.pca` | 2 | - | - |  |
| `describe.permanova` | 2 | 14 | 2 | limitation 5.1 |
| `eval.auc` | 4 | 4 | 2 | limitation 5.10; limitation 5.11 |
| `eval.calibration` | 2 | 1 | - |  |
| `eval.classification` | 3 | 1 | - |  |
| `eval.decision_curve` | 2 | 1 | - |  |
| `eval.internal_external` | 1 | - | - |  |
| `eval.permutation` | - | - | 1 |  |
| `eval.regression` | 1 | 1 | - | limitation 5.11 |
| `eval.validation` | 2 | - | - |  |
| `explain.adjusted` | 2 | 9 | 1 | limitation 5.2; limitation 5.4 |
| `explain.correlation` | 1 | 3 | 3 |  |
| `explain.importance` | - | 1 | - | stability of the selection only |
| `explain.kruskal` | 2 | 2 | 1 |  |
| `explain.mixed` | 2 | 7 | 2 | limitation 5.6 |
| `explain.univariate` | 4 | 5 | 4 | limitation 5.3 |
| `explain.within` | 1 | 3 | 3 |  |
| `features.normalise` | - | 1 | - | PQN; the total is not covered |
| `features.pqn_in_fold` | - | 1 | - |  |
| `features.qc_filter` | - | 2 | - |  |
| `gcms.align` | - | 1 | - | limitation 5.8 |
| `gcms.baseline` | - | 1 | - |  |
| `gcms.bin` | - | 2 | - |  |
| `gcms.crop` | - | 2 | - |  |
| `gcms.grid` | - | 1 | - |  |
| `gcms.retention_index` | - | 2 | - |  |
| `gcms.targeted` | - | 1 | - |  |
| `ims.align` | - | 1 | - | the same warping function as `gcms.align`; limitation 5.8 |
| `ingest.signals` | - | 12 | - | mzML and ANDI-MS; the other formats are not covered; limitation 5.9 |
| `model.apply` | 1 | - | - |  |
| `model.enet` | 2 | - | - |  |
| `model.freeze` | 1 | - | - |  |
| `model.lda` | 4 | - | - |  |
| `model.log` | 10 | - | - |  |
| `model.nested_cv` | 11 | - | 3 |  |
| `model.nsc` | - | 4 | 1 | limitation 5.5 |
| `model.pls_regression` | 1 | 2 | - |  |
| `model.rf` | 2 | - | - |  |
| `model.scale` | 10 | - | - |  |
| `model.svm` | 2 | - | - |  |
| `ms.aggregate` | - | 1 | - |  |
| `ms.background` | - | 1 | - |  |
| `ms.bin` | - | 1 | - |  |
| `ms.scan_normalise` | - | 1 | - |  |
| `qc.balance` | - | 1 | - | Cramér's V only |
| `qc.replicates` | - | 2 | 2 |  |
| `qc.samples` | - | 2 | - |  |
<!-- end steps -->

### 6.2 Not covered

<!-- begin not covered -->
**Ran in a whole run, numbers not compared (9):**
`cohort.assign` (its groups are the input of every whole run), `eval.casemix`, `eval.folds`, `eval.score_drift`, `features.from_table` (its values are the input of every whole run), `ingest.measurements` (its values are the input of every whole run), `model.dataset` (its values are the input of every whole run), `qc.descriptors`, `report.html`.

**Not covered by public data (35):**
`describe.cohorts`, `describe.curves`, `describe.dataset`, `describe.drift`, `describe.quality`, `describe.sensors`, `describe.structure`, `enose.curve`, `enose.features`, `enose.ratio`, `explain.annotate`, `features.aggregate`, `features.clinical`, `features.export`, `features.internal_standard`, `features.join`, `features.pick_replicate`, `features.prevalence_filter`, `features.prevalence_in_fold`, `features.qc_drift`, `features.room_air`, `features.select`, `gcms.select`, `ims.crop`, `ims.grid`, `ims.rip_relative`, `ims.select`, `ims.smooth`, `ims.targeted`, `model.cnn`, `model.enet_regression`, `model.impute_knn`, `model.rf_regression`, `ms.select`, `ms.windows`.
<!-- end not covered -->

Why these are missing:

- **Electronic nose**: an openly licensed set of raw data was found (COPD, Mendeley Data,
  doi:10.17632/h5pcn99zw4.5, CC BY 4.0), but its files could not be downloaded (HTTP 403).
  The gas sensor data of UCI enter as a table of features, not as raw signals.
- **GC-IMS**: the raw data of Zenodo 7941230 ran through the software before
  (`docs/VALIDATION.md`, section 4.1), without a target to compare with.
- **Neural network, imputation, clinical variables, room air, internal standard and the
  descriptive steps**: no public data set with a known solution was at hand.
- **NIST NoInt1** asks for a regression without intercept; no step of breathlab fits one.
  **NIST SmLs03, 06 and 09** hold 18009 values each; their distance matrix needs 2.6 GB.

## 7. Data and licences

Only the targets are part of the repository, never the data. NIST publishes its reference
data for the testing of software without stating a licence; they are downloaded from there
and not passed on.

<!-- begin data -->
| Data | Licence | Source |
|---|---|---|
| NIST StRD Analysis of Variance datasets SiRstv, AtmWtAg, SmLs01, 02, 04, 05, 07, 08 | public information (nist.gov), no licence stated | NIST Statistical Reference Datasets, https://www.itl.nist.gov/div898/strd/ |
| NIST StRD Linear Least Squares datasets Norris, Pontius, Longley, Wampler1, Filip | public information (nist.gov), no licence stated | NIST Statistical Reference Datasets, https://www.itl.nist.gov/div898/strd/ |
| NIST StRD Univariate dataset (Lottery) | public information (nist.gov), no licence stated | NIST Statistical Reference Datasets, https://www.itl.nist.gov/div898/strd/ |
| Breast Cancer Wisconsin (Diagnostic) | CC BY 4.0 | Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B. |
| Connectionist Bench (Sonar, Mines vs. Rocks) | CC BY 4.0 | Sejnowski, T. & Gorman, R. (1988). Connectionist Bench (Sonar, Mines vs. Rocks) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5T01Q. |
| Gas Sensor Array Drift Dataset | CC BY 4.0 | Vergara, A. (2012). Gas Sensor Array Drift Dataset [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RP6W. |
| sacurine (ropls 1.38.0, Bioconductor 3.20) | CeCILL | Thevenot et al. 2015, J Proteome Res 14:3322 (data of the Bioconductor package ropls) |
| ko15.CDF, wt15.CDF (faahKO 1.46.0, Bioconductor 3.20) | LGPL | Saghatelian et al. 2004, Biochemistry 43:14332 (Bioconductor package faahKO) |
| Four mzML files (msdata 0.46.0, Bioconductor 3.20) | GPL (>= 2) | Bioconductor package msdata |
| RECETOX RIAssigner v0.6.1: test data (alkanes, two peak tables with retention indices) | MIT | Hecht et al. 2022, J Open Source Softw 7:4337 |
| Example of epi.tests (epiR 3.0.3, CRAN) | GPL (>= 2) | CRAN package epiR, example of epi.tests |
| PyMassSpec example data, GC-MS run gc01_0812_066 (ANDI-MS netCDF) | GPL-2.0 | PyMassSpec, https://github.com/PyMassSpec/PyMassSpec; documented values: https://pymassspec.readthedocs.io, Reading ANDI GC-MS data |
| R datasets: airquality, iris, PlantGrowth, sleep, HairEyeColor | part of R 4.4.2 (GPL-2 or GPL-3) | help pages of the package, with the original sources |
| Examples of the R help pages: depression scale, permeability, rounding first base (Hollander & Wolfe 1973), approval ratings (Agresti 1990), convictions of twins (Fisher 1935) | part of R 4.4.2 (GPL-2 or GPL-3) | wilcox.test, friedman.test, mcnemar.test, fisher.test |
| aSAH (pROC 1.18.5) | GPL-3 or later | Turck et al. 2010, Intensive Care Med 36:107 |
| dune, varespec (vegan 2.6-10) | GPL-2 | Jongman et al. 1987, Data Analysis in Community and Landscape Ecology; Väre et al. 1995, J Veg Sci 6:523 |
| sleepstudy, Dyestuff, Dyestuff2 (lme4 1.1-36) | GPL-2 or later | Belenky et al. 2003, J Sleep Res 12:1; Davies & Goldsmith 1972; Box & Tiao 1973 |
| Orthodont (nlme 3.1-166) | GPL-2 or later | Potthoff & Roy 1964, Biometrika 51:313 |
| Khan (ISLR2 1.3-2) | GPL-2 | Khan et al. 2001, Nat Med 7:673 |
| golub (multtest 2.62.0) | LGPL | Golub et al. 1999, Science 286:531; Dudoit et al. 2002, JASA 97:77 |
| gasoline, yarn (pls 2.8-5) | GPL-2 | Kalivas 1997, Chemom Intell Lab Syst 37:255; Swierenga et al. 1999, Chemom Intell Lab Syst 49:1 |
| df_binary (dcurves 0.5.0) | MIT | simulated data of the package |
| MTBLS79 as distributed with pmp 1.18.0 | GPL-3 | Kirwan et al. 2014, Sci Data 1:140012 |
| gaschrom (ptw 1.9-16) | GPL-2 or later | Eilers 2004, Anal Chem 76:404 |
| Example of ci.spear (statpsych 1.7.0) | GPL-3 | Bonett & Wright 2000, Psychometrika 65:23 |
<!-- end data -->

## 8. Repeat

<!-- begin versions -->
R version 4.4.2 (2024-10-31), vegan 2.6.10, pROC 1.18.5, lme4 1.1.36, lmerTest 3.1.3, limma 3.62.2, pamr 1.57, pls 2.8.5, dcurves 0.5.0, stabm 1.2.2, pmp 1.18.0, ptw 1.9.16, MetaboCoreUtils 1.14.0, irr 0.84.1, dunn.test 1.3.6, ISLR2 1.3.2, multtest 2.62.0.
<!-- end versions -->

The data go to `~/data/breathlab/benchmarks/` (or `BREATHLAB_BENCHMARKS`).

```bash
cd scripts/benchmarks/public
uv run python fetch.py                                    # data, with checksums
podman build -t breathlab-reference-public .              # R
R="podman run --rm --network none -v $HOME/data/breathlab/benchmarks:/data \
   -v $PWD:/scripts:ro breathlab-reference-public Rscript"
$R /scripts/reference.R /data                             # targets of the functions
uv run python -I reference_readers.py ~/data/breathlab/benchmarks
uv run python compare.py collect && uv run python compare.py run

uv run python runs.py prepare                             # whole runs
uv run python reference_cv.py && $R /scripts/reference_runs.R /data
uv run python runs.py run && uv run python runs.py compare && uv run python runs.py falsify

uv run python simulate.py && uv run python auc_interval.py  # simulations
uv run python report_tables.py                            # the tables of this page
```

`tests/test_reference_public.py` repeats the comparisons of the single functions in the test
suite. Without the data they are skipped. Known deviations are marked as expected failures:
as soon as one is corrected, the test reports it.

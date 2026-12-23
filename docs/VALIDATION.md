# Validation dossier (dev log M24)

What was checked in breathlab, against what, with which result and which tolerance -
and what was not checked, and why. State of 2026-11-27 (branch `m24-validation-dossier`).
Every check is repeatable with the command given; none uses unpublished study data.
Added on 2026-12-23: the results of breathlab on public data sets with certified, published
or independently computed solutions, with the limitations found, in
`docs/VALIDATION_PUBLIC_DATA.md`.

## 1. Sources (citation audit)

Every source the code or the docs cite was looked up; a source counts as verified only
when its record names the method (or its abstract states the claim). Result, the two
corrected references and the sources still marked *unverified*: `docs/CITATION_AUDIT.md`.
No default, threshold or computation depended on the audit.

## 2. Reference values

### 2.1 Published worked examples and independent Python implementations (M24 A)

`tests/test_reference_values.py` and earlier tests: ICC on the example of Shrout & Fleiss
(1979), Bland-Altman bias and limits on the PEFR data of Bland & Altman (1986), the
Wilson interval (statsmodels), Cramér's V (scipy), the McNemar mid-p (statsmodels),
Hodges-Lehmann estimates, Hedges' g, the AUC with ties (Mann-Whitney U), the mixed model
against statsmodels REML. Details: `docs/CITATION_AUDIT.md`, section "Reference values".

### 2.2 R (M24 B)

R 4.4.2 in a container (`scripts/reference_r/Containerfile`; rocker image with the dated
CRAN snapshot of that release) computed reference numbers once from synthetic inputs
(`scripts/reference_r/make_inputs.py` -> `tests/fixtures/reference_r/`);
`tests/test_reference_r.py` compares breathlab with them (no R needed for the tests).

| Computation (breathlab) | R reference | Agreement (relative) |
|---|---|---|
| DeLong variance and 95 % interval of the AUC, with ties (`ml/evaluate`) | pROC 1.18.5 `var`, `ci.auc` | 1e-9 |
| Paired DeLong test: p and interval of the difference | pROC `roc.test(paired = TRUE)` | 1e-9 |
| Linear mixed model, unbalanced repeated measurements: estimates, SE, variance components (`stats/mixed`) | lmerTest 3.1.3 / lme4 1.1.36, REML | 1e-6 (both find the REML optimum numerically) |
| Satterthwaite degrees of freedom and p of every coefficient; joint F test | lmerTest `summary`, `contest(joint = TRUE)` | 1e-4 in df (both use numerical derivatives; observed 1e-5) |
| PERMANOVA pseudo-F and R2, Euclidean and Bray-Curtis (`stats/multivariate`) | vegan 2.6.10 `adonis2` | 1e-9 |
| PERMDISP distances to the centroids and F | vegan `betadisper(type = "centroid")`, `anova` | 1e-9 |
| ICC(A,1) and ICC(C,1) with intervals (`qc/replicates`) | irr 0.84.1 `icc` | 1e-9 |
| Hodges-Lehmann shift and interval, two samples and paired (`stats/tests`) | `wilcox.test(conf.int = TRUE, exact = TRUE)` | 1e-12 (samples without ties) |
| Calibration-in-the-large, intercept and slope (`ml/evaluate`) | `glm(binomial)` with offset / with logit | 1e-7 |

Nothing in breathlab had to change. Repeat: `podman build -t breathlab-reference-r
scripts/reference_r`, then `podman run --rm -v "$PWD":/work:Z -w /work
breathlab-reference-r Rscript scripts/reference_r/reference.R`.

Not covered: the Bonett-Wright interval (no implementation used as reference); the
F-test rule for a direction with at most 2 degrees of freedom (marked NEW in
`stats/mixed.py`; the test data did not reach it); permutation p-values (they depend on
the random permutations; their formula is tested on its own).

## 3. Reproducibility (M24 C)

- **The same run again**: `breathlab rerun RUN` repeats a run without cache and compares
  every result table by SHA-256; a quick check of an eNose study repeated is identical
  (`tests/test_rerun.py`).
- **Number of worker processes**: cross-validation and permutation test with 1 or 4
  workers give identical result tables (`tests/test_reproducibility.py`); the per-run
  GC-MS steps with 1 or 3 workers too (`tests/test_parallel_runs.py`); the benchmark of
  M23 D found every table identical with 12 workers (`scripts/bench.py --compare`).
- **Other operating systems**: the CI workflow (`.github/workflows/ci.yml`) runs the
  tests on Linux (Python 3.12-3.14), Windows and macOS (Python 3.12). First run
  (2026-11-27): Linux green; Windows and macOS failed in 5 of 857 tests. The causes
  were three test problems (files read without an encoding, which Windows then reads
  as cp1252; `Path.home()` follows `USERPROFILE` on Windows) and one real UI bug
  (macOS): packages ticked in "Additional analyses" were lost when facts read later
  redrew the card. All are fixed, with a regression test for the UI bug; the second
  run was green on all platforms, and since then a failure on Windows or macOS fails
  the workflow.

## 4. Public benchmarks (M24 D)

Real files of openly licensed public datasets, kept
under `~/data/breathlab/benchmarks/`, never in the repository; only aggregate numbers
are reported here.

### 4.1 GC-IMS of urine, colorectal cancer vs control (Zenodo 7941230)

Oller-Moreno S, Mallafré-Muro C, Fernández L, et al. Zenodo 2023,
doi:10.5281/zenodo.7941230, CC-BY-4.0. 56 urine samples of 29 persons (15 colorectal
cancer, 14 controls), G.A.S. `.mea` files of about 45 MB, plus analytical standards and
annotated reference peaks. Script: `scripts/benchmarks/zenodo_7941230.py`.

Settings (`scripts/benchmarks/zenodo_7941230.py`, from the published reference peaks and
the reactant ion peak): template `standard_gcims`; drift time relative to the RIP; crop to
retention 30-800 s and relative drift time 1.05-1.8; Savitzky-Golay smoothing 11/2; a
grid of 10 s x 0.025 cells (2310 features); random forest in nested cross-validation
(5 outer folds x 20 repeats, 5 inner folds, grouped by person); permutation test with
the tuned settings fixed, 199 permutations.

| Check | Result |
|---|---|
| Format detection of the `.mea` files | confidence 1.0, all 56 files |
| Reading (byte order, header keys, size) | 56 of 56 read; 5074 spectra x 4500 drift points per file (about 45 MB, more than the 25 MB assumed in M21); little-endian confirmed by plausible values; 26 s for all files |
| Reactant ion peak | median 7.783 ms, range 7.727-7.840 ms over 56 runs |
| Persons and groups from the dataset's annotations | 29 persons (15 cancer / 14 control), 56 samples (29 / 27), at most 2 per person - as the dataset's README states |
| Quick check (`template:smoke`) | 66 s, peak memory 0.6 GB |
| Full analysis | 64 min (nested CV 52 min, permutation test 12 min), peak memory 323 MB, 215 MB per worker |
| Discrimination | pooled out-of-fold AUC 0.44 (95 % CI 0.23-0.66, person bootstrap; DeLong 0.22-0.66); permutation p = 0.71 |
| Descriptive | PERMANOVA R2 0.028, p = 0.72; PERMDISP p = 0.94 |

What this shows: breathlab reads real G.A.S. `.mea` files and runs the whole GC-IMS path
on them within the expected time and memory. It does **not** validate discrimination:
with 29 persons and a coarse grid without peak picking, this analysis finds no
separation of the groups (the interval includes 0.5). Found and fixed on the way:
`breathlab import` stopped with an error when no file name matched a layout
(`cohort/assign.py`; test in `tests/test_cohorts.py`).

Repeat: download the record to `~/data/breathlab/benchmarks/zenodo-7941230/`, then
`uv run python scripts/benchmarks/zenodo_7941230.py prepare` and
`uv run python scripts/benchmarks/zenodo_7941230.py run [--full]`.

### 4.2 Not used

MetaboLights MTBLS497 (TD-GC-MS of bacterial headspace, ANDI files): its licence is the
EMBL-EBI Terms of Use, not an open licence. Since 2026-12-23 the ANDI and mzML readers are
checked on other public files (`docs/VALIDATION_PUBLIC_DATA.md`, section 3.7).

## 5. Not checked, and why

- Study data: no files and no results of a study are part of this repository.
- Screen-reader output and focus order in a real browser (usability round U5).
- Windows and macOS (section 3).

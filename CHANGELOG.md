# Changelog

All notable changes are listed here. Versions follow semantic versioning from 1.0 on;
before that every 0.x release may change the config format (configs carry a
`schema_version` and are migrated when they are read).

## 0.3.0

- Validation on public data: results of breathlab on data sets with certified, published or
  independently computed solutions (NIST, R packages, UCI), whole runs, simulations and the
  limitations that remain (`docs/VALIDATION_PUBLIC_DATA.md`). The comparisons are repeatable
  (`scripts/benchmarks/public/`) and part of the tests when the data are on the computer.

### Results that change

The comparison with public data found errors in 0.2.0. These steps give other numbers now;
their results are computed again at the next run.

- `explain.adjusted`: features without variance (constant ones) stay in the common prior, as
  in limma. One constant feature used to change the moderated p-values of all features.
- `model.nsc` (nearest shrunken centroids): the standard error of the centroid distance is
  `sqrt(1/n_k - 1/n)` (Tibshirani et al. 2003), not with a plus sign. The shrinkage and the
  selected features change. **A frozen model of this kind keeps the old numbers: freeze it
  again.**
- `eval.auc` with three or more classes and `eval.regression`: the person bootstrap gives
  intervals. For a continuous outcome they were missing; for several classes only
  resamples with exactly two classes were used, so they were missing or wrong. The
  regression table says how many resamples were used.
- `features.room_air`: with empty cells in the feature table all criteria use the complete
  pairs of a feature. A missing value used to count against it, and clear breath features
  could be dropped. Features with fewer complete pairs than `min_pairs` are reported as not
  assessable. Without empty cells the result is the same.
- `explain.univariate` and `explain.within`: the interval of the shift (Hodges-Lehmann) uses
  the exact ranks when a group (or the number of pairs) is below 50, as R does. The normal
  approximation gave a slightly too narrow 95 % interval for some group sizes. In very small
  groups the interval is wider than necessary (5 and 5 persons: 96.8 % instead of 95 %).
- `explain.mixed`: values far away from zero (compared with their spread) no longer disturb
  the variance estimate; the values are centred before the fit.
- ANDI-MS files (`.cdf`) whose number of points per scan does not fit the start of the scans:
  each scan ends where the next one starts, with a warning. Points used to be counted twice.
  Cached ANDI-MS signals are read once more after the update.
- `eval.permutation`: a permutation that equals the observed value except for rounding counts
  as a tie, as in `describe.permanova`. In the examples checked p rose by about 1 % of its
  value.
- `gcms.align` and `ims.align`: the warp is fitted degree by degree. Fitted at once, the
  quadratic warp could end worse than the linear one. The log gives the correlation with the
  reference before and after.
- Threshold rule `min_sensitivity` (`model.nested_cv`, `compare.models`, `model.freeze`,
  `eval.internal_external`): with tied scores the threshold with the fewest false alarms is
  found; it could be missed before. Without ties nothing changes. `youden` always gives a
  finite threshold. A note says when the scores do not separate the groups at the threshold.
- DeLong interval of the AUC and of Cliff's delta (`eval.auc`, `eval.validation`,
  `explain.univariate`, `describe.groups`): computed on the logit scale. The plain interval is
  too narrow in small groups or with an AUC near 1 (simulation in the validation report). The
  old one: `interval: wald`.
- An AUC of exactly 1 or 0 has no confidence interval any more: the DeLong and the bootstrap
  interval had the width 0 there, which looks like certainty. The summary says so.
- `ms.bin` and `ms.aggregate`: an m/z value exactly on a bin edge always falls into the bin
  that starts there. By rounding some values fell into the bin below.
- `explain.univariate` with `parametric: true`: a feature without variance within both groups
  has no Welch p-value (it was 0). `describe.groups`: a variable without any data in one group
  is not tested and shown as "no data" (it was "0 (nan%)" with p = 1).
- `eval.classification` has the parameter `level` for the intervals (95 % as before), and
  `eval.validation` uses its `level` for sensitivity and specificity as well.

## 0.2.0

- Version check: at every start breathlab asks GitHub for the latest version and shows a
  notice on the start page when there is a newer one, with links to the changes and to
  the update instructions. Nothing about you or your data is sent and nothing is
  installed. Switch it off on the help page or with `breathlab version-check --off`;
  `breathlab version-check` looks by hand.

## 0.1.0 (first public version)

- Job life cycle: closing breathlab stops its jobs; "Keep running after closing";
  "Continue" reuses finished steps.
- File formats: detection by content, signal kinds, format descriptions (`.nos` ships as
  one), the format assistant and `breathlab formats`.
- `.nos` files are read by the shipped description `nos.yaml`; the coded reader is gone
  (same values, checked on synthetic files and by comparison with the coded reader). Cached `.nos` signals are read once
  more after the update.
- Feature tables (CSV / XLSX, mzTab-M, mwTab), mzXML, `features.export`.
- Apache-2.0 licence, config `schema_version`.
- Study design: comparisons state their outcome (two groups, several classes, a
  continuous value) and design (independent, paired, repeated, crossover); the data are
  checked against the design, steps state what they handle, the report describes the
  design, `explain.mixed` adjusts crossovers for the period.
- Internal-external cross-validation (`eval.internal_external`); "Freeze this model"
  and "Validate this model" on the Results page.
- Statistics: mixed models with Satterthwaite degrees of freedom (own REML fit) and
  group x time; `explain.within` (Wilcoxon / Friedman), `explain.adjusted` (covariates,
  moderated t), `explain.correlation` (continuous outcome), `qc.balance` and a balance
  table in every report; intervals for Cliff's delta and the Hodges-Lehmann shift,
  optional Hedges' g / Welch and equivalence tests; likelihood ratios; McNemar mid-p;
  `breathlab size auc`.
- Models: shrinkage LDA, nearest shrunken centroids, regression models (elastic net,
  PLS, random forest); several classes (Hand & Till AUC, confusion matrix) and
  continuous outcomes (R², calibration) in the nested CV; stability of the selected
  features (Nogueira et al.); optional sigmoid calibration; model card in the frozen
  package.
- Data fusion: clinical fields as a feature block (`features.clinical`), joining
  blocks on the same rows or on person and time point (`features.join`), the net-benefit
  difference at chosen thresholds in `compare.models`.
- Figure styles: a finished run's figures can be drawn again in another style (type
  size, lines, markers, grid, colours, size, resolution, PNG / SVG / PDF; presets
  report, paper, poster, slide) without computing anything again - "Adjust figures" on
  the Results page, `breathlab figures list / restyle`, config section `figures:`. A
  style goes into `<run>/figures/<name>/`; the run stays as it is.
- A step taken from the cache now writes its figure into the new run (it pointed to the
  earlier run's file); long titles of small-multiple figures wrap instead of being cut.
- Reference register (`breathlab.references`): every source once, with DOI and a
  status; every step names its evidence by key or is marked as data handling. The
  reference list of a run has one entry per source with its DOI; sources are marked
  "[unverified]" in one way. Second citation audit (`docs/CITATION_AUDIT.md`).
- Every default value says where it comes from (a source, a convention, a technical or
  display value, or a choice of breathlab without a source): in the parameter help, on the settings form and in the method handbook. Every
  parameter has a description.
- Removed: `model.plsda` (a config that names it is told so and what to use instead).
  `features.pqn_in_fold` has its own parameter (`integral_first`); it accepted and
  ignored `method` before.
- A step taken from the cache brings the files it wrote next to its tables (e.g.
  `curves.csv`) into the new run; the curve explorer works in such runs.
- A config can name a saved pipeline template (`template:<name>`); plugin modules
  under development are loaded from `BREATHLAB_PLUGINS`. `examples/demo.yaml` is gone
  (`breathlab demo` makes the demo project).
- Data profile: `breathlab profile <config>` prints what breathlab knows about the data
  of a project (kinds, files, persons, repeats, timepoints, the main comparison; counts
  only) and stores it next to the config.
- Formats: learning is offered for text files only (it failed for XML, HDF5 and xlsx);
  a project's own formats are recognised on a computer without them. The confirmed
  reading of the file names and what raw sensor values are, are remembered per format
  and proposed to the next project.
- Formats can be learned from workbooks (xlsx): the sheet that holds the sensor curves
  is found and read like a text table.
- Values without a published source (choices of breathlab) are marked as the user's to give: `breathlab validate` lists the ones left at their
  default, every report names them in its methods text. The 5 folds and
  the number of trees have sources now.
- `breathlab plan <config>`: the proposal of an analysis for the project's data - each
  decision proposed (with reason and source), asked or answered - and the checks before
  the start; answers and passed warnings are recorded in the config and printed in the
  report.
- New surface: four screens - Data, Plan, Run, Results - and an expert area (steps and
  graph, sources, comparisons, signals, YAML). The Plan screen shows the proposal with
  reasons and sources, asks what no source decides, checks the plan against the data
  and starts. A new project no longer gets analysis choices silently. Removed: the
  file-name pattern builder, the layout editor and the folder-fields dialog (layouts can
  still be written in YAML). Old addresses lead to the new screens.
- `breathlab-app`: breathlab in its own window (extra `app`) or the browser, on a free
  port; `scripts/build_app.py` builds a package that needs no Python (Linux checked).
  The first start greets once.
- `docs/DESIGN.md` holds the valid design; the build history is kept in a development log outside this repository.

## Internal versions before 0.1.0

- Readers for mzML and `.nos`, metadata and cohorts, MS and
  eNose preprocessing, nested subject-grouped cross-validation, statistics and QC steps,
  report, local user interface, pipeline editor, frozen-model validation.

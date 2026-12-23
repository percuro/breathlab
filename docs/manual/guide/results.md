# Reading the results

The results page shows the newest run first; the run list holds every earlier one.

**Headline** - one sentence per comparison: how well breath separated the groups in
persons the model never saw, as the AUC with its 95 % interval, and what that means for
100 persons of each group.

**Evidence** - the checks behind the headline and their warnings: a small or unbalanced
data set, a device or date that alone separates the groups, a permutation test in its
fast mode, a calibration slope that cannot be estimated. Read the warnings before the
numbers.

**Data**, **Quality control**, **Further analyses** - what the run also computed: the
data overview, QC samples (their limits are conventions of biofluid metabolomics, not
validated for breath), the additional analyses.

Every number and figure has a **"?"**: what it means, how it was computed, the source -
the same texts as in [The numbers and figures explained](../generated/explanations.md).

## The actions of a run

The buttons above a run are grouped: **Report** (the PDF; the report itself opens with
its own button, the figures with **Adjust figures**), **Repeat** (run again, check
reproducibility, copy and change), **Compare and validate** (compare with another run,
add models, freeze or validate the model) and **Run**:

- **Name and note ...** - your own name for the run (shown in the run list) and a note;
  stored in the run folder as `label.json`, the record of what ran stays unchanged.
- **Archive** - hides the run from the list; **Show archived runs** brings it back.
- **Open folder**, **Copy the folder path** - the run folder on this computer.
- **Delete ...** - removes the run folder after a question; not while its analysis
  runs. The cache stays, so the same analysis computes quickly again.

The run's facts show when it was made, how long it took on how many cores, and which
locked plan version it followed (or that it deviates, or that no plan was locked);
**Time per step** lists where the time went.

**Details: all tables** - every result table, filtered by its title if you type in the
filter, each with **copy** (tab-separated, pastes into a spreadsheet) and **download as
CSV**. `breathlab results RUN --grep TEXT` gives the same tables on the command line.

## The report and its files

A run folder (under the data home) holds `shareable/` - the report (HTML; PDF on
request), the result tables as CSV, `results.json`, a draft methods text and the
references - and `private/`, everything that names a sample or a person. Share only
`shareable/`.

## Comparing and repeating runs

- **Compare with ...** shows what differs between two runs: settings and key results.
  It lists the runs of the open project first, then the runs of other projects in the
  same results folder (named with their project), e.g. an earlier round of the study.
- **Run again** repeats a run with exactly its settings into a new run folder; steps
  that did not change come from the cache.
- **Check reproducibility** repeats the run without the cache. When the job is done,
  the original and the repetition both say whether every result table is identical, or
  how many differ and which, whether the input files are the same and which versions
  changed.
- `breathlab rerun RUN` does the same on the command line (exit code 0 identical, 3
  different); with `--queue` it runs as a job, and the run's page shows the answer.

## Adding models to a finished analysis

**Add models ...** fits further models on a finished run - the comparison models of
*Other models* (random forest or elastic net, shrinkage LDA, nearest shrunken centroids,
SVM) and the CNN - without computing the rest again. It starts a new run with the
finished run's own settings (not the project's current plan, which stays as it is) and
the chosen models. They use the same outer folds as the primary model and are compared
with it on the same rows. Every other step comes from the cache, also on a later day.

The models were chosen after the results were seen, so the report says so: the model
comparison marks them *added later*, and the methods text names them as not
pre-specified (exploratory). The primary model and the headline do not change. The two
runs name each other on this page.

The CNN can be added only to a run that models the raw sensor curves, and only when
PyTorch is installed (`uv sync --extra deep`, or `scripts/install_linux.sh --deep`).
On the command line: `breathlab extend RUN` lists what can be added,
`breathlab extend RUN --models cnn,svm` runs it (`--queue` as a job).

## Changing how the figures look

The figures of a finished run can be drawn again in another style - type size, line
width, marker size, grid lines, colours, size, resolution and file format - without
computing anything again. Every figure keeps what it is drawn from in the run's
`private/` folder (most of it is per sample); only the drawn figure is shareable.

- **Adjust figures** on the results page: choose a preset (*Report* is the look of the
  report, *Paper* 8 pt and 600 dpi with the single figures about one journal column
  wide, *Poster*, *Slide*), change single values, look at the live preview of any figure
  and save the style under a name. Larger type usually needs a larger figure (*Figure
  size* or *Width* / *Height* in mm).
- **Figure style** then shows the page's figures in a saved style; **Download figures
  (ZIP)** gives the style's folder.
- On the command line:

  ```console
  breathlab figures list RUN
  breathlab figures restyle RUN --name paper --preset paper --format pdf --report
  breathlab figures restyle RUN --name poster --font-size 18 --scale 1.5 --palette grey
  ```

A style goes into its own folder, `RUN/figures/<name>/` (the figures by step, as in
`shareable/`, and `style.json` with the settings). The run itself - `shareable/`, the
report, the manifest - stays as it is. With `--report` (or *Also the report with these
figures*) the folder also holds the report with the style's figures, with `--pdf` as PDF.

The section `figures:` of a run config sets the style of new runs (the same fields as
`style.json`, see [the configuration](../generated/config.md)). It changes no result, and
a step taken from the cache draws its figure again in the new run's style.

Runs made before breathlab stored the drawing data have none: their figures stay as
they are until the analysis runs again.

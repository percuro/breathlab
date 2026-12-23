# Setting up an analysis

An analysis is one project file (YAML). The user interface writes it for you; everything
it shows is also in that file, so a colleague can repeat the analysis from the file
alone. breathlab has four screens - **Data**, **Plan**, **Run**, **Results** - and an
**Expert area**.

## Data: did breathlab understand your data?

Choose the folder with your measurement files. breathlab looks at every file, recognises
the format (eNose `.nos`, mzML / mzXML, ANDI-MS `.cdf`, G.A.S. `.mea`, feature tables)
and proposes a project template. A format it does not know - a table of sensor curves in
a text file or in a sheet of an Excel workbook - can be taught with the **format
assistant**; it is saved as a description, not as code, and reused for the next project
with files of that format.

The Data screen then shows what breathlab understood (kind of data, measurements,
persons, repeats, timepoints, reference samples) and two cards:

**Files** - what breathlab reads from the file names: person, replicate, timepoint. You
check the reading once; nothing is guessed silently. Once confirmed, the reading is
remembered for the format and proposed to your next project. Reference samples (QC,
blank, room air) get their role here.

**Comparison** - which groups are compared: two folders, or groups from a label table
(Expert area, *Comparisons*).

The **data check** shows how the groups are spread over devices, dates and recording
lengths - the cheapest place to find a confounder. `uv run breathlab profile
config.yaml` prints the same summary (counts only).

## Plan: is this the right analysis?

The Plan screen lists the decisions of the analysis, each with its status:

- **proposal** - breathlab proposes a value and says why: from your data (e.g. no person
  is in both groups: independent groups) or with a published source (e.g. the elastic
  net: penalised regression is as accurate as machine learning with few persons);
- **to answer** - your data cannot tell and no source decides it: which timepoints are
  compared, whether eNose data are used as curves or as summary features, how thorough
  the run is, what raw sensor values are;
- **set** - you have answered it, or the project states it (an older project, a change
  in the expert area); a proposal that differs is shown next to it and **Take all
  proposals** leaves your value alone.

A proposal is in use when its card is marked. The model is the exception in a new
project: the project starts with the random forest of its template, so the model
question reads *to answer*, names the proposal and says "Not taken yet: the project
still uses Random forest" until you take the proposal or choose a model yourself. The
analysis does not start before that.

**Comparisons** - where no source settles a question (how the data are used, how repeat
measurements are used, which seconds of the recordings), the other options can be
ticked **Compare** next to their cards once the question is answered. Your answer stays
the primary analysis; each ticked option runs as an analysis of its own next to it, starts
with it, and appears beside it in the summary on the results page. None is picked
afterwards, and there is no test across them. A value without a published source can be
compared with further values (**Also compute with**). At the model question, **Compare
with other models** fits the chosen models on the same persons and compares them paired
with the primary model. Comparisons cost time: each one is a further analysis (each
model a further cross-validation). The design, what raw values are, the timepoints, the
number of folds and how thorough are not offered: they are facts of the study or ask
another question. When the plan was changed in the expert area, a comparison is not
built (it would undo those changes) and is listed as an open point.

**Values without a published source** - numbers that no source gives (the repeats of
the cross-validation, the bootstrap resamples, the permutations, tuning grids, the
values of the MS window detection). Give your own, or take the default of
breathlab with its button; the report names every one of them. **Take all proposals**
takes what breathlab proposes with a reason - never a value without a source.

**Further analyses** - further questions the same data can answer, each optional and
each saying what it adds to the run time: other models, calibration, decision curve,
effect sizes, adjusted models, within-person tests, mixed models, balance of devices
and batches, added value over clinical data, internal-external validation, QC samples,
GC-MS library candidates, export of the features. **More settings** holds the settings
of the cross-validation and the model and the [sensitivity variants](sensitivity.md).

**Checks before the start** - does the plan fit the data? A check that blocks (the plan
reads another kind of data, a group has fewer persons than test folds, persons in both
groups of an independent comparison) names the decision that fixes it. A warning (the
device or the date alone separates the groups) can be passed with a short reason; the
report prints it.

**Start analysis** is refused while a decision is open, a check blocks or a comparison
could not be built; the open points are then listed by name at the top, each a jump to
its place (before the first click each section shows its own status). The same
proposal on the command line: `uv run breathlab plan config.yaml` (`--accept` takes the
proposals, `--set key=value` answers, `--pass key=reason` passes a warning).

## Locking the plan

**Lock the plan** (optional) stores the current settings as the pre-specified plan.
Later changes are allowed; they create a new version, and every report says whether the
run follows the newest one.

## Run and Results

**Run** follows the jobs of the project: the steps done of all, what the running step
counts (folds, permutations, bootstrap resamples, training epochs of the network), the
time spent and the time left, cancel, and a plain explanation when one fails. A waiting
job says its place in the queue. A failed job can be started again with **Try again**
once the cause is fixed (the steps that were finished come from the cache). The list can
show the open project only, and **Remove finished entries** clears it (results and run
folders stay). **Results** shows the runs of the open project; see
[Reading the results](results.md).

**How long will it take?** Next to **Start analysis** the Plan screen gives the expected
duration. It comes from the steps the cache already holds and from the project's earlier
runs - the quick check gives the first estimate - scaled by the work (folds, model fits,
trees, epochs) and the cores; steps without an earlier run are named, and the estimate
then says "at least". It is a rough guide, and the Run screen corrects it from the
progress of the running step.

## Expert area

The same analysis as **Steps and graph** (the pipeline as a list or a graph, with every
step's parameters; add, remove and connect steps; the compiler refuses an edit that
would break the leakage rules; **Undo** / **Redo**), **Sources** (folders, formats,
fixed values), **Comparisons** (label tables, cohorts, contrasts), **Signals** (the
raw signals, MS windows) and **YAML**. Changes here are deviations from the proposal;
the report names the decisions of the plan. The steps are described in the
[method handbook](../generated/methods.md).

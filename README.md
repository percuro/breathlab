# breathlab

Analysis of exhaled-breath data - electronic nose, real-time MS, GC-MS, GC-IMS and ready
feature tables - from the measurement files to a report you can defend. breathlab first
understands the data (formats are recognised or learned), then proposes the analysis
with reasons and sources and asks what no source decides; every result names its
evidence. One YAML config fully defines a run; the user interface (NiceGUI, in its own
window or the browser) writes it and starts the jobs.

**Status:** before 1.0 (0.1). The engine (pipeline of registered steps,
leakage rules, nested person-grouped cross-validation, report with methods text,
TRIPOD+AI and RO-Crate), the reference register of every source, the data profile, the
proposal of the analysis and the four screens are built; see
[`docs/DESIGN.md`](docs/DESIGN.md) for the design and the milestone plan and
[`CHANGELOG.md`](CHANGELOG.md) for what changed.

## Data protection

- This repository contains **code and synthetic test data only**. A pre-commit
  guard (`scripts/check_no_data.py`) refuses measurement files, data tables and
  anything inside `data/`, `runs/`, `private/` or `.data/`.
- Study data and run outputs live **outside synced folders**, by default under
  `~/data/breathlab/` (`studies/`, `runs/`); `.data` in the project folder is a
  git-ignored symlink to it.
- v1 runs locally only (bound to `127.0.0.1`, no telemetry). Its only network
  request asks GitHub for the latest version at the start; it sends nothing about you
  or your data and can be switched off (`breathlab version-check --off`). Outputs that name individual samples go to `private/` only.

## Install on Linux (use)

```bash
scripts/install_linux.sh              # breathlab + menu entry (window and PDF reports)
scripts/install_linux.sh --deep       # also PyTorch for the CNN
scripts/install_linux.sh --uninstall  # remove it again (the data stay)
```

The program gets its own environment with the package versions of `uv.lock`; update it
with `git pull` and the script again. Details: `docs/manual/install.md`.

## Setup (development)

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                      # create the environment from uv.lock
uv run pre-commit install    # enable the commit hooks (data guard, ruff)
uv run pytest                # run the tests
uv run breathlab --version
```

Python `>=3.12`; development defaults to 3.12 (`.python-version`).

## Getting started (user interface)

```bash
uv run breathlab-app               # own window with `uv sync --extra app`, else the browser
uv run breathlab ui --no-browser   # or: open http://127.0.0.1:8080 yourself
```

Four screens: **Data** (choose the folder; breathlab recognises the format, reads the
file names and shows what it understood, the groups and a data check), **Plan** (the
proposal of the analysis - each decision with its reason and sources; what no source
decides is asked; checks before the start), **Run** and **Results**. The **Expert area**
holds the same analysis as steps and graph, sources, comparisons, signals and YAML.

## Usage (command line)

```bash
breathlab ui config.yaml                       # local user interface (127.0.0.1:8080)
breathlab demo --run                           # synthetic demo project and its quick check
breathlab validate config.yaml                 # check config + pipeline
breathlab profile config.yaml                  # what breathlab understood of the data (counts)
breathlab plan config.yaml                     # the proposal of the analysis, with reasons
breathlab import config.yaml                   # preview measurement table (counts only)
breathlab inspect file1.nos file2.mzML         # file structure, no values or names
breathlab results <run folder>                 # result tables of a run (aggregates)
breathlab sensitivity run config.yaml           # primary analysis + pre-specified variants (dev log M27)
breathlab pipeline show config.yaml            # pipeline graph (Mermaid)
breathlab pipeline steps                       # registered step types
breathlab run config.yaml                      # run now
breathlab run config.yaml --queue              # or queue it ...
breathlab worker                               # ... and run queued jobs
breathlab jobs list | show <id> | cancel <id>
breathlab jobs detach <id> | attach <id>       # keep a job running after closing / undo
breathlab jobs resume <id>                     # continue a stopped job (finished steps are reused)
```

### File formats

Built in: mzML / mzXML (mass spectra), Airsense PEN3 `.nos` (sensor curves) and GC-MS
runs as ANDI-MS netCDF (`.cdf`) or mzML / mzXML (readers `andi_ms`, `gcms_mzml`,
`gcms_mzxml`; pipeline `template:standard_gcms`, see dev log M20), GC-IMS runs as
G.A.S. `.mea` (reader `gas_mea`; pipeline `template:standard_gcims`, dev log M21). Any other text
export with one row per time point and one column per sensor can be **taught**: in the
UI ("Teach breathlab this format" after choosing the data folder, or "Add source" ->
"Learn a new format ...") or on the command line. The result is a *format description*
(YAML, no code) that is saved for reuse and copied into the projects that use it.

```bash
breathlab formats detect <folder>                       # what the folder holds, by content
breathlab formats infer <folder> --extension .csv --id lab -o lab.yaml   # propose a reading
breathlab formats test lab.yaml <folder> --extension .csv                # try it on all files
breathlab formats add lab.yaml                          # save it for other projects
breathlab formats list | show <name>
```

Also read: mzXML (mass spectra, older open format). **Tables of ready features** (peak
or concentration tables from MZmine, MS-DIAL, XCMS or instrument software; CSV / XLSX
with samples as rows or columns, mzTab-M, mwTab) are declared in the config:

```yaml
feature_tables:
  - id: peaks
    path: peaks.csv            # orientation: rows (default) | columns
    names: {subject_id: 'P_\d+', replicate: '[ab]'}   # read from the sample name
pipeline:
  use: template:standard_table
```

The report says that such features were computed outside breathlab. `features.export`
writes any feature matrix as Parquet / CSV with a data package description.

### Jobs

Closing breathlab (the window, "Quit", Ctrl+C, or - in the browser - no open tab for
`--stop-after-close` seconds, default 60) **stops its jobs**. A job keeps running in the
background only when it was set to: "Keep running after closing" on its card,
`breathlab jobs detach <id>` or `breathlab run --queue --detach`. A stopped job can be
continued; the steps that were finished are not computed again.

Runs are written to `~/data/breathlab/runs/` (set `BREATHLAB_HOME` to change the
data home). Unchanged pipeline steps are reused from `~/data/breathlab/cache/`.

## Intended use

breathlab is research software, **not a medical device**: it analyses study data and its
results must not be used for decisions about the care of individual patients
([`docs/INTENDED_USE.md`](docs/INTENDED_USE.md)).

## Licence

Apache License 2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Licences of the packages
breathlab depends on: `python scripts/third_party_licenses.py`. Contributions:
[`CONTRIBUTING.md`](CONTRIBUTING.md). How to cite: [`CITATION.cff`](CITATION.cff).

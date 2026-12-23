# breathlab — design

The valid design of breathlab: architecture, methods and the decisions behind them.
Defaults without a published source are labelled "choice of breathlab without a source".
"dev log" with a milestone (M, U, R + number) points to the development log, which is
not part of this repository.

## 0. Main decisions

| Topic | Decision |
|---|---|
| UI | **NiceGUI** (local web UI or native window, real file paths, async jobs), switchable English / German |
| Architecture | pure-Python core package + CLI + YAML config; the UI only edits the config and submits jobs |
| Code changes | only when backed by literature; new numbers are marked, not guessed |
| Metadata | maximally modular: filename/folder templates, field registry, label tables, cohorts and contrasts all defined in config (§3.1) |
| Analysis | **modular pipeline of registered steps** with a small, extensible standard order and a catalogue of statistical methods (§5.5) |
| Test data | **synthetic data only** in this repository (§8) |
| Precedence | **label table wins** over file header and file/folder names; only explicit manual assignments override it |
| Ambiguity | a measurement matching no or several cohorts is a **hard stop** (CLI) or a **question to the user** (UI); never a silent pick |
| Python | `>=3.12` |
| Research questions | one label table per question; **one run may cover several questions** (§3.1) |
| Label tables | **CSV is the default, XLSX accepted**; columns (key, covariates, labels) are mapped freely; the table ID must **equal** the file-name ID after the same field definition (e.g. lower-case) — no extra ID normalisation |
| Users | **local mode only** so far; a server for several people is a design (§2.1), not built |
| Licence | **Apache-2.0** |
| Raw data in 1.0 | real-time MS spectra, sensor curves, ready feature tables, **GC-MS raw data** (fixed grid + targeted integration; deconvolved peak tables are imported from MZmine / MS-DIAL) and **GC-IMS raw data** |
| Analyses in 1.0 | besides case / control: **more than two groups, continuous outcome, time courses per person, data fusion** |
| Formats | only generally recognised open formats are built in; `.nos` is a shipped *format description*; unknown formats are recognised and learned from the user |
| Jobs | closing breathlab **stops its jobs**; a job keeps running only when it was deliberately detached |
| Study data | outside the project folder, under `~/data/breathlab/` (`studies/`, `runs/`); breathlab stores only paths |

## 1. Open questions

1. Should the app also run msconvert, or expect mzML as input? Today: it expects mzML.
2. Server mode: sign-in, roles, hosting and data protection (§2.1).

## 2. Architecture

```
breathlab/
  pyproject.toml          uv, ruff, pytest, mypy (optional)
  src/breathlab/
    config/   pydantic models of a run config (YAML in/out), defaults, validation
    io/       readers behind one registry: mzml.py (pymzml/pyopenms), nos.py (PEN3);
              file discovery, file hashing (SHA-256); new formats via reader plugins
    metadata/ field registry, path/filename template compiler, extractors (path,
              header, table, manual, constant), resolver (precedence, conflicts,
              provenance, measurement_id), presets/ (example_mzml, example_nos) — §3.1
    cohort/   per-question cohort rules, ambiguity check, contrasts (within and across
              questions), matching report (matched / unmatched both ways), group IDs
    preprocess/
      ms/     tic cutoff, window detection + manual overrides, background subtraction,
              binning, normalisation (TIC, PQN), prevalence filter
      enose/  zero-point/baseline handling, curve features, sensor selection
    qc/       health.py (U3: devices, months, separation by device / date / length,
              precision helper); later: technical descriptors, drift, demographics,
              recruitment timeline, PCA, outliers
    pipeline/ step registry, artefact types, DAG compiler, validation (leakage
              rules), executor with per-node cache and status, Mermaid export — §5.5
    stats/    statistical test steps (group comparison, effect sizes, FDR, PERMANOVA …)
    ml/       model registry, nested CV (grouped), threshold rules, metrics,
              OOF scores, bootstrap / DeLong CI, permutation test, importances,
              contrasts, sensitivity-analysis templates, model comparison
    report/   HTML report (+ CSV/figures), TRIPOD+AI item map, STARD-style flow table,
              run manifest, optional RO-Crate export; summary.py (headline, evidence
              status, icon rows per comparison -> results.json, read by the UI);
              explain.py (one registry of what / how / source texts); methods.py
              (draft methods text, references.bib, filled TRIPOD+AI checklist)
    jobs/     persistent job queue (SQLite), worker process(es), status/progress,
              cancellation, owner + project per job
    server/   (M8, after approval) auth (proxy header or local accounts), projects + roles, permission
              checks, audit log, server-side file browser limited to project roots
    privacy.py  shareable vs private writers
    plugins.py  entry-point loader shared by the reader and step registries
    plan.py     optional plan lock (versions next to the project config)
    compare.py  settings and result diff of two runs
    runs.py     run folders, manifest, RO-Crate (ro-crate-metadata.json)
    cli.py    `breathlab run config.yaml`, `breathlab import`, `breathlab review-windows`
    ui/       NiceGUI pages (see §6)
  tests/      synthetic data generators, unit, golden-file and leakage tests
  docs/       this file, methods text templates, user guide
```

Principles:
- **One YAML config fully defines a run.** GUI = config editor + job launcher. Every run
  writes `runs/<timestamp>_<name>/` with `config.yaml` (resolved, after `use:`),
  `manifest.json` (package versions, git commit + dirty flag, seed, platform,
  start/end time, user, project, job id, config hash, input count + combined hash),
  `status.json` (state per node), `logs/run.log` (shareable), `shareable/<node>/`
  (aggregates, figures, report) and `private/` (private log, error tracebacks,
  `inputs.json` with input paths + hashes — paths may contain IDs, `nodes/<node>/`
  scratch space).
- **Long jobs in a separate process** (hours); UI polls a status file. Never run
  joblib workers inside the UI process; force `MPLBACKEND=Agg` in jobs.
- **Privacy split**: console/shareable outputs never name a
  sample; per-sample outputs go to `private/`. The app binds to `127.0.0.1` only
  (local mode directly, server mode behind a reverse proxy, §2.1); no telemetry.
  The only network request is the version check (`updates.py`, decided December 2026): at
  every start the latest GitHub release is asked for in the background, without any data,
  silent when offline, no installation; on by default, can be switched off. Watch for IDs leaking via tracebacks and error pages.
- Data root configurable; nothing derived from `Path(__file__).parents[n]`.
- **No sensitive data leaves the machine.** Data roots and run outputs default to
  a location outside the repo **and outside synced folders** (a repository may
  itself live in one); the app warns if a configured data/output path is inside a known
  sync folder (Nextcloud, Dropbox, OneDrive …). Git only ever holds code and
  synthetic test data, enforced by `.gitignore` plus a pre-commit guard (dev log M0).
- **Same code, two modes**: `breathlab ui --local` (single user, no login, native
  file dialog) — **the only mode in v1** — and later `breathlab serve` (multi-user,
  §2.1). CLI works in both. Local mode never needs auth because it binds to
  `127.0.0.1` and serves only the logged-in OS user.

### 2.1 Multi-user deployment (planned; not built, §1)
Nothing below is built. The code is only kept ready for it: `user` / `project` fields in jobs and manifests, permission
checks behind one interface (local mode: always allowed), no global state in the UI.

- **Network**: NiceGUI listens on `127.0.0.1`; a reverse proxy (Caddy or nginx)
  terminates TLS and is the only exposed service.
- **Authentication** (proposal): delegated to the proxy (institutional SSO/LDAP via
  e.g. oauth2-proxy), the app trusts a user header set only by the proxy. Fallback
  for small teams: app-internal accounts with argon2-hashed passwords.
- **Projects and roles**: a project = data roots + configs + runs. Roles `owner`
  (members, settings), `analyst` (import, configure, run), `viewer` (results only).
  `private/` outputs (sample IDs) only for roles explicitly allowed. Every page,
  file access and download checks the project permission server-side.
- **Job queue**: persistent SQLite queue, separate worker process(es) with a
  configurable concurrency and CPU budget, FIFO with per-user
  fairness; jobs survive UI restarts; owner can cancel, project owner too.
  Built (dev log R8): one core budget per installation (`resources.py`; default every
  core but one) shared by the analyses running at the same time; `n_jobs` of a step
  maps to the job's share; technical parameters are not part of the cache key.
- **Audit log** (append-only): who imported, ran, edited, downloaded what, when.
  Submitting user recorded in each run manifest.
- **Configs**: stored per project and versioned; a run always snapshots its config,
  so concurrent edits never change a running or finished run.
- **Files**: server-side file browser restricted to the project's data roots
  (native dialogs only in local mode). Upload through the browser is an open question.
- **Ops**: systemd units for app and worker, deployment and backup notes in `docs/`.

## 3. Data model

- **Measurement** (one file = one row): `measurement_id`, `subject_id`, `replicate`,
  `timepoint`, `modality` (ms_pos / ms_neg / enose), `sample_type` (bag / direct /
  blank / room_air / qc), `device_id`, `firmware`, `acquired_at`, `path`, `sha256`,
  `reader_version`, parse warnings.
- **Signal store**: tidy long tables in parquet (MS: `spec_id, time, tic, mz,
  intensity`; eNose: `t_s, sensor, value`), cached per file hash.
- **Label table**: `subject_id` (+ optional `measurement_id`), `cohort`, covariates
  (age, sex, BMI, smoking, site, …). Column names mapped in the config.
- **Question membership**: one row per (measurement, research question) whose label
  table lists the subject; question-level labels live here.
- **Contrast**: name, optional scope filter, list of case cohorts and list of control
  cohorts (qualified `<question>.<cohort>`, may span questions), role (headline /
  negative control / descriptive).
- **Feature matrix**: one row per measurement (or per subject after replicate
  aggregation — configurable), `subject_id` kept as CV group.
- **Provenance**: for every field of every measurement, the source it came from
  (manual / table / header / path / constant / default) and the raw value.

### 3.1 Metadata extraction and cohort assignment (decided 2026-11-19)

Goal: a new filename scheme, new fields, folder- or table-based cohorts and new
contrasts need **config only, no code**.

Pipeline: `discover → extract → normalise → resolve → assign cohorts → contrasts`.
Output: measurement table + provenance + **issues table** (unmatched files, fallback
layout used, conflicts between sources, missing required fields, label rows without
files, unassigned / ambiguous measurements). Issues naming IDs go to `private/`; the
console and shareable outputs show counts only.

**Research questions.** Each question has its own label table; a
run may cover **several questions** (decided 2026-11-19).
- Each `tables` entry declares its `question` id. Membership is long-format: one row
  per (measurement, question) whose table lists the subject. Measurements in no
  listed table are **out of scope** (counted in the STARD flow, not an error); table
  rows without files are reported.
- Table columns are mapped either as **covariates** (subject-level: age, sex, BMI,
  smoking …; merged across tables, disagreement → conflict issue) or as **labels**
  (question-level, e.g. diagnosis; kept per question, never merged).
- Cohorts are defined per question and referenced as `<question>.<cohort>`. Within
  a question every member must match exactly one cohort (hard stop otherwise).
- Contrasts may combine cohorts from one or several questions. A **subject** on both
  sides of a contrast is a validation error; CV groups stay on `subject_id` across
  questions, so a subject never sits in train and test at once.
- Shared parts (sources, fields, presets) can live in a base file pulled in via
  `use: <file>`.

**Field registry.** Standard fields (Measurement above) plus user-defined ones (e.g.
`site`, `question`). Per field: `type` (str / int / bool / category / date /
datetime), `pattern` (default regex used in templates), `transform` (lower, upper,
strip), `map` (value aliases, e.g. `direkt → direct`), `formats` (date formats tried
in order), `plausible` range, `default`, `required`. A template that references an
undeclared field is a validation error.

**Path templates** are matched against the path relative to the source root (posix
`/`). Folders are part of the template, so "folder = cohort" or "folder = research
question" needs no special case.

| Syntax | Meaning |
|---|---|
| `{field}` | field with its registry pattern |
| `{field:REGEX}` | inline pattern override |
| `[ ... ]` | optional part |
| `{_}`, `{_name}` | matched and discarded |
| `*`, `**` | any name / any number of folder levels |
| `regex: ...` | escape hatch: raw regex with named groups |

Each source has an ordered list of `layouts`; the first match wins, a match on a
later (fallback) layout is logged as an issue, and files matching nothing are listed,
never silently dropped. Compiled templates are anchored (full match).

**Simple names** (2026-11-23, docs/CONCEPT.md §12.1): instead of `layouts` a source may
declare `names: {subject_id: <regex>, replicate: <regex>, replicate_required: bool,
timepoint: <regex>}`. The ID (with the repeat letter right after it) is searched as its
own part of the file name (delimited by `_ - . space` or the ends), the first one
wins; the timepoint is a separate part; the rest of the name is ignored. Files without
an ID are `unmatched` like files no layout matches. `names` and `layouts` are mutually
exclusive per source. The UI proposes the rule from all file names
(`metadata/naming.py`) and saves it with field transforms (repeat lower-case,
timepoint upper-case, ID in its usual case).

**Read scope and duplicates** (2026-11-23): `read: compared` (default) - when every cohort used in a contrast is defined by `folders`, only files
in those folders are read; all other files are counted as excluded ("outside the
compared folders") and never opened or hashed (`read: all` restores reading every
file). Duplicate measurement IDs are therefore only checked among the compared files:
- the same measurement in two compared groups -> error `duplicate_across_groups`
  (a person on both sides), whatever `resolve.duplicates` says;
- byte-identical copies -> one is kept, the others are `identical_copy` (also with
  `duplicates: error`; a copy carries no information, counting it twice would be
  pseudo-replication);
- different recordings with one ID -> `resolve.duplicates` (error / keep_latest).
Before: all files were read and checked, so a person also stored in another
question's folder stopped the run, and `keep_latest` broke ties between identical
copies by path, which could drop the copy inside a compared folder.
With `names`, the device number read from the file header (`from_header: device_id`)
is appended to `measurement_id` - not derived from folders.

The measurement step's cache key includes `read` and the compared folders (a table
cached for one comparison is not reused after a second comparison is added).

**Several comparisons** (2026-11-23): `model.dataset` analyses one contrast. The Run page
lists the contrasts (headline ones pre-selected) and queues **one run per comparison**
(`jobs/variants.py`: copy of the resolved config with that contrast, run name
`<name>_<contrast>`), each with its own report - one primary estimate and one
permutation test per report instead of several headlines in one (multiplicity). Every
run still assigns all comparisons; the report notes how many persons of its
comparison also appear in another one (results not independent).

**Preflight** (`breathlab/preflight.py`): the Run page builds the measurement table of
the compared folders, assigns the groups and checks an unanswered recording-length
question before a job is submitted; findings name the stage that fixes them (counts
only, no IDs).

**Extractors**, each yielding `FieldValue(value, raw, source)`:
- `path` — layouts above;
- `header` — file content (.nos `[FileInfo]`/`[Data]` start time, mzML `startTimeStamp`);
- `table` — csv/xlsx label table per research question: key column(s), column →
  covariate / label mapping, key normalisation (strip, lower), sheet selection;
- `manual` — CSV of explicit user decisions (`measurement_id, field, value, reason`),
  stored under `private/` because it names samples;
- `constant` — per source (e.g. `modality`).

**Resolver.** Per-field precedence, default `[manual, table, header, path,
constant]` — the label table beats file and folder names. Configurable per field
(e.g. `acquired_at: [header, path]`). Disagreeing sources → issue
(`on_conflict: warn | error`, default `warn`, value from the higher-precedence
source). `measurement_id` is built from a template (default
`{subject_id}_{replicate}_{timepoint}_{modality}`); duplicates are an error (avoids
ID collisions without the timepoint and silent `pivot_table` averaging).

**Cohorts** are rules over resolved fields and the question's labels: `where` with field = value or field in
list, AND-combined; no free-form expressions, so the UI can edit rules as a form.
Short form `auto_from: <field>` turns each distinct value into a cohort. A
measurement matching **no or more than one** cohort is a hard stop: the CLI exits
with an error (counts on console, details in `private/`); the UI asks the user and
stores the answer in the manual-assignment file so reruns stay reproducible.
`unassigned: exclude` exists only as an explicit opt-in and is reported in the
STARD flow table.

**Contrasts**: `name`, optional `scope` (`where` filter applied before cohorts, e.g.
`{sample_type: bag}`), `case` cohorts, `control` cohorts (qualified
`<question>.<cohort>`), `role`. Subject overlap between case and control is a
validation error.

**Extensibility levels**: (1) config only; (2) presets — reusable YAML snippets
included via `use: preset:<name>`; (3) plugins — a new reader or extractor
registered via decorator / entry point without touching the core.

Example (cohort names and table values are **placeholders**). `fields`, `sources`,
`resolve`, `measurement_id` implemented in M2; `tables`, `manual`, `cohorts`,
`unassigned`, `contrasts` in M3.

```yaml
use: preset:example_nos                # fields, resolve rules and the 'enose' source layout
fields:                             # overrides / additions to built-in + preset fields
  site: {type: category}
sources:                            # list items merge with the preset's by `id`
  - id: enose
    root: ~/data/breathlab/studies/study1/raw
  - id: ms                          # a second source, fully written out
    root: ~/data/breathlab/studies/study2/mzml
    reader: mzml
    reader_params: {tic_cutoff: 50}
    include: "**/*.mzML"
    exclude: ["**/excluded/**"]
    ignore_case: true
    constants: {modality: "ms_{polarity}"}   # constants may use path fields
    from_header: [acquired_at]
    layouts:
      - "**/{polarity}_{subject_id}{_rest:[^_/]*}[_{sample_type}]_{acquired_at:\\d{8}}[-{_sample}].mzML"

tables:                                    # one label table per research question
  - question: q01
    path: ~/data/study1/questions/q01_labels.csv   # CSV default; .xlsx also read
    # format: auto | csv | xlsx;  sheet: 0;  delimiter: auto (, ; tab);  decimal: "." | ","
    # encoding: auto (UTF-8, then cp1252);  na_values: ["", NA, n/a, -]
    key: {subject_id: sample_id}
    covariates: {age: age, sex: sex, bmi: BMI, smoker: smoker}
    labels: {diagnosis: cohort}
  - question: q02
    path: ~/data/study1/questions/q02_labels.csv
    key: {subject_id: ID}
    covariates: {age: age, sex: sex}
    labels: {diagnosis: diagnosis}

resolve:
  precedence: {default: [manual, table, header, path, constant], acquired_at: [header, path]}
  on_conflict: warn                 # warn | error
  duplicates: keep_latest           # error | keep_latest (several samples per .wiff, re-runs)

measurement_id: "{subject_id}_{replicate}_{timepoint}_{modality}"

cohorts:
  q01:
    case_x:  {where: {diagnosis: [X]}}
    control: {where: {diagnosis: [K]}}
  q02:
    auto_from: diagnosis                   # each distinct value becomes a cohort
    rename: {healthy: control}           # optional
    drop: [unclear]                         # optional: values that form no cohort
unassigned: error                          # error (default) | exclude (opt-in, in STARD flow)
manual:                                    # decisions written by the UI (private!)
  fields: ~/data/breathlab/studies/study1/private/manual_fields.csv    # source,file,field,value,reason
  cohorts: ~/data/breathlab/studies/study1/private/manual_cohorts.csv  # measurement_id,question,cohort,reason

contrasts:
  - {name: q01_case_vs_ctrl, case: [q01.case_x], control: [q01.control], role: headline}
  - {name: q01_case_vs_q02_y, case: [q01.case_x], control: [q02.Y], role: descriptive}
```

CLI: `breathlab import config.yaml` prints counts per source and layout, exclusions
by reason, issues by kind and where each field's values came from — without IDs;
`--details` writes the full tables to `<data home>/private/import-<timestamp>/`.
`breathlab inspect FILE...` reports the structure of measurement files (sections,
channel and column counts, parsed start time, warnings) without values or names.

Implementation notes (M2):
- Issue kinds: `unmatched`, `fallback_layout`, `invalid`, `implausible`, `conflict`,
  `missing_required`, `unreadable`, `reader`, `duplicate_id`, `superseded`,
  `review`, `no_files`; severities `error` (stops a run), `warning`, `info`.
- A default value is a fallback only; overriding it is never a conflict. Dates are
  compared at day resolution when one side has no time (file name vs header).
- All-digit dates must round-trip through their format (`202411` is not
  `%Y%m%d`); among several formats the first plausible parse wins.
- `keep_latest`: order by `acquired_at`, keep the last,
  flag dropped files of at least `review_ratio` x the kept size (spectra / rows).
- M3: table cells are read as text (IDs like `007` survive); declared fields are
  normalised with their definition, undeclared columns become numbers when every
  value is numeric. Missing columns / unreadable file / duplicate keys are errors,
  rows without key are skipped with a warning, table rows without measurements are
  reported (`table_row_unmatched`), measurements in no table are `out_of_scope`.
  Covariates from several tables disagreeing → `conflict` naming both tables.
  Labels must not reuse a measurement-field or covariate name. Cohort issues:
  `ambiguous`, `unassigned`, `manual_unknown_cohort`, `contrast_cohort`,
  `contrast_overlap` (subject on both sides), `contrast_empty`. The step
  `cohort.assign` produces the `Labels` artefact (`CohortSet`: assignments,
  one table per contrast with `y` = 1 case / 0 control, STARD counts).
- Duplicate keys in YAML are rejected (plain YAML silently keeps the last one).
- Shipped presets: `example_nos` (with fallback layout for a missing device token,
  DDMMYY / YYYYMMDD, no default timepoint so `_T0` and no-timepoint files never
  collide, `_rerun` recorded) and `example_mzml`.
  Both are examples: a file `<name>.yaml` in `<BREATHLAB_HOME>/presets/` is found under
  `preset:<name>` too, so the naming scheme of a study need not leave the computer.

## 4. Readers

### 4.0 Signal kinds (decided 2026-11-24, M11 part A)
Steps and the UI never ask which reader read a file, only which **kind of signal** it is.
Every reader declares one kind; a reader without a known kind cannot be registered.

| Kind | Signal table (one per measurement) | Header keys the steps rely on |
|---|---|---|
| `spectra` | `spec_id, time, tic, mz, intensity, intensity_norm` (peaks of the scans of one run) | - |
| `channels` | `t_s, sensor, value, zero_point` (one value per channel and time point; `zero_point` marks the reference row) | `value_quantity` (what a value is; `ratio_to_baseline` = G/G0), `t_last` (last second after the reference row) |

- The kind of a measurement is the kind of its source's reader (`io/readers/base.py`:
  `reader_kind`, `project_kinds(config)`); the measurement table has no extra column.
  `SignalSet.kind` holds the kind per measurement.
- `ms.*` steps work on `spectra`, `enose.*` steps on `channels`. The `enose.*` steps
  compute on G/G0 ratios sampled at whole seconds (§5.2); they stop with a plain message
  for measurements whose reader states another `value_quantity` or none, and for time
  points that are not whole seconds. Baseline handling of raw sensor values and
  resampling are new analysis steps that need a source: M19.
- The recording lengths asked before a run come from `read_header()["t_last"]`, not from
  a format-specific parser.
- UI: the project templates, the guide's data choices and the review page are chosen by
  kind. File types are still found by extension (detection by content: part B); the
  texts still name `.nos` / `.mzML` (part F).
- Versions: the `.nos` reader is version 2 (header keys added, signal unchanged),
  `ingest.signals` version 2 (the kind replaces the reader name), so cached signals and
  the steps after them are computed once more; no result changes.
- Later kinds: `features` (M13), `chromatogram` (M20, see dev log M20), IMS (M21).
- As built (2026-11-24): `Reader.kind`, `reader_kind`, `project_kinds` in
  `io/readers/base.py`; `SignalSet.ids(kind)`; `preprocess/steps.py` selects by kind
  (`_ids_for`), checks the eNose input (`_ratio_signals`, message also in the shareable
  log) and reads the recording lengths through `read_header`; UI: `guide.kind_of`,
  `analysis_choices(kind)`, `start.TEMPLATE_OF_KIND`, file extensions from the reader
  registry. A second `channels` reader that exists only in `tests/test_kinds.py` runs
  through `enose.curve` and `enose.features`. That test found one more assumption: the
  step selection read the column `modality`, which only exists when a source sets that
  field (all shipped presets do) - it is optional now. Still named by reader: the two
  source presets of "Add source" (`ui/pages.py`, part E) and the UI texts (part F).

### 4.1 mzML (MS)
- Input: centroided MS1 (msconvert `--filter "peakPicking vendor msLevel=1-"` first).
- File names are free (§3.1); the preset `example_mzml` shows one scheme.
- One mzML per run: if a `.wiff` held several samples, `resolve.duplicates: keep_latest`
  keeps the latest `startTimeStamp`.
- pymzml downloads the PSI-MS ontology when the version named in a file is not
  bundled; the reader always pins the newest bundled version (no network call).
- Import: drop peaks < `tic_cutoff` (50) **before** TIC; scans emptied by the cutoff
  keep their number (TIC 0), so the time axis is not shifted. Skip peak-less runs
  with a report, never crash.

### 4.2 .nos (Airsense PEN3 eNose)
- INI-like text, CRLF, tab-separated, `.` decimals. Sections: `[FileInfo]` (Version
  2.1/2.3, Created, Channels, DeviceInfo = device no + firmware), `[Channels]`
  (`name\tdesc\tvalue`; 10 MOS sensors W1C W5S W3C W6S W5C W1S W1W W2S W2W W3S with
  baseline resistance in Ohm, then setting channels Dilution/ChamberFlow/
  DilutionFlow/Autosampler, DEVB files have 2 extra unnamed rows), `[Comment]`,
  `[Measurement-Method]` (SampleInterval 1 s, MeasurementTime 60, ZeroPointCount…),
  `[Calibration]` (v2.3 only), `[Edu-Method]`, `[Online-Method]`
  (Driftcompensation = 0), `[Data]`, `[Result]`.
- `[Data]`: first line `; <date> <time> [AM/PM]` = start time; then 60 rows at 1 s
  (t = 0…59). Row t=0 is the zero point (flag column = 1, values ≈ 1). Values are
  **G/G0 ratios**. Columns: 10 sensors, settings, flag, t — AIRSENSE 16 columns,
  DEVB 18. **Derive column count from the file**, don't assume per device.
- Dates: v2.3 `DD.MM.YYYY HH:MM:SS`, v2.1 `DD/MM/YYYY hh:mm:ss AM/PM` → explicit
  format per version.
- No temperature/humidity channels (PEN3 limitation).
- The reader is the shipped format description `formats/nos.yaml`. Still not verified:
  the `DeviceInfo` layout (device number = first run of digits, firmware = rest).
  `breathlab inspect <files>` shows the structure of files (no values or names).
- File names are free (§3.1); the preset `example_nos` shows one scheme with common
  inconsistencies (two date orders, a missing device token, upper and lower case).
- Pitfalls the reader avoids: empty channel names, a channel list shorter than the
  columns, IDs without the timepoint, replicates treated as independent samples,
  silently averaged duplicates, dropped metadata sections.

## 5. Analysis methods

### 5.1 MS preprocessing (defaults are choices without a published source)
| Parameter | Default | Note |
|---|---|---|
| `tic_cutoff` | 50 | absolute intensity |
| `baseline_scans` | 90 | background region before detected start |
| `k` | 5 | median ± k·MAD (unscaled), on occupied scans only |
| `min_consecutive` | 10 | scans above/below threshold |
| `rise_scans` | 12 | offset from start |
| `window_length` | 36 | **fixed** window (variable window scales sporadic bins by 1/length) |
| `meas_baseline_scans` | 42 | plateau for end detection (diagnostic) |
| `bin_width` | 0.1 Da | `floor(mz*10)/10` |
| aggregation | mean with implicit zeros | divisor: scan positions in the region (`legacy`: only scans with rows) |
| background | `max(0, I_meas − I_base)` | on TIC-normalised intensities |
| `global_min_frac` | 0.30 | label-free prevalence filter |

- Runs without a detected or manual start are dropped (fallback would sit in background).
- **Every computation is its own step** (decided 2026-11-19: each step computed on
  the data must be visible and selectable): `ms.select` (runs of one modality) →
  `ms.windows` (on the raw TIC) → `ms.scan_normalise` (optional, per-scan TIC) →
  `ms.bin` → `ms.aggregate` (window and background means) → `ms.background`
  (optional) → `features.prevalence_filter` → `features.normalise` (optional).
  Per-scan operations are applied lazily per run (`MsRuns`), so intermediate
  tables are not stored. Order rules are enforced (scan normalisation before
  binning; aggregation needs binned runs; the background is only available until a
  value-changing step). Templates: `ms_preprocessing` (default order),
  `ms_preprocessing_absolute` (no per-scan normalisation, background subtracted on
  absolute intensities, total normalisation last), `ms_preprocessing_legacy`.
- **Implemented in M4.** Statistical review (2026-11-19):
  1. *Divisor*: dividing the implicit-zero mean by the number of scans holding any
     peak, not by the scans in the window, inflates runs with scans emptied by the
     cutoff — a sparsity-dependent bias. Default
     `divisor: positions`; `legacy` (template `ms_preprocessing_legacy`) for comparison.
  2. *Order of normalisation and background subtraction*: with TIC-normalised
     values a compound that rises in absolute terms but loses share of a much larger
     breath TIC is clipped to 0. Both orders are templates; the first one stays
     the default until decided. **Open question** — a sensitivity analysis comparing
     both is the natural way to decide.
  3. *Direct runs*: averaging over the min..max span would include the gaps between
     breaths. Only breath scans enter
     (`breath_min_run` > 1 also removes single-scan spikes; 1 = legacy detection).
  4. *Zero MAD*: a constant background gives MAD 0, so the start threshold equals
     the median and any rise starts the window. Not changed
     (no literature value for a floor); counted as `zero_mad_background` in the
     window summary.
  5. Prevalence filter and PQN are label-free but see all samples; both also exist
     as in-fold steps (`features.prevalence_in_fold`, `features.pqn_in_fold`).
  Manual window review: `manual.windows` CSV (`measurement_id,start_scan,end_scan,
  exclude`), written by the review page later.
- Manual overrides CSV `idx,start_scan,end_scan,exclude` + interactive review page
  (click start/end, exclude, reset).
- Add: PQN normalisation option (Dieterle 2006), blank/room-air subtraction or
  sample/blank ratio filter, bin-width sensitivity run.

### 5.2 eNose preprocessing (new; no single consensus standard exists)
- Keep t=0 as reference, not as feature. Response already G/G0; optionally
  re-baseline from `[Channels]` resistances.
- Features per sensor: max/min response, time to peak, plateau mean, AUC
  (trapezoid), rise slope, decay constant; optional full curve (10×59) for PLS/RF.
- Sensor selection documented — never chosen on outcome outside CV.
- Replicates (A/B): aggregate per subject or keep and group in CV.
- **Default: the raw response** (decided 2026-11-19): `enose.curve` gives every sensor
  at every second as a feature (10 x 59 = 590, zero point left out — it is G/G0 = 1
  by definition). Sensors and seconds are restricted a priori with the generic
  `features.select` step (`include` / `exclude` by feature property, values or
  `{min, max}`; also m/z ranges for MS); labels are never used. Template
  `enose_preprocessing`; summary features in template `enose_features`.
- Summary features (`enose.features`). The PEN3 response has **no plateau**
 , so the defaults assume no curve shape: `peak` (signed
  deviation at max |G/G0−1|), `time_to_peak`, `auc` (∫(G/G0−1)dt over the recorded
  response after the zero point), `end`. Optional: `max`, `min`, `mean`, full curve,
  and — only with an explicitly set window from the protocol — `window_mean` and
  `rise_slope` (OLS); there are no default windows. A decay constant needs a purge phase, which PEN3 files with a
  60 s sample phase do not contain. `features.aggregate` averages replicates and
  refuses to aggregate across subjects.
- Drift: device/firmware and date as batch variables; correction (e.g. component
  correction, calibration transfer) only inside training folds; record that PEN3
  has no humidity/temperature.
- Outliers: Hotelling T² / robust Mahalanobis → flag for human decision, never
  silent drop.

### 5.3 Machine learning (port + fixes)
- Models: RF primary (500 trees, `class_weight="balanced_subsample"`, grid
  max_features {log2, sqrt, 0.1, 0.33} × min_samples_leaf {1,2,3,5,8} × max_depth
  {3,5,None}); comparators elastic-net LR, PLS-DA, RBF-SVM with `log(x+eps)` +
  scaling fitted in the training fold. **Primary model pre-specified; comparison
  never replaces it** (Varma & Simon 2006; Cawley & Talbot 2010).
- Nested CV: outer repeated stratified 5-fold (R = 20 / 10), inner 5-fold grid
  search on ROC AUC. **New: grouped variants (`StratifiedGroupKFold`) on subject ID**
  — mandatory for eNose replicates and any repeated measures.
- Threshold rule `min_sensitivity` (≥ 90 % sensitivity, lowest FPR) chosen on
  inner OOF predictions of the training partition, evaluated on the outer fold;
  Youden and F1 available. Report as data-derived, not pre-specified (STARD).
  All observed scores are candidates (`drop_intermediate=False`; otherwise tied scores
  hide thresholds with fewer false alarms); of equal ones the more sensitive (0.3.0).
  The threshold is always finite; folds whose training scores do not separate the
  groups at it are counted and named.
- Metrics: AUC, AP, sens/spec/PPV/NPV/F1/accuracy at default and tuned threshold;
  fold mean/SD/median/min/max (SD ≠ CI); OOF AUC with subject-level bootstrap
  (2000) and DeLong CI (logit scale, item 5 below); **calibration** (slope, intercept, curve; TRIPOD+AI) and
  optional decision-curve analysis.
- Permutation test: 1000 permutations, `p=(C+1)/(n+1)`; option to re-run the full
  pipeline incl. tuning (more expensive, cleaner) vs fixed configuration (current);
  respect groups.
- Importance: impurity (+ top-20 stability), permutation importance on shortlist,
  univariate screen (Mann-Whitney + Fisher, BH-FDR) — **descriptive only, never
  for preselection**; ranking agreement with isotope/neighbour collapsing (1.05 Da).
- Contrasts as config objects; negative-control contrast gets no p-value
  (equivalence reasoning). Sensitivity templates: residualise on `n_detected`,
  3 outer folds, alternative prevalence filter, compositional (row-sum) scaling,
  total-signal-alone model.
- Confounder-only baseline model (age, sex, BMI, smoking, date, device) as
  reference.
- Sample-size helper (Riley et al., BMJ 2020) shown before a run.

**Implemented in M5** (one step per computation): `model.dataset` (features + labels
of one contrast, CV groups = subjects) → `describe.groups` → `model.nested_cv`
(block; nested `model.log`, `model.scale`, `features.prevalence_in_fold`,
`features.pqn_in_fold`, `model.rf` | `model.enet` | `model.plsda` | `model.svm`) →
`eval.folds`, `eval.auc`, `eval.classification`, `eval.calibration`,
`eval.permutation` → `explain.importance`, `explain.univariate` → `compare.models` →
`report.html`. Templates `analysis`, `standard_ms`, `standard_enose`, `smoke`.

Statistical review (2026-11-19):
1. *Subject grouping*: grouped by subject in the outer **and** inner loop (StratifiedGroupKFold);
   `grouping: none` is refused when a subject has several rows.
2. *Permutation test*: mode `fixed` uses one configuration derived from the outer
   folds, i.e. chosen with the real labels → approximate, likely anti-conservative
   p. Default now `mode: full` with `cv_repeats: 1` (decided 2026-11-19; the observed
   value is recomputed with the same scheme; each permutation re-runs tuning and threshold;
   Ojala & Garriga 2010); `fixed` stays as the fast approximation. Labels are permuted between
   subjects (paired designs: within subjects). Note: scikit-learn's
   `permutation_test_score(groups=...)` permutes *within* groups, which would do
   nothing for replicates with one label per subject.
3. *Elastic net*: `LogisticRegression(l1_ratio=...)` without `penalty` is an
   elastic net only from scikit-learn 1.8 on; pinned `scikit-learn>=1.8`.
4. *PLS-DA* outputs a score, not a probability: calibration is not reported.
5. CIs: pooled OOF AUC with subject bootstrap (and DeLong when rows are
   independent). **DeLong interval on the logit scale by default since 0.3.0**
   (`interval: logit | wald`; user, 2026-12-23): in the own simulation the plain
   interval missed a true AUC of 0.9 in 13.6 % (15 per group) to 5.9 % (100 per group)
   of the data sets instead of 5 %, the logit interval in 3.8-5.1 % throughout
   (`scripts/benchmarks/public/auc_interval.py`). The same choice for Cliff's delta
   (`describe.groups`, `explain.univariate`). At an AUC of exactly 1 or 0 neither the
   DeLong variance nor the bootstrap says anything about the uncertainty (both give
   width 0): no interval (Obuchowski & Lieber 2002, abstract only; to be confirmed);
   `wald` keeps the zero width there, as pROC. Sensitivity etc. with Wilson CIs or subject bootstrap for
   clustered rows; all CIs treat fitted models as fixed (too narrow; Bates et al.
   2023). Fold SD is labelled as not a CI.
6. Descriptive steps (`describe.groups`, `explain.univariate`) work on one row per
   subject (rows averaged) because the tests assume independence; the univariate
   screen is not computed for paired contrasts.
7. Negative-control contrasts get no p-value (report states why).
`breathlab results <run>` prints all result tables (aggregates) of a run;


### 5.4 QC (after v1)
Technical descriptors (n_scans, tic_base, tic_meas, tic_ratio, total_signal,
n_detected) vs cohort (Kruskal-Wallis, single-descriptor AUC, flag > 0.6) and vs
day (Spearman); within-class score drift; demographics on the analysed set only;
recruitment timeline (descriptive); PCA on `log(x+eps)` coloured by cohort **and
date/device**.

**Implemented in M6 part A** (2026-11-23; `qc/checks.py` functions, `qc/steps.py`
steps, all in `template:analysis`):
- `qc.descriptors` (describe, descriptive): `total_signal` (row sum) and `n_detected`
  (features > 0) from the feature matrix, so they exist for MS and eNose (the MS-only
  scan/TIC descriptors need the raw runs and are not computed). One value per person
  (rows averaged): univariate AUC + Mann-Whitney p, separation max(AUC, 1 - AUC) flagged
  > 0.6 (`SEPARATION_FLAG`, a heuristic), Spearman vs measurement day
  (instrument drift), Kruskal-Wallis across devices. Not computed for paired contrasts.
- `eval.score_drift` (evaluate, post_hoc): Spearman of the out-of-fold score vs the
  measurement day within each class, one value per person and class; classes with
  < 8 persons are not tested (`min_n=8`, a heuristic).
- `describe.pca` (describe, descriptive because of the colouring): `log(x+eps)`
  (skipped with a note for negative features, e.g. eNose summary features) +
  standardisation + PCA; figures by group, device and month (Okabe-Ito + marker
  shapes, no labels); robust Mahalanobis outlier flags on the first k = 2 PCs (MCD,
  chi² 0.975 quantile, Rousseeuw & Van Zomeren 1990; no flags with ≤ 5 rows per
  dimension, Rousseeuw & Van Driessen 1999). Counts per group are shareable, flagged
  measurement IDs go to the node's private folder; nothing is removed.
- Day and device per feature row come from the measurement table via the row's
  `measurement_ids` (aggregated replicates: mean day, most frequent device), because
  `features.aggregate` drops `acquired_at` when replicates differ in time.
- `features.room_air` (since 0.3.0, *to be confirmed*): all three criteria of a feature
  use its complete pairs (a value in breath and in room air); the number of pairs is in
  the table per feature. Fewer than `min_pairs` complete pairs: "not assessable", the
  feature does not pass; the count is reported, and apart from it the features with enough
  values in breath and too few in room air, because there an empty cell often means "not
  detected". No fill step: the user enters a number for "not detected" in the table.
- Evidence status (`report/summary.py`): a descriptor with separation > 0.6 and a
  score drift with p < 0.05 within a group (two-sided, unadjusted) are warnings.

### 5.5 Modular analysis pipeline (decided 2026-11-19)
The analysis is not a fixed script but a **pipeline of steps** that the user
composes; a small standard order ships as a template and can be extended.

**Step** = a class registered with `@register_step("<namespace>.<name>")` that
declares:
- typed `inputs` / `outputs` (artefacts: `MeasurementTable`, `SignalStore`,
  `FeatureMatrix`, `Labels`, `CVResult`, `StatTable`, `Figure`, …);
- `params` as a pydantic model (defaults, bounds, help text, citations);
- `stage` and `scope`: `per_sample` (no labels), `global_unsupervised` (all samples,
  no labels), `in_fold` (fitted on the training part of each CV fold only),
  `post_hoc` (on CV results), `descriptive` (may use labels; its output must
  **never** feed a model);
- `requires` (labels, groups, ≥ 3 cohorts, binary data, …), `version`, and whether
  it is `descriptive` or `inferential`.
New steps: a class in the package or a plugin via entry point `breathlab.steps`.

**Stages** give the fixed frame; steps within a stage are free, several steps and
branches per stage are allowed (two models, two feature sets):
`ingest → preprocess → filter → describe → model (CV block) → evaluate → explain →
compare → report`.

**Engine** (`breathlab/pipeline/`): compiles the config into a DAG (nodes = steps,
edges = artefacts); **validates** before running (types, `requires`, stage order,
**leakage rules**: nothing that saw labels may feed the model unless it runs
`in_fold`; univariate screens are always `descriptive`); executes with a **cache per
node** (hash of input hashes + params + step version), so changing one parameter
reruns only the affected part; writes per-node progress to `status.json`; exports
the graph as Mermaid / SVG (`breathlab pipeline show cfg.yaml`).

```yaml
pipeline:
  use: template:standard_ms          # standard order, then overrides
  steps:
    - {id: norm, step: ms.normalise, params: {method: pqn}}
    - {id: demo, step: stats.group_compare, params: {vars: [age, sex, bmi]}}
    - id: cv
      step: model.nested_cv
      params: {groups: subject_id, outer: {k: 5, repeats: 20}}
      steps:                         # in_fold steps, fitted per training fold
        - {id: log, step: model.log_transform}
        - {id: rf, step: model.rf}
    - {id: perm, step: eval.permutation, inputs: [cv], params: {n: 1000, refit: full}}
```

Config mechanics (implemented in M1): override items are matched by `id` against
the template (`params` merge, `before:` / `after:` move or insert, `remove: true`
drops a step); `inputs` is either a mapping `input -> step_id[.output]` or a list
of step ids that restricts automatic wiring (default: latest earlier producer of the
needed artefact type); `enabled: false` switches a step off. Nested `steps:` exist
only for CV-block steps; they are chained by the block (transforms first, one
estimator last). Per-node seeds are derived from the master seed and the node id,
so adding a step does not change the randomness of the others.

**Standard order** (templates `standard_ms`, `standard_enose`):
1. ingest — files, metadata, cohorts, contrast → STARD flow;
2. preprocess — MS: window, background, binning, TIC normalisation; eNose: curve features;
3. filter — prevalence filter (label-free);
4. describe — demographics with tests + SMD; technical descriptors vs cohort; PCA by
   cohort / date / device;
5. model — nested CV grouped by subject, RF primary (comparators optional);
6. evaluate — AUC with DeLong and subject-bootstrap CI, threshold metrics with
   Wilson CI, calibration, permutation test;
7. explain — importances + univariate screen with FDR (descriptive);
8. report.

**Catalogue of statistical methods** (v1 = in the standard templates; later = M6):

| Purpose | Methods | When |
|---|---|---|
| Group comparison, continuous | Mann-Whitney U; Kruskal-Wallis + Dunn (≥ 3 groups, M6 C); Welch t / ANOVA optional | v1 / later |
| Group comparison, categorical | χ², Fisher exact | v1 |
| Effect sizes | SMD, Cliff's δ / rank-biserial (M6), Cohen's d, Cramér's V | v1 / later |
| Univariate feature screen | MWU + Fisher (presence/absence), fold change, volcano | v1 (descriptive) |
| Multiple testing | Benjamini-Hochberg; Benjamini-Yekutieli, Holm, Bonferroni | v1 (BH) / M6 |
| Multivariate, unsupervised | PCA; PERMANOVA + PERMDISP (M6 C); robust Mahalanobis outlier flags (M6 A) | v1 (PCA) / M6 |
| Confounding | technical descriptors: single-descriptor AUC, Kruskal-Wallis; Spearman vs date; confounder-only model | v1 / later |
| Classifier performance | ROC AUC + DeLong CI + subject-bootstrap CI; AP / PR (M6); sens/spec/PPV/NPV with Wilson CI | v1 |
| Classifier significance | permutation test (fixed config vs full pipeline, group-aware) | v1 |
| Calibration | slope, intercept, curve, Brier score | v1 |
| Clinical utility | decision-curve analysis | M6 (opt-in) |
| Model comparison | paired person-bootstrap CI of the AUC difference; paired DeLong test; McNemar at a fixed threshold | M6 / later (McNemar) |
| Replicates / repeatability | ICC, Bland-Altman (eNose A/B), RSD of QC samples, D-ratio | M6 (ICC, BA) / later |
| Repeated measures | mixed models (statsmodels MixedLM) | M6 C (opt-in) |
| Sample size | Riley et al. helper before a run | later |

**Implemented in M6 part B** (2026-11-23):
- `explain.univariate`: `correction: bh | by | holm | bonferroni` (default `bh`;
  statsmodels `multipletests`; Benjamini & Yekutieli 2001, Holm 1979); `q_*` columns
  hold the adjusted p-values of the chosen method.
- Cliff's δ (= rank-biserial = 2·AUC − 1, Cliff 1993) next to every Mann-Whitney test
  (`describe.groups`, `explain.univariate`).
- `eval.auc`: extra row pooled out-of-fold average precision; its no-skill baseline
  is the case share of the rows (Saito & Rehmsmeier 2015); facts `ap`, `ap_baseline`.
- `compare.models`: AUC difference comparison − primary on the same rows (row ids
  checked, else "not comparable"), CI from a paired bootstrap over persons; paired
  DeLong test only with one row per person (DeLong 1988). Comparisons never replace
  the primary model. Facts `kind: model_comparison`.
- `qc.replicates` (describe, global_unsupervised, no labels; in `standard_enose`):
  ICC(2,1) absolute agreement by default (a systematic A/B difference, e.g. drift
  between successive measurements, counts as disagreement), ICC(3,1) consistency as
  option (Shrout & Fleiss 1979; McGraw & Wong 1996), median + quartiles over the
  features, shares in the Koo & Li 2016 bands (applied to point estimates);
  Bland-Altman of the total signal for two replicates (Bland & Altman 1986). Facts
  `kind: replicates`.
- `eval.decision_curve` (post_hoc, opt-in): net benefit of model / treat-all /
  treat-none over thresholds 0.05–0.95 from the out-of-fold probabilities, only for
  probabilistic models (Vickers & Elkin 2006); the case share of the data set is
  not a clinical prevalence. Facts `kind: decision_curve`.

**Implemented in M6 part C** (2026-11-24; `stats/steps.py`, `stats/multivariate.py`,
`stats/mixed.py`):
- `describe.permanova` (in the standard templates, after `describe.pca`): PERMANOVA
  pseudo-F and R² (Anderson 2001) and PERMDISP (Anderson 2006; F of the distances to the
  group centroid in principal-coordinate space, p from permuting the residuals as vegan's
  `permutest.betadisper`). Both are reported together because PERMANOVA also reacts to a
  different spread with unequal groups (Anderson & Walsh 2013). One row per person;
  paired designs: one row per person and group, labels permuted within the person,
  PERMDISP not computed. Distance `euclidean` on log(x + eps), standardised features (as
  `describe.pca`) or `braycurtis` on the raw values. 999 permutations (vegan default;
  `# NEW`), p = (1 + #(F* ≥ F)) / (1 + n) (Phipson & Smyth 2010). Checked against closed
  forms: on one variable with Euclidean distance the pseudo-F equals the one-way ANOVA F
  and the PERMDISP F equals Levene's (mean-centred) F.
- Three or more cohorts of one research question (opt-in; new data view
  `ml.data.CohortData` from `cohort.assign`, `question` / `cohorts` parameters):
  `describe.cohorts` (characteristics per person: median [IQR] + Kruskal-Wallis, counts +
  chi-squared under Cochran's rule) and `explain.kruskal` (per feature Kruskal-Wallis,
  epsilon² = H / (N − 1) (Tomczak & Tomczak 2014), adjusted over the features; Dunn's
  pairwise test (1964), Holm over the pairs of a feature, only for the features below the
  level - a two-stage procedure). Persons in several of the cohorts stop both steps with a
  note (the tests need independent groups; Friedman / mixed models would be needed). For
  two groups Dunn's z² equals the tie-corrected H (tested).
- `explain.mixed` (opt-in, slow: one fit per feature): value ~ group + (1 | person), REML
  (Laird & Ware 1982), Wald z-test of the group effect - too liberal with few persons
  (Luke 2017), so descriptive; log(x + eps) by default, effects as geometric-mean
  ratios; non-converged fits are flagged. Covers replicate rows and paired designs,
  where `explain.univariate` computes nothing. Not computed when every person has one
  row. On balanced data it reproduces the t-test of the person means (independent) and
  the paired t-test exactly (tested).
- Results page: per comparison "Structure of the data" (PERMANOVA R² and p, PERMDISP p,
  PCA figures by group / device / month) and, once per run, "Repeat measurements" (ICC
  median and quartiles, share of features per Koo & Li band, Bland-Altman figure); the
  methods draft names the new steps.
- Not built: Friedman test, Hotelling T², Welch t / ANOVA, Cohen's d, Cramér's V,
  McNemar, RSD of QC samples / D-ratio (need QC samples, which the data model has not
  got yet), Satterthwaite / Kenward-Roger degrees of freedom for the mixed models (not in
  statsmodels). *Since M16 (2026-11-25): Friedman, Welch t with Hedges' g, Cramér's V,
  McNemar (mid-p) and Satterthwaite are built; Hotelling T² stays out (never with more
  features than samples), Kenward-Roger and Welch ANOVA are not built, QC samples are
  M19.*

**External method review** (2026-11-24, of commit dd08fc6; findings checked against the
code and both counter-examples reproduced; user decisions: strict MS profile for new
projects, evaluation per measurement occasion by default):
- P0.1 `describe.groups` on a paired contrast took each person's label from its first
  row. Now: properties of the person once ("all persons", not compared), visit values
  averaged per person and group with the Wilcoxon signed-rank test of the
  within-person differences; `stats.per_subject` refuses rows of one person with
  different labels. Test: shuffling the rows leaves the table unchanged.
- P0.2 the paired permutation shuffled rows within a person, splitting replicates of a
  condition. Now the two conditions of a person swap their labels as blocks
  (probability 1/2); tests "no difference between the conditions" - with a fixed
  before/after order a time trend is part of that difference (interpretation, not test
  validity). `eval.permutation` v2.
- P0.3 the global prevalence filter of `template:ms_preprocessing` saw the test rows (no
  labels). `template:ms_strict` (default for new MS projects and the guide's first
  choice) fits it inside the training folds (`features.prevalence_in_fold`);
  `template:standard_ms` alone keeps it and is shown as legacy.
- P1.4 evaluation unit: `model.nested_cv.evaluation_unit: occasion` (default, v2) - rows
  equal in the occasion fields and the label (`ml.data.occasion_units`) are fitted as
  separate rows, but the threshold, fold metrics and out-of-fold scores use the mean
  score per occasion; `row` keeps the old behaviour. The guide asks how repeats are
  used when the names carry a replicate: per occasion (default), mean
  (`features.aggregate`) or one measurement (`features.pick_replicate`, first / last /
  a fixed letter), always after `qc.replicates`.
- P1.5 the Fisher "detection" test (value > 0) runs only for MS bins (`detection:
  auto`); eNose responses are ratios around 1. Notes state that the two screens are
  separate test families.
- P1.6 `qc.replicates` v2: 95 % CIs of the ICC (McGraw & Wong 1996; checked against
  pingouin), Bland-Altman CIs (Bland & Altman 1999) and Bland-Altman per feature with a
  count of features with a systematic offset (paired t-test, BH) - opposite sensor
  offsets cancel in the total signal. Notes: the CIs treat occasions as independent;
  replicates on different devices mix device and repeat differences.
- Not yet (review roadmap): explicit `StudyDesign` / visit entity, group x time models
  with device covariate, frozen-model validation (M10; done), clinical baseline vs
  breath on the same folds, late fusion.

Guard rails: preconditions are checked (Fisher needs binary data, Kruskal-Wallis
≥ 3 groups, …); no automatic test choice via normality tests; every step lists its
citations, which are marked **unverified** until checked (§7).

**Pipeline visualisation**, staged:
- M1 / M5: `breathlab pipeline show` (Mermaid / SVG); the graph is part of the report.
- M7 (local UI): the Pipeline page draws the graph **live** while the config is
  edited (NiceGUI `ui.mermaid`): stages as columns, CV block as subgraph,
  validation errors in red on the node, click a node to edit its parameters.
- M8: **interactive pipeline editor** (node editor, e.g. Vue Flow inside NiceGUI):
  drag steps from a palette, connect them (only valid connections: types +
  leakage rules), load/save templates; during a run nodes show waiting / running /
  done / cached / failed. YAML stays the single source of truth; editor and YAML
  are kept in sync.

**Implemented in M8** (2026-11-24; design choices):
- **Canvas**: Vue Flow 1.48 (MIT) bundled as one ES module with `vue` external (NiceGUI's
  import map serves Vue 3.5) in `ui/flow/lib/`, shipped with the package - no CDN, works
  offline. Rebuild: `scripts/build_flow.sh` (npm runs in `~/.cache/breathlab/flow-build`,
  never in the synced project folder; versions pinned in `frontend/flow/package-lock.json`;
  licence texts of everything bundled in `lib/THIRD_PARTY_LICENSES.txt`). Component
  `ui/flow/flow.js`, element `ui/flow/element.py`.
- **Edits go through the compiler** (`pipeline/editor.py`): an edit (connect, disconnect,
  add, remove) is applied to a copy of the resolved step list and accepted only if the
  compiler reports no new error **and** no connection changes other than the one made; the
  compiler's message is shown otherwise ("Not connected: leakage: ..."). Type, stage-order,
  leakage and CV-block rules are therefore not duplicated. The client only refuses a drop
  whose artefact types cannot match (ports carry the accepted types), and highlights the
  inputs that accept the dragged output.
- **Connections** are written as explicit `inputs` of the target (`step` when the source has
  one output, else `step.output`); a restriction list (`inputs: [ids]`) is first turned into
  the explicit mapping of today's wiring. A source later in the list is moved just before
  the target, or the target just after the source, only when that changes nothing else.
  Only optional and multi-inputs can lose a connection (an optional one becomes
  `inputs: {x: []}`); a required input is replaced by connecting another source. The
  compiler now flags an explicitly empty required input.
- **Adding** (palette drag or "Add step"): a top-level step goes after the last step of its
  stage or an earlier one and is wired automatically; a step of the CV block must be
  dropped into the block (transforms before the model). Existing inputs whose source
  changes through an add / remove / move are listed in a notice (auto-wiring picks the
  latest producer, so inserting a step can re-route a later step - never silently).
- **Layout** is derived, not stored: layered top-down (each step one row below its lowest
  source, rows ordered by the mean position of the sources - Sugiyama-style layering with
  the barycentre heuristic), inputs on the top edge, outputs on the bottom, the CV block as
  a group holding its nested steps. Dragged positions last for the open page; "Tidy up"
  resets them. A descriptive step has a dashed border, a step with problems a red one plus
  "n problem(s)", run states are icon + word.
- **Live state**: while a job of the project is queued or running, the Pipeline graph shows
  each step's state (poll every 2 s); the Runs page draws the job's graph read-only with
  the same component (Mermaid stays for `breathlab pipeline show` and the report).
- **Templates**: "Save as template" writes the step list to
  `<BREATHLAB_HOME>/templates/<name>.yaml` (asks before replacing); "Use template" lists
  the shipped and the saved ones; a saved template is used as `use: <absolute path>`.
- Not built: keyboard-only connecting (the list view and "Add step" remain the accessible
  path), stored node positions, undo (the YAML file is only written on Save).

## 6. User interface (NiceGUI)

Product view: `docs/CONCEPT.md` §13. Since R5 (2026-11-30) the rail shows four screens
and, set apart, the expert area; the pages before R5 are described in
`the development log` ("The user interface before R5").

| Screen | Address | What it does | Code |
|---|---|---|---|
| Data | `/` (`/new`: start page while a project is open) | choose the folder; format recognised or learned; the reading of the file names (card Files), the groups (card Comparison), a line of the data profile, the data check; "Look at the data first" | `ui/start.py`, `ui/recognise.py`, `ui/format_assistant.py`, `ui/cohorts_page.folder_comparison_widget` |
| Plan | `/plan` | the decisions of `planning.propose` with reason and sources, values without a source, further analyses, more settings, checks before the start, plan lock, the expected duration (R13), Start | `ui/plan_page.py` |
| Run | `/run` | progress of the jobs just started (units of the running step, time spent and left, R13), queue with places, history, try again, clearing (R14) | `ui/views.run_page`, `views.run_progress` |
| Results | `/results` | the runs of the open project: headline, evidence, figures, tables (filter, copy, CSV), the actions in groups - report, repeat, compare and validate (add models R12), run (name and note, archive, folder, delete; R14) | `ui/views.results_page`, `ui/run_admin.py`, `ui/extend_view.py` |
| Expert area | `/expert`, `/expert/sources`, `/expert/comparisons`, `/expert/signals`, `/expert/yaml` | the same analysis as steps and graph, sources, label tables and contrasts, signals, YAML | `ui/pages.py`, `ui/cohorts_page.py`, `ui/views.review_page` |

The UI only shows and writes the config and starts jobs; what it decides lives in the
core: `profile.py` (what the data hold), `planning/` (proposal, the one writer, checks),
`references.py` (sources). Old addresses lead to their new place
(`ui/journey.REDIRECTS`). Design rules: `docs/UI_GUIDELINES.md`. Texts: English source
texts, German catalogs in `ui/locale/de/`.

## 7. Reporting / compliance checklist built into the report
- TRIPOD+AI (Collins et al., BMJ 2024;385:e078378) item map; STARD 2015 flow
  (screened → excluded with reason → analysed, class balance); ERS technical
  standard on exhaled biomarkers (Horváth et al., ERJ 2017;49:1600965) sampling
  metadata (bag type, storage time, room air, device, date); metabolomics reporting
  (Alseekh et al., Nat Methods 2021); QC practice (Broadhurst et al., Metabolomics
  2018); MSI annotation levels (binned m/z mostly level 4).
- Explicit statement whether performance refers to new subjects or new samples.
- Every preprocessing parameter, feature counts before/after each filter, seeds,
  versions, input hashes.
- Provenance export: Workflow Run RO-Crate (Leo et al., PLOS ONE 2024), optional.

Items flagged by the review as **not yet verified** (check before citing):
eNose-specific consensus, IABR/Breath Biopsy consensus, Tedlar vs Nalophan
contamination sources, primary citations for PQN and QC-RLSC.

## 8. Tests
- Synthetic generators: MS runs (background, rise, plateau, decay, sparse bins)
  and PEN3 curves; small fake .nos files of both versions (2.1 DEVB / 2.3 AIRSENSE)
  — **never commit real data or IDs**.
- Unit tests for readers (both .nos variants, malformed/truncated files),
  window detection, binning, features.
- Metadata: template round-trip property tests (fields → filename → parse → same
  fields); golden tests for both presets with **synthetic** names covering every
  known inconsistency; resolver tests (precedence table > path, conflict
  reporting, duplicate `measurement_id`); cohort tests (unassigned and ambiguous →
  hard stop, contrast case/control overlap → validation error).
- Leakage test: permuted labels → AUC ≈ 0.5; grouped CV keeps replicates together.
- Reproducibility test: same config + seed → identical outputs.
- Pipeline engine: DAG validation (types, stage order, leakage rule violations are
  rejected), node cache hit on rerun, rerun of only the changed branch.
- Statistical steps: each tested against reference values (scipy / statsmodels or a
  textbook example) and against its preconditions.
- No real study data: neither files, nor names, nor results of a study are part of this
  repository. Checks on public data sets are in `docs/VALIDATION.md` and
  `docs/VALIDATION_PUBLIC_DATA.md`.

## 9. Current state

The milestones and their decisions are recorded in `the development log` (until R7 this
section). The reordering R0-R7 (2026-11-30, decisions of the user) gave breathlab one
way from the data to a backed result:

- **Evidence** (`references.py`): every source once, with DOI and status; every step
  names its evidence or handles data only; every numeric default has a basis (a source,
  a convention, a technical or display value, or a value without a source, which is the
  user's to give and named in every report). `tests/test_references.py` enforces it and
  keeps the lists of what is still open; `docs/CITATION_AUDIT.md` records the checks.
- **Data** (`profile.py`, `io/formats/`, `io/formats/usage.py`): the data profile of a
  project, stored next to its config; formats recognised by content, learned from text
  files and workbook sheets, kept in the user library and copied into the project; the
  reading of the file names and what raw values are remembered per format.
- **Plan** (`planning/`): `propose` (decisions proposed with a reason, asked, or
  answered), `build.apply` (the one writer of the pipeline; the record `decisions:`),
  `checks.check` (blocks, warnings passed with a reason in `accepted:`), `compare`
  (R11: further options of a decision computed as pre-specified comparisons, variants
  `cmp-...` derived from `decisions.<key>.compare`; *to be confirmed*: Start queues the
  variants with the primary analysis). What the screen shows is what runs (code review
  2026-12-04, *to be confirmed*): a value the project states that differs from the
  proposal is its answer, never overwritten by "take all proposals"; a model proposal
  the project does not follow (the model of its template) is an open point before the
  start; the profile is read again after an answer it depends on, and nothing starts
  without it.
- **Added models** (`planning/extend.py`, R12): models added to a finished analysis as
  a new run from its own settings, every earlier step from the cache (the run keeps the
  ingest key date of the run it comes from), the models named as added later.
- **Surface**: §6.
- **App** (`app.py`, `scripts/build_app.py`): `breathlab-app` opens its own window with
  the extra `app`; a frozen package runs its jobs through itself.

Open before 1.0: a round on real data, the usability round (CONCEPT §7), installers for
Windows and macOS with signing.

## 10. Dependencies (proposal)
numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib, pyarrow, pymzml
(or pyopenms), pydantic, pyyaml, typer, nicegui, joblib, openpyxl, jinja2; dev:
pytest, pytest-cov, pytest-xdist (tests run in parallel by default), hypothesis, ruff, mypy,
pre-commit, vulture. Pinned with `uv.lock`
(see `pyproject.toml`). Front end (M8): Vue Flow and its d3 / VueUse dependencies, bundled
into `ui/flow/lib/` (pinned in `frontend/flow/package-lock.json`, rebuilt with
`scripts/build_flow.sh`); Node/npm is needed only to rebuild the bundle, not to run.

Code hygiene (keep only used code, no duplicate functions): vulture
runs in pre-commit over `src/` (`[tool.vulture]`; framework hooks such as registered
steps, typer commands and pydantic validators are ignored by decorator/name). Code used
only by tests counts as unused; the few deliberate exceptions are listed with their
reason in `scripts/vulture_whitelist.py`. Shared helpers have one home: `io/files.py`
(hashes, `sha256_json`), `paths.safe_name`, `PipelineConfig.walk()`, `metadata/issues.py`,
`plugins.py`; UI building blocks live in `ui/theme.py`.

Ingest robustness (2026-11-19): `resolve.unreadable: exclude | error` (default exclude; excluded files are
counted in the flow, STARD 2015 item 19). With `duplicates: keep_latest`, a dropped
file that is byte-identical to the kept one is reported as `identical_copy` (no data
lost, no review flag); only genuinely different files are `superseded` (+ `review`
when about as long as the kept one). The setup guide shows the failed step and issue
counts from the shareable log.

eNose recording length (2026-11-19: never shorten silently, ask): `enose.curve.seconds` defaults to `ask` -
if the files do not all cover the chosen seconds (`t_min`/`t_max`, `sensors`), the run
stops with the length counts and asks. Options: `common` (seconds every file has),
`drop_incomplete` (keep t_min..t_max, leave out files not covering them; counts
logged), `all` (NaNs for model.dataset's missing policy). The setup guide reads the
lengths before the run (counts overall and per folder group, no IDs) and requires a
choice when they differ; it warns that length must be similar between groups (a
protocol/length difference between cohorts would be a confounder; automated check -> M6).
`enose.features` follows the same rule (`seconds`, `t_min`, `t_max`): peak, AUC, end
value and time to peak are only comparable over the same seconds; the guide asks for
both representations. Feature metadata now splits `W1C_time_to_peak` correctly
(sensor W1C, feature time_to_peak; before: sensor `W1C_time_to`).

Characteristics table (2026-11-19): `describe.groups` compares by default only subject
characteristics (label tables / manual); fields from file names, headers and constants
are technical and compared only when listed in `variables`. Non-numeric variables
that differ within a subject are not summarised per subject (noted instead). r x c
tables get a chi-squared p-value only when Cochran's rule holds (no expected count
< 1, at most 20 % < 5; Cochran 1954, Biometrics 10:417-451); otherwise "not tested".

# breathlab — product & UX concept (2026-11-20)

Companion to `DESIGN.md` (architecture, methods). This file says **what the product
is for its users** and how the UI turns the existing engine into it. Claims about
other tools and standards carry a source; my own assessments are marked *(assessment)*,
unchecked claims *(unverified)*.

## 1. Positioning

**One sentence:** breathlab is the analysis tool with which a researcher who is not a
statistician can get a result that a statistician would sign - because the wrong
analysis cannot be built, every number is explained, and every run can be redone.

| | Strength we adopt | Gap we close |
|---|---|---|
| MetaboAnalyst | guided upload → check → module flow; R history export | PLS-DA scores/VIP from the fitted model as headline result (random data separates almost always: Westerhuis 2008, doi:10.1007/s11306-007-0099-6); normalisation on the whole data set and no subject-grouped CV *(unverified)*; clinical data on a public server |
| Galaxy / W4M | provenance (RO-Crate, citations per tool, DOI) | one long form per tool, values copied from tutorials (GTN XCMS slides); no pipeline-wide leakage check *(assessment)* |
| KNIME / Orange | visual pipeline; Orange fits preprocessing per fold and warns "test on train" | correctness depends on the user's wiring; no nested CV in Orange *(unverified)* |
| JASP / jamovi | narrow menus, live result next to the settings, publication-ready tables (eye-tracking study, n=24, jamovi vs SPSS) | basic statistics only; no grouped/nested CV in JASP ML (forum 2022) |
| SIMCA, Perseus | mature chemometrics / proteomics workflows | fold assignment by row order (Triba 2015, doi:10.1039/c4mb00414k); distorting imputation defaults (Perseus) |
| bioLeak (R, 2026), JADBio | leakage audits; optimism correction | code-only (bioLeak), commercial (JADBio); not breath-specific |

No open eNose/breath GUI from 2024-2026 was found; BALSAM (2020) and the commercial
BreathBase are the nearest *(search, not exhaustive)*. No tool was found that fills
TRIPOD+AI automatically *(unverified)*.

**Our three promises** (each one is a feature that has to be testable):
1. **Correct by construction** - leakage, missing subject grouping, test on training
   data cannot be configured; the engine refuses them (exists: DESIGN §5.5).
2. **Understandable by default** - every result has a plain sentence, its uncertainty
   and a "why" link; every warning says what to do.
3. **Reproducible by export** - every run is a self-describing package (config,
   versions, hashes, seeds, checklists) that `breathlab rerun` repeats exactly.

Plus the non-negotiable frame: **local, private** (data never leaves the machine;
DESIGN §2).

## 2. Users and depth

| Persona | Knows | Wants | Sees by default |
|---|---|---|---|
| **Lab researcher** (main target) | the samples, devices, study | "do the groups differ, how sure are we, can I publish it" | guided flow, plain results |
| **Statistician / data scientist** | methods | full control, audit, comparison of runs | everything, YAML, pipeline graph |
| **Reader** (PI, reviewer, co-author) | the question | trust the result without the app | the report / run package |

Depth is **per screen, not per user** (Nielsen: split by task frequency, not by skill):
every stage has (1) the question with a recommended answer, (2) "More options" in a
fixed place, (3) "Edit as YAML" / pipeline graph. No global expert switch that hides
whole areas; the current separate expert pages are folded into the stages.

## 3. Mental model: one journey, six stages

```
Project ─▶ Data ─▶ Question ─▶ Plan ─▶ Run ─▶ Results ─▶ (Report / Package)
```

The left rail **is** the journey (replaces guide + page list). Each stage shows a
state: *not started / needs attention / done*, and stages that depend on a changed
earlier stage show "outdated". The right side holds the **Checks panel** (§5.1) on
every screen, like the problems panel of a code editor.

| Stage | Question to the user | Content (simple → more → expert) |
|---|---|---|
| **Project** | What are we analysing? | name, data type, folder → output folder → YAML |
| **Data** | Are these the right files and are they readable? | files found, unreadable/duplicates, file-name builder, recording length, data health (counts per folder/device/date; never IDs) → layouts, field registry → Files/Review pages |
| **Question** | What do you compare? | group A vs B from folders or a table, group sizes, overlap of subjects → contrasts, covariates, several questions → Cohorts page |
| **Plan** | How is it analysed? | one plan card in plain words ("Random forest, tested on unseen subjects in 5 groups × 20 repeats; …"), quick vs full, sample-size check → step parameters → pipeline graph/editor |
| **Run** | - | progress per step on the graph, time estimate, cancel; failures with the failed step and what to do |
| **Results** | What did we find, how sure are we? | §5.3 |

**Plan lock** (pre-specification): before the first full run the plan can be
"locked" - its config hash and timestamp go into the package; later changes create
a new plan version and the report lists all versions. This makes "primary model
pre-specified, comparisons never replace it" (DESIGN §5.3; Varma & Simon 2006)
visible instead of a convention.

## 4. Design principles

1. **One question per screen, a recommended default, a visible way back.**
2. **Words before terms**: "tested on people the model never saw" with *(nested
   cross-validation, grouped by subject)* in small print. Terms link to a glossary.
3. **Nothing silent**: no cut, exclusion or default choice without a line in the UI
   and in the report (continues the "ask, don't cut" decisions).
4. **Status = icon + word**, never colour alone (WCAG 1.4.1).
5. **Fixed places**: navigation, Checks panel and primary button never move.
6. **Result next to its uncertainty**: no point estimate without CI; no metric
   without the sentence that reads it.
7. **Privacy visible**: screens that may show IDs are marked "local view"; shareable
   outputs never contain IDs (existing rule).
8. **Every default cites its source** (the existing `# NEW` / citation rule, shown
   in the "why" popover).

## 5. Signature features

### 5.1 Checks panel (the guardrail engine made visible)
A live list over config + data, three levels, each with *reason · source · fix button*:
- **Blocked** (cannot run): label-dependent step outside the CV loop; several rows
  per subject without grouping; a group with < 2 subjects; ambiguous cohort members.
  Mostly existing validation, now presented as checks.
- **Warning** (runs, appears in the report): groups differ in device / date / folder
  (confounding; Leek et al. 2010); recording lengths differ between groups; few
  subjects for the number of features (Riley et al., BMJ 2020 helper, planned M6);
  poor calibration; permutation p not reported.
- **Note**: choices that are fine but must be reported (data-derived threshold,
  excluded files).
An expert may override a warning with a short reason; the override is logged in the
package and printed in the report. Blocks cannot be overridden.
*(Thresholds for warnings that do not exist yet in the code are new numbers and need
a citation before they are built.)*

### 5.2 Explain layer
Every number, chart and option has a "?" with three lines: **what it means**
(plain), **how it was computed** (method + parameters of this run), **source**.
Implemented as one registry of explanations next to `texts.py`, so report and UI
use the same wording.

### 5.3 Results page: three floors
1. **Headline**: one sentence per contrast, built from a template, e.g. "Breath
   distinguishes A from B in people the model never saw: AUC 0.81 (95 % CI
   0.72-0.89); a random person from A gets a higher score than one from B in about
   81 of 100 pairs." (AUC as concordance probability: Hanley & McNeil 1982). Next
   to it the **evidence status**: built **only from the Checks** (blocked / warnings
   / clean), never from AUC cut-offs. Wording templates need testing with users
   *(new design, no source)*.
2. **Key figures**, each with one "what does this show" line: ROC with CI band,
   calibration curve, permutation null distribution with the observed value, group
   sizes / flow (STARD), confounder check. Sensitivity/specificity at the chosen
   threshold also as an **icon array out of 100** (Galesic et al. 2009) - PPV/NPV
   only if the user enters a prevalence, labelled as an assumption.
3. **Details**: all tables, fold spread (labelled "not a CI"), importances
   ("descriptive, not a selection"), methods text, checklists.

### 5.4 Run package and reporting
- Every run: report (HTML, PDF later) + **Process Run RO-Crate** (RO-Crate 1.2,
  Workflow Run RO-Crate profile; Leo et al. 2024) with resolved config, versions,
  `uv.lock` hash, seeds, input hashes (no data), outputs with hashes, overrides.
- Auto-filled **TRIPOD+AI** checklist (Collins et al., BMJ 2024) with each item
  *filled / needs your input / n.a.*; later DOME and a PROBAST+AI analysis-domain
  pre-assessment. Breath context: ERS 2017 sampling fields (Horváth et al.) as
  structured project fields, since no breath/eNose reporting checklist exists
  (2020-2026 search).
- Methods paragraph and BibTeX of all cited methods/software (Galaxy pattern).
- `breathlab rerun <package>` reproduces and diffs against the package.
- **Compare runs**: config diff + result diff of two runs (e.g. curve vs features).

### 5.5 Data health before analysis
Counts per group × device × date × folder, recording lengths per group, unreadable
and duplicate files, all without IDs - the cheapest place to catch confounding.
Descriptive only; never feeds the model (scope `descriptive`).

## 6. Visual language (implemented basis: `ui/theme.py`)
Teal accent, calm light surface with dark mode, cards max ~46 rem wide, 16 px base,
option cards instead of radios for ≤ 4 choices, one primary button per screen.
Charts: Okabe-Ito categorical, viridis/cividis sequential, groups double-encoded
(colour + shape/label), a data table behind every chart. Accessibility target
WCAG 2.2 AA: contrast 4.5:1 text / 3:1 UI and plot marks, targets ≥ 24 px,
keyboard-complete, visible focus, `prefers-reduced-motion` respected.

## 7. How we know it works (acceptance)
- **Usability** (planned; judged by the authors until then): 5 colleagues from the target group (know the data, not statistics)
  run the flow on a synthetic demo project, think-aloud. Goal: ≥ 4/5 reach a report
  without help, and can say in their own words what the headline means.
  *(5 users per round: Nielsen's rule of thumb; no hard SUS target set.)*
- **Correctness**: the existing leakage tests (permuted labels → AUC ≈ 0.5,
  grouping) plus one test per Check; checks on public data sets (`VALIDATION.md`).
- **Reproducibility**: rerun of a package is bit-identical on the same machine.
- **Accessibility**: automated contrast test of the theme tokens in CI.

## 8. Roadmap
To 1.0: installers, a validation dossier, a usability round, documentation. Later: server
mode. What is done is listed in `CHANGELOG.md`.

## 9. Not in scope
Cloud upload or hosted service; automatic "best model" search that replaces the
pre-specified model; automatic test choice via normality tests (DESIGN §5.5);
metabolite identification; a statistics teaching tool.

## 10. Decisions (2026-11-20)
1. UI language: **switchable** (English / German; `ui/i18n.py`, catalogs per module in
   `ui/locale/<lang>/`, completeness enforced by `tests/test_i18n.py`). German uses "Sie".
2. Expert pages: **folded into the stages** as tabs, always one click away (the tab row
   under every stage title); old URLs keep working.
3. Plan lock: **optional**.
4. Usability round: the authors judge the acceptance
   criteria of §7 for the time being; a real round stays planned (U5).

## 11. Status
What is built is described in `DESIGN.md` and, per version, in `CHANGELOG.md`.

## 12. Simple start (2026-11-23; research by two UX agents, sources below)

Findings that drive the redesign:
- Tools that extract metadata from names (Excel Flash Fill / PROSE, Gulwani 2011;
  Wrangler, Kandel et al. 2011; BIDScoin bidsmapper + bidseditor) **propose** a
  reading over all data and let the user check the extracted values; none asks the
  user to give every token a role. Regex-level configuration (Galaxy Rule Builder)
  is where non-programmers fail. Ambiguity is resolved by offering the alternative
  readings (Mayer et al., UIST 2015).
- Recognition over recall (NN/g heuristic 6); defaults are what most users keep
  (NN/g "The power of defaults"), so a guessed value that changes results must be
  visible and confirmed once, never silent.
- Wizards suit first-time setup; for repeated work and **interdependent** steps
  (data ↔ groups ↔ plan, as here) staged disclosure breaks down (NN/g "Wizards",
  "Progressive disclosure": at most 2 disclosure levels). A single **check-your-
  answers** page with "Change" links before submit raises confidence and lowers
  errors (GOV.UK Design System). MetaboAnalyst's data integrity check and Seqera's
  "Summary → Launch" are the closest analysis-tool examples.
- Do not disable the run button silently; say what is missing (Smashing Magazine
  2021). Preflight every cheap check before a long job; show steps done for long
  jobs (NN/g progress indicators).

### 12.1 File names: read, show, confirm (built, U6)
- `sources[].names` (alternative to `layouts`): the subject ID is **searched** in the
  file name as its own part, a repeat letter directly after it, a timepoint (`T0`)
  as a separate part; everything else is ignored. Config stays the single source of
  truth (`names: {subject_id: '[A-Za-z]+_\d+', replicate: '[ab]', timepoint: '[Tt]\d+'}`).
- `metadata/naming.py` infers the reading from **all** file names (candidate ID
  shapes from the tokens, scored by names with exactly one ID, distinct IDs, dates
  ranked last; a trailing letter is a repeat only when several IDs come with two or
  more letters). The second-best reading is offered as an option card (`P_001` vs
  `001`).
- The page shows a one-line summary ("120 files · 30 persons · repeat a/b ·
  timepoints T0, T1, T2"), the table of all files with the recognised parts marked
  in the name, and a "Please check" list that never blocks: files without ID, IDs
  written in different ways (`P_001` / `P001`), persons with one repeat letter only,
  measurements recorded twice (switch: keep the latest, listed in the report). One
  primary button: "Use this reading".

### 12.2 Starting an analysis: three screens instead of six stages (built, U7)
1. **New analysis**: choose the data folder - nothing else is required. Data type
   from the file extensions, project name from the folder, project location the
   default under `~/data/breathlab/studies/` (both editable under "More options").
   Recent projects are listed for reopening.
2. **Check & start**: one page of cards in a fixed order, each with status (icon +
   word) and "Change" (opens the card's form inline; the current expert tabs are its
   "More options", so at most two levels):
   - *Files*: the summary of §12.1; must be confirmed once.
   - *Comparison*: groups proposed from the subfolders (or a label table), group
     sizes in persons and measurements, subject overlap; **which timepoints** are
     used when the names have timepoints (asked, never guessed - mixing T0 and T2
     changes the question).
   - *Analysis*: recommended representation, recording lengths (asked only when
     they differ), quick check vs full analysis.
   - On top, one plain sentence of what will happen ("Breath of group A is compared
     with group B; tested on persons the model never saw; ...") and a readiness
     line ("3 of 4 ready"). The Start button is always enabled; with open points it
     scrolls to them instead of starting.
3. **Run & results**: steps done of all steps, cancel, plain failure explanation
   (exists); afterwards the results page with "Run again" and "Copy and change"
   (opens Check & start prefilled; a new run never overwrites an old one).

The journey rail shrinks to *Project · Check & start · Results*; all current pages
stay reachable as "More options" of the cards (old URLs keep working).

As built (2026-11-23; decisions design choices):
- Groups are **proposed** only when, below the data folder (descending through single
  folders), exactly two subfolders hold measurement files; one, three or more give no
  proposal. A proposal is never saved without "Create comparison".
- The timepoint question has **no preselected answer**; the answer is stored as the
  existing contrast `scope: {timepoint: [...]}` on every comparison (no schema change)
  and survives regrouping. "All timepoints together" lists every timepoint found;
  measurements without a timepoint are then not used (said on screen).
- A new analysis starts as **quick check** (as the former guide did); the sentence on
  top and the Analysis card say so.
- Readiness counts the three cards; the cards read the files in the background
  (names, groups + timepoints, recording lengths), each phase only when its config
  sections changed. Start first waits for these reads, then runs the preflight.
- Results stage: progress of the started job(s) on top (steps done of all, cancel,
  plain failure explanation), then the run picker with "Run again" (the run's exact
  settings as a new job) and "Copy and change" (asks before replacing the project's
  settings with the run's resolved settings, then opens Check & start).
- Code: `ui/start.py` (pages + pure helpers), `ui/journey.py` (stages, cards, states),
  forms reused from `ui/guide.py` (`plan_form`, `start_analysis`, `job_progress`).

Sources: nngroup.com/articles/wizards; nngroup.com/articles/progressive-disclosure;
nngroup.com/articles/recognition-and-recall; nngroup.com/articles/the-power-of-defaults;
nngroup.com/articles/progress-indicators; design-system.service.gov.uk/patterns/check-answers;
Padhi et al. 2018 (FlashProfile, doi:10.1145/3276520); Gulwani, POPL 2011; Mayer et al.,
UIST 2015; Kandel et al., CHI 2011 (Wrangler); bidscoin.readthedocs.io (workflow);
docs.seqera.io (launchpad); smashingmagazine.com 2021 (disabled buttons).

## 13. Reordering (2026-11-30)

breathlab grew piece by piece. It can do much, but there is no single way through it,
the pipeline is set rather than agreed, and the evidence of a method cannot be checked
in one place. The reordering keeps the engine and changes the way to it.

**One sentence:** breathlab first understands the data, then proposes a fitting
analysis with reasons, the user confirms, and every result names its evidence.

### 13.1 Four screens

| Screen | Question to the user | What breathlab does |
|---|---|---|
| **1 Data** | "Did I understand your data?" | Choose a folder. The format is recognised (known, learned, or to be learned now), names and folders are read, and a **data profile** is shown: kind of data, files, persons, repeats, timepoints, devices, groups. The user confirms or corrects in place. |
| **2 Plan** | "Is this the right analysis?" | A **proposal** as a list of decisions, each with what, why (from the data profile), evidence and "Change". What the data cannot tell is asked, never guessed. Below it the checks and one start button. |
| **3 Run** | - | Progress per step, cancel, a plain explanation when it fails. |
| **4 Results** | "What did we find, how sure are we?" | The three floors stay (§5.3). The actions form three groups: report, repeat, compare and validate. |

Next to the screens there is exactly one **expert area**: the same pipeline as a graph
(view and edit) and as YAML. It is the only place for changes beyond the proposal, and
such a change is shown as a deviation from the proposal in the plan and in the report.

### 13.2 What replaces what

| Before | After |
|---|---|
| project created with a silent pipeline | a proposal the user confirms |
| facts recomputed in five places | one stored data profile |
| four ways to describe file names | the recognised reading, corrected in place |
| format learned per project, names per project | a format entry with its names, reused |
| plan form, 33 settings, 17 packages, variants, editor, YAML all write the pipeline | one options register, one writer |
| citations as free text in about 20 modules | one reference register with a status |
| three status systems, six start buttons | the checks, one start path |
| `breathlab ui` in a browser | an installed program with its own window (the browser mode stays) |

### 13.3 Evidence rule
Everything breathlab can do is **backed or labelled**: checked literature, a named
standard, or the visible label "choice of breathlab without a source".
A method or default with none of these is removed, or the value has no default and is
asked. The same rule holds for the proposal: a rule without evidence is a question.

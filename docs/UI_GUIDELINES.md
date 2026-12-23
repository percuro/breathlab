# breathlab — UI guidelines (2026-11-23, applied to all pages)

Companion to `CONCEPT.md` §6 (visual language). Applies to every page in `ui/`. Rule of
thumb: **pages never write raw Quasar props, colours or pixel sizes**. They call
`ui/theme.py` helpers, and only `theme.py` holds props, tokens and CSS. My own
judgements are marked *(assessment)*. Sources are linked. Prototype checked against
NiceGUI 4.0.0 / Quasar 2.35.2 in light and dark mode.

## 1. Page anatomy (stage tabs, especially the expert tabs)

```
Stage title + lead                       (exists: app.py stage frame)
Tab row                                  underline tabs, §6.6
Tab intro: one sentence, ≤ 2 lines       .bl-lead, no second paragraph
[Section nav]                            only when the tab has ≥ 3 sections
Status strip                             one line: icon + word + "show in Checks"
Section card 1 … n                       theme.section()
Footer: the one primary action           right-aligned, last element
```

- **Widths**: guided tabs `.bl-page` (46 rem). Expert form tabs use `.bl-page-form`
  (60 rem). Use `.bl-page-wide` (80 rem) only for tables and graphs. Never stretch a
  form field across 80 rem.
- **Section card** (`theme.section(title, purpose)`): the header holds the title (h2),
  a one-line purpose in muted text, and an optional status chip and actions on the
  right. A 1 px line separates the header from the body. The body comes next, then an
  optional footer row for section actions. Number section titles ("1 Label tables")
  only when the order matters.
- **Grouping many options** (Atlassian Form: sections with "concise section title",
  https://atlassian.design/components/form/usage; NN/g: group related fields,
  https://www.nngroup.com/articles/web-form-design/):
  - One section per user goal ("Where the files are", "How names are read"). The
    split never follows the data model.
  - Within a section, put fields in a `theme.form_grid(2)`. Short related fields
    share a row. Long fields (paths, patterns, YAML) span both columns. NN/g
    recommends one column with a "short, related fields" exception. The guided pages
    stay one column. Expert sections use 2 columns only for short fields
    *(assessment)*.
  - Repeated objects (sources, label tables, cohorts, comparisons, steps) form a
    **list**. Each item is one row or expansion with a summary line (name · key facts
    · status). Items are collapsed by default; the first item and any item with a
    problem start open. "Add …" is one button at the end of the list that opens a
    dialog or an empty item. Never use a free-standing "input + Add button" pair.
- **Progressive disclosure: at most 2 levels** below the tab (section →
  "More options" expansion). Deeper nesting "typically has low usability"
  (https://www.nngroup.com/articles/progressive-disclosure/). Don't put an expansion
  inside an expansion or a toggle-tab inside an expansion.
- **Long tabs** (≥ 3 sections or > 2 screen heights) get `theme.section_nav(items)`: a
  sticky row of anchor links under the tab row (`position: sticky; top: 0`).
- **Problems and status**:
  - Tab level: one status strip at the top. When there are no problems, show nothing
    and leave it to the Checks panel. Never repeat "No problems found" for each
    section.
  - Section level: a status chip in the section header.
  - Field level: the error text under the field (§3).
- **Empty states** (`theme.empty_state`): an icon (48 px, muted), a title ("No runs
  yet"), one sentence on why it is empty, and the next action as a button. No raw
  paths, no "No data available", no warning triangle for a normal empty state
  (https://www.nngroup.com/articles/empty-state-interface-design/).
- **One primary button per tab.** Carbon: "Each page should have only one primary
  button" (https://carbondesignsystem.com/components/button/usage/). Section "Apply"
  buttons are secondary (§4) and appear only while the section has unsaved edits. The
  section header then shows an "Unsaved" chip.

## 2. Spacing, grid, typography

**Spacing scale (4 px base)**: 4 · 8 · 12 · 16 · 24 · 32 · 48 px. Tailwind classes
`gap-1/2/3/4/6/8/12` map to these values. Inside a field, label→control and
control→help are 4 px apart. Between fields: 16 px vertically, 24 px horizontally
(grid columns). Section padding is 24 px (header 16 px vertically). Sections are
24 px apart; sections and the page footer are 32 px apart.

**Widths of controls** (GOV.UK: inputs "the right size for the content",
https://design-system.service.gov.uk/components/text-input/; Atlassian offers fixed
lengths). Classes: `.bl-w-xs` 6 rem (numbers, k, seeds), `.bl-w-s` 12 rem (ids,
short choices), `.bl-w-m` 20 rem (names, selects), `.bl-w-full` (paths, patterns,
multi-selects). Inside `form_grid`, controls default to full cell width.

**Type scale** (one family: Inter/system; mono: `ui-monospace, "JetBrains Mono",
Menlo, monospace`):

| Role | Size / weight / line | Class |
|---|---|---|
| Page title | 1.6 rem / 600 / 1.25 | `.bl-title` (exists) |
| Section title (h2) | 1.125 rem / 600 / 1.5 rem | `.bl-h2` |
| Sub-group title (h3) | 0.9375 rem / 600 | `.bl-h3` |
| Body, lead | 1 rem / 400 / 1.5 | default, `.bl-lead` |
| Field value | 0.9375 rem / 400 | CSS on `.q-field__native` |
| Field label | 0.875 rem / 500 | `.bl-label` |
| Help, caption, table header | 0.8125 rem / 400 (header 600) | `.bl-help` |
| Code, paths, patterns, ids | 0.875 rem mono | `.bl-mono` |

Text the user must read is never below 0.8125 rem (13 px), so Quasar `text-xs`
(12 px) is not used. Use at most three sizes per section.

## 3. Form controls: one field style

**Style: outlined, dense, label above the field.** Labels sit "above a form field" and
"left-aligned" (Atlassian). NN/g puts labels "immediately above the field". Placeholder
text is never a label: "Do not use placeholder text in place of a label, or for hints
or examples" (GOV.UK); placeholders are harmful
(https://www.nngroup.com/articles/form-design-placeholders/). Material 3 has both
filled and outlined fields. Outlined has less visual emphasis, which suits forms with
many fields (https://m3.material.io/components/text-fields/guidelines; *unverified,
page not machine-readable*). Do not mix styles.

Why not Quasar's floating `label=`: an empty field shows the label as large grey text,
and a filled one shows it as tiny text. Long German labels get truncated
("Vorgabe hinzufügen (Dateinam…"), and the field looks different depending on its
value. That is the main cause of the "cheap" look *(assessment)*.

**Defaults, set once** in `theme.install_defaults()`, called at app start before any
element is created. `default_props` is per class and copied at subclass creation, so
set it on each class:

| Control | NiceGUI | Default props |
|---|---|---|
| Text | `ui.input` | `outlined dense hide-bottom-space no-error-icon color=primary` |
| Multi-line / patterns | `ui.textarea` | same + `autogrow`. Use `ui.codemirror` for YAML/patterns, §6.5 |
| Number | `ui.number` | same + `suffix=<unit>` per use; `min`/`max`/`step` from the model |
| Select | `ui.select` | same + `options-dense behavior=menu popup-content-class=bl-menu` |
| Multi-select | `ui.select(multiple=True)` | + `use-chips`; add `with_input=True` if > 15 options |
| Switch | `ui.switch` | `color=primary dense`; text is the label, written as the ON state |
| Button | `ui.button` | `no-caps unelevated` |
| Table | `ui.table` | `flat bordered dense` + class `bl-table` |
| Expansion | `ui.expansion` | `header-class=bl-exp-head` + class `bl-section` |

**Field anatomy** (`theme.field(label, help="", *, optional=False, span=False)`):
`<label class="bl-label" for=uid>` → control (`.props(f"for={uid}")`, so the label is
programmatically bound) → help in `.bl-help` (one short sentence, no full stop,
GOV.UK). An error (`validation=`) replaces the help text in `--q-negative`, and the
border turns red. Mark optional fields "(optional)". Required fields are not marked
(NN/g: "clearly label them as optional").

**Row editors** (pairs, conditions, comparisons): show column headers once above the
rows in `.bl-label`. Controls in rows get no label; set
`.props('aria-label="<column>"')` instead. Rows are 40 px high and the remove button is
an icon button (§4) at the row end.

**Choosing the control**: 2–4 options that matter → `theme.OptionCards` (guided) or
segmented `ui.toggle` (expert). 5–15 → select. > 15 → select with filter. A choice that
triggers an action ("add from template") is **not** a select. Use a menu button
instead: `ui.button("Add source", icon="add")` + `ui.menu()` items.

**Path picker** (`widgets.path_input`): mono input in a full-width cell plus an outline
icon button (40 × 40, `folder_open`, tooltip "Browse"). Show paths relative to the
project folder when they lie inside it. Show the full path in the tooltip.

**CSS for `theme.CSS`** (prototype-checked):

```css
:root{--bl-line-strong:#788a8a;--bl-field-bg:#fff}           /* 3.4:1 on bg: WCAG 1.4.11 */
.body--dark{--bl-line-strong:#5f7474;--bl-field-bg:#162020}  /* 3.1:1 on card */
.q-field--outlined .q-field__control{border-radius:8px;background:var(--bl-field-bg);padding:0 12px}
.q-field--outlined .q-field__control:before{border-color:var(--bl-line-strong)}
.q-field--outlined:hover:not(.q-field--disabled) .q-field__control:before{border-color:var(--bl-text)}
.q-field--outlined.q-field--focused .q-field__control:after{border-width:2px;border-color:var(--bl-accent)}
.q-field--dense .q-field__control,.q-field--dense .q-field__marginal{min-height:40px;height:auto}
.q-field__native,.q-field__input{font-size:.9375rem;color:var(--bl-text)}
.q-field__suffix{color:var(--bl-muted)}
.bl-label{font-size:.875rem;font-weight:500;line-height:1.25rem;color:var(--bl-text)}
.bl-help{font-size:.8125rem;line-height:1.125rem;color:var(--bl-muted)}
.bl-field{display:flex;flex-direction:column;gap:4px;min-width:0}
.bl-grid{display:grid;grid-template-columns:repeat(var(--cols,2),minmax(0,1fr));gap:16px 24px;width:100%}
.bl-grid>.bl-span{grid-column:1/-1}
@media (max-width:640px){.bl-grid{grid-template-columns:1fr}}
.bl-menu{border:1px solid var(--bl-line);border-radius:8px;padding:4px;box-shadow:0 8px 24px rgb(16 40 40/.14)}
.bl-menu .q-item{min-height:36px;border-radius:6px}
.bl-menu .q-item--active{background:var(--bl-accent-soft);color:var(--bl-accent);font-weight:500}
.q-field .q-chip{border-radius:6px;background:var(--bl-accent-soft);color:var(--bl-text)}
.bl-section{background:var(--bl-card);border:1px solid var(--bl-line);border-radius:12px;width:100%}
.bl-section>*{align-self:stretch}            /* NiceGUI columns use align-items:flex-start */
.bl-section-head{padding:16px 24px;border-bottom:1px solid var(--bl-line)}
.bl-section-body{padding:20px 24px 24px}
.q-btn{border-radius:8px;min-height:36px;font-weight:500;letter-spacing:0}
.bl-table thead th{font-size:.8125rem;font-weight:600;color:var(--bl-muted);background:var(--bl-bg)}
.bl-table td{font-variant-numeric:tabular-nums}
:focus-visible{outline:2px solid var(--bl-accent);outline-offset:2px}
.body--dark .text-primary{color:var(--bl-accent)!important}  /* #00796b on dark card = 2.9:1 */
.body--dark .text-negative{color:#ef9a9a!important}
.body--dark .text-positive{color:#81c784!important}
.body--dark .text-warning{color:#ffb74d!important}
```

## 4. Buttons

| Level | Use | Props |
|---|---|---|
| Primary | the one main action of the tab (next stage, start run) | default (filled teal) |
| Secondary | independent, less prominent actions: Apply section, Preview, Load | `outline color=primary` |
| Quiet | add row, show more, back, cancel | `flat color=primary` |
| Danger | remove a source/table/cohort | `flat color=negative`; confirm in a dialog whose confirm button is filled `color=negative` |
| Icon only | row actions (remove, move, browse) | `flat round dense`, icon `color=grey-8` → token, **always** `.tooltip()` and `aria-label` |

Carbon's names for these levels are primary / tertiary (outline) / ghost / danger.
Button labels are verb + object, ≤ 3 words ("Add source", "Apply cohorts"), with no
parentheses. Put icons only on primary and quiet buttons whose meaning is clear (add,
check, play). Row remove icons are neutral; red appears on hover and in the confirm
dialog *(assessment: a column of red × marks reads as errors)*. Order in a button row:
primary on the right of the footer; secondary and quiet to its left; danger far left
or in a ⋮ menu.

## 5. Colour, contrast, accessibility (WCAG 2.2 AA)

- **Teal** is only for: the primary button, the selected state, focus, links, and
  active tabs. **Status colours** are only for status, always as icon + word
  (WCAG 1.4.1).
- **Tokens only.** No `bg-white`, `bg-blue-1`, `text-grey-7/8`, `text-orange-9` in
  pages; they break dark mode. Use `var(--bl-card)`, `--bl-accent-soft`, `.bl-muted`,
  `text-warning`.
- **Contrast** (computed): muted text 5.6:1 on card. Accent on card 5.3:1, and 4.6:1
  on accent-soft. The **warning `#b26a00` is only 4.24:1** on white: change the token
  to `#9a5b00` (5.4:1) (`# NEW: WCAG 1.4.3 contrast`). Grey placeholder text
  (Quasar `text-grey`, 2.5:1) is not allowed. Field borders must reach 3:1 (1.4.11,
  https://www.w3.org/WAI/WCAG22/Understanding/non-text-contrast). The old `--bl-line`
  (1.3:1) is only for decorative dividers.
- **Targets** are ≥ 24 × 24 px (2.5.8,
  https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum). Icon buttons are
  32 px, fields 40 px, buttons 36 px.
- **Focus**: every interactive element shows the 2 px teal outline (2.4.7).
  `OptionCards` and list rows are `div`s with click handlers. They need `tabindex=0`,
  `role="radio"` / `role="option"`, `aria-checked` and Enter/Space handling.
- **Motion**: wrap transitions in `@media (prefers-reduced-motion: no-preference)`.

## 6. Composite components

1. **Step list row** (pipeline): 40 px high and one line, never centred or wrapped.
   - Left: a stage chip (fixed 6 rem, neutral `--bl-bg` fill, 12 px/500, text
     `--bl-muted`).
   - Next: the step name (body/500) and the function id in `.bl-mono .bl-muted`, with
     an ellipsis.
   - Right: actions (move up/down, remove) are visible only on hover, focus or
     selection; otherwise put them in one ⋮ menu.
   - Selected: `--bl-accent-soft` background + 3 px accent left border.
   - Nested steps: indented 24 px with a 1 px tree line.
2. **Tables** (`theme.data_table`):
   - `flat bordered dense`, rows ≈ 36 px, header in `--bl-bg`.
   - Numbers right-aligned in tabular figures; ids and files in mono.
   - Status as a chip with icon + word.
   - Translated column labels (the raw field name only as a tooltip).
   - `virtual-scroll` with `max-height:60vh` and a sticky header for > 20 rows; wide
     tables scroll horizontally inside the card.
   - Set `no-data-label` from `tr()`.
   - Tables that can show IDs carry a "Local view" chip in the section header
     (CONCEPT §4.7).
3. **Expansions**: the header shows the title + a one-line summary + a status chip.
   The icon appears only if it adds meaning. The body uses section padding.
4. **Toolbar** (`theme.toolbar()`): one row above a list. Left: "Add …" menu button.
   Right: view switches and toggles. 8 px gaps, 40 px high.
5. **YAML / pattern editor**: `ui.codemirror(language="YAML")` inside a section with
   a 1 px `--bl-line-strong` border, radius 8, `min-height:12rem`. The syntax help
   goes directly under it in `.bl-help` and is never truncated.
6. **Tabs**: one style app-wide is **underline tabs**: text `--bl-muted`; active =
   accent text + 2 px accent bottom border, no fill. Filled teal tabs look like
   primary buttons and compete with them. Inner sub-tabs use the same style, or a
   segmented toggle when it switches a mode.
7. **Graphs** (Mermaid): put them in their own section, on a `--bl-card` background
   rather than `bg-white`. Node text must be ≥ 12 px at 100 % zoom; otherwise offer
   "Fit / 100 %" and scroll. The list and the graph switch (segmented toggle) instead
   of being stacked.

## 7. Microcopy

- Use sentence case everywhere
  (https://learn.microsoft.com/en-us/style-guide/capitalization). Labels are nouns of
  ≤ 4 words. Explanations go into help text, never into the label or brackets.
- Labels name the thing ("Outer folds"). The parameter name (`outer_k`) goes in help
  or a tooltip in mono, for experts.
- Numbers carry their unit (`suffix="s"`, "folds", "repeats"). Show the default and
  its source in help: "Default 5 (Varma & Simon 2006)".
- Help text is one sentence and gives an example ("e.g. **/*.nos"), not a rule list.
- Errors say what to do: "Enter a whole number from 2 to 20", not "invalid".
- One word per concept across tabs (e.g. "Start analysis", not "Run (queue)" in one
  place and "Save and start" in another). Every string goes through `tr()`; no English
  leftovers ("column", "No data available").

## 8. Review checklist (per PR touching `ui/`)

No raw `.props()`/colour classes in pages · one primary button · every control has a
visible label · no text < 13 px · no `bg-white`/`grey-N` · ≤ 2 disclosure levels · empty
state defined · checked in dark mode · keyboard reaches every action with visible focus.

## 9. Implementation notes (2026-11-23)
- Dark mode uses a lighter teal (`#4db6ac`) as `--q-primary` with dark text on filled
  buttons (Material dark pattern), because `#00796b` text on the dark surface is
  2.9:1. The YAML editor is inverted in dark mode via CSS until CodeMirror gets a
  dark theme switch.
- NiceGUI buttons default to `color=primary`; neutral buttons (rail, tabs, icon
  buttons) pass `color=None`.
- Shared building blocks live in `theme.py` (2026-11-23 cleanup and U2): segmented
  toggle, dialog card + confirm, unsaved tracking (`Pending`), table rows, status
  chip/line (kind `neutral` for a status that is neither good nor bad news), group,
  expansion section, stat tile, explain button ("?": what / how / source), icon array,
  figure tile. Open: the definition row in `views.py`; Mermaid node colours in dark
  mode; readable `title`s for step parameters (labels are humanised names, English).

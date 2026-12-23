# Contributing to breathlab

Thank you for helping. breathlab analyses clinical research data, so two rules come
before everything else:

1. **No study data, ever.** Issues, pull requests, tests and examples contain synthetic
   data only (`tests/synth/` holds the generators). A pre-commit guard refuses data files.
2. **Analysis code needs a source.** A new or changed analysis step cites the literature
   it follows; new numbers and defaults are marked `# NEW: <reason / citation>`; a citation
   that was not checked against the source is marked as unverified. Nothing
   outcome-dependent runs outside the cross-validation loop unless it is descriptive and
   never feeds a model.

## Setup

```bash
uv sync
uv run pre-commit install
uv run ruff check . && uv run ruff format --check . && uv run pytest -q
```

## How we work

- `docs/DESIGN.md` is the single source of truth for decisions; a change of behaviour
  updates it in the same pull request. Comments that name "dev log" and a milestone
  (M12, U7, R10) point to the authors' development log, which is not in this repository.
- Every computation on the data is its own pipeline step with typed inputs and outputs,
  a parameter model, a stage and a scope (`docs/DESIGN.md` §5.5).
- Console output and shareable files never name a sample or a person; per-sample output
  goes to the run's `private/` folder.
- UI texts are written in English and wrapped in `tr(...)`; every text needs its German
  translation (`tests/test_i18n.py` checks this).
- New file formats: prefer a format description (`breathlab formats infer`) over code;
  a coded reader is a plugin (`breathlab.readers` entry point) with a declared signal kind.

By contributing you agree that your contribution is licensed under the Apache License 2.0.

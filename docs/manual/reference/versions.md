# Versions of the files breathlab writes

How breathlab reads a file written by an older or a newer version of itself (dev log
M23 C).

| File | Version | Older | Newer |
|---|---|---|---|
| project / run config | `schema_version` (missing = 1) | migrated in memory on load; `breathlab config migrate` rewrites the file | refused: update breathlab |
| frozen package `package.json` | `schema` 1-2 | read (schema 1 = pickle) | refused |
| `results.json` (results page) | `version` 1 | read | not shown; the run's report and tables still are |
| run `manifest.json` | `schema` 1 | read; new keys are only added | read |
| job database | `PRAGMA user_version` 1 | migrated in place when opened | used as it is |
| format descriptions | none; their hash is part of the reader version | - | - |
| node cache | step and reader versions in the key | recomputed | recomputed |

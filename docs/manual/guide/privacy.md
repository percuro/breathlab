# Where your data stay

- breathlab runs on your computer; the user interface is bound to `127.0.0.1` and
  answers only requests addressed to this computer.
- The only network request breathlab makes by itself is the version check: at the start
  it asks GitHub for the latest version. Nothing about you, your projects or your data is
  sent (GitHub sees your IP address, as with every visit), nothing is installed, and
  without a connection it stays silent. Switch it off on the help page (section
  "Version") or with `breathlab version-check --off`.
- Your measurement files are only read, never changed.
- Every run folder has `shareable/` (aggregates only: report, tables, figures) and
  `private/` (everything that names a sample or a person: per-sample tables, logs with
  IDs, error messages). The console and the shareable log show error ids, not
  messages that could contain a file or person name.
- Share only `shareable/`. Never post files of `private/`, study data or sample IDs in
  an issue.
- The demo project is synthetic and says so wherever it appears.

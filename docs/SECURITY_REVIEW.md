# Security review of the local mode (dev log M23 E, 2026-11-26)

Scope: breathlab as built on branch `u14-m23-stability`, run by one person on their own
computer (`breathlab ui`, `breathlab run`, the worker). Server mode (dev log M9) is
not built and needs its own review (authentication, roles, per-user folders).

## What is protected, against whom

- **The person's computer** against files that come from elsewhere: data files from a
  collaborator or a public repository, project files (YAML), format descriptions,
  spectral libraries (MSP), frozen model packages, plugins.
- **The local web UI** against other web pages open in the same browser.
- **Study data** against leaving the computer (DESIGN §2): no network calls
  except the version check (finding 16), no telemetry, sample IDs only in `private/`.

Not in scope: someone who can already write to the person's files or run programs as
that person (they need no breathlab weakness), and other people with an account on the
same computer (see "Known limits").

## Findings and what was done

| # | Area | Finding | Done |
|---|---|---|---|
| 1 | Frozen model packages | `model.joblib` was a pickle: loading a package from someone else could run any code | Fixed in M23 A: skops with an allowlist of types; a pickle only with `trust_pickle` |
| 2 | Frozen model packages | `trust_pickle: true` in a config was enough, but a config can come from the same person who sent the package | Fixed: the model's hash must also be trusted on this computer (`<BREATHLAB_HOME>/trusted_models.json`: the validate dialog, `breathlab trust-model`, or a pickle frozen on this computer) |
| 3 | Local UI | NiceGUI binds to 127.0.0.1, but answered any `Host`: a web page could point its own domain at 127.0.0.1 (DNS rebinding) and use the UI (read results, edit the project, start jobs) | Fixed: `TrustedHostMiddleware` for `127.0.0.1` / `localhost`, also for the websocket; checked with the running app (local 200, foreign host 400, also the socket.io handshake) |
| 4 | Local UI | `/report/<run>` used the run name in a path (a glob) before checking it | Fixed: the name is checked first (the file itself was already confined to the run's `shareable/` folder) |
| 5 | Node cache | Results of steps are cached as joblib pickles in `<BREATHLAB_HOME>/cache` | Kept: only breathlab of the same person writes and reads it; whoever can write there already has that person's rights. Server mode must keep one cache per person |
| 6 | Project files | YAML is read with a `SafeLoader` subclass (rejects duplicate keys); no other `yaml.load` | Nothing to do (ruff S506 flags the subclass: false positive) |
| 7 | Project files | A config names steps and readers by their registered names; it cannot import code. Format descriptions are declarative and validated | Nothing to do |
| 8 | HTML report | Opened in the browser from the UI's origin, so a script in it could act on the UI | Checked: every table goes through pandas `to_html(escape=True)`, every template value through Jinja's autoescape; the `Markup` pieces (ruff S704) are built only from those escaped tables and `markupsafe.escape` |
| 9 | UI HTML | `ui.html` is used for a label (escaped), the help of form fields (escaped) and the icon array (generated numbers, escaped label) | Nothing to do |
| 10 | Data files | mzXML is parsed with `xml.etree` (ruff S314); Python 3.12 with expat 2.8.4 limits entity expansion and fetches no external entities; pymzml and openpyxl the same | Nothing to do; `defusedxml` not needed |
| 11 | Data files | ZIP containers (format detection) are opened only to read the names | Nothing to do |
| 12 | Processes | `subprocess` with fixed argument lists, no shell (worker, `taskkill` on Windows, `git` for the run manifest) | Nothing to do (ruff S603/S607: no untrusted input) |
| 13 | Plugins | A plugin is code; installing one means trusting it | Documented (`docs/PLUGINS.md`); a failing plugin is skipped (M23 B); a frozen model names its plugin steps |
| 14 | Privacy | Errors with their messages go to `private/errors/`, the console and shareable logs get the error id only | Nothing to do |
| 15 | Spectral libraries | MSP files are read as text; nothing is executed | Nothing to do |
| 16 | Version check (added in 0.2.0) | At the start the app asks `api.github.com` for the latest release (HTTPS, certificate checked, 5 s, at most 1 MB) | The request has a generic `User-Agent` and no data; from the answer only a version number of the form `x.y.z` is used, and the links shown are built in the program; nothing is downloaded or installed; can be switched off |

Checks run: `ruff check --select S` once over `src/` (35 hits: 18 `assert`, 7
`Markup`, 7 `subprocess`, 1 XML, 1 YAML, 1 `try`-`except`-`continue`; each looked at,
see the table; the rule set is not switched on permanently), a search for `pickle`,
`joblib.load`, `yaml.load`, `eval`, `exec`, `shell=True`, network modules and file
uploads, and the tests in `tests/test_security.py` and `tests/test_frozen_package.py`.

## Known limits

- **Other accounts on the same computer** can open `http://127.0.0.1:<port>` while the
  UI runs and use it as the person who started it; local mode has no login. On a shared
  computer, close breathlab after use (it ends itself 60 s after the last tab closes by
  default) or wait for server mode.
- **Dependency vulnerabilities** were not checked against an online database: `pip-audit`
  sends the list of installed packages to that service and runs only when someone starts it on purpose. CI (`.github/workflows/ci.yml`) has a licence check, not a vulnerability check.
- **Native window**: the same server and the same host check; not tested on Windows or
  macOS.

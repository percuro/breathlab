# Installation

breathlab needs Python 3.12 or newer. It is installed
from its source folder with [uv](https://docs.astral.sh/uv/) (on Arch Linux:
`sudo pacman -S uv`).

## Install as a program (Linux)

```bash
git clone https://github.com/percuro/breathlab.git
cd breathlab
scripts/install_linux.sh              # window and PDF reports
scripts/install_linux.sh --deep       # also PyTorch for the CNN (about 1 GB more)
```

breathlab then appears in the application menu, and `breathlab-app` (its own window) and
`breathlab` (all commands, e.g. `breathlab ui`, `breathlab resources`) work in every
terminal. The program has its own environment with exactly the package versions of
`uv.lock`, and it is a snapshot: work in the source folder does not change it. Every run
records the commit it was built from (`git` in `manifest.json`, with `installed: true`;
`dirty` when the folder had uncommitted changes).

- **Update**: see below.
- **Remove**: `scripts/install_linux.sh --uninstall` (program, menu entry and icon; your
  data home stays).
- `~/.local/bin` must be on the `PATH`; if it is not, `uv tool update-shell` and a new
  terminal.
- PDF reports need the Pango library of the system (on Arch Linux: `pango`, usually
  present).

## Update

breathlab looks for a new version at every start and shows a notice on the start page.
It installs nothing by itself. To update, in the folder `breathlab` you cloned:

```bash
git pull
scripts/install_linux.sh       # with --deep if you installed it that way
```

Then quit breathlab and start it again. Your projects and runs stay. `breathlab
version-check` looks by hand; `breathlab version-check --off` (or the switch on the help
page) turns the check at the start off, `--on` turns it on again.

## From the source folder (development)

```bash
uv sync                        # the environment from uv.lock
uv run breathlab --version
uv run breathlab ui            # the user interface in your browser (127.0.0.1:8080)
uv sync --extra app            # optional: breathlab in its own window
uv run breathlab-app           # its own window (else the browser), on a free port
```

A package that needs no Python (one folder with the program) is built for the computer
it is built on: `uv run --group build --extra app python scripts/build_app.py --check`
writes `dist/breathlab/`. Installers for Windows and macOS are not made yet.

Optional parts:

- **PDF reports**: `uv sync --extra pdf` (WeasyPrint; it needs the Pango library of the
  system, present on most Linux systems).
- **Convolutional network** on eNose curves: `uv sync --extra deep` (PyTorch).
- **Own window** instead of the browser: `uv sync --extra app` (pywebview; Qt on Linux).

Where breathlab keeps its files: the *data home*, `~/data/breathlab` by default
(`BREATHLAB_HOME` changes it) - run folders, the cache, the job queue, the demo project.
Keep it out of folders that a cloud client synchronises; breathlab warns when it finds
one.

How many processor cores breathlab uses: every core but one by default. Change it on the
Run screen (section "Computing power") or with `breathlab resources --cpus 6`; there you
also set how many analyses run at the same time (`--jobs 2`), which share the cores.
`breathlab resources` shows the current values; `auto` returns to the default. For one
run started on the command line, `breathlab run <config> --cpus 4`; the environment
variable `BREATHLAB_CPUS` does the same for everything started from that shell. The
number of cores changes the run time, never the results, and a run with other cores
reuses the cached steps.

The per-run steps of GC-MS and GC-IMS use at most half the cores and at most six worker
processes (each needs about 250 MB plus one run), within the cores above;
`BREATHLAB_N_JOBS` sets their number.

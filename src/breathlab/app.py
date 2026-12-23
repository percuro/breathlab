"""The desktop entry of breathlab (DESIGN §9 R6): ``breathlab-app``.

Opens breathlab in its own window when pywebview is installed (extra ``app``), else in
the browser, on a free local port. In a package made by PyInstaller the same binary
also runs the jobs: the worker starts it with ``--breathlab-job`` (there is no Python
to call with ``-m``).
"""

from __future__ import annotations

import argparse
import importlib.util
import multiprocessing
import sys

JOB_FLAG = "--breathlab-job"


def has_window() -> bool:
    """pywebview is installed: breathlab can open its own window."""
    return importlib.util.find_spec("webview") is not None


def job_command() -> list[str]:
    """How a job process is started: the package binary, or this Python with ``-m``."""
    if getattr(sys, "frozen", False):
        return [sys.executable, JOB_FLAG]
    return [sys.executable, "-m", "breathlab.jobs.execute"]


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()  # the parallel folds of joblib in a frozen app
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == [JOB_FLAG]:
        from breathlab.jobs.execute import main as run_job

        return run_job(argv[1:])
    parser = argparse.ArgumentParser(prog="breathlab-app", description=__doc__)
    parser.add_argument("--browser", action="store_true", help="Use the browser, not a window")
    parser.add_argument("--no-browser", action="store_true", help="Open nothing (a server)")
    parser.add_argument("--port", type=int, default=0, help="Local port (0: a free one)")
    args = parser.parse_args(argv)
    from nicegui import native

    from breathlab.ui.app import run_ui

    window = has_window() and not (args.browser or args.no_browser)
    run_ui(
        port=args.port or native.find_open_port(),
        show=not args.no_browser,
        native=window,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - the package binary
    sys.exit(main())

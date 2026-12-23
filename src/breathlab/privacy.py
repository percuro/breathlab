"""Shareable vs private output.

Two loggers:

* ``breathlab`` (shareable): console and ``<run>/logs/run.log``. Must never name an
  individual sample or subject.
* ``breathlab.private``: only ``<run>/private/private.log``. Anything that names a
  sample goes here.

Exceptions are a classic leak (messages and tracebacks often contain IDs or file
names). :func:`report_exception` writes the traceback to ``private/errors/`` and logs
only an error ID and the exception class on the shareable side.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import traceback
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from breathlab import paths

SHAREABLE = "breathlab"
PRIVATE = "breathlab.private"
_FORMAT = "%(asctime)s %(levelname)-7s %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_CONSOLE_TAG = "_breathlab_console"


def get_logger() -> logging.Logger:
    """The shareable logger (console + run log)."""
    return logging.getLogger(SHAREABLE)


def private_logger() -> logging.Logger:
    """The private logger (``private/private.log`` of the active run only)."""
    logger = logging.getLogger(PRIVATE)
    logger.propagate = False
    logger.setLevel(logging.INFO)
    return logger


class _QuietErrorsMixin:
    """A failing handler must not print a traceback: Python's default ``handleError``
    dumps the exception being handled, which may name a sample."""

    def handleError(self, record: logging.LogRecord) -> None:
        if logging.raiseExceptions and sys.__stderr__ is not None:
            with contextlib.suppress(Exception):
                sys.__stderr__.write(f"breathlab: logging failed in {type(self).__name__}\n")


class _StderrHandler(_QuietErrorsMixin, logging.StreamHandler):  # type: ignore[type-arg]
    """Writes to the *current* ``sys.stderr`` (survives redirections and test runners)."""

    def __init__(self) -> None:
        super().__init__(sys.stderr)

    @property  # type: ignore[override]
    def stream(self):  # type: ignore[no-untyped-def]
        return sys.stderr

    @stream.setter
    def stream(self, value) -> None:  # type: ignore[no-untyped-def]
        pass


class _FileHandler(_QuietErrorsMixin, logging.FileHandler):
    pass


def configure_console(level: int = logging.INFO) -> None:
    """Attach a console handler to the shareable logger (idempotent)."""
    logger = get_logger()
    logger.setLevel(level)
    if not any(getattr(h, _CONSOLE_TAG, False) for h in logger.handlers):
        handler = _StderrHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        setattr(handler, _CONSOLE_TAG, True)
        logger.addHandler(handler)


@contextmanager
def run_logging(logs_dir: Path, private_dir: Path) -> Iterator[None]:
    """Route both loggers into the folders of one run for the duration of the block."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    shareable_handler = _FileHandler(logs_dir / "run.log", encoding="utf-8")
    private_handler = _FileHandler(private_dir / "private.log", encoding="utf-8")
    for handler in (shareable_handler, private_handler):
        handler.setFormatter(logging.Formatter(_FORMAT, _DATEFMT))
    shareable, private = get_logger(), private_logger()
    if shareable.level == logging.NOTSET:
        shareable.setLevel(logging.INFO)
    shareable.addHandler(shareable_handler)
    private.addHandler(private_handler)
    try:
        yield
    finally:
        shareable.removeHandler(shareable_handler)
        private.removeHandler(private_handler)
        shareable_handler.close()
        private_handler.close()


def record_exception(exc: BaseException, private_dir: Path | None = None) -> tuple[str, Path]:
    """Write the full traceback to ``<private_dir>/errors/<id>.txt``; return (id, file)."""
    error_id = uuid.uuid4().hex[:8]
    folder = (private_dir or paths.private_dir()) / "errors"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{error_id}.txt"
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    target.write_text(f"{datetime.now():%Y-%m-%d %H:%M:%S}\n{text}", encoding="utf-8")
    return error_id, target


def report_exception(exc: BaseException, private_dir: Path | None = None) -> str:
    """Record ``exc`` privately and log a sample-free pointer on the shareable side."""
    error_id, target = record_exception(exc, private_dir)
    get_logger().error(
        "error %s: %s (message and traceback only in %s)",
        error_id,
        type(exc).__name__,
        target,
    )
    return error_id

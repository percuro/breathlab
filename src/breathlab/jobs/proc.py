"""Process control for job processes on POSIX and Windows (dev log M12).

A job is started in its own process group so that it and the helper processes it starts
(joblib workers) can be ended together. Only two callers end a tree: the worker for its
own child, and a job for itself - never a PID read from the database.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from typing import Any, NoReturn


def spawn_options() -> dict[str, Any]:
    """``subprocess.Popen`` options that give the child its own process group."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


def _taskkill(pid: int) -> None:
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, check=False)


def kill_tree(process: subprocess.Popen[bytes]) -> None:
    """Hard stop of a child started with :func:`spawn_options` and of its helpers."""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        _taskkill(process.pid)
        return
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def end_own_tree(exit_code: int) -> NoReturn:
    """Last resort of a job that was asked to stop and did not return: end this process
    and its helpers at once. The caller records the job state first."""
    if sys.platform == "win32":
        _taskkill(os.getpid())
    elif os.getpgrp() == os.getpid():  # started by the worker: leader of its own group
        os.killpg(os.getpid(), signal.SIGKILL)
    os._exit(exit_code)

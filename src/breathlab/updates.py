"""Is there a newer breathlab? The version check (DESIGN §2).

At every start of the user interface one request asks GitHub for the latest release of
breathlab, in the background and without waiting for it. The request carries nothing
about the user, the project or the data, not even the installed version. Nothing is
downloaded or installed. Without a connection the check stays silent. It is the only
network request breathlab makes by itself, and it can be switched off (setting
``version_check``, or ``BREATHLAB_VERSION_CHECK=off`` for one shell).
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.request
from dataclasses import dataclass
from typing import Literal

from breathlab import __version__, settings_store

REPOSITORY = "https://github.com/percuro/breathlab"
LATEST_URL = "https://api.github.com/repos/percuro/breathlab/releases/latest"
INSTALL_URL = f"{REPOSITORY}/blob/main/docs/manual/install.md#update"
KEY = "version_check"
ENV = "BREATHLAB_VERSION_CHECK"
TIMEOUT_S = 5.0  # technical value
_MAX_BYTES = 1_000_000  # technical value: a release description is far smaller
_VERSION = re.compile(r"v?(\d{1,6})\.(\d{1,6})\.(\d{1,6})")

State = Literal["newer", "current", "unknown", "off"]


@dataclass(frozen=True)
class Outcome:
    """``newer``: ``latest`` is newer than the installed version; ``unknown``: no answer
    (no connection, no release) or a version that cannot be compared."""

    state: State
    latest: str = ""
    url: str = ""


def parse(text: str) -> tuple[int, int, int] | None:
    """``v0.2.0`` or ``0.2.0`` as numbers; None for anything else."""
    match = _VERSION.fullmatch(text.strip())
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def disabled_by_environment() -> bool:
    return os.environ.get(ENV, "").strip().lower() in {"0", "off", "no", "false"}


def enabled() -> bool:
    """On unless it was switched off."""
    return not disabled_by_environment() and settings_store.read().get(KEY) is not False


def set_enabled(on: bool) -> bool:
    """Store the choice for this installation (on is the default: nothing is stored)."""
    return settings_store.write(KEY, None if on else False)


def _fetch() -> bytes:
    request = urllib.request.Request(
        LATEST_URL,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "breathlab"},
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as answer:
        return answer.read(_MAX_BYTES)


def check(installed: str = __version__) -> Outcome:
    """Ask GitHub now, whether the check is switched on or not. Never raises."""
    try:
        data = json.loads(_fetch())
        tag = str(data["tag_name"])
    except Exception:  # no connection, no release, an unexpected answer
        return Outcome("unknown")
    latest, own = parse(tag), parse(installed)
    if latest is None:
        return Outcome("unknown")
    name = ".".join(map(str, latest))
    # the address is built here, not taken from the answer
    url = f"{REPOSITORY}/releases/tag/{tag.strip()}"
    if own is None:
        return Outcome("unknown", name, url)
    return Outcome("newer" if latest > own else "current", name, url)


_last: Outcome | None = None
_running: threading.Thread | None = None


def last() -> Outcome | None:
    """What the check at the start found (None: not finished, or not started)."""
    return _last


def remember(outcome: Outcome | None) -> None:
    global _last
    _last = outcome


def running() -> bool:
    return _running is not None and _running.is_alive()


def start() -> threading.Thread | None:
    """The check at the start of the app, in a thread of its own (None: switched off)."""
    global _running
    if not enabled():
        remember(Outcome("off"))
        return None
    _running = threading.Thread(target=lambda: remember(check()), name="version check", daemon=True)
    _running.start()
    return _running

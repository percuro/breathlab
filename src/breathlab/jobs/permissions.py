"""Permission checks behind one interface (DESIGN §2.1).

Local mode allows everything; the server mode (M9, after institutional approval)
plugs in project roles without changing the callers.
"""

from __future__ import annotations

from typing import Literal, Protocol

Action = Literal["submit", "cancel", "view", "view_private"]


class Permissions(Protocol):
    def can(self, user: str, action: Action, project: str, *, owner: str | None = None) -> bool:
        """Whether ``user`` may perform ``action`` in ``project`` (on ``owner``'s job)."""
        ...


class LocalPermissions:
    """Single-user local mode: the logged-in OS user may do everything."""

    def can(self, user: str, action: Action, project: str, *, owner: str | None = None) -> bool:
        return True

"""The version check: no network in the tests, the request itself is replaced."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

import pytest
from typer.testing import CliRunner

from breathlab import settings_store, updates
from breathlab.cli import app

FETCH = updates._fetch  # conftest replaces it in every test


def answer(monkeypatch: pytest.MonkeyPatch, tag: Any, **more: Any) -> None:
    body = json.dumps({"tag_name": tag, **more}).encode()
    monkeypatch.setattr(updates, "_fetch", lambda: body)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.parametrize(
    ("tag", "installed", "state"),
    [
        ("v0.2.0", "0.1.0", "newer"),
        ("v0.10.0", "0.9.3", "newer"),  # numbers, not text
        ("v0.2.0", "0.2.0", "current"),
        ("v0.2.0", "0.3.0", "current"),  # a development copy
        ("v0.2.0", "0.0.0+unknown", "unknown"),
        ("nightly", "0.1.0", "unknown"),
        ("v1.0.0/../../evil", "0.1.0", "unknown"),
        (None, "0.1.0", "unknown"),
    ],
)
def test_versions_are_compared(
    monkeypatch: pytest.MonkeyPatch, tag: Any, installed: str, state: str
) -> None:
    answer(monkeypatch, tag, html_url="https://attacker.example/")
    found = updates.check(installed)
    assert found.state == state
    assert not found.url or found.url == f"{updates.REPOSITORY}/releases/tag/{tag}"


@pytest.mark.parametrize("body", [b"", b"not json", b"[]", b"{}", b"\xff"])
def test_an_unexpected_answer_is_no_error(monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    monkeypatch.setattr(updates, "_fetch", lambda: body)
    assert updates.check() == updates.Outcome("unknown")


def test_offline_is_silent() -> None:
    assert updates.check() == updates.Outcome("unknown")


def test_the_request_carries_nothing_about_the_user(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[urllib.request.Request, float]] = []

    class Answer:
        def __enter__(self) -> Answer:
            return self

        def __exit__(self, *_: object) -> None: ...

        def read(self, n: int) -> bytes:
            return b"{}"

    def urlopen(request: urllib.request.Request, timeout: float) -> Answer:
        seen.append((request, timeout))
        return Answer()

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    FETCH()
    ((request, timeout),) = seen
    assert request.full_url == updates.LATEST_URL and request.data is None
    assert dict(request.header_items()) == {
        "Accept": "application/vnd.github+json",
        "User-agent": "breathlab",
    }
    assert timeout == updates.TIMEOUT_S


def test_on_by_default_and_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(updates, "_fetch", lambda: calls.append(1) or b'{"tag_name": "v99.0.0"}')
    assert updates.enabled()
    thread = updates.start()
    assert thread is not None
    thread.join(10)
    assert calls == [1] and updates.last() == updates.Outcome(
        "newer", "99.0.0", f"{updates.REPOSITORY}/releases/tag/v99.0.0"
    )
    assert updates.set_enabled(False) and not updates.enabled()
    assert updates.start() is None and calls == [1]  # no request at all
    assert updates.set_enabled(True) and updates.enabled()
    assert updates.KEY not in settings_store.read()
    monkeypatch.setenv(updates.ENV, "off")
    assert updates.start() is None and calls == [1]


def test_the_command(monkeypatch: pytest.MonkeyPatch) -> None:
    run = CliRunner().invoke
    answer(monkeypatch, "v99.0.0")
    shown = run(app, ["version-check"]).output
    assert "latest:    99.0.0" in shown and "releases/tag/v99.0.0" in shown
    assert "check at every start: on" in shown
    assert "off" in run(app, ["version-check", "--off"]).output and not updates.enabled()
    assert "on" in run(app, ["version-check", "--on"]).output and updates.enabled()
    monkeypatch.setattr(updates, "_fetch", lambda: b"")
    offline = run(app, ["version-check"])
    assert offline.exit_code == 0 and "not found out" in offline.output


@pytest.mark.anyio
async def test_the_notice_and_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    from nicegui.testing import user_simulation

    from breathlab.planning.project import ProjectState
    from breathlab.ui.app import Ctx, create_root

    async with user_simulation(root=create_root(Ctx(ProjectState()))) as user:
        await user.open("/")
        await user.should_see(marker="demo", retries=50)
        await user.should_not_see(marker="update-notice")  # nothing known: nothing shown
        updates.remember(updates.Outcome("newer", "99.0.0", f"{updates.REPOSITORY}/releases"))
        await user.open("/")
        await user.should_see("Version 99.0.0 of breathlab is available", retries=50)
        await user.should_see(marker="update-how")
        await user.open("/help")
        await user.should_see("Version 99.0.0 is available.", retries=50)
        answer(monkeypatch, "v0.0.1")
        user.find(marker="update-check").click()
        await user.should_see("breathlab is up to date.", retries=50)
        user.find(marker="update-switch").click()
        await user.should_see(marker="update-switch")
        assert not updates.enabled()

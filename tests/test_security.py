"""Local mode security (dev log M23 E): host check of the UI, file routes."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from breathlab.ui.app import LOCAL_HOSTS, guard_hosts


def test_the_ui_answers_only_this_computer() -> None:
    api = FastAPI()

    @api.get("/")
    def root() -> dict:
        return {"ok": True}

    guard_hosts(api)
    client = TestClient(api)
    for host in LOCAL_HOSTS:
        assert client.get("/", headers={"Host": f"{host}:8080"}).status_code == 200
    # a web page whose domain was pointed at 127.0.0.1 (DNS rebinding)
    assert client.get("/", headers={"Host": "attacker.example:8080"}).status_code == 400

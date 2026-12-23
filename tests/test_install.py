"""Local installation on Linux (dev log R10): the commit an installed copy was built
from reaches the run manifest, and the install script answers its options. The script
itself is checked by hand (it installs into the user's tool folder)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import breathlab
from breathlab import runs

SCRIPT = Path(__file__).parents[1] / "scripts" / "install_linux.sh"


def test_an_installed_copy_records_the_commit_it_was_built_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "site-packages" / "breathlab"
    package.mkdir(parents=True)
    monkeypatch.setattr(breathlab, "__file__", str(package / "__init__.py"))
    assert runs._git_info() is None  # neither a git tree nor a built copy
    (package / runs.BUILD_INFO).write_text(
        json.dumps({"commit": "abc123", "dirty": False, "branch": "main"}), encoding="utf-8"
    )
    assert runs._git_info() == {"commit": "abc123", "dirty": False, "installed": True}


def test_the_source_tree_carries_no_build_info() -> None:
    assert not (Path(breathlab.__file__).parent / runs.BUILD_INFO).exists()


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("bash") is None, reason="bash")
def test_the_install_script_answers_its_options() -> None:
    assert subprocess.run(["bash", "-n", str(SCRIPT)], check=False).returncode == 0
    shown = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
    assert shown.returncode == 0 and "--uninstall" in shown.stdout
    assert "set -euo" not in shown.stdout
    wrong = subprocess.run(["bash", str(SCRIPT), "--nope"], capture_output=True, text=True)
    assert wrong.returncode == 2 and "unknown option" in wrong.stderr

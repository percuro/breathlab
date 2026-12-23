"""Build the breathlab app for this platform with PyInstaller (DESIGN §9 R6).

    uv run --group build --extra app python scripts/build_app.py [--check]

Writes ``dist/breathlab/`` (one folder: the binary ``breathlab`` and its files). With
``--check`` the built binary is started without a window on a free port and asked for
its start page, then stopped. Windows and macOS packages are built on their own
machines (installers and signing: the user's decision, costs)."""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = ("torch", "tensorflow", "IPython", "pytest", "hypothesis", "sphinx", "mypy")
DIST = ROOT / "dist"


def build() -> Path:
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "breathlab",
        "--distpath",
        str(DIST),
        "--workpath",
        str(ROOT / "build" / "pyinstaller"),
        "--specpath",
        str(ROOT / "build"),
        # breathlab's data files (templates, formats, catalogs, report template, graph
        # bundle) and the packages that load modules or files by name
        "--collect-all",
        "breathlab",
        "--collect-all",
        "nicegui",
        "--collect-submodules",
        "sklearn",
        "--collect-submodules",
        "skops",
        "--collect-data",
        "matplotlib",
        "--copy-metadata",
        "breathlab",
        # optional or development packages that would only add size: the CNN needs the
        # extra 'deep' and is not part of the app (model.cnn says so when it is missing)
        *[f"--exclude-module={m}" for m in EXCLUDED],
        str(ROOT / "packaging" / "breathlab_app.py"),
    ]
    subprocess.run(command, check=True, cwd=ROOT)
    return DIST / "breathlab" / ("breathlab.exe" if sys.platform == "win32" else "breathlab")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def check(binary: Path, seconds: float = 120.0) -> None:
    """Start the binary as a server and wait for its start page."""
    port = free_port()
    process = subprocess.Popen([str(binary), "--no-browser", "--port", str(port)])
    try:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                    if r.status == 200:
                        print(f"ok: {binary} answers on port {port}")
                        return
            except OSError:
                time.sleep(2)
        raise SystemExit(f"{binary} did not answer within {seconds:.0f} s")
    finally:
        process.terminate()
        process.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Start the built binary once")
    args = parser.parse_args()
    binary = build()
    if args.check:
        check(binary)

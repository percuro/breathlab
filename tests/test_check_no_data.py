import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_no_data.py"
_spec = importlib.util.spec_from_file_location("check_no_data", _SCRIPT)
assert _spec is not None and _spec.loader is not None
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)


@pytest.mark.parametrize(
    "path",
    [
        "20240101-1200_abc1-A_SN123.nos",
        "some/dir/run.mzML",
        "raw/sample.WIFF.scan",
        "labels.xlsx",
        "docs/table.csv",
        "notes/cache.parquet",
        "runs/2026/report.html",
        "private/log.txt",
        ".data/anything.yaml",
        "src/data/x.py",
    ],
)
def test_refuses_data(path: str) -> None:
    assert guard.refusal_reason(path) is not None
    assert guard.main([path]) == 1


@pytest.mark.parametrize(
    "path",
    [
        "src/breathlab/cli.py",
        "docs/DESIGN.md",
        "pyproject.toml",
        "tests/fixtures/synthetic_v23.nos",
        "tests/fixtures/labels.csv",
        "src/breathlab/metadata/presets/example_nos.yaml",
    ],
)
def test_allows_code_and_fixtures(path: str) -> None:
    assert guard.refusal_reason(path) is None
    assert guard.main([path]) == 0

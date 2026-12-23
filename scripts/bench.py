"""Performance benchmark on synthetic studies of realistic size (dev log M23 D).

    uv run python scripts/bench.py                       # all modalities, default sizes
    uv run python scripts/bench.py --only gcms --scale 0.1
    uv run python scripts/bench.py --compare old.json    # outputs must be identical

Each modality runs in its own process (peak memory per study): synthetic files from
``tests/synth`` and the test helpers, the standard template of the modality with the
quick check (template:smoke) for the model part - the data size, not the number of CV
repeats, is what is measured. Reported per study: wall time per pipeline step (from the
run log), the peak resident memory, and a hash of every result table, so that an
optimisation can be checked to leave the results bit-identical (``--compare``). Not
part of pytest; synthetic data only. Work folder: the scratch folder given by
``--work`` (default: a temporary folder, removed afterwards).
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import resource
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"enose": 150, "ms": 120, "gcms": 120, "ims": 40}  # persons (eNose: x2 replicates)
STEP_LINE = re.compile(r"step (\S+) \((\S+)\): done in ([0-9.]+) s")


def _tests_on_path() -> None:
    for folder in (ROOT / "tests", ROOT / "src"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))


def _enose(work: Path, n: int) -> str:
    from test_ml import SMOKE, config, enose_study

    return config(enose_study(work, n_subjects=n), SMOKE)


def _ms(work: Path, n: int) -> str:
    import pandas as pd
    from synth.mzml import write_mzml

    root = work / "data"
    labels = []
    for i in range(n):
        case = i % 2 == 0
        write_mzml(
            root / f"P{i:03d}.mzML",
            n_scans=240,
            breath=(100, 180),
            n_bins=400,
            seed=i,
            mz_seed=0,
            signal_scale=1.3 if case else 1.0,
        )
        labels.append({"Sample": f"P{i:03d}", "Group": "case" if case else "control"})
    pd.DataFrame(labels).to_csv(work / "labels.csv", index=False)
    return textwrap.dedent(f"""
        name: bench_ms
        sources:
          - id: ms
            root: {root}
            reader: mzml
            include: "**/*.mzML"
            layouts: ["**/{{subject_id}}.mzML"]
            constants: {{modality: ms}}
        tables:
          - question: q
            path: {work / "labels.csv"}
            key: {{subject_id: Sample}}
            labels: {{group: Group}}
        cohorts:
          q: {{auto_from: group}}
        contrasts:
          - {{name: case_vs_control, case: [q.case], control: [q.control], role: headline}}
        pipeline:
          use: [template:standard_ms, template:smoke]
          steps:
            - {{id: data, params: {{contrast: case_vs_control}}}}
        """)


# file sizes like real instruments (--large): GC-MS 0.25 s scans over m/z 35-300 (about
# 5 MB per ANDI file), GC-IMS 1250 spectra x 2500 drift points (about 6 MB per .mea; real
# runs reach about 25 MB, dev log M21)
LARGE = False


def _gcms(work: Path, n: int) -> str:
    from test_gcms import MARKER, PEAK, STANDARD, config, study

    mz_max = 300 if LARGE else 120
    if LARGE:
        import pandas as pd
        from synth.gcms import simulate, write_andi

        root, labels = work / "data", []
        for i in range(n):
            case = i % 2 == 0
            compounds = [PEAK, STANDARD, *([MARKER] if case else [])]
            run = simulate(compounds, noise=5.0, seed=i, scan_interval=0.25, mz_range=(35, mz_max))
            write_andi(root / f"P{i:03d}.cdf", run)
            labels.append({"Sample": f"P{i:03d}", "Group": "case" if case else "control"})
        pd.DataFrame(labels).to_csv(work / "labels.csv", index=False)
    else:
        root = study(work, n=n)
    steps = f"""    - {{id: crop, params: {{rt_min: 90, mz_min: 35, mz_max: {mz_max}}}}}
    - {{id: baseline, params: {{lam: 1.0e6, p: 0.001}}}}
    - {{id: grid, params: {{start: 90, end: 660, width: 10, mz_min: 35, mz_max: {mz_max}}}}}
    - {{id: data, params: {{contrast: case_vs_control}}}}"""
    return config(root, steps, "  use: [template:standard_gcms, template:smoke]")


def _ims(work: Path, n: int) -> str:
    from test_ims import config, study

    if LARGE:
        import pandas as pd
        from synth.ims import simulate, write_mea
        from test_ims import A1, A2, MARKER

        root, labels = work / "data", []
        for i in range(n):
            case = i % 2 == 0
            run = simulate(
                [A1, A2, *([MARKER] if case else [])],
                noise=20.0,
                seed=i,
                n_spectra=1250,
                n_drift=2500,
            )
            write_mea(root / f"P{i:03d}.mea", run)
            labels.append({"Sample": f"P{i:03d}", "Group": "case" if case else "control"})
        pd.DataFrame(labels).to_csv(work / "labels.csv", index=False)
    else:
        root = study(work, n=n)
    steps = """    - {id: crop, params: {dt_min: 1.1, dt_max: 1.6}}
    - {id: smooth, params: {window: 7, order: 2}}
    - {id: grid, params: {rt_start: 40, rt_end: 200, rt_width: 20, dt_start: 1.1,
        dt_end: 1.6, dt_width: 0.05}}
    - {id: data, params: {contrast: case_vs_control}}"""
    return config(root, steps, "  use: [template:standard_gcims, template:smoke]")


STUDIES = {"enose": _enose, "ms": _ms, "gcms": _gcms, "ims": _ims}


def run_one(name: str, n: int, work: Path, large: bool = False) -> dict:
    """Make the study, run it once without cache, measure (in this process)."""
    global LARGE
    LARGE = large
    _tests_on_path()
    import os

    os.environ["BREATHLAB_HOME"] = str(work / "home")  # runs, cache, jobs: in the work folder
    from breathlab.config import load_config
    from breathlab.runner import execute_run
    from breathlab.runs import table_hashes

    work.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    text = STUDIES[name](work, n)
    made = time.perf_counter() - started
    config = work / "bench.yaml"
    config.write_text(
        text + f"\noutput: {{root: {work / 'runs'}, cache: false}}\n", encoding="utf-8"
    )
    started = time.perf_counter()
    outcome = execute_run(load_config(config))
    total = time.perf_counter() - started
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    steps = [
        {"id": m.group(1), "step": m.group(2), "seconds": float(m.group(3))}
        for m in STEP_LINE.finditer(log)
    ]
    skip = (work / "runs", work / "home")
    files = sum(
        1
        for p in work.rglob("*")
        if p.is_file() and not any(p.is_relative_to(s) for s in skip) and p.suffix != ".yaml"
    )
    return {
        "study": name,
        "persons": n,
        "files": files,
        "state": outcome.state,
        "seconds_making_data": round(made, 1),
        "seconds_run": round(total, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        # the largest worker process (per-run steps, CV); several run at the same time
        "peak_worker_rss_mb": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1
        ),
        "steps": sorted(steps, key=lambda s: -s["seconds"]),
        "tables": table_hashes(outcome.run.path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", default=",".join(SIZES), help="comma-separated studies")
    parser.add_argument("--scale", type=float, default=1.0, help="factor on the default sizes")
    parser.add_argument("--work", type=Path, help="work folder (kept)")
    parser.add_argument("--out", type=Path, help="write the result as JSON")
    parser.add_argument("--compare", type=Path, help="earlier JSON: the tables must be equal")
    parser.add_argument(
        "--large", action="store_true", help="GC-MS and GC-IMS files of instrument size"
    )
    parser.add_argument("--one", help=argparse.SUPPRESS)  # child process: one study
    parser.add_argument("--n", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.one:
        print(json.dumps(run_one(args.one, args.n, args.work, args.large)))
        return 0

    temp = None
    work = args.work
    if work is None:
        temp = tempfile.TemporaryDirectory(prefix="breathlab-bench-")
        work = Path(temp.name)
    results = []
    for name in [s.strip() for s in args.only.split(",") if s.strip()]:
        n = max(4, round(SIZES[name] * args.scale))
        child = subprocess.run(
            [
                sys.executable,
                __file__,
                "--one",
                name,
                "--n",
                str(n),
                "--work",
                str(work / name),
                *(["--large"] if args.large else []),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if child.returncode != 0:
            print(child.stderr[-3000:], file=sys.stderr)
            return 1
        result = json.loads(child.stdout.strip().splitlines()[-1])
        result["large"] = args.large
        results.append(result)
        top = ", ".join(f"{s['id']} {s['seconds']:.1f} s" for s in result["steps"][:5])
        print(
            f"{name}: {result['persons']} persons, {result['files']} files, "
            f"{result['seconds_run']} s, peak {result['peak_rss_mb']} MB (worker "
            f"{result['peak_worker_rss_mb']} MB), {result['state']}; "
            f"slowest: {top}"
        )
    report = {
        "machine": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "processor": platform.processor() or platform.machine(),
        },
        "scale": args.scale,
        "large": args.large,
        "results": results,
    }
    if args.out:
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if temp is not None:
        temp.cleanup()
    if args.compare:
        before = {
            r["study"]: r for r in json.loads(args.compare.read_text(encoding="utf-8"))["results"]
        }
        differing = []
        for r in results:
            old = before.get(r["study"])
            if old is None or (old["persons"], old.get("large")) != (r["persons"], r["large"]):
                continue
            for table in sorted(set(old["tables"]) | set(r["tables"])):
                if old["tables"].get(table) != r["tables"].get(table):
                    differing.append(f"{r['study']}: {table}")
        if differing:
            print("results differ from the comparison run:", *differing, sep="\n  ")
            return 1
        print("results identical to the comparison run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

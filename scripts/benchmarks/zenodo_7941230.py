"""Public benchmark: GC-IMS of urine, colorectal cancer vs control (Zenodo 7941230,
CC-BY-4.0; Oller-Moreno et al. 2023). dev log M24 D.

    uv run python scripts/benchmarks/zenodo_7941230.py prepare   # labels, persons, config
    uv run python scripts/benchmarks/zenodo_7941230.py run [--full]

Expects the downloaded and unpacked files under
``~/data/breathlab/benchmarks/zenodo-7941230/`` (``download/`` with annotations.csv and
reference_peaks.csv, ``urines/Urines/*.mea``). Everything it writes stays there, never in
the repository; only aggregate numbers are printed.

Choices without a default (window, smoothing, grid) come from the method information the
dataset publishes - the drift time of the reactant ion peak and the positions of its
reference peaks - never from a comparison of the groups (NEW: benchmark settings).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import pandas as pd

HOME = Path.home() / "data" / "breathlab" / "benchmarks" / "zenodo-7941230"
CITATION = (
    "Oller-Moreno S, Mallafré-Muro C, Fernández L, et al. A Gas Chromatography - Ion "
    "Mobility Spectrometry dataset for colorectal cancer diagnostic of 56 urine samples "
    "corresponding to 29 subjects. Zenodo 2023. doi:10.5281/zenodo.7941230 (CC-BY-4.0)"
)
# from reference_peaks.csv: RIP / injection point at 7.77 ms, peaks at 9.25-11.6 ms
# (relative 1.19-1.50) and 37-730 s; window and grid cover them with a margin
SETTINGS = """    - {id: crop, params: {rt_min: 30, rt_max: 800, dt_min: 1.05, dt_max: 1.8}}
    - {id: smooth, params: {window: 11, order: 2}}
    - {id: grid, params: {rt_start: 30, rt_end: 800, rt_width: 10, dt_start: 1.05,
        dt_end: 1.8, dt_width: 0.025}}
    - {id: data, params: {contrast: cancer_vs_control}}"""


def prepare() -> Path:
    annotations = pd.read_csv(HOME / "download" / "annotations.csv")
    files = {p.stem: p.name for p in (HOME / "urines" / "Urines").glob("*.mea")}
    stem = pd.to_datetime(annotations["AnalysisDateTime"]).dt.strftime("%y%m%d_%H%M%S")
    if set(stem) != set(files):
        raise SystemExit("the files do not match the annotations (analysis times)")
    private = HOME / "prepared"
    private.mkdir(parents=True, exist_ok=True)
    # the person of every file (manual field decisions) and one label row per person
    pd.DataFrame(
        {
            "source": "ims",
            "file": [files[s] for s in stem],
            "field": "subject_id",
            "value": annotations["ID"].astype(str),
            "reason": "annotations.csv of the dataset (analysis time -> file)",
        }
    ).to_csv(private / "persons.csv", index=False)
    labels = annotations.groupby("ID", as_index=False).first()
    labels = labels.rename(columns={"Diagnostic": "diagnostic", "Age_years": "age", "Sex": "sex"})
    labels[["ID", "diagnostic", "age", "sex"]].to_csv(private / "labels.csv", index=False)
    config = f"""name: zenodo_7941230
project: {{name: benchmark-gcims-urine, description: "{CITATION}"}}
sources:
  - id: ims
    root: {HOME / "urines" / "Urines"}
    reader: gas_mea
    include: "*.mea"
    layouts: ['{{replicate:\\d{{6}}_\\d{{6}}}}.mea']
    constants: {{modality: gcims}}
manual: {{fields: {private / "persons.csv"}}}
tables:
  - question: q
    path: {private / "labels.csv"}
    key: {{subject_id: ID}}
    covariates: {{age: age, sex: sex}}
    labels: {{diagnosis: diagnostic}}
cohorts:
  q:
    cancer: {{where: {{diagnosis: ColorectalCancer}}}}
    control: {{where: {{diagnosis: Control}}}}
contrasts:
  - {{name: cancer_vs_control, case: [q.cancer], control: [q.control], role: headline}}
output: {{root: {HOME / "runs"}}}
pipeline:
  use: [template:standard_gcims]
  steps:
{SETTINGS}
"""
    path = private / "config.yaml"
    path.write_text(config, encoding="utf-8")
    print(f"prepared: {len(files)} files, {labels.shape[0]} persons -> {path}")
    return path


def run(full: bool) -> None:
    from breathlab.config import load_config
    from breathlab.runner import execute_run

    path = HOME / "prepared" / "config.yaml"
    if not path.is_file():
        path = prepare()
    text = path.read_text(encoding="utf-8")
    if full:  # benchmark: the permutation test in its fast mode (full mode: days)
        text = text.replace(
            "    - {id: data, params: {contrast: cancer_vs_control}}",
            "    - {id: data, params: {contrast: cancer_vs_control}}\n"
            "    - {id: permutation, params: {mode: fixed, n: 199}}",
        )
    if not full:
        text = text.replace(
            "use: [template:standard_gcims]", "use: [template:standard_gcims, template:smoke]"
        )
    variant = path.with_name("config_full.yaml" if full else "config_quick.yaml")
    variant.write_text(text, encoding="utf-8")
    started = time.perf_counter()
    outcome = execute_run(load_config(variant))
    seconds = time.perf_counter() - started
    log = (outcome.run.logs / "run.log").read_text(encoding="utf-8")
    keep = ("GC-IMS", "measurements:", "signals:", "pooled OOF AUC", "permutation test", "done in")
    lines = [line[20:] for line in log.splitlines() if any(k in line for k in keep)]
    summary = {
        "state": outcome.state,
        "seconds": round(seconds, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "peak_worker_rss_mb": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024, 1
        ),
        "run": outcome.run.path.name,
    }
    (HOME / f"summary_{'full' if full else 'quick'}.json").write_text(
        json.dumps({**summary, "log": lines}, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary))
    print("\n".join(lines[-40:]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument(
        "--full", action="store_true", help="full analysis instead of the quick check"
    )
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run(args.full)
    return 0


if __name__ == "__main__":
    sys.exit(main())

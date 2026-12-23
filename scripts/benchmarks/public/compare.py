"""Compare breathlab with published and independently computed results on public data.

    uv run python scripts/benchmarks/public/compare.py collect    # targets -> expected.json
    uv run python scripts/benchmarks/public/compare.py run        # the table of results

``collect`` writes the certified and printed numbers below and the values of
``reference.R`` and ``reference_readers.py`` to
``tests/fixtures/reference_public/expected.json``. ``run`` computes every check of
``checks.py``, writes ``results.csv`` to the folder ``--out`` and then makes the
counter-check: every target is moved by a little more than its tolerance, and every
check has to notice.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks

# Certified values of the NIST StRD .dat files (B and se without the intercept, which
# breathlab does not report), numbers printed in publications and package examples
PRINTED: dict[str, dict[str, Any]] = {
    "andi_gcms_documented": {
        "scans": 9865,
        "first_times": [305.582, 305.958, 306.333, 306.707, 307.084, 307.459, 307.834, 308.21,
                        308.585, 308.96],
        "last_time": 4007.721,
        "time_step_min_max": [0.37531822789943226, 50.0, 599.9000244140625],
        "first_scan_mz": [50.099998474121094, 51.099998474121094, 53.099998474121094,
                          54.20000076293945, 55.099998474121094, 56.20000076293945,
                          57.20000076293945, 58.20000076293945, 59.099998474121094,
                          60.099998474121094],
        "first_scan_intensity": [22128, 10221, 31400, 27352, 65688, 55416, 75192, 112688,
                                 152256, 21896],
        "first_scan_last_mz": 599.4000244140625,
        "points_per_scan": [56, 40],
    },
    "nist_SiRstv": {"F": 1.18046237440255, "R2": 0.190999039051129},
    "nist_AtmWtAg": {"F": 15.9467335677930, "R2": 0.257426544538321},
    **{f"nist_SmLs0{i}": {"F": 21.0, "R2": 0.482758620689655} for i in (1, 4, 7)},
    **{f"nist_SmLs0{i}": {"F": 201.0, "R2": 0.471830985915493} for i in (2, 5, 8)},
    "nist_Norris": {"B": [1.00211681802045], "se": [0.429796848199937e-3]},
    "nist_Longley": {
        "B": [15.0618722713733, -0.0358191792925910, -2.02022980381683, -1.03322686717359,
              -0.0511041056535807, 1829.15146461355],
        "se": [84.9149257747669, 0.0334910077722432, 0.488399681651699, 0.214274163161675,
               0.226073200069370, 455.478499142212],
    },
    "nist_Wampler1": {"B": [1.0] * 5, "se": [0.0] * 5},
    "nist_Pontius": {
        "B": [0.732059160401003e-06, -0.316081871345029e-14],
        "se": [0.157817399981659e-09, 0.486652849992036e-16],
    },
    "nist_Filip": {
        "B": [-2772.17959193342, -2316.37108160893, -1127.97394098372, -354.478233703349,
              -75.1242017393757, -10.8753180355343, -1.06221498588947, -0.670191154593408e-01,
              -0.246781078275479e-02, -0.402962525080404e-04],
        "se": [559.779865474950, 466.477572127796, 227.204274477751, 71.6478660875927,
               15.2897178747400, 2.23691159816033, 0.221624321934227, 0.142363763154724e-01,
               0.535617408889821e-03, 0.896632837373868e-05],
    },
    "nist_norris_r2": {"R2": 0.999993745883712, "residual_sd": 0.884796396144373, "slope": 1.0},
    "nist_lottery_rsd": {"rsd": 100 * 291.699727470969 / 518.958715596330},
    "spearman_interval": {"conf": [0.5840951, 0.9638297]},
    "epir_ratios": {
        "sensitivity": 0.90, "specificity": 0.76, "lr_positive": [3.75, 3.32, 4.24]
    },
    "shrout_fleiss_printed": {"icc21": 0.29, "icc31": 0.71},
}  # fmt: skip


def _pick(block: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {k: block[k] for k in keys}


def from_r(ref: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The values of reference.R under the names of checks.py."""
    out: dict[str, dict[str, Any]] = {}
    for name in ("dune_bray", "dune_euclidean", "varespec_bray"):
        out[name] = _pick(ref[name], "F", "R2", "disp_F", "disp_distances")
    out["dune_permutation_p"] = {"p": ref["dune_bray"]["p"]}
    for marker in ("s100b", "ndka", "wfns"):
        block = ref[f"asah_{marker}"]
        out[f"asah_{marker}"] = _pick(block, "auc", "var", "low", "high")
        out[f"asah_{marker}_logit"] = {"low": block["logit_low"], "high": block["logit_high"]}
    out["asah_paired"] = _pick(ref["asah_paired"], "p", "conf")
    out["iris_hand_till"] = ref["iris_hand_till"]
    for name in ("sleepstudy", "sleepstudy_holes", "dyestuff", "dyestuff2"):
        out[name] = _pick(ref[name], "effect", "se", "df", "p", "var_person", "var_residual")
    for name in ("orthodont", "orthodont_holes"):
        out[name] = _pick(ref[name], "F", "df1", "df2", "p", "diff", "p_time")
    out["depression_shift"] = _pick(ref["depression"], "shift", "conf")
    out["depression_p"] = _pick(ref["depression"], "p")
    out["permeability"] = _pick(ref["permeability"], "shift", "conf")
    out["plant_growth"] = ref["plant_growth"]
    out["ozone_two"] = ref["ozone_two"]
    out["ozone_kruskal"] = ref["ozone_kruskal"]
    dunn = ref["ozone_dunn"]
    out["ozone_dunn"] = {
        "abs_z": [abs(z) for z in dunn["z"]], "p": dunn["p"], "p_holm": dunn["p_holm"]
    }  # fmt: skip
    out["rounding"] = _pick(ref["rounding"], "p", "W")
    out["sleep_welch"] = ref["sleep_welch"]
    rho = ref["ozone_spearman"]
    out["ozone_spearman"] = {
        "rho": rho["rho"], "p": rho["p"], "partial_rho": rho["partial"],
        "p_partial": rho["p_partial"],
    }  # fmt: skip
    out["approval_mcnemar"] = ref["approval"]
    out["hair_sex"] = ref["hair_sex"]
    out["convictions"] = ref["convictions"]
    out["shrout_fleiss"] = ref["shrout_fleiss"]
    out["dyestuff_shifted"] = _pick(ref["dyestuff"], "se", "df", "var_person", "var_residual")
    limma = ("prior_df", "prior_var", "df_total", "effect", "se", "t", "p", "significant",
             "p_ordinary")  # fmt: skip
    out["golub"] = _pick(ref["golub"], *limma)
    out["golub_twelve"] = _pick(ref["golub_twelve"], "prior_df", "prior_var", "df_total", "p")
    out["golub_constant"] = ref["golub_constant"]
    out["sacurine_adjusted"] = _pick(ref["sacurine_adjusted"], *limma)
    out["sacurine_age"] = ref["sacurine_age"]
    out["sacurine_gender"] = ref["sacurine_gender"]
    for q in ("0", "0.5", "0.9", "0.99"):
        out[f"khan_q{q}"] = ref["khan"][f"q{q}"]
    for name in ("gasoline", "yarn"):
        out[name] = ref[name]
    binary = ref["df_binary"]
    out["df_binary_net_benefit"] = _pick(binary, "model", "all")
    out["df_binary_calibration"] = _pick(binary, "slope", "citl", "brier")
    out["mtbls79_rsd"] = {
        "rsd": ref["mtbls79_rsd"]["rsd"][::50],
        "kept": ref["mtbls79_rsd"]["kept"],
    }
    out["mtbls79_pqn"] = ref["mtbls79_pqn"]
    out["retention_index"] = _pick(ref["retention_index"], "ri")
    out["gaschrom_baseline"] = _pick(ref["gaschrom_baseline"], "z")
    out["gaschrom_align"] = ref["gaschrom_align"]
    out["stability"] = _pick(ref["stability"], "phi")
    out["stability_input"] = _pick(ref["stability"], "selections")
    return out


def _number(value: Any) -> Any:
    """R writes "Inf" and "NA" as text."""
    if isinstance(value, list):
        return [_number(v) for v in value]
    if isinstance(value, dict):
        return {k: _number(v) for k, v in value.items()}
    return {"Inf": math.inf, "-Inf": -math.inf, "NA": math.nan, "NaN": math.nan}.get(value, value) \
        if isinstance(value, str) else value  # fmt: skip


def collect() -> None:
    ref = json.loads((checks.DATA / "r-packages" / "reference.json").read_text(encoding="utf-8"))
    targets = {**PRINTED, **_number(from_r(ref))}
    folder = checks.DATA / "r-packages"
    for name, block in json.loads((folder / "readers.json").read_text(encoding="utf-8")).items():
        targets[f"{name}_chromatogram"] = block
        if name.startswith("mzml"):
            targets[f"{name}_spectra"] = _pick(
                block, "points", "intensity", "weighted_mz", "base_peak_mz"
            )
    targets |= json.loads((folder / "signals.json").read_text(encoding="utf-8"))
    for name in ("SmLs07", "SmLs08"):
        targets[f"nist_{name}_stored"] = checks.exact_f(f"nist-anova/{name}.dat")
    missing = {c.id for c in checks.CHECKS} - set(targets)
    if missing:
        raise SystemExit(f"no target for {sorted(missing)}")
    checks.EXPECTED.parent.mkdir(parents=True, exist_ok=True)
    content = {"versions": ref["versions"], "targets": dict(sorted(targets.items()))}
    checks.EXPECTED.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
    print(f"{len(checks.CHECKS)} checks, targets in {checks.EXPECTED.relative_to(checks.REPO)}")


def rows_of(item: checks.Check, got: dict[str, Any], want: dict[str, Any]) -> list[dict[str, Any]]:
    if set(got) != set(want):
        raise KeyError(f"{item.id}: {sorted(got)} against {sorted(want)}")
    rows = []
    for name, target in want.items():
        g, w = np.atleast_1d(np.asarray(got[name], float)), np.atleast_1d(np.asarray(target, float))
        rows.append(
            {
                "check": item.id, "area": item.area, "method": item.method,
                "function": item.function, "data": item.data, "origin": item.origin,
                "reference": item.reference, "quantity": name, "values": len(w),
                "target": float(w[0]), "breathlab": float(g[0]) if len(g) else np.nan,
                "deviation": item.tolerance.deviation(g, w), "unit": item.tolerance.kind,
                "tolerance": str(item.tolerance), "agrees": item.tolerance.accepts(g, w),
            }
        )  # fmt: skip
    return rows


def run(out: Path) -> int:
    targets = checks.expected()
    rows, pairs, skipped = [], [], []
    for item in checks.CHECKS:
        if not checks.available(item):
            skipped.append(item.id)
            continue
        started = time.perf_counter()
        pairs.append((item, item.compute()))
        rows += rows_of(*pairs[-1], targets[item.id])
        if (seconds := time.perf_counter() - started) > 5:
            print(f"{item.id}: {seconds:.0f} s")
    print(f"no data for {len(skipped)} checks")
    report(rows, out / "results.csv")
    return falsify(pairs)


def report(rows: list[dict[str, Any]], path: Path) -> int:
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    done = frame.groupby("check")["agrees"].all()
    print(f"{int(done.sum())} of {len(done)} checks agree, table in {path}")
    for _i, r in frame[~frame["agrees"]].iterrows():
        print(
            f"  {r['check']}.{r['quantity']}: target {r['target']:.10g}, breathlab "
            f"{r['breathlab']:.10g}, deviation {r['deviation']:.3g} ({r['tolerance']})"
        )
    return 0


def _first(got: dict[str, Any]) -> np.ndarray:
    return np.atleast_1d(np.asarray(next(iter(got.values())), float))


def unnoticed(item: checks.Check, got: dict[str, Any]) -> list[str]:
    """Moves one value of every quantity by twice the tolerance (plus rounding) and
    returns the quantities where the comparison does not report it."""
    missed = []
    for name, value in got.items():
        true = np.atleast_1d(np.asarray(value, float))
        wrong = copy.deepcopy(true)
        i = int(np.flatnonzero(np.isfinite(true))[-1])  # the last one: every value counts
        scale = abs(true[i]) or 1.0
        t = item.tolerance
        wrong[i] += {
            "digits": 2 * 10.0**-t.value * scale, "relative": 2 * t.value * scale + 2 * t.floor,
            "printed": 2 * 10.0**-t.value, "absolute": 2 * t.value,
        }[t.kind]  # fmt: skip
        if t.accepts(true, wrong):
            missed.append(f"{item.id}.{name}")
    return missed


def falsify(pairs: list[tuple[checks.Check, dict[str, Any]]]) -> int:
    """Every falsified target must be reported (a refused file has no values to move)."""
    pairs = [(item, got) for item, got in pairs if np.isfinite(_first(got)).any()]
    missed = [name for item, got in pairs for name in unnoticed(item, got)]
    tested = sum(len(got) for _item, got in pairs)
    print(f"{tested} falsified targets, {tested - len(missed)} noticed")
    for name in missed:
        print(f"  not noticed: {name}")
    return int(bool(missed))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=["collect", "run"])
    parser.add_argument("--out", type=Path, default=checks.DATA / "results")
    args = parser.parse_args()
    if args.action == "collect":
        collect()
        return 0
    return run(args.out)


if __name__ == "__main__":
    sys.exit(main())

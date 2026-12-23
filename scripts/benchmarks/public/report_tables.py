"""Fill the tables of docs/VALIDATION_PUBLIC_DATA.md from the results.

    uv run python scripts/benchmarks/public/report_tables.py          # write
    uv run python scripts/benchmarks/public/report_tables.py --check  # compare only

Reads ``results.csv`` (compare.py), ``results_runs.csv`` (runs.py) and
``simulations.csv`` (simulate.py) in the folder ``results`` of the benchmarks. A
deviation without an explanation in ``NOTES``, or an explanation without a deviation,
stops the script.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from fnmatch import fnmatch
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks

REPORT = checks.REPO / "docs" / "VALIDATION_PUBLIC_DATA.md"
REGISTER = Path(__file__).with_name("register.json")
RESULTS = checks.DATA / "results"

# comparison -> number of the limitation in section 5 of the report
NOTES = {
    "nist_SmLs07": 1, "nist_SmLs08": 1, "plant_growth": 2, "golub_constant": 3,
    "sacurine_constant.adjusted": 3, "khan_q0.5": 4, "khan_q0.9": 4, "khan_q0.99": 4,
    "dyestuff": 5, "dyestuff_shifted": 5, "wdbc.compare": 6, "gaschrom_align": 7,
    "andi_lcms_ko15_chromatogram": 8, "andi_lcms_wt15_chromatogram": 8,
    "DeLong interval of the AUC": 9,
}  # fmt: skip
# limitations found by reading the code, without a comparison above
STEP_NOTES = {"eval.regression": 10, "eval.auc": 10, "features.room_air": 11}

# step -> comparisons (level B and A) and simulations (level C) that cover its numbers
EVIDENCE: dict[str, tuple[list[str], list[str]]] = {
    "ingest.signals": (["mzml_*", "andi_*"], []),
    "gcms.crop": (["gcms_grid", "gcms_targeted"], []),
    "gcms.bin": (["gcms_grid", "gcms_targeted"], []),
    "gcms.grid": (["gcms_grid"], []),
    "gcms.targeted": (["gcms_targeted"], []),
    "gcms.baseline": (["gaschrom_baseline"], []),
    "gcms.retention_index": (["retention_index"], []),
    "gcms.align": (["gaschrom_align"], []),
    "ims.align": (["gaschrom_align"], []),
    "ms.scan_normalise": (["ms_profile"], []),
    "ms.bin": (["ms_profile"], []),
    "ms.aggregate": (["ms_profile"], []),
    "ms.background": (["ms_profile"], []),
    "features.normalise": (["mtbls79_pqn"], []),
    "features.pqn_in_fold": (["mtbls79_pqn"], []),
    "features.qc_filter": (["mtbls79_rsd", "nist_lottery_rsd"], []),
    "qc.samples": (["mtbls79_rsd", "nist_lottery_rsd"], []),
    "qc.replicates": (["shrout_fleiss*"], ["interval of the ICC*"]),
    "qc.balance": (["hair_sex"], []),
    "describe.groups": (["sacurine.characteristics", "hair_sex", "convictions"], []),
    "describe.pca": (["*.pca"], []),
    "describe.permanova": (
        ["*.permanova", "nist_S*", "nist_AtmWtAg", "dune_*", "varespec_*"],
        ["PERMANOVA", "PERMDISP"],
    ),
    "explain.univariate": (
        ["*.univariate", "*.shifts", "ozone_two", "sleep_welch", "permeability", "plant_growth",
         "sacurine_gender"],
        ["Mann-Whitney U", "Welch's t-test", "Hodges-Lehmann interval", "interval of Hedges' g"],
    ),
    "explain.kruskal": (
        ["khan.kruskal", "khan.dunn", "ozone_kruskal", "ozone_dunn"], ["Kruskal-Wallis"]
    ),
    "explain.within": (
        ["sleepstudy.within", "depression_*", "rounding"],
        ["paired Wilcoxon", "Friedman", "Hodges-Lehmann interval, paired"],
    ),
    "explain.mixed": (
        ["*.mixed", "sleepstudy", "sleepstudy_holes", "dyestuff*", "orthodont", "orthodont_holes"],
        ["mixed model*"],
    ),
    "explain.adjusted": (
        ["*.adjusted", "nist_Norris", "nist_Longley", "nist_Wampler1", "golub", "golub_twelve",
         "golub_constant", "sacurine_adjusted"],
        ["moderated t-test*"],
    ),
    "explain.correlation": (
        ["sacurine.with_age", "ozone_spearman", "spearman_interval", "sacurine_age"],
        ["Spearman correlation", "partial Spearman correlation", "interval of Spearman's rho"],
    ),
    "explain.importance": (["stability"], []),
    "model.nested_cv": (
        ["*.oof_cv*"],
        ["nested cross-validation*", "replicates of a person*", "rows of a person*"],
    ),
    "model.log": (["*.oof_cv*"], []),
    "model.scale": (["*.oof_cv*"], []),
    "model.lda": ([f"{name}.oof_cv" for name in ("wdbc", "sonar", "khan", "gas_drift")], []),
    "model.rf": (["*.oof_cv_rf"], []),
    "model.svm": (["*.oof_cv_svm"], []),
    "model.enet": (["*.oof_cv_enet"], []),
    "model.pls_regression": (["gasoline.oof_cv", "gasoline", "yarn"], []),
    "model.nsc": (["khan_q*"], ["feature selection inside the folds"]),
    "model.freeze": (["gas_drift_later.predictions"], []),
    "model.apply": (["gas_drift_later.predictions"], []),
    "eval.auc": (
        ["*.discrimination", "asah_s100b", "asah_ndka", "asah_wfns", "iris_hand_till"],
        ["DeLong interval of the AUC", "person bootstrap interval of the AUC"],
    ),
    "eval.classification": (["{sonar,wdbc,khan}.classification", "epir_ratios"], []),
    "eval.calibration": (["*.calibration", "df_binary_calibration"], []),
    "eval.decision_curve": (["*.decision", "df_binary_net_benefit"], []),
    "eval.regression": (["gasoline.regression", "nist_norris_r2"], []),
    "eval.permutation": ([], ["permutation test of the whole procedure"]),
    "eval.internal_external": (["gas_drift.batches"], []),
    "eval.validation": (["gas_drift_later.validation", "gas_drift_later.classification"], []),
    "compare.models": (
        ["*.compare", "asah_paired", "approval_mcnemar"],
        ["paired DeLong test", "McNemar mid-p"],
    ),
}  # fmt: skip
PART = {
    "ingest.signals": "mzML and ANDI-MS; the other formats are not covered",
    "features.normalise": "PQN; the total is not covered",
    "qc.balance": "Cramér's V only",
    "ims.align": "the same warping function as `gcms.align`",
    "explain.importance": "stability of the selection only",
    "features.from_table": "its values are the input of every whole run",
    "model.dataset": "its values are the input of every whole run",
    "ingest.measurements": "its values are the input of every whole run",
    "cohort.assign": "its groups are the input of every whole run",
}


def matching(names: list[str], patterns: list[str]) -> list[str]:
    """The names a pattern of EVIDENCE stands for; a pattern without a name is an error."""
    out: dict[str, None] = {}
    for pattern in patterns:
        found = re.match(r"\{(.*)\}(.*)", pattern)
        forms = [f"{a}{found[2]}" for a in found[1].split(",")] if found else [pattern]
        for form in forms:
            hits = [name for name in names if fnmatch(name, form)]
            if not hits:
                raise SystemExit(f"EVIDENCE: nothing is called {form!r}")
            out |= dict.fromkeys(hits)
    return list(out)


def grouped(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per comparison: the worst deviation and whether all quantities agree."""
    rows = []
    for name, part in frame.groupby("check", sort=False):
        worst = part["deviation"].min() if (part["unit"] == "digits").all() else None
        worst = part["deviation"].max() if worst is None else worst
        first = part.iloc[0]
        rows.append(
            {
                **{k: first[k] for k in ("area", "method", "function", "data", "origin",
                                         "reference", "tolerance", "unit")},
                "check": name, "quantities": len(part), "values": int(part["values"].sum()),
                "worst": worst, "agrees": bool(part["agrees"].all()),
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def deviation(row: pd.Series) -> str:
    if row["unit"] == "digits":
        return f"{row['worst']:.1f} digits"
    if row["worst"] == float("inf"):
        return "no value"
    if row["worst"] == 0:
        return "0"
    return f"{row['worst']:.1e}"


def verdict(name: str, agrees: bool) -> str:
    return "agrees" if agrees else f"**deviates**, 5.{NOTES[name]}"


def markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def functions_table(single: pd.DataFrame, area: str) -> str:
    rows = [
        [r["method"], r["data"], f"{r['origin']}: {r['reference']}", str(r["values"]),
         deviation(r), r["tolerance"], verdict(r["check"], r["agrees"])]
        for _i, r in single[single["area"] == area].iterrows()
    ]  # fmt: skip
    head = ["Method", "Data", "Target", "Values", "Largest deviation", "Accepted", "Result"]
    return markdown(head, rows)


def runs_table(whole: pd.DataFrame) -> str:
    rows = [
        [r["data"], f"`{r['function'].replace(', ', '`, `')}`", r["method"], r["reference"],
         str(r["values"]), deviation(r), r["tolerance"], verdict(r["check"], r["agrees"])]
        for _i, r in whole.iterrows()
    ]  # fmt: skip
    head = ["Data", "Step", "Numbers", "Computed for comparison with", "Values",
            "Largest deviation", "Accepted", "Result"]  # fmt: skip
    return markdown(head, rows)


def simulations_table(simulated: pd.DataFrame) -> str:
    rows = []
    for _i, r in simulated.iterrows():
        share = r["rule"] in ("level", "at most")
        show = (lambda v: f"{100 * v:.1f} %") if share else (lambda v: f"{v:.2f}")
        limits = {
            "at most": f"at most {show(r['high'])}",
            "leak": f"at least {show(r['low'])}",
        }.get(r["rule"], f"{show(r['low'])} to {show(r['high'])}")
        rows.append(
            [r["method"], r["setting"], str(r["repetitions"]), show(r["observed"]), limits,
             "as expected" if r["agrees"] else f"**outside**, 5.{NOTES[r['method']]}"]
        )  # fmt: skip
    head = ["Method", "Setting", "Repetitions", "Observed", "Expected", "Result"]
    return markdown(head, rows)


def executed() -> set[str]:
    """Steps of the finished whole runs."""
    out: set[str] = set()
    for status in (checks.DATA / "runs").glob("*/out/*/status.json"):
        if json.loads(status.read_text(encoding="utf-8"))["state"] == "done":
            config = yaml.safe_load(status.with_name("config.yaml").read_text(encoding="utf-8"))
            nodes = [config["pipeline"]]
            while nodes:
                node = nodes.pop()
                if isinstance(node, dict):
                    name = node.get("use") or node.get("step")
                    if isinstance(name, str):
                        out.add(name)
                    nodes += node.values()
                elif isinstance(node, list):
                    nodes += node
    return out


def steps_of(
    single: pd.DataFrame, whole: pd.DataFrame, simulated: pd.DataFrame
) -> dict[str, dict[str, object]]:
    from breathlab.pipeline.registry import all_steps, load_steps

    load_steps()
    done = executed()
    agrees = {
        **dict(zip(single["check"], single["agrees"], strict=True)),
        **dict(zip(whole["check"], whole["agrees"], strict=True)),
    }
    expected = simulated.groupby("method", sort=False)["agrees"].all().to_dict()
    unknown = set(EVIDENCE) - set(all_steps())
    if unknown:
        raise SystemExit(f"EVIDENCE: no such step {sorted(unknown)}")
    out: dict[str, dict[str, object]] = {}
    for step in sorted(all_steps()):
        compared, simulations = EVIDENCE.get(step, ([], []))
        names = matching(list(agrees), compared)
        chance = matching(list(expected), simulations)
        notes = {NOTES[n] for n in names if not agrees[n]}
        notes |= {NOTES[n] for n in chance if not expected[n]}
        notes |= {STEP_NOTES[step]} if step in STEP_NOTES else set()
        used = whole["function"].str.split(", ").explode()
        missing = {whole.loc[i, "check"] for i in used.index[used == step]} - set(names)
        if missing:
            raise SystemExit(f"EVIDENCE: {step} lacks {sorted(missing)}")
        out[step] = {
            "whole": [n for n in names if n in set(whole["check"])],
            "single": [n for n in names if n in set(single["check"])],
            "chance": chance, "notes": sorted(notes), "ran": step in done,
        }  # fmt: skip
    return out


def steps_table(steps: dict[str, dict[str, object]]) -> str:
    rows = []
    for step, e in steps.items():
        if not (e["whole"] or e["single"] or e["chance"]):
            continue
        rows.append(
            [f"`{step}`", str(len(e["whole"]) or "-"), str(len(e["single"]) or "-"),
             str(len(e["chance"]) or "-"),
             "; ".join([*([PART[step]] if step in PART else []),
                        *(f"limitation 5.{n}" for n in e["notes"])])]
        )  # fmt: skip
    head = ["Step", "Whole runs", "Single functions", "Simulations", "Remarks"]
    return markdown(head, rows)


def not_covered(steps: dict[str, dict[str, object]]) -> str:
    none = {s: e for s, e in steps.items() if not (e["whole"] or e["single"] or e["chance"])}
    ran = [s for s, e in none.items() if e["ran"]]
    rest = [s for s, e in none.items() if not e["ran"]]
    text = [f"**Ran in a whole run, numbers not compared ({len(ran)}):** "]
    text += [", ".join(f"`{s}`" + (f" ({PART[s]})" if s in PART else "") for s in ran) + "."]
    text += ["", f"**Not covered by public data ({len(rest)}):** "]
    text += [", ".join(f"`{s}`" for s in rest) + "."]
    return "\n".join(text)


def summary(single: pd.DataFrame, whole: pd.DataFrame, simulated: pd.DataFrame, steps: dict) -> str:
    def line(frame: pd.DataFrame, name: str) -> list[str]:
        ok = int(frame["agrees"].sum())
        return [name, str(len(frame)), str(ok), str(len(frame) - ok)]

    covered = [e for e in steps.values() if e["whole"] or e["single"] or e["chance"]]
    clean = sum(not e["notes"] for e in covered)
    rows = [
        line(single, "Single functions against a target"),
        line(whole, "Numbers of whole runs"),
        line(simulated, "Simulations"),
    ]
    published = single[single["origin"] != "computed"]
    certified = int((single["origin"] == "certified").sum())
    return (
        markdown(["Level", "Comparisons", "Agree", "Deviate"], rows)
        + f"\n\n{len(published)} of the {len(single)} targets of single functions are certified "
        f"({certified}) or published ({len(published) - certified}); the others were computed "
        "with R or with own code that uses nothing of breathlab. "
        f"{len(covered)} of the {len(steps)} registered steps are covered, {clean} of them "
        "without a known limitation."
    )


def data_table() -> str:
    register = json.loads(REGISTER.read_text(encoding="utf-8"))
    rows = [
        [e["title"], e["short_licence"] if "short_licence" in e else e["licence"], e["citation"]]
        for e in [*register["downloads"].values(), *register["packages"].values()]
    ]
    return markdown(["Data", "Licence", "Source"], rows)


def blocks() -> dict[str, str]:
    single = grouped(pd.read_csv(RESULTS / "results.csv"))
    whole = grouped(pd.read_csv(RESULTS / "results_runs.csv"))
    simulated = pd.read_csv(RESULTS / "simulations.csv")
    off = {*single.loc[~single["agrees"], "check"], *whole.loc[~whole["agrees"], "check"],
           *simulated.loc[~simulated["agrees"], "method"]}  # fmt: skip
    if off != set(NOTES):
        raise SystemExit(f"NOTES: missing {sorted(off - set(NOTES))}, "
                         f"without a deviation {sorted(set(NOTES) - off)}")  # fmt: skip
    steps = steps_of(single, whole, simulated)
    versions = json.loads(checks.EXPECTED.read_text(encoding="utf-8"))["versions"]
    return {
        "summary": summary(single, whole, simulated, steps),
        **{f"functions: {a}": functions_table(single, a) for a in single["area"].unique()},
        "runs": runs_table(whole),
        "simulations": simulations_table(simulated),
        "steps": steps_table(steps),
        "not covered": not_covered(steps),
        "data": data_table(),
        "versions": ", ".join(f"{k} {v}" for k, v in versions.items()) + ".",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="compare only, write nothing")
    args = parser.parse_args()
    old = REPORT.read_text(encoding="utf-8")
    new, content = old, blocks()
    for name, text in content.items():
        begin, end = f"<!-- begin {name} -->", f"<!-- end {name} -->"
        if new.count(begin) != 1 or new.count(end) != 1:
            raise SystemExit(f"{REPORT.name}: no block {name!r}")
        head, rest = new.split(begin)
        new = head + begin + "\n" + text + "\n" + end + rest.split(end)[1]
    if left := set(re.findall(r"<!-- begin (.*) -->", new)) - set(content):
        raise SystemExit(f"{REPORT.name}: nothing fills {sorted(left)}")
    if args.check:
        print("tables are current" if new == old else "tables differ from the results")
        return int(new != old)
    REPORT.write_text(new, encoding="utf-8")
    print(f"{len(content)} blocks in {REPORT.relative_to(checks.REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

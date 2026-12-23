"""Label tables, membership, cohorts and contrasts (M3) on a synthetic study."""

import json
from pathlib import Path

import pandas as pd
import pytest
from synth.nos import write_nos
from synth.study import make_nos_study
from typer.testing import CliRunner

from breathlab.cli import app
from breathlab.cohort import assign_cohorts
from breathlab.config import load_config
from breathlab.metadata import build_measurements, check_config
from breathlab.metadata.fields import build_registry
from breathlab.metadata.tables import load_table
from breathlab.runner import execute_run

SECRETS = ("abc12", "xyz7", "qq3", "new9", "zz99", "ABC12")

# q01: comma CSV; upper-case ID must match after the subject_id transform (lower)
Q01 = "sample_no,Kohorte,Alter,Geschlecht\nABC12,X,54,f\nxyz7,K,61,m\nzz99,K,40,m\n"
# q02: semicolon CSV with decimal comma
Q02 = "ID;Diagnose;Alter;BMI\nqq3;ASTHMA;70;27,5\nabc12;Kontrolle;54;22,1\n"


@pytest.fixture
def study(tmp_path: Path) -> Path:
    root = make_nos_study(tmp_path / "study")
    write_nos(root / "20240320-0900_new9-A_T0_SN12345.nos", seed=50)  # in no table
    (tmp_path / "q01.csv").write_text(Q01, encoding="utf-8")
    (tmp_path / "q02.csv").write_text(Q02, encoding="utf-8")
    return tmp_path


def config_text(study: Path, cohorts: str = "", extra: str = "") -> str:
    return f"""
name: study
use: preset:example_nos
fields:
  bmi: {{type: float}}
sources:
  - {{id: enose, root: {study / "study"}}}
tables:
  - question: q01
    path: {study / "q01.csv"}
    key: {{subject_id: sample_no}}
    covariates: {{age: Alter, sex: Geschlecht}}
    labels: {{diagnosis: Kohorte}}
  - question: q02
    path: {study / "q02.csv"}
    decimal: ","
    key: {{subject_id: ID}}
    covariates: {{age: Alter, bmi: BMI}}
    labels: {{diagnosis: Diagnose}}
{cohorts}
{extra}
"""


COHORTS = """
cohorts:
  q01:
    case_x: {where: {diagnosis: X}}
    control: {where: {diagnosis: [K]}}
  q02:
    auto_from: diagnosis
    rename: {Kontrolle: control}
contrasts:
  - {name: q01_x, case: [q01.case_x], control: [q01.control], role: headline}
"""


def build(write_config, study: Path, cohorts: str = COHORTS, extra: str = ""):
    loaded = load_config(write_config(config_text(study, cohorts, extra)))
    errors = [p for p in check_config(loaded.config) if p.severity == "error"]
    assert not errors, errors
    m = build_measurements(loaded.config)
    return loaded.config, m


def test_table_loading_csv_variants(study: Path, write_config) -> None:
    config, _ = build(write_config, study)
    registry = build_registry(config.fields)
    q02, issues = load_table(config.tables[1], registry)
    assert issues == []
    frame = q02.frame.set_index("subject_id")
    assert frame.loc["qq3", "bmi"] == 27.5  # declared float, decimal comma
    assert frame.loc["qq3", "age"] == 70  # undeclared: inferred numeric
    q01, _ = load_table(config.tables[0], registry)
    assert "abc12" in set(q01.frame["subject_id"])  # same transform as the file names


def test_table_xlsx_cp1252_and_text_ids(tmp_path: Path, write_config, study: Path) -> None:
    pd.DataFrame({"sample_no": ["007", "abc12"], "Kohorte": ["K", "X"]}).to_excel(
        tmp_path / "q.xlsx", index=False
    )
    (tmp_path / "q.csv").write_bytes("sample_no;Kohorte\n007;Kontrollgruppe ä\n".encode("cp1252"))
    text = f"""
tables:
  - {{question: a, path: {tmp_path / "q.xlsx"}, key: {{subject_id: sample_no}}, labels: {{d: Kohorte}}}}
  - {{question: b, path: {tmp_path / "q.csv"}, key: {{subject_id: sample_no}}, labels: {{d: Kohorte}}}}
"""
    config = load_config(write_config(text)).config
    registry = build_registry(config.fields)
    xlsx, issues = load_table(config.tables[0], registry)
    assert issues == [] and list(xlsx.frame["subject_id"]) == ["007", "abc12"]  # '007' kept
    csv_table, issues = load_table(config.tables[1], registry)
    assert issues == [] and csv_table.frame["d"].iloc[0] == "Kontrollgruppe ä"


def test_table_problems(tmp_path: Path, write_config) -> None:
    (tmp_path / "t.csv").write_text("ID,Kohorte\na1,X\na1,K\n,K\n", encoding="utf-8")
    base = "tables:\n  - {{question: q, path: {p}, key: {{subject_id: {k}}}, labels: {{d: Kohorte}}}}\n"
    config = load_config(write_config(base.format(p=tmp_path / "t.csv", k="ID"))).config
    _, issues = load_table(config.tables[0], build_registry())
    kinds = sorted(i["kind"] for i in issues)
    assert kinds == ["table_duplicate_key", "table_duplicate_key", "table_empty_key"]
    config = load_config(write_config(base.format(p=tmp_path / "t.csv", k="Nope"), "b.yaml")).config
    table, issues = load_table(config.tables[0], build_registry())
    assert table is None and issues[0]["kind"] == "table_column"
    config = load_config(write_config(base.format(p=tmp_path / "x.csv", k="ID"), "c.yaml")).config
    table, issues = load_table(config.tables[0], build_registry())
    assert table is None and issues[0]["kind"] == "table_unreadable"


def test_membership_covariates_and_scope(study: Path, write_config) -> None:
    _, m = build(write_config, study)
    members = m.membership
    q01 = members[members["question"] == "q01"]
    assert sorted(set(q01["subject_id"])) == ["abc12", "xyz7"]
    assert set(members[members["question"] == "q02"]["subject_id"]) == {"abc12", "qq3"}
    table = m.table.set_index("measurement_id")
    assert table.loc["abc12_A_T0_enose_12345", "age"] == 54
    assert table.loc["qq3_A_T0_enose_12345", "bmi"] == 27.5
    summary = m.summary()
    assert summary["out_of_scope"] == 1  # new9
    assert summary["questions"]["q01"] == {
        "table_rows": 3,
        "matched_rows": 2,
        "member_measurements": 4,
        "member_subjects": 2,
    }
    assert (m.issues["kind"] == "table_row_unmatched").sum() == 1  # zz99
    assert m.errors.empty
    text = json.dumps(summary)
    assert not any(secret in text for secret in SECRETS)


def test_covariate_conflict_between_tables(study: Path, write_config) -> None:
    (study / "q02.csv").write_text(
        Q02.replace("abc12;Kontrolle;54", "abc12;Kontrolle;55"), encoding="utf-8"
    )
    _, m = build(write_config, study)
    conflicts = m.issues[(m.issues["kind"] == "conflict") & (m.issues["field"] == "age")]
    assert len(conflicts) == 2  # both abc12 measurements
    assert "table:q02 disagrees with table:q01" in conflicts["message"].iloc[0]


def test_label_table_beats_file_names(study: Path, write_config) -> None:
    (study / "q01.csv").write_text(
        Q01.replace("Geschlecht", "Geschlecht,Standort")
        .replace(",f\n", ",f,graz\n")
        .replace(",m\n", ",m,graz\n"),
        encoding="utf-8",
    )
    text = (
        config_text(study, COHORTS)
        .replace(
            "covariates: {age: Alter, sex: Geschlecht}",
            "covariates: {age: Alter, sex: Geschlecht, site: Standort}",
        )
        .replace(
            "root: " + str(study / "study") + "}",
            "root: " + str(study / "study") + ", constants: {site: vienna}}",
        )
    )
    loaded = load_config(write_config(text))
    m = build_measurements(loaded.config)
    table = m.table.set_index("measurement_id")
    assert table.loc["abc12_A_T0_enose_12345", "site"] == "graz"  # table wins (decided 2026-11-19)
    assert table.loc["qq3_A_T0_enose_12345", "site"] == "vienna"  # not in q01: file-level constant
    prov = m.provenance
    assert set(prov.loc[prov["field"] == "site", "source"]) == {"table", "constant"}


def test_cohort_rules_and_contrast(study: Path, write_config) -> None:
    config, m = build(write_config, study)
    cohorts = assign_cohorts(m, config)
    assert cohorts.errors.empty, cohorts.issues
    a = cohorts.assignments
    q01 = a[a["question"] == "q01"].set_index("measurement_id")
    assert q01.loc["abc12_A_T0_enose_12345", "cohort"] == "case_x"
    assert q01.loc["xyz7_A_T1_enose_12345", "cohort"] == "control"
    q02 = a[a["question"] == "q02"]
    assert set(q02["cohort"]) == {"ASTHMA", "control"}  # auto_from + rename
    contrast = cohorts.contrast("q01_x")
    assert sorted(contrast["y"]) == [0, 0, 1, 1]
    summary = cohorts.summary()
    assert summary["contrasts"]["q01_x"]["case_subjects"] == 1
    assert summary["stard"]["out_of_scope"] == 1
    assert summary["stard"]["contrasts"]["q01_x"] == {
        "outcome": "binary",
        "case": 2,
        "control": 2,
        "measurements": 4,
        "subjects": 2,
    }
    assert not any(secret in json.dumps(summary) for secret in SECRETS)


def test_ambiguous_and_unassigned_are_hard_stops(study: Path, write_config) -> None:
    rules = """
cohorts:
  q01:
    a: {where: {diagnosis: X}}
    b: {where: {sex: f}}
"""
    config, m = build(write_config, study, rules)
    cohorts = assign_cohorts(m, config)
    kinds = cohorts.errors["kind"].value_counts().to_dict()
    assert kinds == {"ambiguous": 2, "unassigned": 2}  # abc12 matches a and b; xyz7 neither

    config, m = build(write_config, study, rules, "unassigned: exclude\n")
    cohorts = assign_cohorts(m, config)
    assert cohorts.errors["kind"].tolist() == ["ambiguous", "ambiguous"]  # still a stop
    assert set(cohorts.issues.loc[cohorts.issues["severity"] == "info", "kind"]) == {"unassigned"}


def test_manual_cohort_decision_resolves_ambiguity(study: Path, write_config) -> None:
    manual = study / "manual_cohorts.csv"
    manual.write_text(
        "measurement_id,question,cohort,reason\n"
        "abc12_A_T0_enose_12345,q01,a,checked\nabc12_B_T0_enose_12345,q01,a,checked\n"
        "xyz7_A_T1_enose_12345,q01,b,checked\nxyz7_A_enose_12345,q01,nope,typo\n",
        encoding="utf-8",
    )
    rules = """
cohorts:
  q01:
    a: {where: {diagnosis: X}}
    b: {where: {sex: f}}
"""
    config, m = build(write_config, study, rules, f"manual: {{cohorts: {manual}}}\n")
    cohorts = assign_cohorts(m, config)
    kinds = sorted(cohorts.errors["kind"])
    assert kinds == ["manual_unknown_cohort", "unassigned"]  # only the 'nope' row is left
    via = cohorts.assignments.set_index("measurement_id")["via"]
    assert via["abc12_A_T0_enose_12345"] == "manual"


def test_contrast_overlap_scope_and_empty(study: Path, write_config) -> None:
    contrasts = (
        COHORTS.split("contrasts:")[0]
        + """
contrasts:
  - {name: across, case: [q01.case_x], control: [q02.control]}
  - {name: scoped, case: [q01.case_x], control: [q01.control], scope: {replicate: B}}
  - {name: empty, case: [q02.ASTHMA], control: [q02.nothing]}
"""
    )
    config, m = build(write_config, study, contrasts)
    cohorts = assign_cohorts(m, config)
    errors = cohorts.errors.groupby("source")["kind"].apply(sorted).to_dict()
    assert errors["contrast:across"] == ["contrast_overlap"]  # abc12 in both questions
    assert errors["contrast:scoped"] == ["contrast_empty"]  # no control with replicate B
    assert errors["contrast:empty"] == ["contrast_cohort", "contrast_empty"]


def test_static_cohort_checks(study: Path, write_config) -> None:
    bad = """
cohorts:
  q09: {x: {where: {diagnosis: X}}}
  q01:
    a: {where: {unknown_field: 1}}
  q02: {auto_from: nope}
contrasts:
  - {name: c1, case: [q01.zzz], control: [q07.a], scope: {weird: 1}}
"""
    text = config_text(study, bad).replace(
        "labels: {diagnosis: Kohorte}", "labels: {diagnosis: Kohorte, age2: Alter}"
    )
    problems = "\n".join(str(p) for p in check_config(load_config(write_config(text)).config))
    assert "no label table for question 'q09'" in problems
    assert "unknown field 'unknown_field'" in problems
    assert "auto_from: unknown field 'nope'" in problems
    assert "'q01.zzz': unknown cohort" in problems
    assert "'q07.a': no cohorts defined" in problems
    assert "scope: unknown field 'weird'" in problems


def test_label_reusing_field_name_rejected(study: Path, write_config) -> None:
    text = config_text(study, "").replace(
        "labels: {diagnosis: Kohorte}", "labels: {replicate: Kohorte}"
    )
    problems = "\n".join(str(p) for p in check_config(load_config(write_config(text)).config))
    assert "must not reuse a measurement field" in problems


PIPELINE = """
pipeline:
  steps:
    - {id: measurements, step: ingest.measurements}
    - {id: cohorts, step: cohort.assign}
"""


def test_cohort_step_in_pipeline(study: Path, write_config) -> None:
    outcome = execute_run(write_config(config_text(study, COHORTS) + PIPELINE))
    assert outcome.state == "done"
    run = outcome.run
    shareable = json.loads((run.shareable / "cohorts" / "cohorts.json").read_text(encoding="utf-8"))
    assert shareable["contrasts"]["q01_x"]["case_measurements"] == 2
    log = (run.logs / "run.log").read_text(encoding="utf-8")
    assert "contrast q01_x (headline, binary, independent): case 2 (1 subj.) vs control 2" in log
    assert (run.private / "nodes" / "cohorts" / "contrast_q01_x.csv").is_file()
    assert not any(s in log + json.dumps(shareable) for s in SECRETS)


def test_cohort_errors_stop_pipeline(study: Path, write_config) -> None:
    rules = "cohorts:\n  q01:\n    a: {where: {diagnosis: X}}\n    b: {where: {sex: f}}\n"
    outcome = execute_run(write_config(config_text(study, rules) + PIPELINE))
    assert outcome.state == "failed"
    message = (outcome.run.private / "errors" / f"{outcome.error_id}.txt").read_text(
        encoding="utf-8"
    )
    assert "ambiguous x2" in message and "unassigned x2" in message
    assert not any(s in (outcome.run.logs / "run.log").read_text(encoding="utf-8") for s in SECRETS)


def test_cli_import_shows_cohorts(study: Path, write_config) -> None:
    result = CliRunner().invoke(app, ["import", str(write_config(config_text(study, COHORTS)))])
    assert result.exit_code == 0, result.output
    assert (
        "question q01: table rows 3 (matched 2), members 4 measurements / 2 subjects"
        in result.output
    )
    assert "out of scope (in no label table): 1" in result.output
    assert "cohorts q01: case_x: 2 (1 subj.), control: 2 (1 subj.)" in result.output
    assert (
        "contrast q01_x (headline, independent): case 2 (1 subj.) vs control 2 (1 subj.)"
        in result.output
    )
    assert not any(s in result.output for s in SECRETS)


def test_members_all_for_technical_comparisons(tmp_path: Path, write_config) -> None:
    """E.g. direct vs other bags: cohorts over all measurements, no label table."""
    from synth.study import make_ms_study

    root = make_ms_study(tmp_path / "ms")
    text = f"""
use: preset:example_mzml
sources:
  - {{id: ms, root: {root}}}
cohorts:
  bags:
    members: all
    direct: {{where: {{sample_type: direct}}}}
    bag: {{where: {{sample_type: bag}}}}
contrasts:
  - {{name: direct_vs_bag, case: [bags.direct], control: [bags.bag], scope: {{polarity: pos}}}}
"""
    loaded = load_config(write_config(text))
    assert not [p for p in check_config(loaded.config) if p.severity == "error"]
    m = build_measurements(loaded.config)
    cohorts = assign_cohorts(m, loaded.config)
    # ab12 has a direct and a bag run -> same subject on both sides is reported
    assert cohorts.errors["kind"].tolist() == ["contrast_overlap"]
    paired_text = text.replace("polarity: pos}}", "polarity: pos}, design: paired}")
    paired_cohorts = assign_cohorts(m, load_config(write_config(paired_text, "p.yaml")).config)
    assert paired_cohorts.errors.empty
    assert paired_cohorts.issues["kind"].tolist() == ["unpaired"]  # cd34, ef56 only as bag
    assert paired_cohorts.summary()["contrasts"]["direct_vs_bag"]["design"] == "paired"
    sizes = cohorts.summary()["questions"]["bags"]["cohorts"]
    assert sizes == {
        "bag": {"measurements": 4, "subjects": 3},
        "direct": {"measurements": 1, "subjects": 1},
    }


def test_import_preview_without_any_matching_file(tmp_path: Path, write_config) -> None:
    """No layout fits the file names: the preview says so instead of crashing (found
    with the public GC-IMS benchmark, dev log M24 D)."""
    from typer.testing import CliRunner

    from breathlab.cli import app

    root = tmp_path / "raw"
    write_nos(root / "220221_123143.nos")
    labels = tmp_path / "labels.csv"
    labels.write_text("ID,group\ns1,a\n", encoding="utf-8")
    path = write_config(
        f"""
name: nomatch
sources:
  - {{id: e, root: {root}, reader: nos, include: "*.nos", layouts: ["{{subject_id}}_x.nos"]}}
tables:
  - {{question: q, path: {labels}, key: {{subject_id: ID}}, labels: {{grp: group}}}}
cohorts:
  q: {{a: {{where: {{grp: a}}}}}}
"""
    )
    result = CliRunner().invoke(app, ["import", str(path)])
    assert result.exit_code == 0, result.output
    assert "measurements: 0" in result.output
    assert "Traceback" not in result.output

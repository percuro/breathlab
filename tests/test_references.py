"""The reference register and the evidence rule (dev log R1): every source is written
once, every step names its evidence or only handles data, and what is not checked yet
stands on a list that may only get shorter."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

import breathlab
from breathlab.pipeline.registry import all_steps
from breathlab.references import (
    REFERENCES,
    UNVERIFIED,
    Evidence,
    cite,
    cited,
    key_of,
    reference,
)
from breathlab.report.methods import bibtex

SRC = Path(breathlab.__file__).parent

# Steps that state a method and name no evidence yet. The evidence rule
# asks for a source, the label "no published source", or their removal;
# this list may only shrink.
STEPS_WITHOUT_EVIDENCE = {
    "gcms.bin",
}

# Sources that have not been checked yet (the register says why); may only shrink.
UNVERIFIED_SOURCES = {
    "cramer1946",
    "eilers2005",
    "hedges1985",
    "platt1999",
    "vautz2009",
    "vegan",
}

# Uses of a checked source for a claim that was not seen in it: step -> source.
UNSEEN_CLAIMS = {
    ("enose.ratio", "gutierrez2002"),
    ("explain.annotate", "sumner2007"),
    ("explain.importance", "breiman2001"),
    ("features.aggregate", "lazic2010"),
    ("model.freeze", "krstajic2014"),
}


def visible_steps() -> dict[str, type]:
    return {name: cls for name, cls in all_steps().items() if not cls.hidden}


def test_the_register_is_well_formed() -> None:
    for key, ref in REFERENCES.items():
        assert re.fullmatch(r"[a-z][a-z0-9_]*", key), key
        assert ref.text and not ref.text.endswith("."), key
        assert "unverified" not in ref.text.lower(), f"{key}: the status says it, not the text"
        if ref.status == "verified":
            assert ref.seen, f"{key}: a verified source says what was seen"
        if ref.doi:
            assert re.fullmatch(r"10\.\d{4,9}/\S+", ref.doi), key
        assert ref.seen == ref.seen.strip() and "10." not in ref.seen, key
    texts = [ref.text for ref in REFERENCES.values()]
    assert len(texts) == len(set(texts))
    dois = [ref.doi for ref in REFERENCES.values() if ref.doi]
    assert len(dois) == len(set(dois))


def test_citing_marks_what_is_not_checked() -> None:
    assert cite("hanley1982") == "Hanley JA, McNeil BJ. Radiology 1982;143:29-36"
    assert cite("platt1999").endswith(UNVERIFIED)
    use = Evidence("krstajic2014", claim="the final model is fitted on all data")
    assert cite(use).endswith("[unverified: the final model is fitted on all data]")
    assert cite("arulvasan2024", "section 2.3").endswith("2024;20:102 [section 2.3]")
    assert cited(("hanley1982", use)) == (cite("hanley1982"), cite(use))
    assert key_of(cite(use)) == "krstajic2014"
    assert key_of("Smith J. A journal 2020;1:2") is None
    with pytest.raises(KeyError, match="no reference 'nobody1900'"):
        reference("nobody1900")


def test_every_step_names_its_evidence_or_only_handles_data() -> None:
    without = set()
    for name, cls in visible_steps().items():
        assert not (cls.evidence and cls.data_handling), f"{name}: evidence or data handling"
        assert cls.citations == cited(cls.evidence), f"{name}: citations follow from evidence"
        if not cls.evidence and not cls.data_handling:
            without.add(name)
    assert without == STEPS_WITHOUT_EVIDENCE


def test_what_is_not_checked_stands_on_the_list() -> None:
    unverified = {key for key, ref in REFERENCES.items() if ref.status == "unverified"}
    assert unverified == UNVERIFIED_SOURCES
    claims = {
        (name, item.key)
        for name, cls in visible_steps().items()
        for item in cls.evidence
        if isinstance(item, Evidence) and item.claim
    }
    assert claims == UNSEEN_CLAIMS


def _strings(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


def test_a_source_is_written_in_one_place_and_every_source_is_used() -> None:
    used: set[str] = set()
    for path in SRC.rglob("*.py"):
        if path.name == "references.py":
            continue
        for text in _strings(path):
            if text in REFERENCES:
                used.add(text)
            for key, ref in REFERENCES.items():
                assert ref.text not in text, f"{path.name}: write '{key}', not the reference"
    assert used == set(REFERENCES)


def test_bibtex_has_one_entry_per_source_with_its_doi() -> None:
    text = bibtex(
        [
            cite("hanley1982"),
            cite("arulvasan2024", "section 2.3"),
            cite("arulvasan2024", "this step differs"),
            cite("platt1999"),
        ]
    )
    assert text.count("@misc{") == 3
    assert "@misc{hanley1982,\n  note = {Hanley JA, McNeil BJ. Radiology 1982;143:29-36}" in text
    assert "doi = {10.1148/radiology.143.1.7063747}" in text
    assert "1999:61-74 [unverified]}" in text


# Values without evidence that are the user's to give: choices of breathlab. The guided path asks them; this list may only shrink (a source found for
# a value takes it off the list).
ASKED_VALUES = {
    "compare.models.n_boot",
    "eval.auc.n_boot",
    "eval.internal_external.n_boot",
    "eval.permutation.n",
    "eval.regression.n_boot",
    "eval.validation.n_boot",
    "explain.importance.top_k",
    "features.prevalence_filter.min_frac",
    "features.prevalence_in_fold.min_frac",
    "model.cnn.epochs",
    "model.cnn (grid)",
    "model.enet (grid)",
    "model.enet_regression (grid)",
    "model.nested_cv.min_sensitivity",
    "model.nested_cv.outer_repeats",
    "model.nsc (grid)",
    "model.pls_regression (grid)",
    "model.rf (grid)",
    "model.rf_regression (grid)",
    "model.svm (grid)",
    "ms.bin.width",
    "ms.windows.baseline_scans",
    "ms.windows.breath_min_run",
    "ms.windows.k",
    "ms.windows.meas_baseline_scans",
    "ms.windows.min_consecutive",
    "ms.windows.rise_scans",
    "ms.windows.window_length",
}
# Own choices that are not asked: guards (a minimum below which a step does not compute)
# and flags for review that remove nothing; the form of the DeLong interval.
OWN_NOT_ASKED = {
    "describe.groups.interval",
    "eval.auc.interval",
    "eval.validation.interval",
    "explain.univariate.interval",
    "describe.pca.outlier_components",
    "describe.structure.outlier_components",
    "eval.casemix.min_n",
    "eval.score_drift.min_n",
    "features.room_air.min_pairs",
}


def _numeric(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int | float):
        return True
    return (
        isinstance(value, list | tuple)
        and bool(value)
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
    )


def test_every_parameter_is_described_and_every_numeric_default_has_a_basis() -> None:
    asked, own = set(), set()
    for name, cls in visible_steps().items():
        params = cls.Params
        for field, info in params.model_fields.items():
            basis = params.basis_of(field)
            assert info.description, f"{name}.{field}: no description"
            if _numeric(info.default):
                assert basis is not None, f"{name}.{field}: no basis for the default"
            if basis is None:
                continue
            assert basis.text()
            assert not basis.asked or basis.kind == "own"
            if basis.asked:
                asked.add(f"{name}.{field}")
            elif basis.kind == "own":
                own.add(f"{name}.{field}")
        if cls.grid_basis is not None and cls.grid_basis.asked:
            asked.add(f"{name} (grid)")
    assert asked == ASKED_VALUES
    assert own == OWN_NOT_ASKED


def test_a_pipeline_lists_its_asked_values_and_what_the_config_states() -> None:
    from breathlab.config import PipelineConfig
    from breathlab.config.loader import resolve_uses
    from breathlab.pipeline import compile_pipeline

    def asked(extra: list[dict]) -> dict[str, bool]:
        data = resolve_uses({"use": ["template:standard_enose"], "steps": extra}, None)
        pipeline = compile_pipeline(PipelineConfig.model_validate(data))
        return {f"{v.node}.{v.param}": v.confirmed for v in pipeline.asked_values()}

    left = asked([])
    assert left == {
        "cv.outer_repeats": False,
        "cv.min_sensitivity": False,
        "rf.grid": False,
        "auc.n_boot": False,
        "permutation.n": False,
        "importance.top_k": False,
    }  # the shipped templates state none of them
    stated = asked(
        [
            {"id": "cv", "params": {"outer_repeats": 20}},  # the same number, now an answer
            {"id": "auc", "params": {"n_boot": 500}},
        ]
    )
    assert stated["cv.outer_repeats"] and stated["auc.n_boot"] and not stated["permutation.n"]


def test_the_methods_text_and_validate_name_the_values_without_a_source(tmp_path: Path) -> None:
    from test_ui import config_file, study
    from typer.testing import CliRunner

    from breathlab.cli import app
    from breathlab.config import PipelineConfig
    from breathlab.config.loader import resolve_uses
    from breathlab.pipeline import compile_pipeline
    from breathlab.report.methods import methods_text

    data = resolve_uses(
        {
            "use": ["template:standard_enose"],
            "steps": [{"id": "cv", "params": {"outer_repeats": 10}}],
        },
        None,
    )
    pipeline = compile_pipeline(PipelineConfig.model_validate(data))
    text = methods_text(pipeline, {"comparisons": []}, {})[-1]
    assert text.startswith("Values that no published source gives")
    assert "cv.outer_repeats = 10 (choice of breathlab" in text
    assert "set for this analysis)" in text
    assert "auc.n_boot = 2000" in text and "default, not confirmed" in text
    assert "rf.grid = the step's grid" in text

    result = CliRunner().invoke(app, ["validate", str(config_file(study(tmp_path, n=2)))])
    assert result.exit_code == 0, result.output
    assert "value(s) without a published source are left at their default" in result.output
    assert "permutation.n = 1000" in result.output

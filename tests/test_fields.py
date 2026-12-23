from datetime import date, datetime

from breathlab.config.models import FieldSpec
from breathlab.metadata.fields import (
    Field,
    FieldValue,
    build_registry,
    normalise,
    same_value,
)
from breathlab.metadata.resolve import format_id, precedence_for, resolve_field

TODAY = date(2026, 11, 19)


def test_registry_merges_overrides() -> None:
    reg = build_registry(
        {
            "subject_id": FieldSpec(pattern=r"\d+"),
            "rerun": FieldSpec(type="bool"),
        }
    )
    assert reg["subject_id"].pattern == r"\d+"
    assert reg["subject_id"].required is True  # built-in kept
    assert reg["rerun"].type == "bool" and reg["rerun"].pattern == "[A-Za-z0-9]+"
    assert reg["acquired_at"].type == "datetime"


def test_transform_and_map() -> None:
    fld = Field(
        "sample_type",
        "category",
        transform=("lower",),
        map={"direkt": "direct", "direct": "direct"},
    )
    assert normalise(fld, "DIREKT").value == "direct"
    assert normalise(fld, "bag").value == "bag"
    strict = Field("x", "category", map={"a": "A"}, map_strict=True)
    n = normalise(strict, "b")
    assert n.value is None and n.issue_kind == "invalid"


def test_types() -> None:
    assert normalise(Field("n", "int"), "007").value == 7
    assert normalise(Field("n", "int"), "x").issue_kind == "invalid"
    assert normalise(Field("f", "float"), "1.5").value == 1.5
    assert normalise(Field("b", "bool"), "Ja").value is True
    assert normalise(Field("b", "bool"), "no").value is False
    assert normalise(Field("b", "bool"), "maybe").issue_kind == "invalid"
    assert normalise(Field("s", "str"), 12).value == "12"
    assert normalise(Field("s", "str"), "").value is None
    assert normalise(Field("s", "str"), None).value is None


def test_dates_with_formats_and_round_trip() -> None:
    fld = Field("acquired_at", "datetime", formats=("%Y%m%d", "%d%m%y"))
    n = normalise(fld, "20240312", TODAY)
    assert n.value == datetime(2024, 3, 12) and n.date_only
    assert normalise(fld, "120324", TODAY).value == datetime(2024, 3, 12)
    # "202411" would parse as %Y%m%d (2024-01-01) without the round-trip check
    assert normalise(Field("d", "datetime", formats=("%Y%m%d",)), "202411", TODAY).value is None


def test_plausible_range_prefers_plausible_format_and_flags_typos() -> None:
    fld = Field(
        "acquired_at", "datetime", formats=("%Y%m%d", "%d%m%y"), plausible=("2015-01-01", "today")
    )
    typo = normalise(fld, "20290312", TODAY)
    assert typo.issue_kind == "implausible" and typo.value == datetime(2029, 3, 12)
    ok = normalise(fld, "120324", TODAY)
    assert ok.issue is None
    header = normalise(fld, datetime(2030, 1, 1), TODAY)
    assert header.issue_kind == "implausible"


def test_date_type_and_default_formats() -> None:
    assert normalise(Field("d", "date"), "2024-03-12").value == date(2024, 3, 12)
    assert normalise(Field("d", "datetime"), "2024-03-12T10:15:00").date_only is False
    assert normalise(Field("d", "datetime"), "garbage").issue_kind == "invalid"


def test_same_value_compares_dates_at_day_resolution() -> None:
    header = FieldValue(datetime(2024, 3, 12, 10, 15), "header")
    path = FieldValue(datetime(2024, 3, 12), "path", date_only=True)
    other_day = FieldValue(datetime(2024, 3, 13), "path", date_only=True)
    assert same_value(header, path)
    assert not same_value(header, other_day)


def test_resolve_field_precedence_and_conflicts() -> None:
    cands = [FieldValue("x", "path"), FieldValue("y", "table"), FieldValue("x", "constant")]
    chosen, disagree = resolve_field(cands, precedence_for("f", {}))
    assert chosen is not None and chosen.source == "table" and chosen.value == "y"
    assert {c.source for c in disagree} == {"path", "constant"}
    chosen, _ = resolve_field(cands, precedence_for("f", {"f": ["path"]}))
    assert chosen is not None and chosen.source == "path"
    assert resolve_field([FieldValue(None, "path")], ("path",)) == (None, [])
    _, disagree = resolve_field(
        [FieldValue("direct", "path"), FieldValue("bag", "default")], ("path",)
    )
    assert disagree == []  # overriding a default is not a conflict


def test_format_id_drops_empty_parts() -> None:
    values = {"subject_id": "s1", "replicate": None, "timepoint": "T0", "modality": "enose"}
    assert format_id("{subject_id}_{replicate}_{timepoint}_{modality}", values) == "s1_T0_enose"
    assert format_id("{a}_{b}", {}) == ""
    assert format_id("{d}", {"d": datetime(2024, 3, 12, 10, 0)}) == "20240312T100000"

import pytest
from hypothesis import given
from hypothesis import strategies as st

from breathlab.metadata.fields import TYPE_PATTERNS, build_registry
from breathlab.metadata.template import TemplateError, compile_template

PATTERNS = {name: f.pattern for name, f in build_registry().items()}
PATTERNS["acquired_at"] = r"\d{8}"


def test_simple_filename_template() -> None:
    t = compile_template("{polarity}_{subject_id}_{acquired_at}.mzML", PATTERNS)
    assert not t.match_path
    assert t.match("some/folder/pos_ab12_20240312.mzML") == {
        "acquired_at": "20240312",
        "subject_id": "ab12",
        "polarity": "pos",
    }
    assert t.match("pos_ab12_20240312.mzXML") is None  # literal extension
    assert t.fields == ("polarity", "subject_id", "acquired_at")


def test_optional_parts_and_discard() -> None:
    t = compile_template("{subject_id}[_{timepoint}][_x{_n}]-{_}.nos", PATTERNS)
    assert t.match("s1-anything.nos") == {"subject_id": "s1"}
    assert t.match("s1_T0-a.nos") == {"subject_id": "s1", "timepoint": "T0"}
    assert t.match("s1_T0_x99-a.nos") == {"subject_id": "s1", "timepoint": "T0"}


def test_nested_optional() -> None:
    t = compile_template("{subject_id}[_{replicate}[_{timepoint}]].txt", PATTERNS)
    assert t.match("a1_B_T2.txt") == {"subject_id": "a1", "replicate": "B", "timepoint": "T2"}
    assert t.match("a1_B.txt") == {"subject_id": "a1", "replicate": "B"}


def test_folders_and_double_star() -> None:
    t = compile_template("{site}/**/{subject_id}.nos", PATTERNS)
    assert t.match_path
    assert t.match("vienna/a/b/s7.nos") == {"site": "vienna", "subject_id": "s7"}
    assert t.match("vienna/s7.nos") == {"site": "vienna", "subject_id": "s7"}
    assert t.match("s7.nos") is None
    star = compile_template("*/{subject_id}.nos", PATTERNS)
    assert star.match("x/s7.nos") and star.match("x/y/s7.nos") is None


def test_inline_regex_with_braces() -> None:
    t = compile_template("{acquired_at:\\d{8}|\\d{6}}_{subject_id:[a-z]{2}\\d+}.nos", PATTERNS)
    assert t.match("120324_ab1.nos") == {"acquired_at": "120324", "subject_id": "ab1"}
    assert t.match("20240312_ab1.nos") is not None
    assert t.match("2024031_ab1.nos") is None


def test_ignore_case() -> None:
    t = compile_template("Sample_{subject_id}.nos", PATTERNS, ignore_case=True)
    assert t.match("sample_s1.NOS") == {"subject_id": "s1"}
    assert compile_template("Sample_{subject_id}.nos", PATTERNS).match("sample_s1.nos") is None


def test_regex_escape_hatch() -> None:
    t = compile_template(r"regex:(?P<subject_id>\w+?)-(?P<replicate>\d)\.nos", PATTERNS)
    assert t.match("abc-2.nos") == {"subject_id": "abc", "replicate": "2"}
    with pytest.raises(TemplateError, match="unknown field"):
        compile_template(r"regex:(?P<nope>\w+)", PATTERNS)


@pytest.mark.parametrize(
    ("template", "message"),
    [
        ("{nope}.nos", "unknown field 'nope'"),
        ("{subject_id}_{subject_id}", "appears twice"),
        ("{subject_id", "unbalanced"),
        ("[{subject_id}", "unclosed"),
        ("{subject_id}]", "unmatched ']'"),
        ("{subject_id}}", "unmatched '}'"),
        ("{1bad}", "invalid placeholder"),
        ("{subject_id:(}", "invalid pattern"),
    ],
)
def test_template_errors(template: str, message: str) -> None:
    with pytest.raises(TemplateError, match=message):
        compile_template(template, PATTERNS)


def test_literal_special_characters_are_escaped() -> None:
    t = compile_template("{subject_id}(1)+.nos", PATTERNS)
    assert t.match("s1(1)+.nos") == {"subject_id": "s1"}
    assert t.match("s1(1)).nos") is None


ALNUM = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    min_size=1,
    max_size=8,
)


@given(
    subject=ALNUM,
    replicate=st.sampled_from(["A", "B"]),
    timepoint=st.one_of(st.none(), st.integers(0, 9).map(lambda i: f"T{i}")),
    date=st.dates().map(lambda d: d.strftime("%Y%m%d")).filter(lambda s: len(s) == 8),
    device=st.integers(1, 99999).map(str),
)
def test_round_trip(subject, replicate, timepoint, date, device) -> None:
    """fields -> file name -> parse -> same fields (DESIGN §8)."""
    patterns = {**PATTERNS, "replicate": "[AB]", "timepoint": r"T\d", "device_id": r"\d+"}
    t = compile_template(
        "{acquired_at}_{subject_id}-{replicate}[_{timepoint}]_SN{device_id}.nos", patterns
    )
    name = f"{date}_{subject}-{replicate}{'_' + timepoint if timepoint else ''}_SN{device}.nos"
    expected = {
        "subject_id": subject,
        "replicate": replicate,
        "device_id": device,
        "acquired_at": date,
    }
    if timepoint:
        expected["timepoint"] = timepoint
    assert t.match(name) == expected


def test_default_type_patterns_have_no_separators() -> None:
    for pattern in (TYPE_PATTERNS["str"], TYPE_PATTERNS["category"], TYPE_PATTERNS["int"]):
        assert "_" not in pattern and "/" not in pattern

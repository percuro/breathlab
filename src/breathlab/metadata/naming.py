"""Simple file-name recognition: subject ID (+ replicate letter) and timepoint.

Instead of describing every part of a file name (layout templates), a source may
declare ``names``: the ID is *searched* anywhere in the file name as its own part,
an optional replicate letter directly after it, an optional timepoint (``T0``) as a
separate part. Everything else in the name is ignored. ``infer_names`` proposes such
a rule from all file names of a folder, so the user only checks the result.

Inference follows the pattern-profiling idea of FlashProfile (Padhi et al., OOPSLA
2018, doi:10.1145/3276520) in a reduced form: candidate ID shapes come from the
tokens of every name; each candidate is scored over all names (names with exactly
one ID, number of distinct IDs, date-like values ranked last). A trailing letter is
read as a replicate only when several IDs occur with more than one letter (otherwise
it may belong to the ID).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# A part of a name is delimited by these characters (or the start/end of the name).
SEPARATORS = "_-. "
_LEFT = r"(?<![A-Za-z0-9])"
_RIGHT = r"(?![A-Za-z0-9])"
TIMEPOINT = r"[Tt]\d+"
_TOKEN = re.compile(r"[A-Za-z0-9]+")
# NEW: at most this many distinct replicate letters (a/b, A/B/C); more distinct
# trailing letters look like part of the ID, not like replicates (design choice,
# no source).
MAX_REPLICATE_LETTERS = 4


def stem(name: str) -> str:
    """File name without folders and without its (last) extension."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    head, dot, _ext = base.rpartition(".")
    return head if dot and head else base


@dataclass(frozen=True)
class NameRule:
    """Compiled ``names`` rule of a source; ``match`` has the interface of a layout."""

    subject_id: str
    replicate: str | None = None
    replicate_required: bool = False
    timepoint: str | None = None
    source: str = field(default="names", compare=False)

    def __post_init__(self) -> None:
        rep = ""
        if self.replicate:
            rep = f"(?P<replicate>{self.replicate})"
            rep = rep if self.replicate_required else f"(?:{rep})?"
        object.__setattr__(
            self,
            "_id",
            re.compile(f"{_LEFT}(?P<subject_id>{self.subject_id}){rep}{_RIGHT}", re.IGNORECASE),
        )
        object.__setattr__(
            self,
            "_tp",
            re.compile(f"{_LEFT}(?P<timepoint>{self.timepoint}){_RIGHT}", re.IGNORECASE)
            if self.timepoint
            else None,
        )

    @classmethod
    def from_config(cls, spec: Any) -> NameRule:
        return cls(spec.subject_id, spec.replicate, spec.replicate_required, spec.timepoint)

    def ids(self, name: str) -> list[re.Match[str]]:
        """All ID matches in a name (timepoint parts excluded)."""
        text = stem(name)
        tp = self._tp  # type: ignore[attr-defined]
        taken = [m.span() for m in tp.finditer(text)] if tp else []
        return [
            m
            for m in self._id.finditer(text)  # type: ignore[attr-defined]
            if not any(a <= m.start() < b for a, b in taken)
        ]

    def match(self, relative_path: str) -> dict[str, str] | None:
        """Fields of one file (None: no ID found). The first ID in the name is used."""
        found = self.ids(relative_path)
        if not found:
            return None
        hit = found[0]
        out = {k: v for k, v in hit.groupdict().items() if v}
        if self._tp is not None:  # type: ignore[attr-defined]
            text = stem(relative_path)
            for m in self._tp.finditer(text):  # type: ignore[attr-defined]
                if not (hit.start() <= m.start() < hit.end()):
                    out["timepoint"] = m.group("timepoint")
                    break
        return out

    def spans(self, name: str) -> list[tuple[int, int, str]]:
        """(start, end, field) of the recognised parts in the file name (no folders)."""
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        found = self.ids(base)
        if not found:
            return []
        hit = found[0]
        out = [(hit.start(k), hit.end(k), k) for k in hit.groupdict() if hit.group(k)]
        if self._tp is not None:  # type: ignore[attr-defined]
            for m in self._tp.finditer(stem(base)):  # type: ignore[attr-defined]
                if not (hit.start() <= m.start() < hit.end()):
                    out.append((m.start(), m.end(), "timepoint"))
                    break
        return sorted(out)

    def as_config(self) -> dict[str, Any]:
        out: dict[str, Any] = {"subject_id": self.subject_id}
        if self.replicate:
            out["replicate"] = self.replicate
            if self.replicate_required:
                out["replicate_required"] = True
        if self.timepoint:
            out["timepoint"] = self.timepoint
        return out


# --- inference -------------------------------------------------------------------------
def _looks_like_date(text: str) -> bool:
    if not text.isdigit() or len(text) not in (6, 8):
        return False
    formats = ("%Y%m%d", "%d%m%Y") if len(text) == 8 else ("%d%m%y", "%y%m%d")
    for fmt in formats:
        try:
            year = datetime.strptime(text, fmt).year
        except ValueError:
            continue
        if 1990 <= year <= 2100:
            return True
    return False


def _candidates(names: Iterable[str]) -> list[tuple[str, int]]:
    """Candidate ID regexes (with a specificity rank) from the tokens of all names:
    letters+digits (``s12``), letters, separator, digits (``P_001``), digits (``001``).
    A trailing letter (``001a``) is left to the replicate step."""
    shapes: set[tuple[str, int]] = set()
    for name in names:
        text = stem(name)
        tokens = list(_TOKEN.finditer(text))
        for i, tok in enumerate(tokens):
            t = tok.group()
            if re.fullmatch(TIMEPOINT, t):
                continue
            if re.fullmatch(r"[A-Za-z]+\d+[A-Za-z]?", t):
                shapes.add((r"[A-Za-z]+\d+", 2))
            if re.fullmatch(r"\d+[A-Za-z]?", t):
                shapes.add((r"\d+", 1))
                if i > 0:
                    prev = tokens[i - 1]
                    between = text[prev.end() : tok.start()]
                    if (
                        prev.group().isalpha()
                        and len(between) == 1
                        and not re.fullmatch(TIMEPOINT, prev.group())
                    ):
                        shapes.add((r"[A-Za-z]+" + re.escape(between) + r"\d+", 3))
    return sorted(shapes)


@dataclass
class Reading:
    """One way to read the names: the rule and what it yields over all files."""

    rule: NameRule
    files: int = 0
    matched: int = 0  # names with an ID
    clear: int = 0  # names with exactly one ID
    subjects: int = 0
    date_like: bool = False
    rank: int = 0
    replicates: dict[str, int] = field(default_factory=dict)  # letter -> files
    timepoints: dict[str, int] = field(default_factory=dict)  # value -> files
    example_id: str = ""

    def score(self) -> tuple[int, int, int, int]:
        return (self.clear, 0 if self.date_like else 1, self.subjects, self.rank)


def _replicate_for(core: str, names: list[str]) -> tuple[str | None, bool]:
    """Replicate letter rule after ``core``: (regex, required) or (None, False)."""
    probe = re.compile(f"{_LEFT}({core})([A-Za-z]){_RIGHT}")
    bare = re.compile(f"{_LEFT}({core}){_RIGHT}")
    letters: Counter[str] = Counter()
    per_id: dict[str, set[str]] = {}
    without = 0
    for name in names:
        m = probe.search(stem(name))
        without += m is None and bare.search(stem(name)) is not None
        if m:
            letters[m.group(2).lower()] += 1
            per_id.setdefault(m.group(1).lower(), set()).add(m.group(2).lower())
    if not letters or len(letters) > MAX_REPLICATE_LETTERS:
        return None, False
    # NEW: a trailing letter is a replicate only if at least two IDs occur with two or
    # more letters (else it may be part of the ID, e.g. '12a' vs '12b' as different
    # people) - heuristic, the user confirms the reading.
    repeated = sum(1 for v in per_id.values() if len(v) > 1)
    if repeated < min(2, len(per_id)):
        return None, False
    pattern = "[" + "".join(sorted(letters)) + "]"
    return pattern, without == 0


def evaluate(rule: NameRule, names: list[str], rank: int = 0) -> Reading:
    reading = Reading(rule, files=len(names), rank=rank)
    ids: Counter[str] = Counter()
    dates = 0
    for name in names:
        found = rule.ids(name)
        if not found:
            continue
        reading.matched += 1
        if len({m.group("subject_id").lower() for m in found}) == 1:
            reading.clear += 1
        fields = rule.match(name) or {}
        sid = fields["subject_id"]
        ids[sid.lower()] += 1
        reading.example_id = reading.example_id or sid
        dates += _looks_like_date(sid)
        if rule.replicate:
            rep = fields.get("replicate")
            if rep:
                reading.replicates[rep.lower()] = reading.replicates.get(rep.lower(), 0) + 1
        if rule.timepoint:
            tp = fields.get("timepoint")
            if tp:
                reading.timepoints[tp.upper()] = reading.timepoints.get(tp.upper(), 0) + 1
    reading.subjects = len(ids)
    reading.date_like = bool(reading.matched) and dates > reading.matched / 2
    return reading


def infer_names(names: list[str]) -> list[Reading]:
    """Readings of the file names, best first (empty: no ID-like part at all)."""
    names = [n for n in names if n]
    if not names:
        return []
    has_timepoint = any(
        re.search(f"{_LEFT}{TIMEPOINT}{_RIGHT}", stem(n), re.IGNORECASE) for n in names
    )
    readings = []
    for core, rank in _candidates(names):
        replicate, required = _replicate_for(core, names)
        if replicate is None:
            core += "[A-Za-z]?"  # a trailing letter that is no repeat belongs to the ID
        rule = NameRule(core, replicate, required, TIMEPOINT if has_timepoint else None)
        reading = evaluate(rule, names, rank)
        if reading.matched:
            readings.append(reading)
    readings.sort(key=Reading.score, reverse=True)
    return readings


def remembered_reading(reader: str, names: list[str]) -> Reading | None:
    """The reading remembered for files of this reader (``io/formats/usage.py``), when
    it reads these names as it should: exactly one person in every name. Else None, and
    the names are read afresh."""
    from pydantic import ValidationError

    from breathlab.config.models import NamesConfig
    from breathlab.io.formats.usage import usage_of

    spec = usage_of(reader).names
    if spec is None or not names:
        return None
    try:
        rule = NameRule.from_config(NamesConfig.model_validate(spec))
    except ValidationError:
        return None
    reading = evaluate(rule, names)
    return reading if reading.clear == len(names) else None


def propose_names(names: list[str], reader: str | None = None) -> list[Reading]:
    """Readings of the file names, best first: the one remembered for this reader when
    it fits, then what the names themselves suggest."""
    readings = infer_names(names)
    known = remembered_reading(reader, [n for n in names if n]) if reader else None
    if known is not None:
        readings = [known, *(r for r in readings if r.rule != known.rule)]
    return readings


def apply_remembered(state: Any, source_id: str) -> Reading | None:
    """Give a source of a new project the name reading remembered for its reader, when
    it fits every file; returns the reading used (None: nothing remembered or it does
    not fit - the user confirms a reading as before)."""
    from pathlib import Path

    from breathlab.io.files import discover
    from breathlab.io.formats.usage import usage_of

    config = state.loaded.config if state.loaded else None
    source = next((s for s in config.sources if s.id == source_id), None) if config else None
    if source is None or source.names is not None or source.layouts:
        return None
    files = discover(Path(source.root).expanduser(), source.include, source.exclude)
    reading = remembered_reading(source.reader, [f.relative for f in files])
    if reading is None:
        return None
    apply_names(state, source_id, reading.rule, usage_of(source.reader).id_case, keep_latest=None)
    return reading


def id_case(values: Iterable[str]) -> str | None:
    """'upper' / 'lower' when an ID's letters mostly come in that case (used as field
    transform so that ``p_001`` and ``P_001`` are one subject); None without letters."""
    upper = lower = 0
    for value in values:
        upper += sum(c.isupper() for c in value)
        lower += sum(c.islower() for c in value)
    if not upper and not lower:
        return None
    return "upper" if upper >= lower else "lower"


def describe(rule: NameRule, example: str = "") -> str:
    """Short English description of a rule, e.g. 'ID like P_001, then a/b; timepoint T0'."""
    parts = [f"ID like {example}" if example else "ID"]
    if rule.replicate:
        letters = "/".join(re.sub(r"[\[\]]", "", rule.replicate))
        parts.append(f"then {letters}")
    text = ", ".join(parts)
    if rule.timepoint:
        text += "; timepoint T0, T1, ..."
    return text


def spelling_variants(ids: Iterable[str]) -> list[list[str]]:
    """Groups of IDs that differ only by separators, case or leading zeros
    (``P_001``, ``P001``, ``p_1``) - probably the same person spelled differently."""
    groups: dict[str, set[str]] = {}
    for value in ids:
        key = re.sub(r"(?<!\d)0+(?=\d)", "", re.sub(r"[_\-. ]", "", value.lower()))
        groups.setdefault(key, set()).add(value)
    return [sorted(v) for v in groups.values() if len(v) > 1]


# --- preview and saving (used by the Data page; pure logic) -----------------------------
@dataclass
class Preview:
    """What a rule yields for the files of a source. Rows name files and IDs: show them
    only in the local UI, never in logs or shareable outputs."""

    rows: list[dict[str, Any]]  # file, subject_id, replicate, timepoint, spans
    unmatched: list[str]
    single_replicate: list[str]  # IDs seen with only one replicate letter
    variants: list[list[str]]  # IDs probably spelled differently
    duplicates: list[tuple[str, int]]  # (ID/letter/timepoint, files) twice in one folder

    @property
    def subjects(self) -> int:
        return len({r["subject_id"] for r in self.rows})


def _normal(value: str | None, case: str | None) -> str | None:
    if value is None:
        return None
    return value.upper() if case == "upper" else value.lower() if case == "lower" else value


def preview(
    rule: NameRule,
    relative_paths: list[str],
    id_transform: str | None,
    group_of: Callable[[str], str | None] | None = None,
) -> Preview:
    """Rows and checks for the files of a source. ``group_of``: the compared group of a
    file (None: not compared); duplicates are then counted per group like the analysis
    does, otherwise per folder."""
    rows: list[dict[str, Any]] = []
    unmatched: list[str] = []
    for rel in relative_paths:
        fields = rule.match(rel)
        if fields is None:
            unmatched.append(rel)
            continue
        rows.append(
            {
                "file": rel,
                "subject_id": _normal(fields["subject_id"], id_transform),
                "replicate": _normal(fields.get("replicate"), "lower"),
                "timepoint": _normal(fields.get("timepoint"), "upper"),
                "spans": rule.spans(rel),
            }
        )
    letters: dict[str, set[str]] = {}
    # recorded twice = same ID, letter and timepoint in the same folder; the same person
    # in another folder belongs to another question (or device) and is no duplicate
    combos: Counter[tuple[str, str]] = Counter()
    for row in rows:
        letters.setdefault(row["subject_id"], set()).add(row["replicate"] or "")
        key = " ".join(str(row[k]) for k in ("subject_id", "replicate", "timepoint") if row[k])
        if group_of is not None:
            folder = group_of(row["file"])
            if folder is None:
                continue  # not compared: not read by the analysis
        else:
            folder = row["file"].rsplit("/", 1)[0] if "/" in row["file"] else ""
        combos[(folder, key)] += 1
    single = sorted(k for k, v in letters.items() if len(v) == 1) if rule.replicate else []
    return Preview(
        rows,
        unmatched,
        single,
        spelling_variants(letters),
        sorted((key, n) for (_folder, key), n in combos.items() if n > 1),
    )


def names_fields(id_transform: str | None) -> dict[str, dict[str, Any]]:
    """Field definitions that go with a ``names`` rule: replicate lower-case, timepoint
    upper-case, the ID in its usual case (``p_001`` and ``P_001`` are one subject; a
    label table is normalised the same way, DESIGN §3.1)."""
    return {
        "subject_id": {"transform": [id_transform]} if id_transform else {},
        "replicate": {"transform": ["lower"]},
        "timepoint": {"transform": ["upper"]},
    }


def apply_names(
    state: Any,
    source_id: str,
    rule: NameRule,
    id_transform: str | None,
    keep_latest: bool | None,
) -> None:
    """Save a ``names`` rule for a source (replaces its layouts) with its fields; with
    ``keep_latest`` repeated recordings keep the latest one (listed in the report);
    None leaves that setting as it is.

    When the reader takes the device number from the file header, it becomes part of
    the measurement ID: the same person measured on two devices stays two measurements
    (independent of any folder structure)."""
    config = state.loaded.config if state.loaded else None
    source = next((s for s in config.sources if s.id == source_id), None) if config else None
    if (
        config is not None
        and source is not None
        and "device_id" in source.from_header
        and "{device_id}" not in config.measurement_id
    ):
        state.raw["measurement_id"] = config.measurement_id + "_{device_id}"
    fields = dict(state.raw.get("fields") or {})
    for name, spec in names_fields(id_transform).items():
        merged = {**(fields.get(name) or {})}
        merged.pop("transform", None)
        merged.update(spec)
        if merged:
            fields[name] = merged
        else:
            fields.pop(name, None)
    state.raw["fields"] = fields
    if keep_latest is not None:
        _set_duplicates(state, keep_latest)
    # a preset may bring layouts for this source; an empty list replaces them
    layouts = [] if state.raw.get("use") else None
    state.upsert_item("sources", source_id, {"names": rule.as_config(), "layouts": layouts})


def _set_duplicates(state: Any, keep_latest: bool) -> None:
    resolve = dict(state.raw.get("resolve") or {})
    if keep_latest:
        resolve["duplicates"] = "keep_latest"
    else:
        resolve.pop("duplicates", None)
    if resolve:
        state.raw["resolve"] = resolve
    else:
        state.raw.pop("resolve", None)


def set_keep_latest(state: Any, keep_latest: bool) -> None:
    """Repeat recordings with one measurement ID: keep the latest (True) or stop and ask
    (False). Saved at once (the Data page switch)."""
    _set_duplicates(state, keep_latest)
    state._changed()

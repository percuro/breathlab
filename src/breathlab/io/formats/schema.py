"""Format descriptions: how to read a text file format, as data (dev log M11 part C).

A description is YAML, validated by these models and interpreted by one generic engine
(``io/formats/engine.py``). Version 1 covers text files that yield the signal kind
``channels`` as a wide table (one row per time point, one column per channel). It holds
names of sections, keys and columns and patterns - never values of a measurement.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from breathlab.io.readers.base import CHANNELS, RATIO_TO_BASELINE

FORMAT_VERSION = 1
_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_\-]*$")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class KeyRef(Strict):
    """A ``key = value`` line of a section; written ``Section.Key`` (``Key`` alone: the
    lines before the first section, or a file without sections)."""

    section: str = ""
    key: str

    @model_validator(mode="before")
    @classmethod
    def _from_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            section, dot, key = value.partition(".")
            return {"section": section, "key": key} if dot else {"key": value}
        return value

    def __str__(self) -> str:
        return f"{self.section}.{self.key}" if self.section else self.key


class Match(Strict):
    """How a file of this format is recognised (``io.detect``)."""

    extensions: list[str] = Field(default_factory=list, description="e.g. ['.nos']")
    sections: list[str] = Field(
        default_factory=list, description="Section names that must all be present"
    )
    header_contains: list[str] = Field(
        default_factory=list, description="Texts that must all be in the first lines"
    )

    @field_validator("extensions")
    @classmethod
    def _lower(cls, value: list[str]) -> list[str]:
        return [v.lower() if v.startswith(".") else "." + v.lower() for v in value]


class TextOptions(Strict):
    encoding: str = Field("auto", description="auto: BOM, else UTF-8, else cp1252")
    sheet: str | None = Field(
        None,
        description="The files are workbooks (xlsx) and this sheet holds the data: its rows "
        "are read as tab-separated text. None: text files",
    )


class Layout(Strict):
    section: str | None = Field(
        None, description="Regex of a section line with a group 'name'; none: one block"
    )
    key_value_separator: str = "="
    comment: str | None = Field(None, description="Lines starting with this are no keys")

    @field_validator("section")
    @classmethod
    def _has_name(cls, value: str | None) -> str | None:
        if value is not None and "name" not in re.compile(value).groupindex:
            raise ValueError("the section pattern needs a group (?P<name>...)")
        return value


class VariantCase(Strict):
    datetime_formats: list[str] = Field(default_factory=list)


class Variant(Strict):
    """A key whose value (e.g. the file version) decides how the file is read."""

    key: KeyRef
    label: str = Field("variant", description="Name of the key in warnings")
    cases: dict[str, VariantCase]


class ChannelRule(Strict):
    """Channels that are settings of the device, not signals (first matching rule)."""

    role: Literal["setting"] = "setting"
    names: list[str] = Field(default_factory=list)
    description_startswith: list[str] = Field(default_factory=list)


class ChannelList(Strict):
    """A table in a section with one row per data column."""

    section: str
    delimiter: str = "\t"
    columns: list[Literal["name", "description", "value"]] = Field(
        default_factory=lambda: ["name", "description", "value"]
    )
    unnamed: str = Field("_unnamed{n}", description="Name of a row without a name")
    rules: list[ChannelRule] = Field(default_factory=list)
    declared_count: KeyRef | None = Field(None, description="Key that states the row count")
    value_header: str | None = Field(
        None, description="Header key for the value of each signal channel, e.g. 'x_{name}'"
    )


class Column(Strict):
    """One or several columns of the data table and what they are."""

    from_channels: bool = Field(False, description="The first columns, named by the channel list")
    index: int | None = Field(None, description="Position; negative counts from the end")
    name: str | None = None
    names: list[str] = Field(default_factory=list)
    pattern: str | None = Field(None, description="Regex on the column name (full match)")
    role: Literal["time", "signal", "reference_flag", "ignore"] = "signal"
    unit: Literal["s", "ms", "min", "h", "datetime"] = Field("s", description="Role time")
    formats: list[str] = Field(default_factory=list, description="Role time, unit datetime")
    true_value: float = Field(1, description="Role reference_flag: value of the reference row")

    @model_validator(mode="after")
    def _one_selector(self) -> Column:
        chosen = sum(
            [
                self.from_channels,
                self.index is not None,
                self.name is not None,
                bool(self.names),
                self.pattern is not None,
            ]
        )
        if chosen != 1:
            raise ValueError(
                "a column needs exactly one of from_channels, index, name, names, pattern"
            )
        if self.role in ("time", "reference_flag") and (
            self.from_channels or self.names or self.pattern
        ):
            raise ValueError(f"role '{self.role}' needs one column (index or name)")
        if self.role == "time" and self.unit == "datetime" and not self.formats:
            raise ValueError("a time column with unit 'datetime' needs 'formats'")
        return self


class StartLine(Strict):
    """A line before the rows that holds the start time, e.g. ``; 12.03.2024 10:15:00``."""

    prefix: str


class DataTable(Strict):
    section: str = Field("", description="Section that holds the table ('' = whole file)")
    skip_rows: int = Field(0, ge=0, description="Lines before the table (blank lines count)")
    start_line: StartLine | None = None
    header_rows: Literal[0, 1] = 0
    delimiter: str = "\t"
    decimal: str = "."
    quote: str | None = Field(None, description="Quote character of the cells, e.g. '\"'")
    missing: list[str] = Field(default_factory=list, description="Cells that mean 'no value'")
    columns: list[Column]
    warn_rest: bool = Field(False, description="Warn about columns that are not described")
    reference: Literal["flag", "first_row", "none"] = Field(
        "none", description="Which row is the reference (zero point)"
    )
    sample_interval_s: float | None = Field(
        None, gt=0, description="Seconds between rows when there is no time column"
    )

    @model_validator(mode="after")
    def _consistent(self) -> DataTable:
        roles = [c.role for c in self.columns]
        if roles.count("time") > 1 or roles.count("reference_flag") > 1:
            raise ValueError("at most one time column and one reference flag column")
        if "signal" not in roles and not any(c.from_channels for c in self.columns):
            raise ValueError("no signal column described")
        if "time" not in roles and self.sample_interval_s is None:
            raise ValueError("no time column: state 'sample_interval_s'")
        if self.reference == "flag" and "reference_flag" not in roles:
            raise ValueError("reference: flag needs a column with role reference_flag")
        if any(c.from_channels for c in self.columns) and not self.columns[0].from_channels:
            raise ValueError("'from_channels' must be the first column entry")
        if self.header_rows == 0 and any(c.name or c.names or c.pattern for c in self.columns):
            raise ValueError("columns addressed by name need 'header_rows: 1'")
        return self


class Value(Strict):
    quantity: Literal["ratio_to_baseline", "raw"] = Field(
        RATIO_TO_BASELINE, description="What a value is; the eNose steps need ratio_to_baseline"
    )
    unit: str | None = None


class HeaderField(Strict):
    """A header field from a key: the whole value, or a regex group of it."""

    key: KeyRef
    regex: str | None = None
    group: int = 0
    strip: str | None = Field(None, description="Characters removed at both ends")
    warn_if_missing: bool = False


class Checks(Strict):
    """Conditions that add a warning (the file is still read)."""

    time_increasing: bool = True
    time_step: KeyRef | None = Field(None, description="Key that states the seconds per row")
    first_row_is_reference: bool = False
    single_reference: bool = False


class FormatDescription(Strict):
    format: Literal[1] = Field(FORMAT_VERSION, description="Version of the description language")
    id: str
    title: str = ""
    kind: Literal["channels"] = CHANNELS
    match: Match = Field(default_factory=Match)
    text: TextOptions = Field(default_factory=TextOptions)
    layout: Layout = Field(default_factory=Layout)
    variant: Variant | None = None
    datetime_formats: list[str] = Field(
        default_factory=list, description="Formats of the start time (no variant, or fallback)"
    )
    start_key: KeyRef | None = Field(None, description="Key whose value is the start time")
    channels: ChannelList | None = None
    data: DataTable
    value: Value = Field(default_factory=Value)
    header: dict[str, HeaderField] = Field(default_factory=dict)
    checks: Checks = Field(default_factory=Checks)

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _ID.match(value):
            raise ValueError("must start with a letter or '_' and contain only A-Z a-z 0-9 _ -")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> FormatDescription:
        if self.channels is None and any(c.from_channels for c in self.data.columns):
            raise ValueError("'from_channels' needs a 'channels' list")
        sectioned = self.layout.section is not None
        used = [self.data.section, *([self.channels.section] if self.channels else [])]
        if not sectioned and any(used):
            raise ValueError("sections are named but 'layout.section' is not set")
        return self

    def digest(self) -> str:
        """SHA-256 of the description (part of the reader version and so of cache keys)."""
        data = self.model_dump(mode="json")
        if data["text"].get("sheet") is None:  # text formats keep the digest they had
            data["text"].pop("sheet", None)
        canonical = json.dumps(data, sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()

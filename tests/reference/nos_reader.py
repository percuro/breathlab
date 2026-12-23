"""Test oracle: the coded reader for Airsense PEN3 ``.nos`` files as it was shipped
until M11 part F (dev log), frozen. Not registered and not part of the package; the
comparison tests in ``test_formats.py`` compare the shipped description ``nos.yaml`` with it,
so a change of the format engine cannot change how ``.nos`` files are read unnoticed.
Do not edit it to make a test pass.

Original description (DESIGN §4.2):

Format (DESIGN §4.2): INI-like text, CRLF,
tab-separated, ``.`` decimals. Sections ``[FileInfo]`` (Version 2.1 / 2.3, Created,
Channels, DeviceInfo), ``[Channels]`` (``name<TAB>desc<TAB>value``; sensors carry
the baseline resistance in Ohm, setting channels have a description starting with
``(`` or ``[``; DEVB files have unnamed extra rows), ``[Comment]``,
``[Measurement-Method]``, ``[Calibration]`` (2.3 only), ``[Edu-Method]``,
``[Online-Method]``, ``[Data]`` and ``[Result]``.

``[Data]`` starts with ``; <date> <time> [AM/PM]`` (start time); then one row per
second: channel values (sensors as G/G0 ratios), a zero-point flag and ``t``. The
column count is taken from the file, never assumed per device.

Note (DESIGN §4.2): lines are not ``strip()``-ed (empty
channel names survive), column names come from the channel rows actually present,
all metadata sections are kept, the zero point is marked instead of mixed in, and
nothing is averaged or silently dropped.

Assumptions not verified on real files (check with ``breathlab inspect``):
the ``key=value`` form of the INI sections and the ``DeviceInfo`` layout
(device number = first run of digits, firmware = the rest).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from breathlab.io.readers.base import (
    CHANNELS,
    RATIO_TO_BASELINE,
    VALUE_QUANTITY,
    Reader,
    ReaderError,
    ReadResult,
)
from breathlab.io.text import decode

SENSORS = ("W1C", "W5S", "W3C", "W6S", "W5C", "W1S", "W1W", "W2S", "W2W", "W3S")
SETTING_CHANNELS = ("Dilution", "ChamberFlow", "DilutionFlow", "Autosampler")
DATE_FORMATS = {
    "2.3": ("%d.%m.%Y %H:%M:%S",),
    "2.1": ("%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S"),
}
_SECTION = re.compile(r"^\[(?P<name>[^\]]+)\]\s*$")
_DIGITS = re.compile(r"\d+")
_SECTION_LINE = re.compile(rb"^\[([^\]\r\n]+)\][ \t]*\r?$", re.MULTILINE)


@dataclass
class NosFile:
    version: str | None
    sections: dict[str, dict[str, str]]  # key=value sections, raw strings
    raw_sections: dict[str, list[str]]  # every section's raw lines
    channels: pd.DataFrame  # name, desc, value, kind (sensor|setting|unnamed)
    start: datetime | None
    data: pd.DataFrame  # columns: t_s, zero_point, <channels...>
    device_no: str | None
    firmware: str | None
    warnings: list[str] = field(default_factory=list)

    @property
    def sensors(self) -> list[str]:
        return self.channels.loc[self.channels["kind"] == "sensor", "name"].tolist()


def _split_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        m = _SECTION.match(line.strip()) if line.strip().startswith("[") else None
        if m:
            name = m.group("name").strip()
            current = sections.setdefault(name, [])
            continue
        if current is not None:
            current.append(line)
    return sections


def _key_values(lines: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in lines:
        if "=" in line and not line.lstrip().startswith(";"):
            key, _, value = line.partition("=")
            out[key.strip()] = value.strip()
    return out


def _parse_start(line: str, version: str | None, warnings: list[str]) -> datetime | None:
    text = line.lstrip(";").strip()
    formats = DATE_FORMATS.get(version or "", ())
    candidates = list(formats) + [f for v in DATE_FORMATS.values() for f in v if f not in formats]
    for fmt in candidates:
        try:
            value = datetime.strptime(text, fmt)
        except ValueError:
            continue
        if fmt not in formats:
            warnings.append(f"start time in a format not expected for version {version}")
        return value
    warnings.append("start time in [Data] could not be parsed")
    return None


def _channels(lines: list[str]) -> pd.DataFrame:
    rows = []
    unnamed = 0
    for line in lines:
        if "\t" not in line:  # blank or comment lines; channel rows always contain tabs
            continue
        parts = [*line.split("\t"), "", "", ""][:3]
        name, desc, value = (p.strip() for p in parts)
        if not name:
            unnamed += 1
            kind, name = "unnamed", f"_unnamed{unnamed}"
        elif name in SETTING_CHANNELS or desc.startswith(("(", "[")):
            kind = "setting"
        else:
            kind = "sensor"
        try:
            number = float(value) if value else None
        except ValueError:
            number = None
        rows.append({"name": name, "desc": desc, "value": number, "kind": kind})
    return pd.DataFrame(rows, columns=["name", "desc", "value", "kind"])


def parse_nos(path: Path) -> NosFile:
    try:
        text = decode(path.read_bytes())
    except OSError as exc:
        raise ReaderError(f"cannot read file: {exc.strerror}") from None
    raw = _split_sections(text)
    warnings: list[str] = []
    if "Data" not in raw:
        raise ReaderError("no [Data] section")
    if "Channels" not in raw:
        raise ReaderError("no [Channels] section")
    sections = {
        name: _key_values(lines)
        for name, lines in raw.items()
        if name not in ("Channels", "Data", "Comment")
    }
    info = sections.get("FileInfo", {})
    version = info.get("Version")
    if version not in DATE_FORMATS:
        warnings.append(f"unknown file version {version!r}")

    channels = _channels(raw["Channels"])
    declared = info.get("Channels")
    if declared and declared.isdigit() and int(declared) != len(channels):
        warnings.append(
            f"[FileInfo] declares {declared} channels, [Channels] lists {len(channels)}"
        )

    data_lines = [line for line in raw["Data"] if line.strip()]
    start = None
    if data_lines and data_lines[0].lstrip().startswith(";"):
        start = _parse_start(data_lines[0], version, warnings)
        data_lines = data_lines[1:]
    else:
        warnings.append("[Data] has no start-time line")
    if not data_lines:
        raise ReaderError("[Data] contains no rows")

    rows = [line.rstrip("\r\n").split("\t") for line in data_lines]
    widths = {len(r) for r in rows}
    if len(widths) > 1:
        raise ReaderError(f"[Data] rows have different column counts: {sorted(widths)}")
    width = widths.pop()
    n_channels = len(channels)
    if width < n_channels + 2:
        raise ReaderError(
            f"[Data] has {width} columns, fewer than {n_channels} channels + flag + t"
        )
    extra = width - (n_channels + 2)
    if extra:
        warnings.append(f"[Data] has {extra} more column(s) than channels + flag + t")
    names = channels["name"].tolist() + [f"_extra{i + 1}" for i in range(extra)] + ["flag", "t_s"]
    try:
        values = pd.DataFrame(rows, columns=names).apply(pd.to_numeric, errors="raise")
    except ValueError:
        raise ReaderError("[Data] contains non-numeric values") from None
    data = values.drop(columns=["flag", "t_s"])
    data.insert(0, "zero_point", values["flag"].astype(int) == 1)
    data.insert(0, "t_s", values["t_s"].astype(int))

    method = sections.get("Measurement-Method", {})
    interval = method.get("SampleInterval")
    t = data["t_s"].to_numpy()
    if len(t) > 1 and (t[1:] <= t[:-1]).any():
        warnings.append("time column is not strictly increasing")
    if interval and interval.replace(".", "", 1).isdigit() and len(t) > 1:
        steps = set((t[1:] - t[:-1]).tolist())
        if steps != {int(float(interval))}:
            warnings.append("time steps differ from SampleInterval")
    if not bool(data["zero_point"].iloc[0]):
        warnings.append("first row is not flagged as zero point")
    if int(data["zero_point"].sum()) > 1:
        warnings.append("more than one row flagged as zero point")

    device_raw = info.get("DeviceInfo", "")
    m = _DIGITS.search(device_raw)
    device_no = m.group(0) if m else None
    firmware = device_raw[m.end() :].strip(" ,;:/\t") or None if m else (device_raw or None)
    if not device_raw:
        warnings.append("no DeviceInfo in [FileInfo]")

    return NosFile(
        version=version,
        sections=sections,
        raw_sections=raw,
        channels=channels,
        start=start,
        data=data,
        device_no=device_no,
        firmware=firmware,
        warnings=warnings,
    )


class NosReader(Reader):
    """Airsense PEN3 ``.nos``; signal = long table ``t_s, sensor, value, zero_point``."""

    name = "nos"
    kind = CHANNELS
    version = "2"  # 2: header keys value_quantity and t_last (signal unchanged)
    extensions = (".nos",)
    header_fields = ("acquired_at", "device_id", "firmware", "file_version", "n_rows")

    @classmethod
    def sniff(cls, path: Path, container: str, head: bytes) -> float:
        if container == "text":
            sections = set(_SECTION_LINE.findall(head))
            if {b"FileInfo", b"Data"} <= sections:
                return 1.0
        return super().sniff(path, container, head)

    @staticmethod
    def _header(nos: NosFile) -> dict[str, Any]:
        measured = nos.data.loc[~nos.data["zero_point"].astype(bool), "t_s"]
        header: dict[str, Any] = {
            "acquired_at": nos.start,
            "device_id": nos.device_no,
            "firmware": nos.firmware,
            "file_version": nos.version,
            "n_rows": len(nos.data),
            "n_channels": len(nos.channels),
            "sensors": nos.sensors,
            VALUE_QUANTITY: RATIO_TO_BASELINE,  # the file stores G/G0
            "t_last": int(measured.max()) if len(measured) else 0,
        }
        for row in nos.channels.itertuples():
            if row.kind == "sensor":
                header[f"baseline_ohm_{row.name}"] = row.value
        return header

    def read_header(self, path: Path) -> tuple[dict[str, Any], list[str]]:
        nos = parse_nos(path)
        return self._header(nos), nos.warnings

    def describe(self, path: Path) -> dict[str, Any]:
        nos = parse_nos(path)
        kinds = nos.channels["kind"].value_counts().to_dict()
        t = nos.data["t_s"]
        return {
            "version": nos.version,
            "sections": list(nos.raw_sections),
            "channels": len(nos.channels),
            "sensors": int(kinds.get("sensor", 0)),
            "settings": int(kinds.get("setting", 0)),
            "unnamed_channels": int(kinds.get("unnamed", 0)),
            "known_pen3_sensors": sorted(set(nos.sensors) & set(SENSORS)),
            "data_columns": nos.data.shape[1],  # channels (+ extras) + zero-point flag + t
            "data_rows": len(nos.data),
            "t_range": [int(t.min()), int(t.max())],
            "zero_point_rows": int(nos.data["zero_point"].sum()),
            "start_time_parsed": nos.start is not None,
            "device_number_found": nos.device_no is not None,
            "firmware_found": nos.firmware is not None,
            "warnings": nos.warnings,
        }

    def read(self, path: Path) -> ReadResult:
        nos = parse_nos(path)
        sensors = nos.sensors
        long = nos.data.melt(
            id_vars=["t_s", "zero_point"],
            value_vars=sensors,
            var_name="sensor",
            value_name="value",
        )[["t_s", "sensor", "value", "zero_point"]]
        return ReadResult(signal=long, header=self._header(nos), warnings=nos.warnings)

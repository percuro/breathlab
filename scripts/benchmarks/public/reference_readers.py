"""Independent reading of the public raw files: standard library and numpy only.

    uv run python -I scripts/benchmarks/public/reference_readers.py ~/data/breathlab/benchmarks

Nothing of breathlab and nothing of the libraries it reads with (pyteomics, lxml,
scipy). mzML: every spectrum of MS level 1 is decoded by hand; netCDF: the header of the
classic format is parsed here. Writes ``readers.json`` next to the values of
``reference.R``.

The two LC-MS files of faahKO are cut-down copies of the originals: ``scan_index`` fits
the points that are left, ``point_count`` and ``total_intensity`` still describe the
originals. The scans are therefore cut at ``scan_index``.

``signals.json`` holds features of two of the files, computed point by point from their
definition: areas of a GC-MS run (time cells and windows) and mean normalised spectra
minus the background of an MS run. The windows are arbitrary, not a sensible analysis.
It also passes on the retention indices that RIAssigner publishes as the expected values
of its own tests.
"""

from __future__ import annotations

import base64
import csv
import json
import math
import struct
import sys
import xml.etree.ElementTree as ET
import zlib
from collections import defaultdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

MZML = {
    "tof": "msdata/msdata/inst/microtofq/MM14.mzML",
    "ion_trap": "msdata/msdata/inst/iontrap/extracted.mzML",
    "fticr": "msdata/msdata/inst/fticr-mzML/ham4/HAM004_641fE_14-11-07--Exp1.extracted.mzML",
    "ce_ms": "msdata/msdata/inst/CE-MS/CEMS_10ppm.mzML",
}
CDF = {
    "gcms": "pymassspec/gc01_0812_066.cdf",
    "lcms_ko15": "faahko/faahKO/inst/cdf/KO/ko15.CDF",
    "lcms_wt15": "faahko/faahKO/inst/cdf/WT/wt15.CDF",
}
SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}
TYPES = {1: "i1", 2: "S1", 3: ">i2", 4: ">i4", 5: ">f4", 6: ">f8"}


def scans_of_mzml(path: Path) -> list[tuple[float, np.ndarray, np.ndarray]]:
    scans = []
    with path.open("rb") as handle:
        for _event, node in ET.iterparse(handle):
            if node.tag.rsplit("}", 1)[-1] != "spectrum":
                continue
            terms = {c.get("accession"): c for c in node.iter() if c.tag.endswith("}cvParam")}
            if terms["MS:1000511"].get("value") == "1":  # ms level
                time = terms["MS:1000016"]  # scan start time
                scale = 60.0 if time.get("unitAccession") == "UO:0000031" else 1.0
                arrays = {}
                for part in node.iter():
                    if not part.tag.endswith("}binaryDataArray"):
                        continue
                    kinds = {c.get("accession") for c in part if c.tag.endswith("}cvParam")}
                    text = next(c.text for c in part if c.tag.endswith("}binary")) or ""
                    raw = base64.b64decode(text)
                    if "MS:1000574" in kinds and raw:  # zlib
                        raw = zlib.decompress(raw)
                    values = np.frombuffer(raw, "<f8" if "MS:1000523" in kinds else "<f4")
                    arrays["mz" if "MS:1000514" in kinds else "i"] = values.astype(float)
                scans.append((float(time.get("value")) * scale, arrays["mz"], arrays["i"]))
            node.clear()
    return scans


def variables_of_cdf(content: bytes) -> dict[str, np.ndarray]:
    """The variables of a classic netCDF file (version 1 or 2) without record dimension."""
    assert content[:3] == b"CDF" and content[3] in (1, 2)
    wide, at = content[3] == 2, 8  # magic and number of records

    def number() -> int:
        nonlocal at
        at += 4
        return int(struct.unpack(">i", content[at - 4 : at])[0])

    def name() -> str:
        nonlocal at
        n = number()
        text = content[at : at + n].decode("latin-1")
        at += (n + 3) // 4 * 4
        return text

    def attributes() -> None:
        nonlocal at
        _tag, n = number(), number()
        for _ in range(n):
            name()
            kind, count = number(), number()
            at += (count * SIZES[kind] + 3) // 4 * 4

    _tag, n = number(), number()
    dims = []
    for _ in range(n):
        name()
        dims.append(number())
    attributes()
    _tag, n = number(), number()
    out = {}
    for _ in range(n):
        label = name()
        shape = [dims[number()] for _ in range(number())]
        attributes()
        kind, _size = number(), number()
        begin = number() if not wide else (number() << 32) + (number() & 0xFFFFFFFF)
        if 0 not in shape:  # 0: the record dimension, not used by the data variables
            count = int(np.prod(shape, dtype=np.int64))
            out[label] = np.frombuffer(content, TYPES[kind], count, begin).reshape(shape)
    return out


def summary(scans: list[tuple[float, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """What a reader must reproduce; points without intensity do not count."""
    mz = np.concatenate([m[i > 0] for _t, m, i in scans])
    intensity = np.concatenate([i[i > 0] for _t, _m, i in scans])
    return {
        "scans": len(scans),
        "points": len(mz),
        "intensity": float(intensity.sum()),
        "weighted_mz": float((mz * intensity).sum() / intensity.sum()),
        "base_peak_mz": float(mz[np.argmax(intensity)]),
        "seconds": [scans[0][0], scans[-1][0]],
        "scan_intensity": [float(i[i > 0].sum()) for _t, _m, i in scans][
            :: max(len(scans) // 40, 1)
        ],
    }


def gcms_areas(scans: list[tuple[float, np.ndarray, np.ndarray]]) -> dict[str, dict[str, Any]]:
    """Nominal mass traces of 600 to 1800 s and m/z 50 to 200, areas in intensity x s."""
    scans = [s for s in scans if 600 <= s[0] <= 1800]
    times = [t for t, _m, _i in scans]
    ions = (73, 91, 105, 147)
    trace = {ion: [0.0] * len(scans) for ion in ions}
    for k, (_t, mz, intensity) in enumerate(scans):
        for m, i in zip(mz.tolist(), intensity.tolist(), strict=True):
            nominal = math.floor(Fraction(m) + Fraction(1, 2))
            if 50 <= m <= 200 and nominal in trace:
                trace[nominal][k] += i
    # a scan stands for the time half way to its neighbours
    border = [times[0], *((a + b) / 2 for a, b in pairwise(times)), times[-1]]
    width = [b - a for a, b in pairwise(border)]

    def area(ion: int, inside: list[bool]) -> float:
        parts = zip(trace[ion], width, inside, strict=True)
        return math.fsum(i * w for i, w, yes in parts if yes)

    cells = [
        area(ion, [lo <= t < lo + 60 for t in times]) for lo in range(600, 1800, 60) for ion in ions
    ]
    windows = [(73, 900, 15), (91, 1200, 10), (147, 1500, 30)]
    return {
        "gcms_grid": {
            "cells": cells,
            "whole_trace": [float(np.trapezoid(trace[ion], times)) for ion in ions],
        },
        "gcms_targeted": {
            "windows": [area(ion, [c - h <= t <= c + h for t in times]) for ion, c, h in windows]
        },
    }


def ms_profile(scans: list[tuple[float, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Every scan divided by its total, summed in m/z bins of 0.1 (exact fractions), mean
    of the scans 40 to 99 minus mean of the scans 0 to 29, negative values set to 0."""

    def mean(first: int, last: int) -> dict[int, float]:
        parts = defaultdict(list)
        for _t, mz, intensity in scans[first : last + 1]:
            total = math.fsum(intensity.tolist())
            for m, i in zip(mz.tolist(), intensity.tolist(), strict=True):
                if i > 0:
                    parts[math.floor(Fraction(m) * 10)].append(i / total)
        return {b: math.fsum(v) / (last - first + 1) for b, v in parts.items()}

    signal, background = mean(40, 99), mean(0, 29)
    bins = sorted(signal)
    values = [max(signal[b] - background.get(b, 0.0), 0.0) for b in bins]
    return {
        "bins": len(bins),
        "above_background": sum(v > 0 for v in values),
        "sum": math.fsum(values),
        "bin": [b / 10 for b in bins[::100]],
        "value": values[::100],
    }


def published_indices(folder: Path) -> dict[str, Any]:
    """Every 25th peak between the first and the last alkane (alkanes in minutes, peaks in
    seconds). RIAssigner also extrapolates outside the alkanes, breathlab drops these."""

    def column(name: str, key: str) -> np.ndarray:
        with (folder / "csv" / name).open(encoding="utf-8-sig", newline="") as file:
            return np.array([float(row[key]) for row in csv.DictReader(file)])

    alkanes = 60 * column("Alkanes_20210325.csv", "RT")
    out = {}
    for name in ("aplcms_aligned_peaks", "xcms_variable_metadata"):
        rt = np.sort(column(f"{name}.csv", "rt"))  # the published values are in this order
        ri = np.load(folder / "kovats" / f"{name}.npy", allow_pickle=False)
        inside = (rt >= alkanes.min()) & (rt <= alkanes.max())
        out[name] = ri[inside][::25].tolist()
    return out


def main() -> int:
    data = Path(sys.argv[1]).expanduser()
    signals: dict[str, Any] = {"ms_profile": ms_profile(scans_of_mzml(data / MZML["tof"]))}
    out = {f"mzml_{name}": summary(scans_of_mzml(data / file)) for name, file in MZML.items()}
    for name, file in CDF.items():
        v = variables_of_cdf((data / file).read_bytes())
        start = [int(s) for s in v["scan_index"]]
        scans = [
            (float(t), v["mass_values"][s:e].astype(float),
             v["intensity_values"][s:e].astype(float))
            for t, s, e in zip(v["scan_acquisition_time"], start, [*start[1:], None], strict=True)
        ]  # fmt: skip
        out[f"andi_{name}"] = summary(scans)
        if name == "gcms":
            signals |= gcms_areas(scans)
    tests = data / "riassigner" / "RECETOX-RIAssigner-6a306d8" / "tests" / "data"
    signals["retention_index_published"] = published_indices(tests)
    path = data / "r-packages" / "readers.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    path.with_name("signals.json").write_text(json.dumps(signals, indent=1), encoding="utf-8")
    for name, block in out.items():
        print(name, {k: v for k, v in block.items() if k != "scan_intensity"})
    return 0


if __name__ == "__main__":
    sys.exit(main())

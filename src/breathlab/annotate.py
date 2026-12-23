"""Descriptive GC-MS annotation against a spectral library (dev log M28).

``read_msp`` reads a library in the MSP text format; ``explain.annotate`` builds the mean
apex spectrum of chosen GC-MS features and lists the best library matches by cosine
similarity. The result is descriptive: it never feeds a model and is no identification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import Field

from breathlab.features import FeatureSet, study_mask
from breathlab.io.files import sha256_file
from breathlab.io.signals import SignalSet
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import DISPLAY, Basis, Step, StepContext, StepParams
from breathlab.pipeline.types import FeatureMatrix, Input, Scope, SignalStore, Stage, StatTable
from breathlab.preprocess import gcms
from breathlab.preprocess.gcms_steps import bin_rule
from breathlab.preprocess.steps import PreprocessError
from breathlab.references import Evidence
from breathlab.results import Table

LEVEL = "putatively annotated (MSI level 2)"
LEVELS = Evidence("sumner2007", note="annotation levels", claim="definition of the levels")
_RI_KEYS = ("ri", "retentionindex", "retention_index", "retention index")
_RI_COMMENT = re.compile(r"\bRI\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_PAIR = re.compile(r"([0-9]+(?:\.[0-9]+)?)[\s:,]+([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)")


@dataclass
class LibrarySpectrum:
    name: str
    mz: np.ndarray
    intensity: np.ndarray
    ri: float | None = None
    fields: dict[str, str] = field(default_factory=dict)


def _ri(fields: dict[str, str]) -> float | None:
    for key, value in fields.items():
        if key.lower() in _RI_KEYS:
            try:
                return float(value.split()[0])
            except (ValueError, IndexError):
                return None
    match = _RI_COMMENT.search(fields.get("Comments", "") or fields.get("Comment", ""))
    return float(match.group(1)) if match else None


def read_msp(path: Path) -> list[LibrarySpectrum]:
    """Library entries of an MSP file (``Name:``, ``Num Peaks:``, m/z - intensity pairs)."""
    text = Path(path).expanduser().read_text(encoding="utf-8", errors="replace")
    entries: list[LibrarySpectrum] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        fields: dict[str, str] = {}
        peaks: list[tuple[float, float]] = []
        expected: int | None = None
        for line in block.strip().splitlines():
            if expected is None:
                key, sep, value = line.partition(":")
                if not sep:
                    continue
                key = key.strip()
                fields[key] = value.strip()
                if key.lower() in ("num peaks", "num_peaks", "numpeaks"):
                    expected = int(float(value.strip() or 0))
            else:
                peaks += [(float(m), float(i)) for m, i in _PAIR.findall(line)]
        name = next((fields[k] for k in fields if k.lower() == "name"), None)
        if name is None or not peaks:
            continue
        mz, intensity = (np.array(v, dtype=float) for v in zip(*peaks, strict=True))
        entries.append(LibrarySpectrum(name, mz, intensity, _ri(fields), fields))
    return entries


def binned(mz: np.ndarray, intensity: np.ndarray, mode: str, width: float | None) -> pd.Series:
    """Intensities summed per m/z bin (the runs' rule)."""
    return pd.Series(intensity).groupby(gcms.bin_value(mz, mode, width)).sum()


def cosine(a: pd.Series, b: pd.Series, lo: float, hi: float) -> float:
    """Cosine similarity of two binned spectra on the bins in [lo, hi]."""
    index = a.index.union(b.index)
    index = index[(index >= lo) & (index <= hi)]
    x = a.reindex(index, fill_value=0.0).to_numpy()
    y = b.reindex(index, fill_value=0.0).to_numpy()
    norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y / norm) if norm > 0 else 0.0


def window_of(info: pd.Series) -> tuple[str, float, float, float]:
    """(axis, low, high, m/z bin) of a GC-MS feature."""
    if info.get("kind") == "gc_cell":
        return str(info["axis"]), float(info["lo"]), float(info["hi"]), float(info["mz"])
    if info.get("kind") == "gc_target":
        centre, half = float(info["centre"]), float(info["half_width"])
        return str(info["axis"]), centre - half, centre + half, float(info["mz"])
    raise PreprocessError(
        "explain.annotate: only GC-MS features (grid cells, targets) are annotated"
    )


def apex_spectrum(
    table: pd.DataFrame, axis: str, lo: float, hi: float, mz: float
) -> tuple[pd.Series, float] | None:
    """Spectrum (base peak 1) of the scan with the largest value of bin ``mz`` in the
    window and that value; None when the bin has no point there."""
    points = table[table["mz"].notna()]
    inside = points[(points[axis] >= lo) & (points[axis] <= hi)]
    trace = inside[inside["mz"] == mz]
    if trace.empty or trace["intensity"].max() <= 0:
        return None
    scan = trace.loc[trace["intensity"].idxmax(), "scan"]
    spectrum = points[points["scan"] == scan].groupby("mz")["intensity"].sum()
    spectrum = spectrum[spectrum > 0]
    return spectrum / spectrum.max(), float(trace["intensity"].max())


class AnnotateParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "candidates": DISPLAY,
    }
    library: Path = Field(..., description="Spectral library (MSP text format)")
    features: list[str] | None = Field(None, description="Features to annotate (names)")
    top: int | None = Field(
        None, ge=1, description="Or: the most important features of an importance table"
    )
    importance: str | None = Field(None, description="Id of the explain.importance step (top)")
    candidates: int = Field(3, ge=1, le=20, description="Library matches listed per feature")
    # no default: the tolerance depends on the column and the method
    ri_tolerance: float | None = Field(
        None, gt=0, description="Drop candidates whose retention index differs by more"
    )


@register_step("explain.annotate")
class ExplainAnnotate(Step):
    """Library candidates for GC-MS features (mean apex spectrum, cosine similarity);
    descriptive - a candidate is a putative annotation, not an identification."""

    stage = Stage.EXPLAIN
    scope = Scope.DESCRIPTIVE
    kind = "descriptive"
    version = "2"  # 2: key numbers for the results page (U14 B)
    inputs = {
        "features": FeatureMatrix,
        "signals": SignalStore,
        "tables": Input(StatTable, many=True, description="importance table (param 'top')"),
    }
    outputs = {"table": StatTable}
    Params = AnnotateParams
    evidence = ("stein1994", LEVELS)
    outcomes = frozenset({"binary", "multiclass", "continuous"})

    def check(self) -> list[str]:
        p: AnnotateParams = self.params  # type: ignore[assignment]
        if p.features and p.top:
            return ["name features or ask for the top ones, not both"]
        if p.top and not p.importance:
            return ["'top' needs the id of the importance step ('importance')"]
        return []

    def cache_salt(self, ctx: StepContext) -> str:
        path = Path(self.params.library).expanduser()  # type: ignore[attr-defined]
        return sha256_file(path) if path.is_file() else ""

    def _chosen(self, fs: FeatureSet, tables: list[Any]) -> list[str]:
        p: AnnotateParams = self.params  # type: ignore[assignment]
        if p.features:
            unknown = [f for f in p.features if f not in fs.X.columns]
            if unknown:
                raise PreprocessError(f"explain.annotate: {len(unknown)} named feature(s) unknown")
            return list(p.features)
        if p.top:
            table = next(
                (t for t in tables if isinstance(t, Table) and t.key == p.importance), None
            )
            if table is None or "feature" not in table.frame.columns:
                raise PreprocessError(
                    f"explain.annotate: no importance table from step '{p.importance}'"
                )
            names = [f for f in table.frame["feature"].astype(str) if f in fs.X.columns]
            return names[: p.top]
        targets = list(fs.info.index[fs.info.get("kind", pd.Series(dtype=str)) == "gc_target"])
        if not targets:
            raise PreprocessError("explain.annotate: name features, use 'top' or targeted windows")
        return targets

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: AnnotateParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        signals: SignalSet = inputs["signals"]
        library_path = Path(p.library).expanduser()
        if not library_path.is_file():
            raise PreprocessError("explain.annotate: the library file does not exist")
        library = read_msp(library_path)
        if not library:
            raise PreprocessError("explain.annotate: no spectrum in the library file")
        chosen = self._chosen(fs, inputs.get("tables") or [])
        runs = [
            str(m)
            for ids in fs.rows.loc[study_mask(fs.rows).to_numpy(), "measurement_ids"]
            for m in ids
            if str(m) in signals.files
        ]
        mode, width = bin_rule(signals, runs, self.name)
        lib = [(e, binned(e.mz, e.intensity, mode, width)) for e in library]
        loaded = {m: signals.load(m) for m in runs}
        rows, no_signal = [], 0
        for name in chosen:
            axis, lo, hi, mz = window_of(fs.info.loc[name])
            spectra = [
                a for t in loaded.values() if (a := apex_spectrum(t, axis, lo, hi, mz)) is not None
            ]
            if not spectra:
                no_signal += 1
                continue
            # NEW: weighted by the apex value of the feature's bin, so runs that hold the
            # compound dominate the mean and runs with residual noise do not dilute it
            weights = np.array([w for _s, w in spectra])
            stacked = pd.concat([s for s, _w in spectra], axis=1).fillna(0.0)
            mean = (stacked * weights).sum(axis=1) / weights.sum()
            low, high = float(mean.index.min()), float(mean.index.max())
            centre = (lo + hi) / 2
            scored = []
            for entry, spectrum in lib:
                delta = entry.ri - centre if axis == "ri" and entry.ri is not None else None
                if p.ri_tolerance is not None and delta is not None and abs(delta) > p.ri_tolerance:
                    continue
                scored.append((cosine(mean, spectrum, low, high), entry, delta))
            scored.sort(key=lambda x: -x[0])
            for rank, (score, entry, delta) in enumerate(scored[: p.candidates], start=1):
                rows.append(
                    {
                        "feature": name,
                        "rank": rank,
                        "candidate": entry.name,
                        "score": round(score, 4),
                        "ri_difference": None if delta is None else round(delta, 1),
                        "runs": len(spectra),
                        "level": LEVEL,
                    }
                )
        frame = pd.DataFrame(rows)
        notes = (
            f"Library candidates for {len(chosen)} GC-MS feature(s) from {len(library)} library "
            "spectra: the mean apex spectrum of each feature over the study runs (base peak "
            "1, weighted by the apex value) "
            "against every library spectrum by cosine similarity on the measured m/z range "
            "(Stein & Scott 1994; intensities not weighted)"
            + (
                f", candidates within {p.ri_tolerance:g} retention-index units"
                if p.ri_tolerance
                else ""
            )
            + ". A candidate is a putative annotation, not an identification: without "
            "deconvolution co-eluting compounds share the spectrum, and only a reference "
            "standard identifies a compound."
            + (f" {no_signal} feature(s) had no signal in their window." if no_signal else "")
        )
        if p.top:
            notes += (
                " The features were chosen by model importance (outcome-dependent; "
                "descriptive only)."
            )
        ctx.log.info(
            "annotation: %d feature(s), %d library spectra, %d candidate rows",
            len(chosen),
            len(library),
            len(frame),
        )
        if ctx.shareable_dir is not None and not frame.empty:
            frame.to_csv(ctx.shareable_dir / "annotation.csv", index=False)
        best = frame[frame["rank"] == 1] if not frame.empty else frame
        facts = {  # the results page (dev log U14 B): no sample is named
            "kind": "annotation",
            "features": len(chosen),
            "with_candidate": int(best["feature"].nunique()) if not best.empty else 0,
            "library": len(library),
            "by_importance": bool(p.top),
            "ri_tolerance": p.ri_tolerance,
            "level": LEVEL,
            "best": [
                {"feature": str(r.feature), "candidate": str(r.candidate), "score": float(r.score)}
                for r in best.head(20).itertuples()
            ],
        }
        table = Table(
            ctx.node_id, "Library candidates (GC-MS)", frame, notes, self.citations, facts
        )
        return {"table": table}

"""GC-MS steps (dev log M20 parts B-D): from raw chromatograms to a feature matrix.

Every step looks at one run at a time (scope ``per_sample``, no labels, nothing fitted
over samples). Signal steps write their result per run into ``<cache>/signals_derived/``
(keyed by the input file, the step and its parameters, as ``enose.ratio``) and record what
was done in the headers of the signal store, so later steps can check the order:

* ``gc_mz_bin``: ``nominal`` or ``width:<w>`` (set by ``gcms.bin``),
* ``gc_cropped``, ``gc_baseline``, ``gc_aligned``: what was applied,
* ``gc_axis``: ``ri`` once ``gcms.retention_index`` added the retention index.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from breathlab import paths
from breathlab.features import FeatureSet, rows_from_measurements
from breathlab.io.files import sha256_file, sha256_json
from breathlab.io.formats.library import resolve_reader
from breathlab.io.readers import CHROMATOGRAM, ReaderError
from breathlab.io.signals import SignalSet, write_parquet_atomic
from breathlab.metadata.measurements import Measurements
from breathlab.pipeline.executor import atomic_write_json
from breathlab.pipeline.registry import get_step, register_step
from breathlab.pipeline.step import Basis, Step, StepContext, StepParams, backed
from breathlab.pipeline.types import FeatureMatrix, MeasurementTable, Scope, SignalStore, Stage
from breathlab.preprocess import gcms
from breathlab.preprocess.steps import PreprocessError, _write_feature_summary, ids_for
from breathlab.references import Evidence

Run = Callable[[pd.DataFrame], tuple[pd.DataFrame, dict[str, Any]]]


def header_values(signals: SignalSet, ids: list[str], key: str) -> pd.Series:
    if key not in signals.headers.columns:
        return pd.Series([None] * len(ids), index=ids, dtype=object)
    return signals.headers[key].reindex(ids)


def runs_marked(signals: SignalSet, ids: list[str], key: str) -> int:
    """Number of runs on which the step that sets ``key`` was applied."""
    return int(header_values(signals, ids, key).notna().sum())


def bin_rule(signals: SignalSet, ids: list[str], step: str) -> tuple[str, float | None]:
    rules = set(header_values(signals, ids, "gc_mz_bin").dropna())
    if runs_marked(signals, ids, "gc_mz_bin") < len(ids):
        raise PreprocessError(f"{step} needs runs in m/z bins (add gcms.bin before it)")
    if len(rules) != 1:
        raise PreprocessError(f"{step}: the runs have different m/z bins")
    rule = str(next(iter(rules)))
    if rule == "nominal":
        return "nominal", None
    return "width", float(rule.split(":", 1)[1])


def _chromatograms(signals: SignalSet, step: str) -> list[str]:
    ids = signals.ids(CHROMATOGRAM)
    if not ids:
        raise PreprocessError(f"{step}: no GC-MS run (signal kind chromatogram)")
    return ids


# NEW: per-run steps run their runs in worker processes (dev log M23 D); a technical
# setting without effect on the results (each run is computed on its own, as before)
N_JOBS_ENV = "BREATHLAB_N_JOBS"
MIN_PARALLEL = 4  # fewer runs to compute: starting workers costs more than it saves
# every worker imports breathlab (about 250 MB) and holds one run: by default half the
# cores, at most MAX_DEFAULT, so that a laptop with 8-16 GB stays usable
MAX_DEFAULT = 6


def worker_count(todo: int) -> int:
    """Worker processes for ``todo`` runs: ``BREATHLAB_N_JOBS``, else half the cores (at
    most ``MAX_DEFAULT``); never more than the core budget (dev log R8) nor one per run;
    1 (no workers) below ``MIN_PARALLEL``."""
    import os

    from breathlab import resources

    wanted = os.environ.get(N_JOBS_ENV, "").strip()
    try:
        n = int(wanted) if wanted else 0
    except ValueError:
        n = 0
    if n < 1:
        n = min(MAX_DEFAULT, max(1, resources.machine_cores() // 2))
    n = min(n, resources.budget())
    return 1 if todo < MIN_PARALLEL else max(1, min(n, todo))


def _derive_one(
    signals: SignalSet, mid: str, run: Run, target: Path, info_file: Path
) -> tuple[dict[str, Any] | None, str | None]:
    """One run: (info, None) after writing its table, or (None, reason) when the run
    cannot be processed. Runs in a worker process or in the main process."""
    try:
        table, info = run(signals.load(mid))
    except gcms.GcmsError as exc:
        return None, str(exc)
    write_parquet_atomic(table, target)
    atomic_write_json(info_file, info)
    return info, None


def derive(
    step: str,
    signals: SignalSet,
    ids: list[str],
    material: dict[str, Any],
    run: Run,
    ctx: StepContext,
    header: dict[str, Any],
) -> tuple[SignalSet, list[dict[str, Any]]]:
    """Apply ``run`` to every run in ``ids``; results are cached per input file,
    ``material`` and step version. Returns the new store (``header`` set for ``ids``) and
    the per-run information of ``run`` (counts only, in the order of ``ids``). Runs that are
    not cached are computed in worker processes (``worker_count``)."""
    known = get_step(step)
    if known is not None and known.version != "1":  # "1" left out: files made before stay valid
        material = {**material, "version": known.version}
    tag = sha256_json({"step": step, **material})[:16]
    root = paths.cache_dir() / "signals_derived"
    files = dict(signals.files)
    infos: dict[str, dict[str, Any]] = {}
    todo: list[tuple[str, Path, Path]] = []
    for mid in ids:
        key = sha256_json([signals.files[mid].name, tag])[:32]
        target = root / key[:2] / f"{key}_{step.replace('.', '_')}.parquet"
        info_file = target.with_suffix(".json")
        if target.is_file() and info_file.is_file():
            infos[mid] = json.loads(info_file.read_text(encoding="utf-8"))
            files[mid] = target
        else:
            todo.append((mid, target, info_file))
    failed = 0
    workers = worker_count(len(todo))
    if workers == 1:
        results = (_derive_one(signals, mid, run, target, info) for mid, target, info in todo)
    else:
        from joblib import delayed

        from breathlab import resources

        results = resources.parallel(workers, return_as="generator")(
            delayed(_derive_one)(signals, mid, run, target, info) for mid, target, info in todo
        )
    done = len(ids) - len(todo)
    for (mid, target, _info), (info, reason) in zip(todo, results, strict=True):
        ctx.check_cancelled()
        done += 1
        ctx.progress(done / max(len(ids), 1))
        if info is None:
            failed += 1
            ctx.private(f"{mid}: {step}: {reason}")
            continue
        infos[mid] = info
        files[mid] = target
    if failed:
        raise PreprocessError(
            f"{step}: {failed} of {len(ids)} run(s) could not be processed (reasons in the "
            "private log)"
        )
    headers = signals.headers.copy()
    for column, value in header.items():
        if column not in headers.columns:
            headers[column] = pd.Series([None] * len(headers), index=headers.index, dtype=object)
        headers.loc[headers.index.isin(ids), column] = value
    out = SignalSet(dict(signals.kind), files, headers, list(signals.warnings))
    return out, [infos[mid] for mid in ids if mid in infos]


def subset_of(signals: SignalSet, ids: list[str]) -> SignalSet:
    keep = set(ids)
    headers = (
        signals.headers[signals.headers.index.isin(keep)]
        if len(signals.headers)
        else signals.headers
    )
    return SignalSet(
        {m: k for m, k in signals.kind.items() if m in keep},
        {m: f for m, f in signals.files.items() if m in keep},
        headers,
        [w for w in signals.warnings if w.get("measurement_id") in keep],
    )


def file_salt(path: Path) -> str:
    """SHA-256 of a file the step reads (empty when it is missing: the run then stops),
    so that later cached steps see a changed file under the same path."""
    path = Path(path).expanduser()
    return sha256_file(path) if path.is_file() else ""


def read_reference(
    step: str,
    reference: Path,
    reader: str | None,
    m: Measurements,
    ids: list[str],
    ctx: StepContext,
    kind: str,
) -> pd.DataFrame:
    """Signal of an external reference run, read with ``reader`` or with the reader of
    the runs' source (one source only)."""
    path = Path(reference).expanduser()
    if not path.is_file():
        raise PreprocessError(f"{step}: the reference run does not exist")
    config = ctx.config
    name, params = reader, {}
    if name is None:
        source_ids = set(m.table.set_index("measurement_id").loc[ids, "source"].astype(str))
        sources = [s for s in config.sources if s.id in source_ids] if config else []
        if len({s.reader for s in sources}) != 1:
            raise PreprocessError(f"{step}: name the reader of the reference ('reader')")
        name, params = sources[0].reader, dict(sources[0].reader_params)
    reader_cls = resolve_reader(name, config)
    if reader_cls is None or reader_cls.kind != kind:
        raise PreprocessError(f"{step}: the reference reader does not read signals of kind {kind}")
    try:
        return reader_cls(**params).read(path).signal
    except ReaderError as exc:
        raise PreprocessError(f"{step}: the reference run cannot be read ({exc})") from None


# --- part B: signal steps ----------------------------------------------------------------
class SelectParams(StepParams):
    modality: str | None = Field(
        None, description="Runs of this modality (needed when the data hold several)"
    )


class SelectRuns(Step):
    """The runs of one signal kind and modality (base of ``gcms.select`` and
    ``ims.select``)."""

    data_handling = True
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = SelectParams
    signal_kind: ClassVar[str]
    instrument: ClassVar[str]

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: SelectParams = self.params  # type: ignore[assignment]
        ids = ids_for(inputs["signals"], inputs["measurements"], self.signal_kind, p.modality)
        if not ids:
            raise PreprocessError(
                f"no {self.instrument} run selected (signal kind {self.signal_kind})"
            )
        ctx.log.info(
            "%s runs selected: %d (modality %s)", self.instrument, len(ids), p.modality or "single"
        )
        return {"signals": subset_of(inputs["signals"], ids)}


@register_step("gcms.select")
class GcmsSelect(SelectRuns):
    """Choose the GC-MS runs (signal kind chromatogram) of one modality."""

    signal_kind = CHROMATOGRAM
    instrument = "GC-MS"


def window_problems(params: Any, axes: tuple[str, ...]) -> list[str]:
    """A window whose end is not above its start, per axis (``<axis>_min`` / ``_max``)."""
    problems = []
    for axis in axes:
        low, high = getattr(params, f"{axis}_min"), getattr(params, f"{axis}_max")
        if low is not None and high is not None and high <= low:
            problems.append(f"{axis}_max must be larger than {axis}_min")
    return problems


class CropParams(StepParams):
    rt_min: float | None = Field(None, ge=0, description="First retention time (s) to keep")
    rt_max: float | None = Field(None, gt=0, description="Last retention time (s) to keep")
    mz_min: float | None = Field(None, ge=0, description="Smallest m/z to keep")
    mz_max: float | None = Field(None, gt=0, description="Largest m/z to keep")


@register_step("gcms.crop")
class GcmsCrop(Step):
    """Keep an a priori window of retention time and m/z (e.g. after the solvent delay,
    the scanned mass range of the method); nothing is cut that is not named."""

    data_handling = True
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = CropParams
    cacheable = False  # derived signals live in the signal cache

    def check(self) -> list[str]:
        return window_problems(self.params, ("rt", "mz"))

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: CropParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _chromatograms(signals, self.name)

        def one(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            out = gcms.crop(table, p.rt_min, p.rt_max, p.mz_min, p.mz_max)
            if out.empty:
                raise gcms.GcmsError("no scan inside the retention-time window")
            return out, {"scans": int(out["scan"].nunique())}

        material = p.model_dump(mode="json")
        out, infos = derive(self.name, signals, ids, material, one, ctx, {"gc_cropped": "yes"})
        scans = [i["scans"] for i in infos]

        def bound(value: float | None, open_end: str) -> str:
            return open_end if value is None else f"{value:g}"

        ctx.log.info(
            "GC-MS crop: rt %s to %s s, m/z %s to %s; scans kept per run %d-%d",
            bound(p.rt_min, "start"),
            bound(p.rt_max, "end"),
            bound(p.mz_min, "lowest"),
            bound(p.mz_max, "highest"),
            min(scans),
            max(scans),
        )
        return {"signals": out}


class BinParams(StepParams):
    mode: Literal["nominal", "width"] = Field(
        "nominal",
        description="nominal: nearest integer m/z (nominal mass, EI libraries); width: "
        "floor(mz / width) * width",
    )
    width: float | None = Field(None, gt=0, description="Bin width in Da (mode width)")


@register_step("gcms.bin")
class GcmsBin(Step):
    """Sum the points of every scan into m/z bins (nominal mass by default)."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = BinParams
    cacheable = False

    def check(self) -> list[str]:
        p: BinParams = self.params  # type: ignore[assignment]
        if p.mode == "width" and p.width is None:
            return ["mode 'width' needs a width"]
        if p.mode == "nominal" and p.width is not None:
            return ["'width' is only used with mode 'width'"]
        return []

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: BinParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _chromatograms(signals, self.name)
        if runs_marked(signals, ids, "gc_mz_bin"):
            raise PreprocessError("gcms.bin: the runs are in m/z bins already")

        def one(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            out = gcms.bin_mz(table, p.mode, p.width)
            return out, {"bins": int(out["mz"].nunique())}

        rule = "nominal" if p.mode == "nominal" else f"width:{p.width:g}"
        out, infos = derive(
            self.name, signals, ids, p.model_dump(mode="json"), one, ctx, {"gc_mz_bin": rule}
        )
        bins = [i["bins"] for i in infos]
        ctx.log.info("GC-MS m/z bins (%s): %d-%d per run", rule, min(bins), max(bins))
        return {"signals": out}


class BaselineParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "iterations": backed("eilers2005"),
    }
    # no literature default for lam and p: the user sets them (dev log M20 part B)
    lam: float = Field(
        ..., gt=0, description="Smoothness (Eilers & Boelens 2005 suggest 1e2 - 1e9)"
    )
    p: float = Field(
        ..., gt=0, lt=0.5, description="Asymmetry (Eilers & Boelens 2005 suggest 0.001 - 0.1)"
    )
    # NEW: Eilers & Boelens 2005 state that 5 - 10 iterations suffice (unverified)
    iterations: int = Field(10, ge=1, le=100, description="Re-weighting rounds")
    clip_negative: bool = Field(True, description="Set negative corrected values to 0")


@register_step("gcms.baseline")
class GcmsBaseline(Step):
    """Subtract a baseline from every ion trace (asymmetric least squares)."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = BaselineParams
    cacheable = False
    evidence = ("eilers2005",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: BaselineParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _chromatograms(signals, self.name)
        bin_rule(signals, ids, self.name)
        if runs_marked(signals, ids, "gc_baseline"):
            raise PreprocessError("gcms.baseline: a baseline was subtracted already")

        def one(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            out, negative = gcms.baseline_correct(table, p.lam, p.p, p.iterations, p.clip_negative)
            return out, {"negative": negative}

        label = f"asls lam={p.lam:g} p={p.p:g}"
        out, infos = derive(
            self.name, signals, ids, p.model_dump(mode="json"), one, ctx, {"gc_baseline": label}
        )
        ctx.log.info(
            "GC-MS baseline (%s, %d iterations): %d negative values %s",
            label,
            p.iterations,
            sum(i["negative"] for i in infos),
            "set to 0" if p.clip_negative else "kept",
        )
        return {"signals": out}


# --- part C: retention axis --------------------------------------------------------------
class RetentionIndexParams(StepParams):
    alkanes: Path = Field(
        ...,
        description="CSV with carbon_number, rt_s (and optionally batch) of the alkane run",
    )
    by: str | None = Field(
        None, description="Measurement field whose value names the batch (column batch)"
    )


def read_alkanes(path: Path, by: str | None) -> dict[str | None, tuple[list[float], list[float]]]:
    """Alkane retention times per batch (None: one table for every run)."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise PreprocessError("gcms.retention_index: the alkane table does not exist")
    frame = pd.read_csv(path, dtype={"batch": str})
    missing = [c for c in ("carbon_number", "rt_s") if c not in frame.columns]
    if missing:
        raise PreprocessError(
            f"gcms.retention_index: the alkane table needs the column(s) {', '.join(missing)}"
        )
    has_batch = "batch" in frame.columns
    if has_batch and by is None:
        raise PreprocessError(
            "gcms.retention_index: the alkane table has a column batch; name the "
            "measurement field that holds the batch ('by')"
        )
    if by is not None and not has_batch:
        raise PreprocessError("gcms.retention_index: 'by' needs a column batch in the table")
    groups = frame.groupby("batch") if has_batch else [(None, frame)]
    tables: dict[str | None, tuple[list[float], list[float]]] = {}
    for batch, g in groups:
        carbon = pd.to_numeric(g["carbon_number"], errors="coerce").tolist()
        rt = pd.to_numeric(g["rt_s"], errors="coerce").tolist()
        if any(np.isnan(carbon)) or any(np.isnan(rt)):
            raise PreprocessError(
                "gcms.retention_index: a value of the alkane table is not a number"
            )
        problems = gcms.check_alkanes(carbon, rt)
        if problems:
            where = "" if batch is None else " (a batch)"
            raise PreprocessError(
                f"gcms.retention_index: alkane table{where}: {'; '.join(problems)}"
            )
        tables[None if batch is None else str(batch)] = (carbon, rt)
    return tables


@register_step("gcms.retention_index")
class GcmsRetentionIndex(Step):
    """Linear retention index from an alkane run (van den Dool & Kratz); scans outside
    the first and last alkane are dropped."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = RetentionIndexParams
    cacheable = False
    evidence = ("vandendool1963",)

    def cache_salt(self, ctx: StepContext) -> str:
        return file_salt(self.params.alkanes)  # type: ignore[attr-defined]

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: RetentionIndexParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        m: Measurements = inputs["measurements"]
        ids = _chromatograms(signals, self.name)
        tables = read_alkanes(p.alkanes, p.by)
        batch_of: dict[str, str | None] = dict.fromkeys(ids)
        if p.by is not None:
            if p.by not in m.table.columns:
                raise PreprocessError(f"gcms.retention_index: no measurement field '{p.by}'")
            values = m.table.set_index("measurement_id")[p.by]
            batch_of = {i: None if pd.isna(values.get(i)) else str(values.get(i)) for i in ids}
            without = sum(1 for i in ids if batch_of[i] not in tables)
            if without:
                raise PreprocessError(
                    f"gcms.retention_index: {without} run(s) have a batch without alkane times"
                )
        dropped = 0
        result = signals
        for batch in sorted(set(batch_of.values()), key=str):
            members = [i for i in ids if batch_of[i] == batch]
            carbon, rt = tables[batch]

            def one(table: pd.DataFrame, c=carbon, t=rt) -> tuple[pd.DataFrame, dict[str, Any]]:
                out, n = gcms.retention_index(table, c, t)
                if out.empty:
                    raise gcms.GcmsError("no scan between the first and last alkane")
                return out, {"dropped": n}

            material = {"carbon": carbon, "rt": rt}
            result, infos = derive(
                self.name, result, members, material, one, ctx, {"gc_axis": "ri"}
            )
            dropped += sum(i["dropped"] for i in infos)
        ctx.log.info(
            "GC-MS retention index: %d run(s), %d alkane table(s); %d scans outside the "
            "alkane range dropped",
            len(ids),
            len(tables),
            dropped,
        )
        return {"signals": result}


class AlignParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "order": backed(
            "eilers2004", Evidence("bloemberg2010", claim="the quadratic warp as the default")
        ),
    }
    reference: Path = Field(
        ..., description="External reference run (a file, never a mean of the samples)"
    )
    reader: str | None = Field(
        None, description="Reader of the reference file (default: the runs' reader)"
    )
    # NEW: quadratic warp as in Eilers 2004 and the R package ptw (Bloemberg et al. 2010,
    # unverified)
    order: int = Field(2, ge=1, le=5, description="Degree of the warping polynomial")


def log_alignment(
    kind: str, order: int, ids: list[str], infos: list[dict[str, Any]], ctx: StepContext
) -> None:
    """Shifts and the agreement with the reference before and after: over all runs in the
    log, per run in the private log."""
    shifts, before, after = (
        np.array([i[key] for i in infos], dtype=float) for key in ("shift", "before", "after")
    )
    ctx.log.info(
        "%s alignment (PTW, order %d) to an external reference: %d run(s); largest "
        "shift per run median %.2f s, max %.2f s",
        kind,
        order,
        len(ids),
        float(np.median(shifts)),
        float(shifts.max()),
    )
    known = np.isfinite(before) & np.isfinite(after)
    if known.any():
        ctx.log.info(
            "  correlation with the reference: median %.3f before, %.3f after (lowest %.3f); "
            "lower than before in %d run(s)",
            float(np.median(before[known])),
            float(np.median(after[known])),
            float(after[known].min()),
            # NEW: 1e-6 for rounding: a run that is the reference itself has 1.0 twice
            int((after[known] < before[known] - 1e-6).sum()),
        )
    for mid, shift, first, last in zip(ids, shifts, before, after, strict=True):
        ctx.private(
            f"{mid}: largest shift {shift:.2f} s, correlation with the reference "
            f"{first:.3f} before, {last:.3f} after the alignment"
        )


@register_step("gcms.align")
class GcmsAlign(Step):
    """Align every run to an external reference run by parametric time warping of the
    total ion current (Eilers 2004); retention times are mapped, intensities unchanged."""

    version = "2"  # fitted degree by degree (0.3.0)
    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE  # each run against a fixed external reference
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"signals": SignalStore}
    Params = AlignParams
    cacheable = False
    evidence = ("eilers2004", "bloemberg2010")

    def cache_salt(self, ctx: StepContext) -> str:
        return file_salt(self.params.reference)  # type: ignore[attr-defined]

    def _reference(self, m: Measurements, ids: list[str], ctx: StepContext) -> pd.DataFrame:
        p: AlignParams = self.params  # type: ignore[assignment]
        return read_reference(self.name, p.reference, p.reader, m, ids, ctx, CHROMATOGRAM)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: AlignParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _chromatograms(signals, self.name)
        for key, what in (("gc_cropped", "gcms.crop"), ("gc_baseline", "gcms.baseline")):
            if runs_marked(signals, ids, key):
                raise PreprocessError(
                    f"gcms.align compares the runs with the reference as read: put it before {what}"
                )
        if runs_marked(signals, ids, "gc_aligned"):
            raise PreprocessError("gcms.align: the runs are aligned already")
        reference = gcms.tic(self._reference(inputs["measurements"], ids, ctx))

        def one(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
            trace = gcms.tic(table)
            warp = gcms.fit_warp(trace, reference, p.order)
            out, shift = gcms.apply_warp(table, warp)
            return out, {
                "shift": shift,
                "before": gcms.tic_agreement(trace, reference),
                "after": gcms.tic_agreement(trace, reference, warp),
            }

        material = {
            **p.model_dump(mode="json"),
            "reference": file_salt(p.reference),
        }
        out, infos = derive(self.name, signals, ids, material, one, ctx, {"gc_aligned": "ptw"})
        log_alignment("GC-MS", p.order, ids, infos, ctx)
        return {"signals": out}


# --- part D: features --------------------------------------------------------------------
def _axis_column(signals: SignalSet, ids: list[str], axis: str, step: str) -> None:
    if axis == "ri" and runs_marked(signals, ids, "gc_axis") < len(ids):
        raise PreprocessError(f"{step}: axis 'ri' needs gcms.retention_index before it")


def feature_set(
    X: pd.DataFrame, info: pd.DataFrame, m: Measurements, history: list[str], ctx: StepContext
) -> dict[str, Any]:
    X.index.name = "row_id"
    rows = rows_from_measurements(m.table, list(X.index))
    features = FeatureSet(X, rows, info, history)
    _write_feature_summary(ctx, features)
    return {"features": features}


def _history(signals: SignalSet, ids: list[str]) -> list[str]:
    done = []
    for key, label in (
        ("gc_aligned", "aligned"),
        ("gc_cropped", "cropped"),
        ("gc_mz_bin", "m/z bins"),
        ("gc_baseline", "baseline"),
        ("gc_axis", "axis"),
    ):
        values = sorted(set(header_values(signals, ids, key).dropna().astype(str)))
        if values:
            done.append(f"{label} {'/'.join(values)}")
    return [f"GC-MS runs: {len(ids)} ({'; '.join(done) or 'as read'})"]


class GridParams(StepParams):
    axis: Literal["rt_s", "ri"] = Field("rt_s", description="Retention time (s) or index")
    # no literature default: the grid follows the method and is set by the user
    start: float = Field(..., description="First cell edge on the axis")
    end: float = Field(..., description="Last cell edge on the axis")
    width: float = Field(..., gt=0, description="Cell width on the axis")
    mz_min: float = Field(..., ge=0, description="Smallest m/z bin")
    mz_max: float = Field(..., gt=0, description="Largest m/z bin")


def mz_bins(mode: str, width: float | None, lo: float, hi: float) -> np.ndarray:
    step = 1.0 if mode == "nominal" else float(width or 1.0)
    values = np.arange(lo, hi + step / 2, step)
    bins = np.unique(gcms.bin_value(values, mode, width))
    return bins[(bins >= gcms.bin_value(lo, mode, width)) & (bins <= hi)]


@register_step("gcms.grid")
class GcmsGrid(Step):
    """Area per cell of a fixed grid (retention axis x m/z bin): the same columns for
    every run and for new data."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    # the area in cells the user names; nothing is fitted and no value has a default
    data_handling = True
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"features": FeatureMatrix}
    Params = GridParams

    def check(self) -> list[str]:
        p: GridParams = self.params  # type: ignore[assignment]
        problems = []
        if p.end <= p.start:
            problems.append("end must be larger than start")
        if p.mz_max < p.mz_min:
            problems.append("mz_max must not be smaller than mz_min")
        return problems

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: GridParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _chromatograms(signals, self.name)
        mode, width = bin_rule(signals, ids, self.name)
        _axis_column(signals, ids, p.axis, self.name)
        cells = int(np.ceil((p.end - p.start) / p.width - 1e-9))
        edges = p.start + p.width * np.arange(cells + 1)
        mzs = mz_bins(mode, width, p.mz_min, p.mz_max)
        values = np.empty((len(ids), cells * len(mzs)))
        for i, mid in enumerate(ids):
            ctx.progress(i / max(len(ids), 1))
            values[i] = gcms.grid_areas(signals.load(mid), p.axis, edges, mzs).ravel()
        tag = "ri" if p.axis == "ri" else "rt"
        lo = np.repeat(edges[:-1], len(mzs))
        mz = np.tile(mzs, cells)
        names = [f"gc_{tag}{a:g}_mz{b:g}" for a, b in zip(lo, mz, strict=True)]
        X = pd.DataFrame(values, index=ids, columns=names)
        info = pd.DataFrame(
            {"kind": "gc_cell", "axis": p.axis, "lo": lo, "hi": lo + p.width, "mz": mz},
            index=names,
        )
        history = [
            *_history(signals, ids),
            f"gcms.grid: area per cell, {p.axis} {p.start:g}-{p.end:g} in steps of "
            f"{p.width:g}, m/z {p.mz_min:g}-{p.mz_max:g}",
        ]
        ctx.log.info("GC-MS grid: %d runs x %d cells (%d x %d m/z)", *X.shape, cells, len(mzs))
        return feature_set(X, info, inputs["measurements"], history, ctx)


class TargetedParams(StepParams):
    positions: Path = Field(
        ..., description="CSV with name, mz, centre, half_width (frozen windows)"
    )
    axis: Literal["rt_s", "ri"] = Field("rt_s", description="Axis of centre and half_width")


def position_list(
    path: Path, step: str, numbers: tuple[str, ...], widths: tuple[str, ...], rule: str
) -> pd.DataFrame:
    """The position list of a targeted step: a CSV with ``name`` and the ``numbers``
    columns; names are unique, the ``widths`` are positive (``rule`` says it)."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise PreprocessError(f"{step}: the position list does not exist")
    frame = pd.read_csv(path, dtype={"name": str})
    missing = [c for c in ("name", *numbers) if c not in frame.columns]
    if missing:
        raise PreprocessError(f"{step}: the position list needs {', '.join(missing)}")
    if frame["name"].isna().any() or frame["name"].duplicated().any():
        raise PreprocessError(f"{step}: every position needs its own name")
    values = frame[list(numbers)].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any() or (values[list(widths)] <= 0).any().any():
        raise PreprocessError(f"{step}: {rule}")
    frame[list(numbers)] = values
    return frame


def read_positions(path: Path, mode: str, width: float | None) -> pd.DataFrame:
    frame = position_list(
        path,
        "gcms.targeted",
        ("mz", "centre", "half_width"),
        ("half_width",),
        "mz, centre and half_width must be numbers (half_width > 0)",
    )
    frame["bin"] = gcms.bin_value(frame["mz"].to_numpy(), mode, width)
    return frame


@register_step("gcms.targeted")
class GcmsTargeted(Step):
    """Area of one m/z bin in a frozen window per position of a list (targeted
    integration); a window without points has area 0."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE
    # the area in windows the user names; nothing is fitted
    data_handling = True
    inputs = {"measurements": MeasurementTable, "signals": SignalStore}
    outputs = {"features": FeatureMatrix}
    Params = TargetedParams

    def cache_salt(self, ctx: StepContext) -> str:
        return file_salt(self.params.positions)  # type: ignore[attr-defined]

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: TargetedParams = self.params  # type: ignore[assignment]
        signals: SignalSet = inputs["signals"]
        ids = _chromatograms(signals, self.name)
        mode, width = bin_rule(signals, ids, self.name)
        _axis_column(signals, ids, p.axis, self.name)
        pos = read_positions(p.positions, mode, width)
        args = (
            pos["bin"].to_numpy(),
            pos["centre"].to_numpy(),
            pos["half_width"].to_numpy(),
        )
        values = np.empty((len(ids), len(pos)))
        for i, mid in enumerate(ids):
            ctx.progress(i / max(len(ids), 1))
            values[i] = gcms.target_areas(signals.load(mid), p.axis, *args)
        names = pos["name"].astype(str).tolist()
        X = pd.DataFrame(values, index=ids, columns=names)
        info = pd.DataFrame(
            {
                "kind": "gc_target",
                "axis": p.axis,
                "mz": pos["bin"].to_numpy(),
                "centre": pos["centre"].to_numpy(),
                "half_width": pos["half_width"].to_numpy(),
            },
            index=names,
        )
        empty = int((values == 0).sum())
        history = [
            *_history(signals, ids),
            f"gcms.targeted: area in {len(pos)} frozen windows on {p.axis}",
        ]
        ctx.log.info(
            "GC-MS targeted: %d runs x %d positions; %d windows without signal",
            len(ids),
            len(pos),
            empty,
        )
        return feature_set(X, info, inputs["measurements"], history, ctx)

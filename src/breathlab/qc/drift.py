"""Drift correction within a batch from QC samples: QC-RLSC (dev log M19 part D).

As described by Dunn et al. 2011 (Nat Protoc 6:1060, Procedure step 33): per feature
and batch a LOESS curve (local polynomial of degree 1 or 2, tri-cube weights, weighted
least squares) is fitted to the QC values over the injection order; degree and span are
chosen by leave-one-out cross-validation over every integer span n*alpha with
(degree + 1) / n <= alpha <= 1; a cubic spline through the fitted QC values gives the
correction curve for the whole run, and every value is divided by it.

A LOESS fit is linear in the values, so for one set of QC positions the fits of every
feature come from a few smoother matrices - computed once per batch and per pattern of
detected QC values, then applied to all features of that pattern at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from pydantic import Field
from scipy.interpolate import CubicSpline

from breathlab.features import FeatureSet
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import OFF, Basis, Step, StepContext, StepParams
from breathlab.pipeline.types import FeatureMatrix, Scope, Stage, StatTable
from breathlab.preprocess.steps import PreprocessError
from breathlab.qc.samples import roles_of
from breathlab.results import Table

DEGREES = (1, 2)  # "either locally linear or locally quadratic" (Dunn et al. 2011)
# NEW: "at least eight pooled QCs samples" for a nonlinear correction (Broadhurst 2018)
MIN_QC_NONLINEAR = 8
MIN_FIT = 3  # a degree-1 curve with one point left out needs at least 3 values


def tricube(d: np.ndarray) -> np.ndarray:
    return np.where(d < 1, (1 - np.clip(d, 0, 1) ** 3) ** 3, 0.0)


def smoother_matrix(x: np.ndarray, degree: int, span: int, leave_out: bool) -> np.ndarray | None:
    """n x n smoother: row i holds the weights of the LOESS fit at x_i (``leave_out``:
    from the other points only, the span counted among them). None when a local fit is
    not determined (Cleveland 1979: tri-cube weights scaled by the distance of the
    span-th nearest point)."""
    n = len(x)
    diff = x[None, :] - x[:, None]  # [i, j] = x_j - x_i
    distance = np.abs(diff)
    if leave_out:
        distance = distance + np.diag(np.full(n, np.inf))
    k = min(span, n - 1 if leave_out else n)
    d_max = np.sort(distance, axis=1)[:, k - 1]
    if (d_max <= 0).any():
        return None
    w = tricube(distance / d_max[:, None])
    p = degree + 1
    powers = diff[:, :, None] ** np.arange(p)  # n x n x p: design rows per target
    M = np.einsum("ij,ijk,ijl->ikl", w, powers, powers)
    if (np.linalg.matrix_rank(M) < p).any():
        return None
    # fitted value at x_i = e1' M_i^-1 A_i' W_i
    first = np.linalg.solve(M, np.broadcast_to(np.eye(p)[0], (n, p))[..., None])[..., 0]
    return np.einsum("ik,ijk,ij->ij", first, powers, w)


def loo_matrix(x: np.ndarray, degree: int, span: int) -> np.ndarray | None:
    """n x n: row i predicts y_i from the other points (span counted among them)."""
    return smoother_matrix(x, degree, span, leave_out=True)


def fit_matrix(x: np.ndarray, degree: int, span: int) -> np.ndarray | None:
    return smoother_matrix(x, degree, span, leave_out=False)


def choose(x: np.ndarray, Y: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Leave-one-out choice of (degree, span) for every column of ``Y`` (QC x features):
    the index into the returned candidate list (-1: no candidate could be fitted).
    Ties: lower degree, then larger span (the smoother curve)."""
    n = len(x)
    candidates: list[tuple[int, int]] = []
    errors = []
    for degree in DEGREES:
        for span in range(n, degree, -1):  # alpha from 1 down to (degree + 1) / n
            L = loo_matrix(x, degree, span)
            # the full fit counts the point itself among the span: it must exist as well
            if L is None or fit_matrix(x, degree, span) is None:
                continue
            residual = Y - L @ Y
            errors.append((residual**2).sum(axis=0))
            candidates.append((degree, span))
    if not candidates:
        return np.full(Y.shape[1], -1), []
    E = np.vstack(errors)
    E[~np.isfinite(E)] = np.inf
    lowest = E.min(axis=0)
    # first candidate within rounding of the minimum = lower degree, larger span
    limit = lowest * (1 + 1e-9) + 1e-300
    best = np.argmax(limit >= E, axis=0)
    best[~np.isfinite(lowest)] = -1
    return best, candidates


@dataclass
class BatchResult:
    corrected: pd.DataFrame  # rows of the batch x features (NaN where not correctable)
    failed: set[str] = field(default_factory=set)  # features that could not be fitted
    chosen: list[tuple[int, int]] = field(default_factory=list)  # (degree, span) per fit


def correct_batch(
    X: pd.DataFrame, order: pd.Series, is_qc: pd.Series, min_fit: int = MIN_FIT
) -> BatchResult:
    """QC-RLSC of one batch. ``order``: injection position per row; ``is_qc``: QC rows
    (already without conditioning injections). Values > 0 of the QC rows are fitted."""
    position = order.to_numpy(dtype=float)
    lo, hi = position.min(), position.max()
    scale = hi - lo if hi > lo else 1.0
    position = (position - lo) / scale  # LOESS is invariant to the scale of x
    qc_rows = np.flatnonzero(is_qc.to_numpy())
    Q = X.iloc[qc_rows].to_numpy(dtype=float)
    detected = np.nan_to_num(Q) > 0
    result = BatchResult(pd.DataFrame(np.nan, index=X.index, columns=X.columns))
    patterns: dict[bytes, list[int]] = {}
    for j in range(X.shape[1]):
        patterns.setdefault(detected[:, j].tobytes(), []).append(j)
    values = X.to_numpy(dtype=float)
    out = np.full(values.shape, np.nan)
    for key, columns in patterns.items():
        mask = np.frombuffer(key, dtype=bool)
        if mask.sum() < min_fit:
            result.failed.update(X.columns[columns])
            continue
        x = position[qc_rows][mask]
        Y = Q[np.ix_(mask, columns)]
        best, candidates = choose(x, Y)
        for c, (degree, span) in enumerate(candidates):
            picked = [columns[i] for i in np.flatnonzero(best == c)]
            if not picked:
                continue
            F = fit_matrix(x, degree, span)
            fitted = F @ Q[np.ix_(mask, picked)]  # type: ignore[operator]
            # one value per distinct position (the spline needs increasing x)
            ux, inverse = np.unique(x, return_inverse=True)
            means = np.vstack([fitted[inverse == k].mean(axis=0) for k in range(len(ux))])
            if len(ux) < 2:
                result.failed.update(X.columns[picked])
                continue
            curve = CubicSpline(ux, means, axis=0)(position)
            bad = (curve <= 0).any(axis=0)
            good = [p for p, b in zip(picked, bad, strict=True) if not b]
            result.failed.update(X.columns[[p for p, b in zip(picked, bad, strict=True) if b]])
            if good:
                keep = ~bad
                out[:, good] = values[:, good] / curve[:, keep]
                result.chosen.extend([(degree, span)] * len(good))
        result.failed.update(X.columns[[columns[i] for i in np.flatnonzero(best == -1)]])
    result.corrected = pd.DataFrame(out, index=X.index, columns=X.columns)
    return result


def _rsd(values: pd.DataFrame) -> float:
    mean = values.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsd = (values.std(ddof=1) / mean.where(mean > 0) * 100).replace([np.inf], np.nan)
    return float(rsd.median()) if rsd.notna().any() else float("nan")


class DriftParams(StepParams):
    basis: ClassVar[dict[str, Basis]] = {
        "skip_first": OFF,
    }
    skip_first: int = Field(
        0,
        ge=0,
        description="Conditioning QC injections left out at the start of each batch (Dunn "
        "et al. 2011: 3 for GC-MS, 8 for UPLC-MS)",
    )
    outside: str = Field(
        "error",
        pattern="^(error|exclude)$",
        description="Rows before the first or after the last QC sample of their batch: "
        "stop, or leave them out (counted) - a correction there would extrapolate",
    )


@register_step("features.qc_drift")
class QcDrift(Step):
    """Signal drift within each batch corrected from the QC samples (QC-RLSC, Dunn et al.
    2011): every value divided by a LOESS curve through the QC values over the
    injection order."""

    stage = Stage.PREPROCESS
    # a row's correction uses its own value and position and the QC samples of its batch
    # only - no other study row, no labels; a validation run corrects with its own QCs
    scope = Scope.PER_SAMPLE
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix, "table": StatTable}
    Params = DriftParams
    evidence = ("dunn2011", "broadhurst2018")

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: DriftParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        rows = fs.rows
        if "run_order" in rows.columns and rows["run_order"].notna().any():
            order_name = "run_order"
            order = pd.to_numeric(rows["run_order"], errors="coerce")
        elif "acquired_at" in rows.columns:
            order_name = "acquired_at"
            stamps = pd.to_datetime(rows["acquired_at"], errors="coerce")
            order = (stamps - pd.Timestamp("1970-01-01")).dt.total_seconds()
        else:
            raise PreprocessError(
                "features.qc_drift needs the injection order: a run_order field or "
                "acquired_at (place it before features.aggregate)"
            )
        if order.isna().any():
            raise PreprocessError(
                f"features.qc_drift: {int(order.isna().sum())} row(s) without {order_name} "
                "(place the step before features.aggregate)"
            )
        roles = roles_of(rows)
        is_qc = roles == "qc"
        if not is_qc.any():
            raise PreprocessError(
                "features.qc_drift: no QC samples (declare them under 'samples:')"
            )
        batch = (
            rows["batch"].astype("string").fillna("(none)")
            if "batch" in rows.columns
            else pd.Series("(all)", index=rows.index)
        )
        keep = pd.Series(True, index=rows.index)
        conditioning = pd.Series(False, index=rows.index)
        outside = 0
        for _, index in batch.groupby(batch).groups.items():
            qc_index = order[index][is_qc[index]].sort_values(kind="stable").index
            conditioning[qc_index[: p.skip_first]] = True
            used = qc_index[p.skip_first :]
            if len(used) == 0:
                raise PreprocessError("features.qc_drift: a batch has no QC sample left")
            first, last = order[used].min(), order[used].max()
            beyond = order[index][(order[index] < first) | (order[index] > last)].index
            beyond = beyond.difference(conditioning[conditioning].index)
            outside += len(beyond)
            keep[beyond] = False
        if outside and p.outside == "error":
            raise PreprocessError(
                f"features.qc_drift: {outside} row(s) lie before the first or after the last "
                "QC sample of their batch (a correction would extrapolate); set "
                "'outside: exclude' to leave them out"
            )
        keep &= ~conditioning
        X = fs.X[keep.to_numpy()]
        parts, failed, chosen, batches = [], set(), [], []
        for name, index in batch[keep].groupby(batch[keep]).groups.items():
            qc_n = int(is_qc[index].sum())
            res = correct_batch(X.loc[index], order[index], is_qc[index])
            parts.append(res.corrected)
            failed |= res.failed
            chosen += res.chosen
            batches.append(
                {
                    "batch": str(name),
                    "qc": qc_n,
                    "rsd_before": _rsd(X.loc[index][is_qc[index].to_numpy()]),
                    "corrected": res.corrected[is_qc[index].to_numpy()],
                }
            )
        corrected = pd.concat(parts).loc[X.index]
        kept = [c for c in X.columns if c not in failed]
        if not kept:
            raise PreprocessError("features.qc_drift: no feature could be corrected")
        corrected = corrected[kept]
        for entry in batches:
            entry["rsd_after"] = _rsd(entry.pop("corrected")[kept])
        degrees = pd.Series([d for d, _ in chosen]).value_counts().to_dict() if chosen else {}
        spans = pd.Series([s for _, s in chosen]) if chosen else pd.Series(dtype=float)
        quantities: dict[str, Any] = {
            "order": order_name,
            "batches": len(batches),
            "conditioning QC injections left out": int(conditioning.sum()),
            "rows outside the QC range left out": outside,
            "features": X.shape[1],
            "features corrected": len(kept),
            "features left out (too few detected QC values, or a curve <= 0)": len(failed),
            "fits with degree 1": int(degrees.get(1, 0)),
            "fits with degree 2": int(degrees.get(2, 0)),
            "span (QC points), median": float(spans.median()) if len(spans) else None,
        }
        for entry in batches:
            quantities[f"batch {entry['batch']}: QC samples"] = entry["qc"]
            quantities[f"batch {entry['batch']}: median RSD of the QC samples before (%)"] = entry[
                "rsd_before"
            ]
            quantities[f"batch {entry['batch']}: median RSD after (%)"] = entry["rsd_after"]
        few = [e["batch"] for e in batches if e["qc"] < MIN_QC_NONLINEAR]
        notes = (
            "QC-RLSC (Dunn et al. 2011): per feature and batch a LOESS curve (degree 1 or 2, "
            "tri-cube weights) through the QC values over the injection order, degree and "
            "span chosen by leave-one-out cross-validation; a cubic spline through the fitted "
            "QC values; every value divided by it (values are then relative to the QC "
            "samples). The RSD after correction is optimistic: the curve was fitted to "
            "these QC values."
        )
        if "sensor" in fs.info.columns:
            notes += (
                " eNose: QC-RLSC comes from MS metabolomics; that it suits sensor drift with "
                "reference-gas measurements is not shown by a source (component correction, "
                "the eNose method, could not be checked and is not built)."
            )
        if few:
            notes += (
                f" Warning: fewer than {MIN_QC_NONLINEAR} QC samples in batch(es) "
                f"{', '.join(few)} (Broadhurst et al. 2018 recommend at least "
                f"{MIN_QC_NONLINEAR} for a nonlinear correction)."
            )
        ctx.log.info(
            "QC drift correction (%s order, %d batch(es)): %d -> %d features, %d row(s) "
            "outside the QC range left out, %d conditioning QC injection(s) left out",
            order_name,
            len(batches),
            X.shape[1],
            len(kept),
            outside,
            int(conditioning.sum()),
        )
        table = pd.DataFrame({"quantity": list(quantities), "value": list(quantities.values())})
        info = fs.info.loc[kept]
        out = FeatureSet(
            corrected,
            rows.loc[corrected.index],
            info,
            [*fs.history, f"features.qc_drift: QC-RLSC by {order_name} ({len(kept)} features)"],
            None,
            fs.fitted,
        )
        facts = {
            "kind": "qc_drift",
            "few_qc": bool(few),
            "min_qc": MIN_QC_NONLINEAR,
            "features_left_out": len(failed),
        }
        return {
            "features": out,
            "table": Table(ctx.node_id, "QC drift correction", table, notes, self.citations, facts),
        }

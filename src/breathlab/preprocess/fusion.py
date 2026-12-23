"""Feature blocks for data fusion (dev log M18).

``features.clinical`` turns clinical fields of the feature rows into a block of
features on the same rows; ``features.join`` puts several blocks side by side
(mid-level fusion: every block is preprocessed on its own, then joined).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import Field

from breathlab.features import FeatureSet, study_mask
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import Step, StepContext, StepParams
from breathlab.pipeline.types import FeatureMatrix, Input, Scope, Stage
from breathlab.preprocess.steps import _FROZEN_HELP, PreprocessError, frozen_state


class ClinicalParams(StepParams):
    fields: list[str] = Field(
        min_length=1,
        description="Fields of the feature rows (measurement fields, label-table "
        "covariates) to use as features, e.g. age, sex, smoking",
    )
    frozen: dict[str, Any] | None = Field(None, description=_FROZEN_HELP)


def encode(rows: pd.DataFrame, fields: list[str], levels: dict[str, list[str]] | None):
    """Numbers as they are, categorical fields as indicators of all but their first
    level. ``levels``: the stored levels of a frozen model (None: from these rows)."""
    columns: dict[str, pd.Series] = {}
    used: dict[str, list[str]] = {}
    for field in fields:
        values = rows[field]
        numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        if numeric and (levels is None or field not in levels):
            columns[field] = values.astype(float)
            continue
        text = values.astype("string")
        known = (
            levels[field]
            if levels is not None and field in levels
            else sorted(text.dropna().unique().tolist())
        )
        used[field] = list(known)
        for level in known[1:]:
            column = (text == level).astype(float)
            columns[f"{field}={level}"] = column.where(text.notna())
    return pd.DataFrame(columns, index=rows.index), used


@register_step("features.clinical")
class ClinicalFeatures(Step):
    """Clinical fields (age, sex, smoking, ...) of the feature rows as a feature block on
    the same rows - the clinical baseline of an added-value analysis."""

    stage = Stage.PREPROCESS
    scope = Scope.GLOBAL_UNSUPERVISED  # category levels from all rows; labels never used
    inputs = {"features": FeatureMatrix}
    outputs = {"features": FeatureMatrix}
    Params = ClinicalParams
    freezable = True
    evidence = ("borras2015",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: ClinicalParams = self.params  # type: ignore[assignment]
        fs: FeatureSet = inputs["features"]
        missing = [f for f in p.fields if f not in fs.rows.columns]
        if missing:
            raise PreprocessError(
                f"the feature rows have no field(s) {', '.join(missing)} (covariates come "
                "from the label tables; aggregate with them in 'by')"
            )
        state = frozen_state(self, ctx, ("levels",))
        given = state["levels"] if state else None
        study = study_mask(fs.rows).to_numpy()
        if given is None and not study.all():  # levels of the study population only
            _, given = encode(fs.rows[study], p.fields, None)
        X, levels = encode(fs.rows, p.fields, given)
        info = pd.DataFrame(
            {"kind": "clinical", "source": [c.split("=")[0] for c in X.columns]}, index=X.columns
        )
        n_missing = int(X.isna().sum().sum())
        ctx.log.info(
            "clinical features: %d fields -> %d columns on %d rows (%d missing values)",
            len(p.fields),
            X.shape[1],
            len(X),
            n_missing,
        )
        out = FeatureSet(
            X,
            fs.rows,
            info,
            [*fs.history, f"features.clinical: {', '.join(p.fields)}"],
            None,
            {**fs.fitted, ctx.node_id: {"step": self.name, "levels": levels}},
        )
        return {"features": out}


class JoinParams(StepParams):
    on: list[str] = Field(
        default_factory=lambda: ["subject_id", "timepoint"],
        description="Key fields for blocks with different rows (two instruments): every "
        "block needs one row per key; unused when all blocks have the same rows",
    )


@register_step("features.join")
class JoinFeatures(Step):
    """Join feature blocks side by side: on the same rows, or on key fields (one row per
    person and time point in every block)."""

    stage = Stage.PREPROCESS
    scope = Scope.PER_SAMPLE  # combines the rows' own values, nothing across rows
    inputs = {"features": Input(FeatureMatrix, many=True)}
    outputs = {"features": FeatureMatrix}
    Params = JoinParams
    evidence = ("borras2015",)

    def run(self, inputs: dict[str, Any], ctx: StepContext) -> dict[str, Any]:
        p: JoinParams = self.params  # type: ignore[assignment]
        blocks: list[FeatureSet] = list(inputs["features"])
        names = list(ctx.input_sources.get("features", [])) if ctx.input_sources else []
        names = (
            names if len(names) == len(blocks) else [f"block{i + 1}" for i in range(len(blocks))]
        )
        if len(blocks) < 2:
            raise PreprocessError("features.join needs at least two feature blocks")
        same = all(b.X.index.equals(blocks[0].X.index) for b in blocks[1:])
        if same:
            rows = blocks[0].rows
            index = blocks[0].X.index
            dropped = 0
        else:
            # a QC sample of one instrument is not the QC sample of another (M19 A)
            references = sum(int((~study_mask(b.rows)).sum()) for b in blocks)
            if references:
                blocks = [
                    b.with_X(b.X[study_mask(b.rows).to_numpy()], "study rows") for b in blocks
                ]
                ctx.log.info("join on keys: %d reference row(s) left out", references)
            rows, index, dropped = _key_rows(blocks, p.on)
        parts, infos = [], []
        for name, block in zip(names, blocks, strict=True):
            X = block.X if same else _by_key(block, p.on).loc[index]
            X = X.rename(columns=lambda c, n=name: f"{n}:{c}")
            X.index = rows.index
            parts.append(X)
            infos.append(block.info.rename(index=lambda c, n=name: f"{n}:{c}"))
        X = pd.concat(parts, axis=1)
        fitted: dict[str, Any] = {}
        for block in blocks:
            fitted.update(block.fitted)
        ctx.log.info(
            "join: %d blocks (%s), %d rows, %d features%s",
            len(blocks),
            ", ".join(names),
            len(X),
            X.shape[1],
            f", {dropped} key(s) not in every block left out" if dropped else "",
        )
        history = [*blocks[0].history, f"features.join: {' + '.join(names)}"]
        return {"features": FeatureSet(X, rows, pd.concat(infos), history, None, fitted)}


def _keys(block: FeatureSet, on: list[str]) -> pd.Series:
    missing = [k for k in on if k not in block.rows.columns]
    if missing:
        raise PreprocessError(f"a feature block has no key field(s) {', '.join(missing)}")
    keys = block.rows[on].astype("string").fillna("").agg("\x1f".join, axis=1)
    if keys.duplicated().any():
        raise PreprocessError(
            f"{int(keys.duplicated().sum())} row(s) share their key ({', '.join(on)}) in a "
            "block; aggregate the block by these fields first (features.aggregate)"
        )
    return keys


def _by_key(block: FeatureSet, on: list[str]) -> pd.DataFrame:
    X = block.X.copy()
    X.index = _keys(block, on).to_numpy()
    return X


def _key_rows(blocks: list[FeatureSet], on: list[str]) -> tuple[pd.DataFrame, list[str], int]:
    keys = [_keys(b, on) for b in blocks]
    common = set(keys[0])
    for k in keys[1:]:
        common &= set(k)
    order = [k for k in keys[0] if k in common]
    if not order:
        raise PreprocessError(f"no key ({', '.join(on)}) is present in every block")
    first = blocks[0].rows.copy()
    first.index = keys[0].to_numpy()
    rows = first.loc[order].copy()
    ids = []
    for key in order:
        collected: tuple[str, ...] = ()
        for block, block_keys in zip(blocks, keys, strict=True):
            position = int(np.flatnonzero(block_keys.to_numpy() == key)[0])
            collected += tuple(block.rows["measurement_ids"].iloc[position])
        ids.append(collected)
    rows["measurement_ids"] = ids
    if "n_measurements" in rows:
        rows["n_measurements"] = [len(i) for i in ids]
    rows.index = pd.Index([f"j{i}" for i in range(len(order))], name="row_id")
    dropped = len(set().union(*map(set, keys))) - len(order)
    return rows, order, dropped

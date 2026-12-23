"""Occasions that the occasion fields cannot tell apart, found in the folders
(dev log U9 B): the same person with replicate 'a' twice in one occasion, the two
rows lying in different folders - typically two devices or sample types told apart only
by the folder. Counts and folder names only (folder names are no sample IDs)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from breathlab.features import OCCASION, mixed_occasions, study_mask
from breathlab.metadata.measurements import folder_levels


def folder_occasions(table: pd.DataFrame, config: Any) -> dict[str, Any] | None:
    """None when every occasion is clean; else ``mixed`` / ``total`` occasions, the
    folder ``level`` (1 = first folder below the source root) that differs within the
    mixed occasions (None when it is not a folder) and that level's folder names."""
    if table is None or table.empty or "replicate" not in table.columns:
        return None
    if "measurement_id" in table.columns:
        # one measurement ID twice is a duplicate (an identical copy or a re-run): the
        # import's own checks name it, it is no question of devices or sample types
        table = table[~table["measurement_id"].duplicated(keep=False)]
    keys = [c for c in OCCASION if c in table.columns]
    mixed, total = mixed_occasions(table, keys)
    if not mixed:
        return None
    rows = table[study_mask(table).to_numpy() & table["replicate"].notna().to_numpy()]
    roots = {s.id: Path(s.root) for s in getattr(config, "sources", []) if s.root is not None}
    folders = []
    for source, path in zip(rows["source"], rows["path"], strict=True):
        root = roots.get(str(source))
        try:
            relative = Path(str(path)).relative_to(root).as_posix() if root else ""
        except ValueError:
            relative = ""
        folders.append(folder_levels(relative))
    folders_of = pd.Series(folders, index=rows.index)
    occasion = rows[keys].astype("string").fillna("").agg("\x1f".join, axis=1)
    label = rows["replicate"].astype("string")
    counts = pd.crosstab(occasion, label)
    bad = set(counts.index[(counts > 1).any(axis=1)])
    levels: Counter[int] = Counter()
    for _occasion, group in folders_of[occasion.isin(bad)].groupby(occasion[occasion.isin(bad)]):
        depth = min(len(f) for f in group)
        for level in range(1, depth + 1):
            if len({f[f"folder{level}"] for f in group}) > 1:
                levels[level] += 1
                break
    level = levels.most_common(1)[0][0] if levels else None
    values = (
        sorted({f[f"folder{level}"] for f in folders if f"folder{level}" in f})[:10]
        if level
        else []
    )
    return {"mixed": mixed, "total": total, "level": level, "values": values}


def separate_by_folder(
    raw: dict[str, Any], level: int, field: str, template: str | None = None
) -> None:
    """Make the folder ``level`` a field of every source (``device_id`` or
    ``sample_type``) and part of the measurement ID, so the two folders' files of one
    person are two occasions and never duplicates. Edits the raw config in place;
    ``template``: the measurement ID in use when the raw config has none of its own."""
    if field not in ("device_id", "sample_type"):
        raise ValueError(f"unexpected field '{field}'")
    for source in raw.get("sources") or []:
        constants = dict(source.get("constants") or {})
        constants[field] = f"{{folder{level}}}"
        source["constants"] = constants
        # a value from the file header (e.g. the device number) would win over the folder
        if field in (source.get("from_header") or []):
            source["from_header"] = [f for f in source["from_header"] if f != field]
    template = raw.get("measurement_id") or template
    if template and "{" + field + "}" not in template:
        raw["measurement_id"] = template + "_{" + field + "}"

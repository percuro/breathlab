"""What a figure is drawn from, kept so it can be drawn again in another style (DESIGN
§9 M29).

``make`` stores the drawing data of a figure in the private folder of its step
(``private/nodes/<node>/figures/<name>/``: ``figure.json``, arrays in ``arrays.npz``,
tables as Parquet) and draws it with the run's style. Private, because most drawing
data is per sample (no IDs are stored: the steps pass only what is drawn). Nothing is
pickled: arrays are read with ``allow_pickle=False``, so reading runs no code."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from breathlab.report.style import FigureStyle, Look

FORMAT_VERSION = 1
FOLDER = "figures"  # inside a node's private folder
META = "figure.json"
ARRAYS = "arrays.npz"


# --- encoding --------------------------------------------------------------------
class _Writer:
    def __init__(self, folder: Path):
        self.folder = folder
        self.arrays: dict[str, np.ndarray] = {}
        self.frames = 0

    def encode(self, value: Any) -> dict[str, Any]:
        if isinstance(value, pd.DataFrame):
            return {"t": "frame", "k": self._frame(value)}
        if isinstance(value, pd.Series):
            frame = value.to_frame(name="value")
            return {"t": "series", "k": self._frame(frame), "name": _plain(value.name)}
        if isinstance(value, np.ndarray):
            key = f"a{len(self.arrays)}"
            # strings instead of objects: an object array would need pickle
            self.arrays[key] = value.astype(str) if value.dtype == object else value
            return {"t": "array", "k": key}
        if isinstance(value, dict):
            return {"t": "dict", "v": {str(k): self.encode(v) for k, v in value.items()}}
        if isinstance(value, list | tuple):
            kind = "tuple" if isinstance(value, tuple) else "list"
            return {"t": kind, "v": [self.encode(v) for v in value]}
        return {"t": "value", "v": _plain(value)}

    def _frame(self, frame: pd.DataFrame) -> str:
        key = f"f{self.frames}.parquet"
        self.frames += 1
        # the index is dropped: the figures use positions, and an index may hold IDs
        frame = frame.reset_index(drop=True)
        frame.columns = [str(c) for c in frame.columns]
        frame.to_parquet(self.folder / key, index=False)
        return key


def _plain(value: Any) -> Any:
    """A JSON value (numpy scalars as Python numbers)."""
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"figure data: cannot store a {type(value).__name__}")


def _decode(node: dict[str, Any], folder: Path, arrays: Any) -> Any:
    kind = node["t"]
    if kind == "value":
        return node["v"]
    if kind == "array":
        return arrays[node["k"]]
    if kind == "frame":
        return pd.read_parquet(folder / node["k"])
    if kind == "series":
        series = pd.read_parquet(folder / node["k"])["value"]
        return series.rename(node.get("name"))
    if kind == "dict":
        return {k: _decode(v, folder, arrays) for k, v in node["v"].items()}
    if kind in ("list", "tuple"):
        items = [_decode(v, folder, arrays) for v in node["v"]]
        return tuple(items) if kind == "tuple" else items
    raise ValueError(f"figure data: unknown entry {kind!r}")


# --- storing and drawing -----------------------------------------------------------
@dataclass(frozen=True)
class Stored:
    """One figure's drawing data on disk."""

    folder: Path
    draw: str
    title: str
    file: str  # PNG path relative to the run's shareable folder, e.g. "auc/roc.png"

    def load(self) -> dict[str, Any]:
        meta = read_meta(self.folder)
        arrays_file = self.folder / ARRAYS
        arrays: Any = {}
        if arrays_file.is_file():
            with np.load(arrays_file, allow_pickle=False) as npz:
                arrays = {k: npz[k] for k in npz.files}
        return _decode(meta["data"], self.folder, arrays)

    def draw_to(self, path: Path, look: Look) -> None:
        from breathlab.report.figures import DRAW

        DRAW[self.draw](**self.load(), path=path, title=self.title, look=look)

    def sha256(self) -> str:
        """One hash over the files of the drawing data (name and content)."""
        digest = hashlib.sha256()
        for file in sorted(p for p in self.folder.iterdir() if p.is_file()):
            digest.update(file.name.encode())
            digest.update(file.read_bytes())
        return digest.hexdigest()


def read_meta(folder: Path) -> dict[str, Any]:
    return json.loads((folder / META).read_text(encoding="utf-8"))


def store(folder: Path, draw: str, title: str, file: str, data: dict[str, Any]) -> Stored:
    """Write the drawing data of one figure into ``folder`` (replaced if present)."""
    from breathlab.report.figures import DRAW

    if draw not in DRAW:
        raise ValueError(f"unknown figure kind {draw!r} (known: {', '.join(sorted(DRAW))})")
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    writer = _Writer(folder)
    tree = writer.encode(data)
    if writer.arrays:
        np.savez_compressed(folder / ARRAYS, **writer.arrays)  # type: ignore[arg-type]
    meta = {
        "format_version": FORMAT_VERSION,
        "draw": draw,
        "title": title,
        "file": file,
        "data": tree,
    }
    (folder / META).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return Stored(folder, draw, title, file)


def stored(folder: Path) -> Stored | None:
    """The figure stored in ``folder``; None when there is none or its format is newer."""
    try:
        meta = read_meta(folder)
    except (OSError, ValueError):
        return None
    if meta.get("format_version") != FORMAT_VERSION:
        return None
    return Stored(folder, str(meta["draw"]), str(meta["title"]), str(meta["file"]))


def run_style(ctx: Any) -> FigureStyle | None:
    """The style of the run a step belongs to (config ``figures:``)."""
    return getattr(getattr(ctx, "config", None), "figures", None)


def make(ctx: Any, draw: str, path: Path, title: str, **data: Any) -> Path:
    """Draw a figure of kind ``draw`` at ``path`` in the run's style and keep its
    drawing data in the step's private folder (when the step has one)."""
    from breathlab.report.figures import DRAW

    path = Path(path)
    look = Look.of(run_style(ctx))
    workdir = getattr(ctx, "workdir", None)
    if workdir is not None:
        shareable = getattr(ctx, "shareable_dir", None) or path.parent
        file = f"{Path(shareable).name}/{path.name}"
        store(Path(workdir) / FOLDER / path.stem, draw, title, file, data)
    DRAW[draw](**data, path=path, title=title, look=look)
    return path


# --- the step cache (pipeline/executor.py) -------------------------------------------
def _data_folder(png: Path) -> Path | None:
    """The drawing data of the figure at ``<run>/shareable/<node>/<name>.png``."""
    node, shareable = png.parent, png.parent.parent
    if shareable.name != "shareable":
        return None
    folder = shareable.parent / "private" / "nodes" / node.name / FOLDER / png.stem
    return folder if (folder / META).is_file() else None


def keep_in_cache(value: Any, directory: Path, name: str) -> None:
    """Store a figure's PNG and drawing data in its step's cache entry."""
    path = getattr(value, "path", None)
    if not path:
        return
    png = Path(path)
    if png.is_file():
        shutil.copy2(png, directory / f"{name}.png")
    folder = _data_folder(png)
    if folder is not None:
        shutil.copytree(folder, directory / f"{name}.figure")


def restore_from_cache(value: Any, directory: Path, name: str, ctx: Any) -> Any:
    """A cached figure in this run: drawn again from the cached drawing data in the
    run's style (or the cached PNG copied) into the step's own folder. A cache entry
    made before M29 has neither: the figure stays the earlier run's."""
    import dataclasses

    path = getattr(value, "path", None)
    shareable = getattr(ctx, "shareable_dir", None)
    if not path or shareable is None or not dataclasses.is_dataclass(value):
        return value
    target = Path(shareable) / Path(path).name
    cached = stored(directory / f"{name}.figure")
    png = directory / f"{name}.png"
    if cached is None and not png.is_file():
        return value
    target.parent.mkdir(parents=True, exist_ok=True)
    if cached is not None:
        workdir = getattr(ctx, "workdir", None)
        if workdir is not None:
            folder = Path(workdir) / FOLDER / target.stem
            if folder.exists():
                shutil.rmtree(folder)
            shutil.copytree(cached.folder, folder)
            meta = read_meta(folder)
            meta["file"] = f"{Path(shareable).name}/{target.name}"
            (folder / META).write_text(json.dumps(meta, indent=1), encoding="utf-8")
            cached = Stored(folder, cached.draw, cached.title, meta["file"])
        cached.draw_to(target, Look.of(run_style(ctx)))
    else:
        shutil.copy2(png, target)
    return dataclasses.replace(value, path=str(target))

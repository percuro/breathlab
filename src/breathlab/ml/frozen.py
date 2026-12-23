"""Frozen model packages and the pipeline of a validation run (dev log M10, M23 A).

A package is the folder of a ``model.freeze`` step: the fitted scikit-learn pipeline
(every in-fold transform and the estimator) and ``package.json`` (what the model needs
and promises: feature names, threshold, evaluation unit, the contrast it separates, the
upstream step configs with the frozen states of every global step, hashes). No sample
or subject IDs.

The model is stored with skops (``model.skops``, package schema 2): the file holds the
state of the objects, not code, and loading builds only trusted types
(:data:`TRUSTED_TYPES` and the types plugins register). A pickle (``model.joblib``:
schema 1, or ``format: pickle`` for a model skops cannot hold) runs code when loaded,
so it is loaded only when the validating person trusts it (``trust_pickle``). Every
model file is checked against its SHA-256 in ``package.json`` before loading.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import joblib

from breathlab.io.files import sha256_file
from breathlab.pipeline.executor import atomic_write_json

PACKAGE_SCHEMA = 2  # 2: skops by default, "format" in package.json (M23 A)
READABLE_SCHEMAS = (1, 2)
META_FILE = "package.json"
MODEL_FILES = {"skops": "model.skops", "pickle": "model.joblib"}
FORMATS = tuple(MODEL_FILES)
# Types beyond those skops trusts itself (scikit-learn, NumPy, SciPy) that a shipped model
# holds: breathlab's in-fold estimators and transforms, and the tree structure of the
# forests (a probe over every model step, dev log M23 A). Plugins add theirs.
TRUSTED_TYPES: tuple[str, ...] = (
    "breathlab.ml.impute.KnnObsSelImputer",
    "breathlab.ml.models.LogTransformer",
    "breathlab.ml.models.NearestShrunkenCentroids",
    "breathlab.ml.models.PLSRegressor",
    "breathlab.ml.models.SigmoidCalibrated",
    "breathlab.ml.models.SmallClassFolds",
    "sklearn.calibration._CalibratedClassifier",  # model.svm since no. 55
    "sklearn.calibration._SigmoidCalibration",
    "sklearn.tree._tree.Tree",
)
_PLUGIN_TYPES: set[str] = set()


class PackageError(Exception):
    """The frozen model package is missing, damaged or does not fit the data."""


# pickle packages this installation trusts, by the SHA-256 of the model file (dev log
# M23 E): a config's trust_pickle alone is not enough, a config can come from someone else
TRUST_FILE = "trusted_models.json"


def _trust_file() -> Path:
    from breathlab import paths

    return paths.data_home() / TRUST_FILE


def trusted_models() -> dict[str, dict[str, Any]]:
    """Model hash -> what was trusted (label, when, by whom)."""
    try:
        data = json.loads(_trust_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def trust_model(meta: dict[str, Any]) -> None:
    """Record that the person on this computer trusts this package's model file."""
    import getpass
    from datetime import datetime

    found = trusted_models()
    found[str(meta["hashes"]["model"])] = {
        "label": meta.get("label"),
        "contrast": (meta.get("contrast") or {}).get("name"),
        "created": meta.get("created"),
        "trusted_at": datetime.now().isoformat(timespec="seconds"),
        "user": getpass.getuser(),
    }
    _trust_file().parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(_trust_file(), found)


def trust_types(*names: str) -> None:
    """Add types (``module.Class``) a plugin's estimators hold to the allowlist."""
    _PLUGIN_TYPES.update(names)


def trusted_types() -> list[str]:
    return sorted({*TRUSTED_TYPES, *_PLUGIN_TYPES})


def find_package(path: Path) -> Path:
    """The package folder for ``path``: a package folder itself, or a run folder with
    exactly one package (``private/nodes/<freeze step>/``)."""
    path = path.expanduser()
    if (path / META_FILE).is_file():
        return path
    found = sorted((path / "private" / "nodes").glob(f"*/{META_FILE}"))
    if len(found) == 1:
        return found[0].parent
    if not found:
        raise PackageError(f"no frozen model in {path} (run a pipeline with model.freeze first)")
    names = ", ".join(p.parent.name for p in found)
    raise PackageError(f"{len(found)} frozen models in this run ({names}); name the folder")


def read_meta(folder: Path) -> dict[str, Any]:
    """``package.json`` of a package folder (plain JSON - safe to read)."""
    try:
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PackageError(f"cannot read the frozen model description: {exc}") from None
    if meta.get("schema") not in READABLE_SCHEMAS:
        raise PackageError(f"unsupported package schema {meta.get('schema')}")
    return meta  # type: ignore[no-any-return]


def model_format(meta: dict[str, Any]) -> str:
    """skops | pickle (schema 1 packages are pickles)."""
    found = meta.get("format", "pickle" if meta.get("schema") == 1 else "skops")
    if found not in FORMATS:
        raise PackageError(f"unknown model format {found!r}")
    return str(found)


def model_file(folder: Path, meta: dict[str, Any]) -> Path:
    return folder / MODEL_FILES[model_format(meta)]


def load_estimator(folder: Path, meta: dict[str, Any], *, trust_pickle: bool = False) -> Any:
    """The fitted pipeline, after checking the file against its recorded hash. A skops
    file builds only trusted types; a pickle is loaded only with ``trust_pickle``."""
    path = model_file(folder, meta)
    if not path.is_file():
        raise PackageError("the package has no model file")
    if sha256_file(path) != meta["hashes"]["model"]:
        raise PackageError("the model file does not match its recorded hash (changed or damaged)")
    if model_format(meta) == "pickle":
        if not trust_pickle:
            raise PackageError(
                "this package stores the model as a pickle, which runs code when it is "
                "loaded; set 'trust_pickle: true' in the 'validation:' section only if you "
                "trust where the package comes from"
            )
        if meta["hashes"]["model"] not in trusted_models():
            raise PackageError(
                "this pickle package was not trusted on this computer: tick 'I trust the "
                "source of this package' when validating, or run 'breathlab trust-model "
                "<package or run folder>' (a config alone cannot trust a pickle)"
            )
        return joblib.load(path)  # trusted by config and by this computer
    from skops import io as sio

    unknown = sorted(set(sio.get_untrusted_types(file=path)) - set(trusted_types()))
    if unknown:
        raise PackageError(
            "the model file holds types breathlab does not trust: " + ", ".join(unknown)
        )
    return sio.load(path, trusted=trusted_types())


def write_package(
    folder: Path, estimator: Any, meta: dict[str, Any], fmt: str = "skops"
) -> dict[str, Any]:
    """Write model and description; returns the description with format and model hash.
    With skops, a model holding a type that is not trusted is refused (PackageError)."""
    if fmt not in FORMATS:
        raise PackageError(f"unknown model format {fmt!r}")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / MODEL_FILES[fmt]
    if fmt == "pickle":
        joblib.dump(estimator, path)
    else:
        from skops import io as sio

        try:
            sio.dump(estimator, path)
        except Exception as exc:  # skops cannot hold this object at all
            path.unlink(missing_ok=True)
            raise PackageError(
                f"the model cannot be stored with skops ({type(exc).__name__}: {exc}); "
                "set 'format: pickle' on the freeze step to store it as a pickle"
            ) from None
        unknown = sorted(set(sio.get_untrusted_types(file=path)) - set(trusted_types()))
        if unknown:
            path.unlink()
            raise PackageError(
                "the model holds types breathlab does not trust: "
                + ", ".join(unknown)
                + ". A plugin can register them as trusted; otherwise set 'format: pickle' "
                "on the freeze step (whoever validates it must then trust the package)"
            )
    meta = {
        **meta,
        "schema": PACKAGE_SCHEMA,
        "format": fmt,
        "hashes": {**meta.get("hashes", {}), "model": sha256_file(path)},
    }
    atomic_write_json(folder / META_FILE, meta)
    return meta


# --- validation pipeline --------------------------------------------------------------
def validation_steps(
    meta: dict[str, Any], package: Path, contrast: str, trust_pickle: bool = False
) -> list[dict[str, Any]]:
    """Step configs of a validation run: the development steps up to the data set
    (global steps with their frozen state), then apply, evaluate, report."""
    steps = copy.deepcopy(meta["steps"])
    data_id = meta["dataset_node"]
    for step in steps:
        if step["id"] == data_id:
            step.setdefault("params", {})["contrast"] = contrast
    apply: dict[str, Any] = {"package": str(package)}
    if trust_pickle:
        apply["trust_pickle"] = True
    return [
        *steps,
        {"id": "apply", "step": "model.apply", "params": apply},
        {"id": "validation", "step": "eval.validation"},
        {"id": "casemix", "step": "eval.casemix"},
        {"id": "report", "step": "report.html"},
    ]


# config sections that describe the data (a split validation takes them from the package)
DATA_SECTIONS = (
    "fields",
    "sources",
    "resolve",
    "measurement_id",
    "tables",
    "manual",
    "cohorts",
    "unassigned",
    "contrasts",
    "read",
    "split",
)


def _split_data(meta: dict[str, Any], resolved: dict[str, Any]) -> dict[str, Any]:
    """The development data description with the validation part of its split."""
    data = meta.get("data_config")
    if not data or not data.get("split"):
        raise PackageError(
            "design 'split' needs a model developed with a 'split:' section; this model "
            "was developed on all its data - validate it on another dataset (external)"
        )
    expected = copy.deepcopy(data)
    expected["split"]["part"] = "validate"
    differing = [k for k in DATA_SECTIONS if k in resolved and resolved[k] != expected.get(k)]
    if differing:
        raise PackageError(
            "a split validation uses the development data description from the model; "
            f"remove {', '.join(differing)} from this config"
        )
    return expected


def expand_validation(resolved: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    """A resolved config with a ``validation:`` section gets its pipeline from the
    package (and, for ``design: split``, the development data description with the
    validation part of the split). A config without own pipeline steps, or with exactly
    the generated ones (a run snapshot), is accepted; anything else is an error."""
    section = resolved.get("validation")
    if not isinstance(section, dict) or "model" not in section:
        return resolved
    model = Path(str(section["model"])).expanduser()
    folder = find_package(model if model.is_absolute() else base_dir / model)
    meta = read_meta(folder)
    contrast = section.get("contrast") or meta["contrast"]["name"]
    trust = bool(section.get("trust_pickle", False))
    generated = {"steps": validation_steps(meta, folder.resolve(), contrast, trust)}
    own = resolved.get("pipeline")
    if own and own.get("steps") and own != generated:
        raise PackageError(
            "a validation config takes its pipeline from the frozen model; remove the "
            "'pipeline:' section"
        )
    out = {**resolved, "pipeline": generated}
    if section.get("design") == "split":
        out.update(_split_data(meta, resolved))
    elif resolved.get("split"):
        raise PackageError("'split:' belongs to the development config, not to a validation")
    return out

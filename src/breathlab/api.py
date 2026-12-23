"""The plugin API of breathlab, version 1 (dev log M23 B; docs/PLUGINS.md).

A plugin imports only from here; everything else in breathlab is internal and may change
without notice. This module changes only together with ``PLUGIN_API_VERSION``.

A plugin module starts with::

    from breathlab import api

    api.require(1)

and registers its steps (``@api.register_step("myplugin.step")``) or readers
(``@api.register_reader``). It is found through an entry point of its distribution in
the group ``breathlab.steps`` or ``breathlab.readers``. Estimators that a frozen model
may hold name their types with ``api.trust_types("mypackage.module.Class")``.
"""

from __future__ import annotations

from breathlab.features import FeatureSet
from breathlab.io.readers.base import (
    CHANNELS,
    CHROMATOGRAM,
    IMS,
    KINDS,
    SPECTRA,
    Reader,
    ReaderError,
    ReadResult,
    register_reader,
)
from breathlab.ml.frozen import trust_types
from breathlab.pipeline.registry import register_step
from breathlab.pipeline.step import (
    BlockStep,
    InFoldStep,
    NoParams,
    Step,
    StepContext,
    StepParams,
)
from breathlab.pipeline.types import (
    CVResult,
    Dataset,
    FeatureMatrix,
    Figure,
    FrozenModel,
    Input,
    Labels,
    MeasurementTable,
    Predictions,
    Report,
    Scope,
    SignalStore,
    Stage,
    StatTable,
)
from breathlab.plugins import PLUGIN_API_VERSION, PluginAPIError, require
from breathlab.results import FigureRef, Table

__all__ = [
    "CHANNELS",
    "CHROMATOGRAM",
    "IMS",
    "KINDS",
    "PLUGIN_API_VERSION",
    "SPECTRA",
    "BlockStep",
    "CVResult",
    "Dataset",
    "FeatureMatrix",
    "FeatureSet",
    "Figure",
    "FigureRef",
    "FrozenModel",
    "InFoldStep",
    "Input",
    "Labels",
    "MeasurementTable",
    "NoParams",
    "PluginAPIError",
    "Predictions",
    "ReadResult",
    "Reader",
    "ReaderError",
    "Report",
    "Scope",
    "SignalStore",
    "Stage",
    "StatTable",
    "Step",
    "StepContext",
    "StepParams",
    "Table",
    "register_reader",
    "register_step",
    "require",
    "trust_types",
]

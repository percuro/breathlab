"""Metadata from file paths, file headers and constants (DESIGN §3.1)."""

from breathlab.metadata.fields import Field, FieldValue, build_registry, normalise
from breathlab.metadata.measurements import Measurements, build_measurements, check_config
from breathlab.metadata.template import CompiledTemplate, TemplateError, compile_template

__all__ = [
    "CompiledTemplate",
    "Field",
    "FieldValue",
    "Measurements",
    "TemplateError",
    "build_measurements",
    "build_registry",
    "check_config",
    "compile_template",
    "normalise",
]

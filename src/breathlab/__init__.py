"""breathlab: modular, config-driven analysis of exhaled-breath data."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("breathlab")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]

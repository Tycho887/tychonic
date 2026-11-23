"""Satellite orbit determination, filtering, and acquisition."""

from importlib.metadata import version as _package_version

from ._native import core_version as __core_version__
from .api import *  # noqa: F403
from .api import __all__ as _public

__version__ = _package_version("tychonic")

__all__ = [*_public, "__core_version__", "__version__"]

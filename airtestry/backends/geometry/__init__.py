"""Built-in 3D geometry & asset generation model registrations."""

from __future__ import annotations

from airtestry.backends.geometry.base import (
    BaseGeometryModel,
    GeometryRequest,
    GeometryResult,
)
from airtestry.backends.geometry.registry import GeometryRegistry


def register_builtin_geometry_models() -> None:
    """Import all built-in 3D geometry & asset models so they self-register."""
    import airtestry.backends.geometry.trellis2  # noqa: F401
    import airtestry.backends.geometry.moge_v2  # noqa: F401
    import airtestry.backends.geometry.chord_pbr  # noqa: F401


__all__ = [
    "BaseGeometryModel",
    "GeometryRegistry",
    "GeometryRequest",
    "GeometryResult",
    "register_builtin_geometry_models",
]

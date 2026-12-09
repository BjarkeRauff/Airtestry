"""Built-in single-video 3D motion capture backends."""

from __future__ import annotations

from airtestry.backends.mocap.base import (
    BaseMocapModel,
    CameraTrack,
    DetectedPerson,
    FootLockSettings,
    MocapProgressCallback,
    MocapRequest,
    MocapResult,
    PersonMocapTrack,
)
from airtestry.backends.mocap.registry import MocapRegistry


def register_builtin_mocap_models() -> None:
    """Import all built-in mocap backends so they register with MocapRegistry."""
    import airtestry.backends.mocap.exmr  # noqa: F401


__all__ = [
    "BaseMocapModel",
    "CameraTrack",
    "DetectedPerson",
    "FootLockSettings",
    "MocapProgressCallback",
    "MocapRegistry",
    "MocapRequest",
    "MocapResult",
    "PersonMocapTrack",
    "register_builtin_mocap_models",
]

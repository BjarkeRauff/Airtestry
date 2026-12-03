"""Built-in local video generation model backends."""

from __future__ import annotations

from airtestry.backends.videogen.base import (
    BaseVideoGenModel,
    VideoGenRequest,
    VideoGenResult,
    VideoProgressCallback,
)
from airtestry.backends.videogen.registry import VideoGenRegistry


def register_builtin_videogen_models() -> None:
    """Import all built-in video generation backends so they register with VideoGenRegistry."""
    import airtestry.backends.videogen.wan22_ti2v  # noqa: F401


__all__ = [
    "BaseVideoGenModel",
    "VideoGenRegistry",
    "VideoGenRequest",
    "VideoGenResult",
    "VideoProgressCallback",
    "register_builtin_videogen_models",
]

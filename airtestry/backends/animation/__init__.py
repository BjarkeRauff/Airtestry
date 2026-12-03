"""Built-in 3D skeletal animation model backends."""

from __future__ import annotations

from airtestry.backends.animation.base import (
    AnimationProgressCallback,
    AnimationRequest,
    AnimationResult,
    BaseAnimationModel,
)
from airtestry.backends.animation.registry import AnimationRegistry


def register_builtin_animation_models() -> None:
    """Import all built-in animation backends so they register with AnimationRegistry."""
    import airtestry.backends.animation.kimodo  # noqa: F401


__all__ = [
    "AnimationProgressCallback",
    "AnimationRegistry",
    "AnimationRequest",
    "AnimationResult",
    "BaseAnimationModel",
    "register_builtin_animation_models",
]

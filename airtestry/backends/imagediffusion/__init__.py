"""Built-in image diffusion model registrations."""

from __future__ import annotations

from airtestry.backends.imagediffusion.base import BaseImageDiffusionModel, GenerationRequest
from airtestry.backends.imagediffusion.registry import ImageDiffusionRegistry


def register_builtin_imagediffusion_models() -> None:
    """Import all built-in image diffusion models so they self-register."""
    import airtestry.backends.imagediffusion.flux3_klein  # noqa: F401
    import airtestry.backends.imagediffusion.sdxl_turbo  # noqa: F401


__all__ = [
    "BaseImageDiffusionModel",
    "GenerationRequest",
    "ImageDiffusionRegistry",
    "register_builtin_imagediffusion_models",
]

"""Built-in image upscaling model registrations."""

from __future__ import annotations

from airtestry.backends.imageupscale.base import BaseImageUpscaleModel, UpscaleRequest
from airtestry.backends.imageupscale.registry import ImageUpscaleRegistry


def register_builtin_imageupscale_models() -> None:
    """Import all built-in image upscale models so they self-register."""
    import airtestry.backends.imageupscale.ultrasharp  # noqa: F401
    import airtestry.backends.imageupscale.kandinsky_sr  # noqa: F401


__all__ = [
    "BaseImageUpscaleModel",
    "ImageUpscaleRegistry",
    "UpscaleRequest",
    "register_builtin_imageupscale_models",
]

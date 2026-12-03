"""Base abstractions for modular image upscaling backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from airtestry.backends.imagediffusion.base import ProgressCallback, StatusCallback
from airtestry.core.paths import IMAGE_UPSCALE_MODELS_DIR


@dataclass(slots=True)
class UpscaleRequest:
    """Parameters for a single image upscale run."""

    image: Image.Image
    scale_factor: int = 2
    creativity: int = 4


class BaseImageUpscaleModel:
    """Base class for all image upscaling models managed under models/_imageupscale/."""

    model_id: str = ""
    display_name: str = "Unnamed Upscaler"
    repo_id: str = ""
    local_subdir: str = ""
    description: str = ""
    model_order: int = 100
    supported_scales: tuple[int, ...] = (2, 4, 8)

    @property
    def local_dir(self) -> Path:
        """Directory under models/_imageupscale/ where this model's weights live."""
        return IMAGE_UPSCALE_MODELS_DIR / (self.local_subdir or self.model_id)

    def is_downloaded(self) -> bool:
        """Return True if local model weights appear to be present."""
        if not self.local_dir.exists():
            return False
        if any(self.local_dir.glob("*.gguf")):
            return True
        return (self.local_dir / "model_index.json").is_file()

    def is_loaded(self) -> bool:
        """Return True if the upscaler pipeline is loaded in memory."""
        return False

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        """Load the upscaler model into memory."""
        raise NotImplementedError

    def upscale(
        self,
        request: UpscaleRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> Image.Image:
        """Upscale the input image and return a PIL RGB image."""
        raise NotImplementedError

    def unload(self) -> None:
        """Release model weights from RAM/VRAM."""

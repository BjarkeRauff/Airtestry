"""Base abstractions for modular image diffusion backends."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

from PIL import Image

from airtestry.core.paths import IMAGE_DIFFUSION_MODELS_DIR

StatusCallback = Callable[[str], None]
# (current, total, label) — total == 0 indicates an indeterminate/busy phase
ProgressCallback = Callable[[int, int, str], None]


@contextmanager
def capture_tqdm_progress(progress_cb: ProgressCallback | None) -> Iterator[None]:
    """Mirror tqdm progress bar updates to ``progress_cb`` while preserving terminal output."""
    if progress_cb is None:
        yield
        return

    try:
        from tqdm.std import tqdm as std_tqdm
    except ImportError:
        yield
        return

    orig_update = std_tqdm.update
    orig_display = std_tqdm.display

    def _format_bytes_pair(cur_b: float, tot_b: float) -> str:
        if tot_b >= 1024**3:
            return f"{cur_b / (1024**3):.2f} / {tot_b / (1024**3):.2f} GB"
        return f"{cur_b / (1024**2):.1f} / {tot_b / (1024**2):.1f} MB"

    def _emit_bar(bar_self) -> None:
        total = getattr(bar_self, "total", None)
        current = getattr(bar_self, "n", 0)
        desc = (getattr(bar_self, "desc", None) or "").strip().rstrip(":")
        if not total or total <= 0:
            return

        # Qt Signal(int, int, str) and QProgressBar use 32-bit signed ints (max ~2.14 GB).
        # Normalize large byte/step totals into 0..1000 so multi-GB downloads never overflow.
        if total > 100_000:
            unit = getattr(bar_self, "unit", "") or ""
            unit_scale = bool(getattr(bar_self, "unit_scale", False))
            if unit == "B" or unit_scale or total >= 1_000_000:
                size_str = _format_bytes_pair(float(current), float(total))
                label = f"{desc} ({size_str})" if desc else size_str
            else:
                label = desc
            scaled = max(0, min(1000, int(round((float(current) / float(total)) * 1000))))
            progress_cb(scaled, 1000, label)
        else:
            progress_cb(int(current), int(total), desc)

    def wrapped_update(bar_self, n: int | float = 1):
        from airtestry.core.cancellation import cancel_controller

        cancel_controller.raise_if_cancelled()
        result = orig_update(bar_self, n)
        _emit_bar(bar_self)
        return result

    def wrapped_display(bar_self, *args, **kwargs):
        result = orig_display(bar_self, *args, **kwargs)
        _emit_bar(bar_self)
        return result

    std_tqdm.update = wrapped_update
    std_tqdm.display = wrapped_display
    try:
        yield
    finally:
        std_tqdm.update = orig_update
        std_tqdm.display = orig_display


@dataclass(slots=True)
class GenerationRequest:
    """Parameters for a single image generation or image-to-image edit run."""

    prompt: str
    images: list[Image.Image] | None = None
    width: int | None = None
    height: int | None = None
    seed: int | None = None
    num_inference_steps: int | None = None
    guidance_scale: float | None = None


class BaseImageDiffusionModel:
    """Base class for all image diffusion models managed under models/_imagediffusion/.

    To add a new image diffusion model:
    1. Subclass ``BaseImageDiffusionModel``.
    2. Define ``model_id``, ``display_name``, ``repo_id``, and ``local_subdir``.
    3. Decorate with ``@ImageDiffusionRegistry.register``.
    4. Import the module inside ``airtestry/backends/imagediffusion/__init__.py``.
    """

    model_id: str = ""
    display_name: str = "Unnamed Model"
    repo_id: str = ""
    local_subdir: str = ""
    description: str = ""
    model_order: int = 100

    @property
    def local_dir(self) -> Path:
        """Directory under models/_imagediffusion/ where this model's weights live."""
        return IMAGE_DIFFUSION_MODELS_DIR / (self.local_subdir or self.model_id)

    def is_downloaded(self) -> bool:
        """Return True if model weights/config appear to be present locally."""
        if not self.local_dir.exists():
            return False
        for marker in ("modular_model_index.json", "model_index.json", "config.json"):
            if (self.local_dir / marker).is_file():
                return True
        return any(self.local_dir.rglob("*.safetensors"))

    def is_loaded(self) -> bool:
        """Return True if the pipeline is currently loaded in memory."""
        return False

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        """Load the model into memory."""
        raise NotImplementedError

    def generate(
        self,
        request: GenerationRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> Image.Image:
        """Run inference and return a PIL RGB image."""
        raise NotImplementedError

    def unload(self) -> None:
        """Release model weights from RAM/VRAM."""

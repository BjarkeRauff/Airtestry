"""Kandinsky ImageSR 2.0 upscaler adapter (local GGUF or BF16 Diffusers weights)."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any
import warnings

from PIL import Image

from airtestry.backends.imagediffusion.base import (
    ProgressCallback,
    StatusCallback,
    capture_tqdm_progress,
)
from airtestry.backends.imageupscale.base import BaseImageUpscaleModel, UpscaleRequest
from airtestry.backends.imageupscale.registry import ImageUpscaleRegistry


def _emit(status_cb: StatusCallback | None, message: str) -> None:
    if status_cb is not None:
        status_cb(message)


def _emit_progress(
    progress_cb: ProgressCallback | None,
    current: int,
    total: int,
    label: str = "",
) -> None:
    if progress_cb is not None:
        progress_cb(current, total, label)


@ImageUpscaleRegistry.register
class KandinskyImageSRModel(BaseImageUpscaleModel):
    """Kandinsky ImageSR 2.0 loaded from models/_imageupscale/kandinsky-imagesr-2.0/."""

    model_id = "kandinsky_imagesr_2"
    display_name = "Kandinsky ImageSR 2.0"
    repo_id = "kandinskylab/Kandinsky-ImageSR-2.0-GGUF"
    local_subdir = "kandinsky-imagesr-2.0"
    description = "Kandinsky ImageSR 2.0 one-step diffusion super-resolution (2x / 4x / 8x)"
    model_order = 10
    supported_scales = (2, 4, 8)

    def __init__(self) -> None:
        self._pipe: Any = None

    def is_loaded(self) -> bool:
        return self._pipe is not None

    def _find_gguf_weights(self) -> Path | None:
        if not self.local_dir.is_dir():
            return None
        files = sorted(self.local_dir.glob("*.gguf"))
        return files[0] if files else None

    def is_downloaded(self) -> bool:
        if not self.local_dir.is_dir():
            return False
        if self._find_gguf_weights() is not None:
            return (self.local_dir / "model_index.json").is_file()
        return (self.local_dir / "model_index.json").is_file() and (
            self.local_dir / "transformer"
        ).is_dir()

    def verify_local_weights(self) -> None:
        self.local_dir.mkdir(parents=True, exist_ok=True)
        if self.is_downloaded():
            return

        raise FileNotFoundError(
            f"Local weights for {self.display_name} were not found.\n\n"
            f"Download page (MIT license, ungated — recommended for 8 GB VRAM):\n"
            f"https://huggingface.co/{self.repo_id}/tree/main\n\n"
            f"Place the downloaded files in:\n"
            f"{self.local_dir}\n\n"
            f"See models/_imageupscale/README.md for the exact setup checklist."
        )

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        if self._pipe is not None:
            return

        self.verify_local_weights()

        try:
            import torch
            from kandinsky_image_sr import KandinskyImageSRPipeline
        except ImportError as exc:
            raise RuntimeError(
                "kandinsky-image-sr is an optional non-PyPI package and is not installed.\n\n"
                "Install it with:\n"
                "pip install https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/"
                "resolve/main/python/kandinsky_image_sr-1.1.1-py3-none-any.whl\n\n"
                "Or switch to 4x-UltraSharp (Fast), which works out of the box."
            ) from exc

        has_cuda = torch.cuda.is_available()
        device = "cuda" if has_cuda else "cpu"
        gguf_file = self._find_gguf_weights()

        _emit(status_cb, f"Loading {self.display_name} from local weights...")
        _emit_progress(progress_cb, 0, 0, "Loading upscaler weights")

        with capture_tqdm_progress(progress_cb):
            if gguf_file is not None:
                from kandinsky_image_sr.quantization import load_quantized_pipeline

                _emit(status_cb, f"Loading GGUF weights ({gguf_file.name})...")
                pipe = load_quantized_pipeline(
                    str(self.local_dir),
                    str(gguf_file),
                    device=device,
                )
            else:
                dtype = torch.bfloat16 if has_cuda else torch.float32
                pipe = KandinskyImageSRPipeline.from_pretrained(
                    str(self.local_dir),
                    torch_dtype=dtype,
                    local_files_only=True,
                )
                if has_cuda:
                    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    if vram_gb <= 12.0 and hasattr(pipe, "enable_model_cpu_offload"):
                        pipe.enable_model_cpu_offload()
                    else:
                        pipe.to("cuda")
                else:
                    pipe.to("cpu")

        self._pipe = pipe
        _emit(status_cb, f"{self.display_name} ready")

    def upscale(
        self,
        request: UpscaleRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> Image.Image:
        if request.scale_factor not in self.supported_scales:
            raise ValueError(
                f"Unsupported scale factor {request.scale_factor}x. "
                f"Supported: {self.supported_scales}"
            )

        if self._pipe is None:
            self.load(status_cb=status_cb, progress_cb=progress_cb)

        # Kandinsky ImageSR supports 2x and 4x natively; 8x chains 4x -> 2x
        passes = [4, 2] if request.scale_factor == 8 else [request.scale_factor]
        current_img = request.image.convert("RGB")
        total_passes = len(passes)

        orig_tile_predictions = getattr(self._pipe, "_tile_predictions", None)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Mismatch dtype between input and weight.*rms_norm.*",
                category=UserWarning,
            )
            warnings.filterwarnings(
                "ignore",
                message=r"Mismatch dtype between input and weight:.*",
                category=UserWarning,
            )

            for idx, factor in enumerate(passes, start=1):
                if total_passes > 1:
                    stage = f"Upscaling pass {idx}/{total_passes} ({factor}x)"
                else:
                    stage = f"Upscaling {factor}x"
                _emit(status_cb, f"{stage}...")
                _emit_progress(progress_cb, 0, 0, f"{stage} — preparing tiles")

                if orig_tile_predictions is not None and progress_cb is not None:
                    def _tracked_tile_predictions(
                        chunks,
                        prepare,
                        timestep,
                        device,
                        timestep_index,
                        secondary_pipeline,
                        _orig=orig_tile_predictions,
                        _stage=stage,
                    ):
                        chunk_list = list(chunks)
                        total_tiles = len(chunk_list)
                        _emit_progress(progress_cb, 0, total_tiles, f"{_stage} — tile")
                        for done_idx, item in enumerate(
                            _orig(
                                iter(chunk_list),
                                prepare,
                                timestep,
                                device,
                                timestep_index,
                                secondary_pipeline,
                            ),
                            start=1,
                        ):
                            _emit_progress(progress_cb, done_idx, total_tiles, f"{_stage} — tile")
                            yield item

                    self._pipe._tile_predictions = _tracked_tile_predictions

                import torch

                tile_batch_size = 1
                if torch.cuda.is_available():
                    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                    if vram_gb > 10.0:
                        tile_batch_size = 2

                try:
                    with torch.inference_mode():
                        output = self._pipe(
                            current_img,
                            upscale_factor=factor,
                            creativity=request.creativity,
                            tile_batch_size=tile_batch_size,
                            output_type="pil",
                            return_dict=True,
                        )
                finally:
                    if orig_tile_predictions is not None:
                        self._pipe._tile_predictions = orig_tile_predictions

                images = output.images if hasattr(output, "images") else output
                if not images:
                    raise RuntimeError("Upscaler pipeline returned no images.")
                current_img = images[0].convert("RGB")

        _emit_progress(progress_cb, 1, 1, "Complete")
        return current_img

    def unload(self) -> None:
        self._pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

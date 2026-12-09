"""4x-UltraSharp fast RRDB super-resolution backend powered by Spandrel."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from airtestry.backends.imagediffusion.base import ProgressCallback, StatusCallback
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
class UltraSharpUpscaleModel(BaseImageUpscaleModel):
    """Fast 4x-UltraSharp RRDB upscaler stored in models/_imageupscale/4x-ultrasharp/."""

    model_id = "4x_ultrasharp"
    display_name = "4x-UltraSharp (Fast)"
    repo_id = "Kim2091/UltraSharp"
    local_subdir = "4x-ultrasharp"
    description = "Fast RRDB super-resolution (~64 MB, 2x / 4x / 8x in seconds)"
    model_order = 10
    supported_scales = (2, 4, 8)

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"
        self._use_fp16: bool = False
        self._tile_size: int = 512

    def is_loaded(self) -> bool:
        return self._model is not None

    def _find_weights_file(self) -> Path | None:
        if not self.local_dir.is_dir():
            return None
        for pattern in ("*.pth", "*.safetensors", "*.pt"):
            files = sorted(self.local_dir.glob(pattern))
            if files:
                return files[0]
        return None

    def is_downloaded(self) -> bool:
        return self._find_weights_file() is not None

    def verify_local_weights(self) -> Path:
        self.local_dir.mkdir(parents=True, exist_ok=True)
        weights = self._find_weights_file()
        if weights is not None:
            return weights
        raise FileNotFoundError(
            f"Local weights for {self.display_name} were not found.\n\n"
            f"Download 4x-UltraSharp.pth from:\n"
            f"https://huggingface.co/{self.repo_id}/tree/main\n\n"
            f"Place it inside:\n{self.local_dir}"
        )

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        if self._model is not None:
            return

        weights_path = self.verify_local_weights()

        try:
            import spandrel
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "spandrel or torch is not installed in the active environment."
            ) from exc

        _emit(status_cb, f"Loading {self.display_name}...")
        _emit_progress(progress_cb, 0, 0, "Loading 4x-UltraSharp")

        has_cuda = torch.cuda.is_available()
        self._device = "cuda" if has_cuda else "cpu"
        self._use_fp16 = has_cuda
        if has_cuda:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            self._tile_size = 768 if vram_gb >= 6.0 else 512
        else:
            self._tile_size = 512

        descriptor = spandrel.ModelLoader(device=torch.device(self._device)).load_from_file(
            weights_path
        )
        model = descriptor.model.eval()
        if self._use_fp16:
            model = model.half()
        if has_cuda:
            model = model.to(memory_format=torch.channels_last)
        self._model = model
        _emit(status_cb, f"{self.display_name} ready")

    def _run_4x_tiled(
        self,
        image: Image.Image,
        stage: str,
        progress_cb: ProgressCallback | None = None,
        tile_size: int | None = None,
        tile_pad: int = 32,
    ) -> Image.Image:
        import torch

        tile_size = tile_size or self._tile_size

        scale = 4
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]

        _, _, h, w = img_tensor.shape
        out_h, out_w = h * scale, w * scale
        output = torch.zeros((1, 3, out_h, out_w), dtype=torch.float32)

        tiles_x = max(1, (w + tile_size - 1) // tile_size)
        tiles_y = max(1, (h + tile_size - 1) // tile_size)
        total_tiles = tiles_x * tiles_y

        _emit_progress(progress_cb, 0, total_tiles, f"{stage} — tile")

        dtype = torch.float16 if self._use_fp16 else torch.float32
        done = 0

        with torch.inference_mode():
            for y in range(tiles_y):
                for x in range(tiles_x):
                    ofs_x = x * tile_size
                    ofs_y = y * tile_size

                    input_start_x = ofs_x
                    input_end_x = min(ofs_x + tile_size, w)
                    input_start_y = ofs_y
                    input_end_y = min(ofs_y + tile_size, h)

                    pad_start_x = max(input_start_x - tile_pad, 0)
                    pad_end_x = min(input_end_x + tile_pad, w)
                    pad_start_y = max(input_start_y - tile_pad, 0)
                    pad_end_y = min(input_end_y + tile_pad, h)

                    tile = img_tensor[
                        :, :, pad_start_y:pad_end_y, pad_start_x:pad_end_x
                    ]
                    if self._device == "cuda":
                        tile = tile.to(
                            device=self._device,
                            dtype=dtype,
                            memory_format=torch.channels_last,
                            non_blocking=True,
                        )
                    else:
                        tile = tile.to(device=self._device, dtype=dtype)

                    sr_tile = self._model(tile).float().clamp(0.0, 1.0).cpu()

                    crop_start_x = (input_start_x - pad_start_x) * scale
                    crop_end_x = (input_end_x - pad_start_x) * scale
                    crop_start_y = (input_start_y - pad_start_y) * scale
                    crop_end_y = (input_end_y - pad_start_y) * scale

                    output[
                        :,
                        :,
                        input_start_y * scale : input_end_y * scale,
                        input_start_x * scale : input_end_x * scale,
                    ] = sr_tile[:, :, crop_start_y:crop_end_y, crop_start_x:crop_end_x]

                    done += 1
                    _emit_progress(progress_cb, done, total_tiles, f"{stage} — tile")

        out_np = (output.squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        return Image.fromarray(out_np, mode="RGB")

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

        if self._model is None:
            self.load(status_cb=status_cb, progress_cb=progress_cb)

        src = request.image.convert("RGB")
        target_size = (src.width * request.scale_factor, src.height * request.scale_factor)

        if request.scale_factor in (2, 4):
            stage = f"Upscaling {request.scale_factor}x"
            _emit(status_cb, f"{stage} with {self.display_name}...")
            result = self._run_4x_tiled(src, stage=stage, progress_cb=progress_cb)
            if result.size != target_size:
                result = result.resize(target_size, Image.Resampling.LANCZOS)
        else:
            # 8x: two 4x passes -> crisp LANCZOS downscale to exact 8x
            _emit(status_cb, "Upscaling pass 1/2 (4x)...")
            mid = self._run_4x_tiled(src, stage="Upscaling pass 1/2 (4x)", progress_cb=progress_cb)
            # Downscale mid to 2x first so pass 2 outputs exact 8x cleanly and fast!
            mid_2x = mid.resize((src.width * 2, src.height * 2), Image.Resampling.LANCZOS)
            _emit(status_cb, "Upscaling pass 2/2 (8x)...")
            result = self._run_4x_tiled(mid_2x, stage="Upscaling pass 2/2 (8x)", progress_cb=progress_cb)

        _emit_progress(progress_cb, 1, 1, "Complete")
        return result

    def unload(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

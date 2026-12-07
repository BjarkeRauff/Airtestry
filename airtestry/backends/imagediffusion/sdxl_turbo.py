"""SDXL Turbo fast 4-step text-to-image and single-image img2img backend."""

from __future__ import annotations

import gc
from typing import Any

from PIL import Image

from airtestry.backends.imagediffusion.base import (
    BaseImageDiffusionModel,
    GenerationRequest,
    ProgressCallback,
    StatusCallback,
    capture_tqdm_progress,
)
from airtestry.backends.imagediffusion.registry import ImageDiffusionRegistry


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


@ImageDiffusionRegistry.register
class SDXLTurboModel(BaseImageDiffusionModel):
    """Stability AI SDXL Turbo (fast 4-step T2I + single-image Img2Img)."""

    model_id = "sdxl_turbo"
    display_name = "SDXL Turbo (Fast 4-Step)"
    repo_id = "stabilityai/sdxl-turbo"
    local_subdir = "sdxl-turbo"
    description = "Fast 4-step concept generation & single-image Img2Img (~6.9 GB FP16)"
    model_order = 20

    def __init__(self) -> None:
        self._t2i_pipe: Any = None
        self._i2i_pipe: Any = None

    def is_loaded(self) -> bool:
        return self._t2i_pipe is not None

    def is_downloaded(self) -> bool:
        if not (self.local_dir / "model_index.json").is_file():
            return False
        unet_dir = self.local_dir / "unet"
        return unet_dir.is_dir() and any(unet_dir.glob("*.safetensors"))

    def verify_local_weights(self) -> None:
        self.local_dir.mkdir(parents=True, exist_ok=True)
        if self.is_downloaded():
            return
        raise FileNotFoundError(
            f"Local weights for {self.display_name} were not found.\n\n"
            f"Open the Models tab and click 'Quick Download' for SDXL Turbo,\n"
            f"or place the files from https://huggingface.co/{self.repo_id}/tree/main into:\n"
            f"{self.local_dir}"
        )

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        if self._t2i_pipe is not None:
            return

        self.verify_local_weights()

        try:
            import torch
            from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image
        except ImportError as exc:
            raise RuntimeError(
                "Missing ML dependencies (torch / diffusers)."
            ) from exc

        has_cuda = torch.cuda.is_available()
        has_fp16_variant = any(self.local_dir.rglob("*.fp16.safetensors"))

        _emit(status_cb, f"Loading {self.display_name} from local weights...")
        _emit_progress(progress_cb, 0, 0, "Loading SDXL Turbo")

        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch.float16 if has_cuda else torch.float32,
            "local_files_only": True,
        }
        if has_fp16_variant:
            load_kwargs["variant"] = "fp16"

        with capture_tqdm_progress(progress_cb):
            pipe = AutoPipelineForText2Image.from_pretrained(
                str(self.local_dir),
                **load_kwargs,
            )

        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

        if has_cuda:
            if hasattr(pipe, "unet"):
                pipe.unet.to(memory_format=torch.channels_last)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb <= 12.0 and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")
        else:
            pipe.to("cpu")

        self._t2i_pipe = pipe
        # Share the exact same weights in memory for single-image Img2Img
        self._i2i_pipe = AutoPipelineForImage2Image.from_pipe(pipe)
        _emit(status_cb, f"{self.display_name} ready")

    def generate(
        self,
        request: GenerationRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> Image.Image:
        if not request.prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if self._t2i_pipe is None:
            self.load(status_cb=status_cb, progress_cb=progress_cb)

        import torch

        steps = request.num_inference_steps or 4
        guidance = 0.0 if request.guidance_scale is None else request.guidance_scale

        kwargs: dict[str, Any] = {
            "prompt": request.prompt.strip(),
            "num_inference_steps": steps,
            "guidance_scale": guidance,
        }
        if request.seed is not None:
            kwargs["generator"] = torch.Generator().manual_seed(request.seed)

        def _stage_progress(current: int, total: int, desc: str) -> None:
            _emit_progress(progress_cb, current, total, desc or "Denoising")

        if request.images:
            # SDXL Turbo supports single-image Img2Img (uses Image 1)
            ref = request.images[0].convert("RGB")
            max_side = max(ref.size)
            if max_side > 768:
                scale = 768.0 / max_side
                ref = ref.resize(
                    (max(64, int(round(ref.width * scale) // 8 * 8)),
                     max(64, int(round(ref.height * scale) // 8 * 8))),
                    Image.Resampling.LANCZOS,
                )
            else:
                # SDXL requires dimensions divisible by 8
                ref = ref.resize(
                    (max(64, ref.width // 8 * 8), max(64, ref.height // 8 * 8)),
                    Image.Resampling.LANCZOS,
                )
            # Ensure strength * steps >= 1 so at least 1 denoising step executes
            kwargs["image"] = ref
            kwargs["strength"] = 0.5
            kwargs["num_inference_steps"] = max(4, steps)
            _emit(status_cb, f"Editing Image 1 with {self.display_name}...")
            _emit_progress(progress_cb, 0, 0, "Denoising")
            with capture_tqdm_progress(_stage_progress), torch.inference_mode():
                result = self._i2i_pipe(**kwargs)
        else:
            if request.width is not None:
                kwargs["width"] = request.width
            if request.height is not None:
                kwargs["height"] = request.height
            _emit(status_cb, f"Generating image with {self.display_name}...")
            _emit_progress(progress_cb, 0, 0, "Denoising")
            with capture_tqdm_progress(_stage_progress), torch.inference_mode():
                result = self._t2i_pipe(**kwargs)

        images = result.images if hasattr(result, "images") else result
        if not images:
            raise RuntimeError("SDXL Turbo returned no images.")

        _emit_progress(progress_cb, 1, 1, "Complete")
        return images[0].convert("RGB")

    def unload(self) -> None:
        self._i2i_pipe = None
        self._t2i_pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

"""FLUX.3 Image Klein diffusion model adapter (local weights, BFL FP8/NVFP4 support)."""

from __future__ import annotations

import gc
from pathlib import Path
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
class Flux3ImageKleinModel(BaseImageDiffusionModel):
    """Step-distilled FLUX.3 Image Klein (NVFP4) loaded from models/_imagediffusion/flux-3-image-klein/."""

    model_id = "flux_3_image_klein"
    display_name = "FLUX.3 Image Klein (NVFP4)"
    repo_id = "black-forest-labs/flux-3-image-klein"
    local_subdir = "flux-3-image-klein"
    description = "Black Forest Labs FLUX.3 Image Klein (NVFP4 Blackwell quantized weights)"
    model_order = 10

    def __init__(self) -> None:
        self._pipe: Any = None
        self._low_vram: bool = False
        self._transformer_offload_mode: str = "none"

    def is_loaded(self) -> bool:
        return self._pipe is not None

    def _find_nvfp4_transformer(self) -> Path | None:
        """Return the NVFP4 single-file transformer (.safetensors) if present."""
        folder = self.local_dir / "variants" / "nvfp4"
        if folder.is_dir():
            files = sorted(folder.glob("*.safetensors"))
            if files:
                return files[0]
        return None

    def is_downloaded(self) -> bool:
        """Require root index + text_encoder + vae + transformer/config.json + variants/nvfp4/*.safetensors."""
        if not (self.local_dir / "modular_model_index.json").is_file():
            return False
        if not (self.local_dir / "text_encoder" / "config.json").is_file():
            return False
        if not (self.local_dir / "vae" / "diffusion_pytorch_model.safetensors").is_file():
            return False
        if not (self.local_dir / "transformer" / "config.json").is_file():
            return False
        return self._find_nvfp4_transformer() is not None

    def verify_local_weights(self) -> None:
        """Ensure required local weights exist before loading."""
        self.local_dir.mkdir(parents=True, exist_ok=True)
        if self.is_downloaded():
            return

        raise FileNotFoundError(
            f"Local weights for {self.display_name} are incomplete or missing.\n\n"
            f"Download page:\n"
            f"https://huggingface.co/{self.repo_id}/tree/main/variants/nvfp4\n\n"
            f"Required inside {self.local_dir}:\n"
            f"- modular_model_index.json and config.json\n"
            f"- variants/nvfp4/<model>.safetensors (NVFP4 quantized transformer)\n"
            f"- transformer/config.json\n"
            f"- text_encoder/ (weights + tokenizer/processor files)\n"
            f"- vae/ (config.json + diffusion_pytorch_model.safetensors)\n\n"
            f"See models/_imagediffusion/README.md for the exact file checklist."
        )

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        """Load the ModularPipeline from local weights with BFL FP8/NVFP4 & VRAM-aware offloading."""
        if self._pipe is not None:
            return

        self.verify_local_weights()

        try:
            import torch
            from diffusers import (
                BFLQuantizationConfig,
                Flux3Transformer2DModel,
                ModularPipeline,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Missing ML dependencies (torch / diffusers). Please install them in your environment."
            ) from exc

        nvfp4_checkpoint = self._find_nvfp4_transformer()
        assert nvfp4_checkpoint is not None
        _emit(status_cb, f"Loading {self.display_name} from local weights...")
        _emit_progress(progress_cb, 0, 0, "Loading weights")

        with capture_tqdm_progress(progress_cb):
            pipe = ModularPipeline.from_pretrained(
                str(self.local_dir),
                local_files_only=True,
            )

            # Skip the optional separate prompt upsampler (flux-3-image-klein-pup) so
            # prompts are encoded directly using the local Qwen3-VL text encoder.
            # Note: `pipe.blocks` returns a copy, so we mutate `pipe._blocks` directly.
            if hasattr(pipe, "_blocks") and hasattr(pipe._blocks, "sub_blocks"):
                pipe._blocks.sub_blocks.pop("prompt_upsampler", None)

            has_cuda = torch.cuda.is_available()
            compute_dtype = torch.bfloat16 if has_cuda else torch.float32
            dtype_map = {"vae": torch.float32, "default": compute_dtype}

            # Load shared components (text_encoder, tokenizer, vae) locally
            pipe.load_components(
                names=["text_encoder", "tokenizer", "vae"],
                pretrained_model_name_or_path=str(self.local_dir),
                dtype=dtype_map,
                local_files_only=True,
            )

            _emit(status_cb, "Loading NVFP4 quantized transformer...")
            transformer = Flux3Transformer2DModel.from_single_file(
                str(nvfp4_checkpoint),
                config=str(self.local_dir / "transformer"),
                quantization_config=BFLQuantizationConfig(compute_dtype=compute_dtype),
                torch_dtype=compute_dtype,
                local_files_only=True,
            )
            pipe.update_components(transformer=transformer)

        if has_cuda:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if vram_gb <= 28.0:
                from diffusers.hooks import apply_group_offloading

                _emit(status_cb, f"Configuring GPU/CPU offload ({vram_gb:.1f} GB VRAM)...")
                _emit_progress(progress_cb, 0, 0, "Configuring GPU offload")

                # Text encoder (~8.3 GB BF16): stream layer-by-layer with non_blocking transfers
                # so warm prompt encoding takes ~3s at <1 GB peak VRAM on 8 GB GPUs.
                text_encoder = getattr(pipe, "text_encoder", None)
                if isinstance(text_encoder, torch.nn.Module):
                    if vram_gb <= 12.0:
                        apply_group_offloading(
                            text_encoder,
                            onload_device=torch.device("cuda"),
                            offload_device=torch.device("cpu"),
                            offload_type="leaf_level",
                            non_blocking=True,
                        )
                    else:
                        apply_group_offloading(
                            text_encoder,
                            onload_device=torch.device("cuda"),
                            offload_device=torch.device("cpu"),
                            offload_type="block_level",
                            num_blocks_per_group=1,
                            non_blocking=True,
                            use_stream=True,
                        )

                if vram_gb <= 12.0:
                    # On 8-12 GB GPUs, use sequential GPU residency for Text-to-Image
                    # (~5.0 GB NVFP4 transformer stays on GPU during denoise, ~6.4 GB peak,
                    # nearly 2x faster than per-block streaming) and switch to block_level
                    # streaming only for Image Edit where reference tokens double activation VRAM.
                    self._low_vram = True
                    self._transformer_offload_mode = "resident"
                else:
                    self._low_vram = False
                    self._transformer_offload_mode = "none"
                    transformer_mod = getattr(pipe, "transformer", None)
                    if isinstance(transformer_mod, torch.nn.Module):
                        transformer_mod.to("cuda")
                    vae_mod = getattr(pipe, "vae", None)
                    if isinstance(vae_mod, torch.nn.Module):
                        vae_mod.to("cuda")
            else:
                self._low_vram = False
                self._transformer_offload_mode = "none"
                pipe.to("cuda")
        else:
            self._low_vram = False
            self._transformer_offload_mode = "none"
            _emit(status_cb, "CUDA GPU not detected — running on CPU (slow)...")
            pipe.to("cpu")

        self._pipe = pipe
        _emit(status_cb, f"{self.display_name} ready")

    def generate(
        self,
        request: GenerationRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> Image.Image:
        """Generate a single image from a text prompt."""
        if not request.prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if self._pipe is None:
            self.load(status_cb=status_cb, progress_cb=progress_cb)

        import torch

        kwargs: dict[str, Any] = {
            "prompt": request.prompt.strip(),
            "output": "images",
        }
        is_edit = bool(request.images)
        if request.images:
            ref_images: list[Image.Image] = []
            for raw_img in request.images[:10]:
                img_rgb = raw_img.convert("RGB")
                # Keep reference images <= 1024px on the longest side so FP32 VAE
                # encoding and attention stay inside 8 GB VRAM instead of spilling.
                max_side = max(img_rgb.size)
                if max_side > 1024:
                    scale = 1024.0 / max_side
                    new_size = (
                        max(16, int(round(img_rgb.width * scale))),
                        max(16, int(round(img_rgb.height * scale))),
                    )
                    img_rgb = img_rgb.resize(new_size, Image.Resampling.LANCZOS)
                ref_images.append(img_rgb)
            kwargs["image"] = ref_images[0] if len(ref_images) == 1 else ref_images
            _emit(
                status_cb,
                f"Editing with {len(ref_images)} reference image(s)...",
            )
            _emit_progress(progress_cb, 0, 0, "Encoding prompt (Qwen3-VL)")
        else:
            _emit(status_cb, f"Generating image with {self.display_name}...")
            _emit_progress(progress_cb, 0, 0, "Encoding prompt (Qwen3-VL)")

        if request.width is not None:
            kwargs["width"] = request.width
        if request.height is not None:
            kwargs["height"] = request.height
        if request.seed is not None:
            kwargs["generator"] = torch.Generator().manual_seed(request.seed)
        if request.num_inference_steps is not None:
            kwargs["num_inference_steps"] = request.num_inference_steps
        if request.guidance_scale is not None:
            kwargs["guidance_scale"] = request.guidance_scale

        if self._low_vram:
            self._configure_transformer_for_run(use_block_offload=is_edit)

        # Hook ModularPipeline sub-blocks so every phase updates the progress bar live
        # and (on <=12 GB GPUs) swaps transformer/VAE sequentially to maximize speed within 8 GB VRAM.
        stage_labels = {
            "text_encoder": "Encoding prompt (Qwen3-VL)",
            "vae_encoder": "Encoding reference image(s)" if is_edit else "Preparing latents",
            "denoise": "Denoising",
            "decode": "Decoding image (VAE)",
        }
        sub_blocks = (
            getattr(self._pipe._blocks, "sub_blocks", None)
            if hasattr(self._pipe, "_blocks")
            else None
        )
        orig_blocks: dict[str, Any] = {}
        low_vram = self._low_vram
        transformer_resident = self._transformer_offload_mode == "resident"

        class _StageHookProxy:
            def __init__(self, target: Any, key: str, label: str) -> None:
                self._target = target
                self._key = key
                self._label = label

            def __getattr__(self, name: str) -> Any:
                return getattr(self._target, name)

            def __call__(self, pipeline: Any, state: Any) -> Any:
                _emit(status_cb, f"{self._label}...")
                _emit_progress(progress_cb, 0, 0, self._label)
                if low_vram:
                    if self._key == "text_encoder":
                        if transformer_resident and hasattr(pipeline, "transformer"):
                            pipeline.transformer.to("cpu")
                        if hasattr(pipeline, "vae"):
                            pipeline.vae.to("cpu")
                        torch.cuda.empty_cache()
                    elif self._key == "vae_encoder":
                        if hasattr(pipeline, "vae"):
                            pipeline.vae.to("cuda", non_blocking=True)
                    elif self._key == "denoise":
                        if hasattr(pipeline, "vae"):
                            pipeline.vae.to("cpu")
                        torch.cuda.empty_cache()
                        if transformer_resident and hasattr(pipeline, "transformer"):
                            pipeline.transformer.to("cuda", non_blocking=True)
                    elif self._key == "decode":
                        if transformer_resident and hasattr(pipeline, "transformer"):
                            pipeline.transformer.to("cpu")
                        torch.cuda.empty_cache()
                        if hasattr(pipeline, "vae"):
                            pipeline.vae.to("cuda", non_blocking=True)
                return self._target(pipeline, state)

        if sub_blocks is not None:
            for key, stage_label in stage_labels.items():
                if key in sub_blocks:
                    orig = sub_blocks[key]
                    orig_blocks[key] = orig
                    sub_blocks[key] = _StageHookProxy(orig, key, stage_label)

        def _stage_progress(current: int, total: int, desc: str) -> None:
            _emit_progress(progress_cb, current, total, desc or "Denoising")

        try:
            with capture_tqdm_progress(_stage_progress):
                result = self._pipe(**kwargs)
        finally:
            if sub_blocks is not None:
                for key, orig in orig_blocks.items():
                    sub_blocks[key] = orig
            if low_vram and self._pipe is not None:
                if transformer_resident and hasattr(self._pipe, "transformer"):
                    self._pipe.transformer.to("cpu")
                if hasattr(self._pipe, "vae"):
                    self._pipe.vae.to("cpu")
                torch.cuda.empty_cache()

        images = result.images if hasattr(result, "images") else result
        if not images:
            raise RuntimeError("Pipeline returned no images.")

        image = images[0]
        if not isinstance(image, Image.Image):
            raise TypeError(f"Expected PIL.Image.Image, got {type(image).__name__}")

        _emit_progress(progress_cb, 1, 1, "Complete")
        return image.convert("RGB")

    def _configure_transformer_for_run(self, *, use_block_offload: bool) -> None:
        """Switch between fast GPU residency (T2I) and safe block-level streaming (Image Edit)."""
        import torch
        from diffusers.hooks import apply_group_offloading

        transformer_mod = getattr(self._pipe, "transformer", None)
        if not isinstance(transformer_mod, torch.nn.Module):
            return

        if use_block_offload:
            if self._transformer_offload_mode != "block_level":
                transformer_mod.to("cpu")
                torch.cuda.empty_cache()
                apply_group_offloading(
                    transformer_mod,
                    onload_device=torch.device("cuda"),
                    offload_device=torch.device("cpu"),
                    offload_type="block_level",
                    num_blocks_per_group=1,
                    non_blocking=True,
                    use_stream=True,
                )
                self._transformer_offload_mode = "block_level"
        else:
            if self._transformer_offload_mode == "block_level":
                for submod in transformer_mod.modules():
                    registry = getattr(submod, "_diffusers_hook", None)
                    if registry is not None:
                        for hook_name in list(registry.hooks.keys()):
                            registry.remove_hook(hook_name, recurse=False)
                transformer_mod.to("cpu")
                torch.cuda.empty_cache()
            self._transformer_offload_mode = "resident"

    def unload(self) -> None:
        """Unload pipeline and free GPU cache."""
        self._pipe = None
        self._low_vram = False
        self._transformer_offload_mode = "none"
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

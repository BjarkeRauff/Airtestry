"""Wan 2.2 TI2V-5B local Image-to-Video & Text-to-Video backend (8 GB VRAM safe)."""

from __future__ import annotations

import atexit
import gc
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from airtestry.backends.videogen.base import (
    BaseVideoGenModel,
    VideoGenRequest,
    VideoGenResult,
    VideoProgressCallback,
)
from airtestry.backends.videogen.registry import VideoGenRegistry
from airtestry.core.paths import VIDEO_GEN_MODELS_DIR

_STAGING_DIRS: list[Path] = []


def _cleanup_staging_dirs() -> None:
    for path in _STAGING_DIRS:
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup_staging_dirs)


def _save_frames_to_mp4(frames: list[Image.Image], output_path: Path, fps: int = 24) -> Path:
    """Encode RGB PIL frames to an H.264 MP4 file using PyAV (zero external ffmpeg binary needed)."""
    import av

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = frames[0].size
    # Ensure even dimensions for yuv420p
    w_even = w - (w % 2)
    h_even = h - (h % 2)

    container = av.open(str(output_path), mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps)
        stream.width = w_even
        stream.height = h_even
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "medium"}

        for img in frames:
            rgb = img.convert("RGB")
            if rgb.size != (w_even, h_even):
                rgb = rgb.resize((w_even, h_even), Image.Resampling.LANCZOS)
            av_frame = av.VideoFrame.from_image(rgb)
            for packet in stream.encode(av_frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    return output_path


def _fit_image_to_dims(image: Image.Image, width: int, height: int) -> Image.Image:
    """Center-crop and resize image cleanly to (width, height) preserving aspect ratio."""
    rgb = image.convert("RGB")
    src_w, src_h = rgb.size
    target_ratio = width / max(1, height)
    src_ratio = src_w / max(1, src_h)
    if abs(src_ratio - target_ratio) > 0.01:
        if src_ratio > target_ratio:
            new_w = int(round(src_h * target_ratio))
            left = (src_w - new_w) // 2
            rgb = rgb.crop((left, 0, left + new_w, src_h))
        else:
            new_h = int(round(src_w / target_ratio))
            top = (src_h - new_h) // 2
            rgb = rgb.crop((0, top, src_w, top + new_h))
    if rgb.size != (width, height):
        rgb = rgb.resize((width, height), Image.Resampling.LANCZOS)
    return rgb


def _install_ftfy_shim_if_missing() -> None:
    """Provide a pure-Python ``ftfy.fix_text`` shim when ``ftfy`` is not installed."""
    import html
    import importlib.machinery
    import importlib.util
    import sys
    import types
    import unicodedata

    if "ftfy" not in sys.modules and importlib.util.find_spec("ftfy") is None:
        mod = types.ModuleType("ftfy")
        mod.__spec__ = importlib.machinery.ModuleSpec("ftfy", loader=None)
        mod.__version__ = "6.2.0"
        mod.fix_text = lambda text, *a, **kw: unicodedata.normalize("NFC", html.unescape(str(text)))  # type: ignore[attr-defined]
        sys.modules["ftfy"] = mod

    ftfy_mod = sys.modules.get("ftfy")
    if ftfy_mod is not None:
        for mod_name in (
            "diffusers.pipelines.wan.pipeline_wan",
            "diffusers.pipelines.wan.pipeline_wan_i2v",
        ):
            m = sys.modules.get(mod_name)
            if m is not None and not hasattr(m, "ftfy"):
                setattr(m, "ftfy", ftfy_mod)


@VideoGenRegistry.register
class Wan22TI2VModel(BaseVideoGenModel):
    """Wan 2.2 TI2V-5B (Diffusers) — supports Text-to-Video, Start-Frame I2V, and Start+End Frame I2V."""

    model_id = "wan22_ti2v_5b"
    display_name = "Wan 2.2 TI2V-5B (Image / Text → Video)"
    repo_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    local_dir = VIDEO_GEN_MODELS_DIR / "wan2.2-ti2v-5b"
    supports_end_frame = True

    def __init__(self) -> None:
        self._pipe_i2v: Any = None
        self._pipe_t2v: Any = None

    def is_downloaded(self) -> bool:
        if not self.local_dir.is_dir():
            return False
        has_index = (self.local_dir / "model_index.json").is_file()
        has_transformer = (self.local_dir / "transformer").is_dir() and any(
            (self.local_dir / "transformer").glob("*.safetensors")
        )
        has_vae = (self.local_dir / "vae").is_dir() and any(
            (self.local_dir / "vae").glob("*.safetensors")
        )
        return has_index and has_transformer and has_vae

    @property
    def is_loaded(self) -> bool:
        return self._pipe_i2v is not None or self._pipe_t2v is not None

    def _configure_low_vram(self, pipe: Any) -> None:
        """Apply fast low-VRAM offloading + tiled bf16 3D VAE so Wan 2.2 5B fits in 8 GB VRAM without hanging."""
        if hasattr(pipe, "vae"):
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()

        if torch.cuda.is_available():
            # Apply group offloading cleanly:
            # - transformer & text_encoder: block_level (1 block/group) with CUDA stream prefetch (fast & <5 GB VRAM)
            # - vae: keep on CPU when idle and move whole 1.4 GB bf16 VAE to CUDA during encode/decode
            #   (leaf_level offloading on a tiled 3D Conv3d VAE causes thousands of PCIe copies and stalls after step N/N!)
            applied_components: list[Any] = []
            try:
                from diffusers.hooks import apply_group_offloading

                onload = torch.device("cuda")
                offload = torch.device("cpu")
                for comp_name in ("text_encoder", "transformer"):
                    comp = getattr(pipe, comp_name, None)
                    if comp is None:
                        continue
                    if comp_name == "transformer":
                        apply_group_offloading(
                            comp,
                            onload_device=onload,
                            offload_device=offload,
                            offload_type="block_level",
                            num_blocks_per_group=1,
                            non_blocking=True,
                            use_stream=True,
                        )
                    else:
                        apply_group_offloading(
                            comp,
                            onload_device=onload,
                            offload_device=offload,
                            offload_type="leaf_level",
                            non_blocking=True,
                            use_stream=False,
                        )
                    applied_components.append(comp)

                # Whole-module CUDA offload for the tiled bf16 3D VAE (~1.41 GB weights, ~2.3 GB peak decode VRAM)
                vae = getattr(pipe, "vae", None)
                if vae is not None:
                    vae.to(offload)
                    orig_encode = vae.encode
                    orig_decode = vae.decode

                    def _wrap_vae_method(fn: Any, move_output_to_cpu: bool = False) -> Any:
                        def _wrapped(*args: Any, **kwargs: Any) -> Any:
                            torch.cuda.empty_cache()
                            vae.to(onload)
                            cuda_args = tuple(
                                a.to(device=onload, dtype=vae.dtype) if isinstance(a, torch.Tensor) else a
                                for a in args
                            )
                            cuda_kwargs = {
                                k: (v.to(device=onload, dtype=vae.dtype) if isinstance(v, torch.Tensor) else v)
                                for k, v in kwargs.items()
                            }
                            try:
                                result = fn(*cuda_args, **cuda_kwargs)
                                if move_output_to_cpu:
                                    if isinstance(result, tuple):
                                        result = tuple(
                                            r.to(offload) if isinstance(r, torch.Tensor) else r for r in result
                                        )
                                    elif isinstance(result, torch.Tensor):
                                        result = result.to(offload)
                                return result
                            finally:
                                vae.to(offload)
                                torch.cuda.empty_cache()

                        return _wrapped

                    vae.encode = _wrap_vae_method(orig_encode, move_output_to_cpu=False)
                    vae.decode = _wrap_vae_method(orig_decode, move_output_to_cpu=True)
            except Exception:  # noqa: BLE001
                try:
                    from diffusers.hooks import remove_group_offloading

                    for comp in applied_components:
                        remove_group_offloading(comp)
                except Exception:  # noqa: BLE001
                    pass
                pipe.enable_sequential_cpu_offload()

    def load(self, progress_callback: VideoProgressCallback | None = None) -> None:
        if self._pipe_i2v is not None:
            return

        if not self.is_downloaded():
            raise FileNotFoundError(
                "Wan 2.2 TI2V-5B weights are not installed locally.\n"
                "Open the Models tab -> VIDEO GEN -> Wan 2.2 TI2V-5B and click Quick Download."
            )

        if progress_callback:
            progress_callback(0, 0, "Loading Wan 2.2 TI2V-5B (8 GB low-VRAM offload)...")

        _install_ftfy_shim_if_missing()
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
        _install_ftfy_shim_if_missing()

        vae = AutoencoderKLWan.from_pretrained(
            str(self.local_dir),
            subfolder="vae",
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        pipe = WanImageToVideoPipeline.from_pretrained(
            str(self.local_dir),
            vae=vae,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        self._configure_low_vram(pipe)
        self._pipe_i2v = pipe

        if progress_callback:
            progress_callback(1, 1, "Wan 2.2 TI2V-5B ready.")

    def _get_t2v_pipe(self) -> Any:
        if self._pipe_t2v is None:
            assert self._pipe_i2v is not None
            _install_ftfy_shim_if_missing()
            from diffusers import WanPipeline
            _install_ftfy_shim_if_missing()

            self._pipe_t2v = WanPipeline.from_pipe(self._pipe_i2v)
        return self._pipe_t2v

    def unload(self) -> None:
        self._pipe_t2v = None
        if self._pipe_i2v is not None:
            del self._pipe_i2v
            self._pipe_i2v = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(
        self,
        request: VideoGenRequest,
        progress_callback: VideoProgressCallback | None = None,
    ) -> VideoGenResult:
        if not self.is_loaded:
            self.load(progress_callback=progress_callback)

        assert self._pipe_i2v is not None

        prompt = request.prompt.strip()
        if not prompt:
            raise ValueError("Please enter a video motion prompt.")

        seed = request.seed if request.seed is not None else random.randint(0, 2**31 - 1)
        generator = torch.Generator(device="cpu").manual_seed(seed)

        # Wan requires dimensions divisible by 32 and frame count == 4k + 1
        width = max(256, (int(request.width) // 32) * 32)
        height = max(256, (int(request.height) // 32) * 32)
        num_frames = max(9, ((int(request.num_frames) - 1) // 4) * 4 + 1)
        total_steps = max(1, int(request.num_inference_steps))

        def _on_step_end(_pipe: Any, step: int, _timestep: Any, callback_kwargs: dict) -> dict:
            if progress_callback:
                if step + 1 >= total_steps:
                    progress_callback(total_steps, total_steps, "Decoding 3D video frames (VAE)...")
                else:
                    progress_callback(step + 1, total_steps, f"Denoising video frames ({step + 1}/{total_steps})...")
            return callback_kwargs

        if progress_callback:
            mode_label = (
                "Start + End Frame I2V"
                if (request.start_image is not None and request.end_image is not None)
                else ("Image-to-Video" if request.start_image is not None else "Text-to-Video")
            )
            progress_callback(0, total_steps, f"Encoding prompt ({mode_label})...")

        common_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": request.negative_prompt,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_inference_steps": total_steps,
            "guidance_scale": float(request.guidance_scale),
            "generator": generator,
            "callback_on_step_end": _on_step_end,
        }

        with torch.inference_mode():
            if request.start_image is not None:
                start_img = _fit_image_to_dims(request.start_image, width, height)
                common_kwargs["image"] = start_img
                if request.end_image is not None:
                    common_kwargs["last_image"] = _fit_image_to_dims(request.end_image, width, height)
                output = self._pipe_i2v(**common_kwargs)
            else:
                t2v_pipe = self._get_t2v_pipe()
                output = t2v_pipe(**common_kwargs)

        raw_frames = output.frames[0]
        pil_frames: list[Image.Image] = []
        for f in raw_frames:
            if isinstance(f, Image.Image):
                pil_frames.append(f.convert("RGB"))
            else:
                arr = np.asarray(f)
                if arr.dtype != np.uint8:
                    arr = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
                pil_frames.append(Image.fromarray(arr, mode="RGB"))

        if progress_callback:
            progress_callback(total_steps, total_steps, "Encoding MP4 video...")

        staging_dir = Path(tempfile.mkdtemp(prefix="airtestry_vid_"))
        _STAGING_DIRS.append(staging_dir)
        mp4_path = _save_frames_to_mp4(pil_frames, staging_dir / "wan22_video.mp4", fps=request.fps)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return VideoGenResult(
            frames=pil_frames,
            fps=request.fps,
            prompt=prompt,
            seed=seed,
            model_id=self.model_id,
            mp4_path=mp4_path,
            metadata={
                "width": width,
                "height": height,
                "steps": total_steps,
                "has_start_frame": request.start_image is not None,
                "has_end_frame": request.end_image is not None,
            },
        )

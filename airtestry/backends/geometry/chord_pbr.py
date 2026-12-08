"""Ubisoft CHORD single-image to PBR material maps backend (BaseColor, Normal, Roughness, Metallic, Height)."""

from __future__ import annotations

import atexit
import gc
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from airtestry.backends.geometry.base import (
    BaseGeometryModel,
    GeometryRequest,
    GeometryResult,
)
from airtestry.backends.geometry.registry import GeometryRegistry
from airtestry.backends.imagediffusion.base import (
    ProgressCallback,
    StatusCallback,
    capture_tqdm_progress,
)
from airtestry.core.paths import PREVIEW_MESHES_DIR, PROJECT_ROOT

SUPPORTED_PREVIEW_MESH_EXTS = {".glb", ".gltf", ".obj", ".ply", ".stl"}

_STAGING_DIRS: list[Path] = []


def _cleanup_staging_dirs() -> None:
    for path in _STAGING_DIRS:
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup_staging_dirs)


def _normal_to_height(normal_pil: Image.Image) -> Image.Image:
    """Fast Frankot-Chellappa Poisson FFT integration from tangent-space normal map to height map."""
    n = np.asarray(normal_pil.convert("RGB"), dtype=np.float32) / 255.0
    nx = n[..., 0] * 2.0 - 1.0
    ny = n[..., 1] * 2.0 - 1.0
    nz = np.clip(n[..., 2] * 2.0 - 1.0, 0.15, 1.0)

    gx = -nx / nz
    gy = -ny / nz

    h, w = gx.shape
    fx = np.fft.fftfreq(w)[None, :]
    fy = np.fft.fftfreq(h)[:, None]
    denom = (2.0 * np.pi) ** 2 * (fx * fx + fy * fy)
    denom[0, 0] = 1.0

    Gx = np.fft.fft2(gx)
    Gy = np.fft.fft2(gy)
    Z = (-1j * 2.0 * np.pi * fx * Gx - 1j * 2.0 * np.pi * fy * Gy) / denom
    Z[0, 0] = 0.0
    height = np.real(np.fft.ifft2(Z)).astype(np.float32)

    lo, hi = float(np.percentile(height, 1.0)), float(np.percentile(height, 99.0))
    if hi - lo > 1e-6:
        height = np.clip((height - lo) / (hi - lo), 0.0, 1.0)
    else:
        height = np.full_like(height, 0.5)
    return Image.fromarray((height * 255.0).round().astype(np.uint8), mode="L")


def _build_uv_preview_mesh(
    shape: str,
    uv_repeat: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a clean UV-mapped 3D preview primitive ('sphere', 'plane', or 'cube')."""
    rep = max(0.5, float(uv_repeat))
    if shape == "plane":
        # Horizontal XZ ground plane facing +Y (CCW winding from above)
        verts = np.array(
            [
                [-0.85, 0.0, 0.85],
                [0.85, 0.0, 0.85],
                [0.85, 0.0, -0.85],
                [-0.85, 0.0, -0.85],
            ],
            dtype=np.float32,
        )
        norms = np.array([[0.0, 1.0, 0.0]] * 4, dtype=np.float32)
        uvs = np.array([[0.0, 0.0], [rep, 0.0], [rep, rep], [0.0, rep]], dtype=np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
        return verts, norms, uvs, faces

    if shape == "cube":
        s = 0.62
        face_defs = [
            ((0, 0, 1), [(-s, -s, s), (s, -s, s), (s, s, s), (-s, s, s)]),
            ((0, 0, -1), [(s, -s, -s), (-s, -s, -s), (-s, s, -s), (s, s, -s)]),
            ((1, 0, 0), [(s, -s, s), (s, -s, -s), (s, s, -s), (s, s, s)]),
            ((-1, 0, 0), [(-s, -s, -s), (-s, -s, s), (-s, s, s), (-s, s, -s)]),
            ((0, 1, 0), [(-s, s, s), (s, s, s), (s, s, -s), (-s, s, -s)]),
            ((0, -1, 0), [(-s, -s, -s), (s, -s, -s), (s, -s, s), (-s, -s, s)]),
        ]
        verts_l, norms_l, uvs_l, faces_l = [], [], [], []
        for idx, (nrm, corners) in enumerate(face_defs):
            base = idx * 4
            verts_l.extend(corners)
            norms_l.extend([nrm] * 4)
            uvs_l.extend([(0.0, 0.0), (rep, 0.0), (rep, rep), (0.0, rep)])
            faces_l.append((base, base + 1, base + 2))
            faces_l.append((base, base + 2, base + 3))
        return (
            np.asarray(verts_l, dtype=np.float32),
            np.asarray(norms_l, dtype=np.float32),
            np.asarray(uvs_l, dtype=np.float32),
            np.asarray(faces_l, dtype=np.uint32),
        )

    # Default: smooth UV shader-ball sphere (48x32)
    rings, sectors = 36, 56
    radius = 0.78
    verts_l = []
    norms_l = []
    uvs_l = []
    for r in range(rings + 1):
        v = r / rings
        phi = v * math.pi
        for s_idx in range(sectors + 1):
            u = s_idx / sectors
            theta = u * 2.0 * math.pi
            nx = math.sin(phi) * math.cos(theta)
            ny = math.cos(phi)
            nz = math.sin(phi) * math.sin(theta)
            verts_l.append((radius * nx, radius * ny, radius * nz))
            norms_l.append((nx, ny, nz))
            uvs_l.append((u * 2.0 * rep, (1.0 - v) * rep))

    faces_l = []
    stride = sectors + 1
    for r in range(rings):
        for s_idx in range(sectors):
            a = r * stride + s_idx
            b = a + stride
            # Outward CCW winding so gl_FrontFacing is True on the exterior of the sphere
            faces_l.append((a, a + 1, b))
            faces_l.append((a + 1, b + 1, b))

    return (
        np.asarray(verts_l, dtype=np.float32),
        np.asarray(norms_l, dtype=np.float32),
        np.asarray(uvs_l, dtype=np.float32),
        np.asarray(faces_l, dtype=np.uint32),
    )


def _edge_flow_blend_array(arr: np.ndarray, border_frac: float = 0.22) -> np.ndarray:
    """Make a (H, W[, C]) float32 array tile seamlessly with crisp center and smooth border flow.

    Uses a half-offset cross-fade concentrated on the outer border band (leaving the interior
    sharp) plus local variance preservation so blended seams don't lose contrast.
    """
    h, w = arr.shape[:2]

    def _axis_weight(n: int) -> np.ndarray:
        t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
        dist_edge = np.minimum(t, 1.0 - t)  # 0 at borders, 0.5 at center
        u = np.clip(dist_edge / max(border_frac, 1e-3), 0.0, 1.0)
        # Smoothstep cosine ramp: 0 at edge, 1 inside interior
        return 0.5 - 0.5 * np.cos(np.pi * u)

    wy = _axis_weight(h)
    wx = _axis_weight(w)
    w_a = wy[:, None] * wx[None, :]
    w_b = np.roll(np.roll(w_a, h // 2, axis=0), w // 2, axis=1)
    alpha = w_a / np.maximum(w_a + w_b, 1e-6)

    shifted = np.roll(np.roll(arr, h // 2, axis=0), w // 2, axis=1)
    if arr.ndim == 3:
        alpha_b = alpha[:, :, None]
        mean = arr.mean(axis=(0, 1), keepdims=True)
    else:
        alpha_b = alpha
        mean = arr.mean()

    # Variance-preserving blend prevents muddy/flat contrast inside the cross-fade seam
    var_scale = 1.0 / np.sqrt(np.maximum(alpha_b * alpha_b + (1.0 - alpha_b) ** 2, 0.25))
    blended = mean + ((arr - mean) * alpha_b + (shifted - mean) * (1.0 - alpha_b)) * np.minimum(var_scale, 1.35)
    return blended


def _mirror_tile_array(arr: np.ndarray, is_normal: bool = False) -> np.ndarray:
    """Create a 100% continuous mirror-tiled texture resized back to original resolution."""
    h, w = arr.shape[:2]
    # Half-resolution quadrants mirrored along X and Y so opposite borders match identically
    q_h, q_w = max(1, h // 2), max(1, w // 2)
    pil_mode = "RGB" if arr.ndim == 3 else "L"
    q = np.asarray(
        Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode=pil_mode).resize(
            (q_w, q_h), Image.Resampling.LANCZOS
        ),
        dtype=np.float32,
    ) / 255.0

    q_fx = q[:, ::-1].copy()
    q_fy = q[::-1, :].copy()
    q_fxy = q[::-1, ::-1].copy()

    if is_normal and arr.ndim == 3:
        # Flip tangent-space X/Y normal channels on mirrored quadrants so lighting stays physically valid
        q_fx[..., 0] = 1.0 - q_fx[..., 0]
        q_fy[..., 1] = 1.0 - q_fy[..., 1]
        q_fxy[..., 0] = 1.0 - q_fxy[..., 0]
        q_fxy[..., 1] = 1.0 - q_fxy[..., 1]

    top = np.concatenate([q, q_fx], axis=1)
    bot = np.concatenate([q_fy, q_fxy], axis=1)
    tiled = np.concatenate([top, bot], axis=0)
    if tiled.shape[:2] != (h, w):
        tiled = np.asarray(
            Image.fromarray((np.clip(tiled, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode=pil_mode).resize(
                (w, h), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        ) / 255.0
    return tiled


def make_seamless_pbr_maps(
    pbr_maps: dict[str, Image.Image],
    mode: str = "edge_flow",
    border_frac: float = 0.22,
) -> dict[str, Image.Image]:
    """Make all CHORD PBR maps seamlessly tileable in lockstep (re-normalizing normals & height)."""
    if mode not in ("edge_flow", "mirror"):
        return dict(pbr_maps)

    bf = max(0.03, min(0.49, float(border_frac)))
    out: dict[str, Image.Image] = {}

    for key in ("basecolor", "roughness", "metalness"):
        if key not in pbr_maps:
            continue
        img = pbr_maps[key]
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if mode == "mirror":
            blended = _mirror_tile_array(arr, is_normal=False)
        else:
            blended = _edge_flow_blend_array(arr, border_frac=bf)
        blended = np.clip(blended, 0.0, 1.0)
        out[key] = Image.fromarray((blended * 255.0).round().astype(np.uint8), mode=img.mode)

    if "normal" in pbr_maps:
        n_arr = np.asarray(pbr_maps["normal"].convert("RGB"), dtype=np.float32) / 255.0
        if mode == "mirror":
            n_unit = _mirror_tile_array(n_arr, is_normal=True)
            n_vec = n_unit * 2.0 - 1.0
        else:
            n_vec = _edge_flow_blend_array(n_arr * 2.0 - 1.0, border_frac=bf)
        n_len = np.maximum(np.linalg.norm(n_vec, axis=-1, keepdims=True), 1e-6)
        n_unit = np.clip((n_vec / n_len) * 0.5 + 0.5, 0.0, 1.0)
        out["normal"] = Image.fromarray((n_unit * 255.0).round().astype(np.uint8), mode="RGB")
        # Re-integrate Height from the seamless normal map so displacement is also 100% tileable
        out["height"] = _normal_to_height(out["normal"])
    elif "height" in pbr_maps:
        h_arr = np.asarray(pbr_maps["height"].convert("L"), dtype=np.float32) / 255.0
        h_blend = _mirror_tile_array(h_arr) if mode == "mirror" else _edge_flow_blend_array(h_arr)
        out["height"] = Image.fromarray((np.clip(h_blend, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L")

    return out


def list_custom_preview_meshes() -> list[Path]:
    """Return sorted list of custom 3D preview meshes inside assets/preview_meshes/."""
    PREVIEW_MESHES_DIR.mkdir(parents=True, exist_ok=True)
    files = [
        p
        for p in PREVIEW_MESHES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_PREVIEW_MESH_EXTS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def _box_project_uvs(verts: np.ndarray, norms: np.ndarray, uv_repeat: float = 1.0) -> np.ndarray:
    """Fallback triplanar/box UV projection for custom meshes that have no UV coordinates."""
    vmin = verts.min(axis=0)
    extent = max(float((verts.max(axis=0) - vmin).max()), 1e-5)
    p = (verts - vmin) / extent
    abs_n = np.abs(norms)
    dom = np.argmax(abs_n, axis=1)  # 0=X, 1=Y, 2=Z
    uvs = np.empty((len(verts), 2), dtype=np.float32)
    m0 = dom == 0
    m1 = dom == 1
    m2 = dom == 2
    uvs[m0, 0], uvs[m0, 1] = p[m0, 2], p[m0, 1]
    uvs[m1, 0], uvs[m1, 1] = p[m1, 0], p[m1, 2]
    uvs[m2, 0], uvs[m2, 1] = p[m2, 0], p[m2, 1]
    return np.ascontiguousarray(uvs * float(uv_repeat), dtype=np.float32)


def _load_custom_preview_mesh(
    mesh_path: Path,
    uv_repeat: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load any .glb/.gltf/.obj/.ply/.stl mesh for live CHORD PBR preview."""
    import trimesh

    loaded = trimesh.load(str(mesh_path))
    if isinstance(loaded, trimesh.Scene):
        mesh = loaded.to_geometry()
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise RuntimeError(f"Unsupported 3D mesh format in {mesh_path.name}")

    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise RuntimeError(f"No triangle geometry found in {mesh_path.name}")

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    norms = np.asarray(mesh.vertex_normals, dtype=np.float32)
    if len(norms) != len(verts):
        norms = np.zeros_like(verts, dtype=np.float32)

    rep = max(1.0, float(uv_repeat))
    raw_uv = getattr(mesh.visual, "uv", None)
    if raw_uv is not None and len(raw_uv) == len(verts):
        uvs = np.ascontiguousarray(np.asarray(raw_uv[:, :2], dtype=np.float32) * rep, dtype=np.float32)
    else:
        uvs = _box_project_uvs(verts, norms, uv_repeat=rep)
    return verts, norms, uvs, faces


def build_pbr_preview_bundle(
    pbr_maps: dict[str, Image.Image],
    shape: str = "sphere",
    uv_repeat: float = 1.0,
    glb_path: Path | None = None,
    custom_mesh_path: Path | None = None,
    export_glb: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Image.Image, Image.Image, Image.Image | None, Path | None]:
    """Build UV-mapped preview mesh, packed glTF MR texture, and optional staged PBR GLB from PBR maps."""
    basecolor = pbr_maps["basecolor"].convert("RGB")
    roughness_l = pbr_maps.get("roughness", Image.new("L", basecolor.size, 180)).convert("L")
    metallic_l = pbr_maps.get("metalness", Image.new("L", basecolor.size, 0)).convert("L")
    normal_rgb = pbr_maps.get("normal")
    if normal_rgb is not None:
        normal_rgb = normal_rgb.convert("RGB")

    r_ch = Image.new("L", basecolor.size, 255)
    mr_image = Image.merge("RGB", (r_ch, roughness_l, metallic_l))
    if shape == "other" and custom_mesh_path is not None and custom_mesh_path.is_file():
        verts, norms, uvs, faces = _load_custom_preview_mesh(custom_mesh_path, uv_repeat=uv_repeat)
    else:
        verts, norms, uvs, faces = _build_uv_preview_mesh(shape, uv_repeat=uv_repeat)

    out_glb: Path | None = None
    if export_glb:
        out_glb = glb_path
        try:
            import trimesh

            if out_glb is None:
                staging_dir = Path(tempfile.mkdtemp(prefix="airtestry_chord_"))
                _STAGING_DIRS.append(staging_dir)
                out_glb = staging_dir / "chord_material.glb"

            mat = trimesh.visual.material.PBRMaterial(
                name="CHORD_Material",
                baseColorTexture=basecolor,
                metallicRoughnessTexture=mr_image,
                normalTexture=normal_rgb,
                metallicFactor=1.0,
                roughnessFactor=1.0,
            )
            visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
            mesh = trimesh.Trimesh(
                vertices=verts,
                faces=faces,
                vertex_normals=norms,
                visual=visual,
                process=False,
            )
            mesh.export(str(out_glb))
        except Exception:  # noqa: BLE001
            out_glb = None

    return verts, norms, uvs, faces, basecolor, mr_image, normal_rgb, out_glb


@GeometryRegistry.register
class ChordPBRModel(BaseGeometryModel):
    """Ubisoft CHORD v1 — single-image to PBR material maps (BaseColor, Normal, Roughness, Metalness, Height)."""

    model_id = "chord_pbr"
    display_name = "Ubisoft CHORD (Image → PBR)"
    repo_id = "Ubisoft/ubisoft-laforge-chord"
    local_subdir = "chord"
    description = "Decompose a texture or material image into full PBR maps (BaseColor, Normal, Roughness, Metallic, Height)."
    model_order = 30

    supports_depth_normal_maps = False
    supports_trellis_options = False
    supports_pbr_maps = True
    action_label = "Generate PBR Material"

    _SD21_CONFIG_REPO = "sd2-community/stable-diffusion-2-1-base"
    _VENDOR_DIR = PROJECT_ROOT / "third_party" / "chord"

    def __init__(self) -> None:
        self._model: Any = None
        self._device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def checkpoint_path(self) -> Path:
        return self.local_dir / "chord_v1.safetensors"

    def sd21_config_dir(self) -> Path:
        return self.local_dir / "sd21_config"

    def is_downloaded(self) -> bool:
        p = self.checkpoint_path()
        return p.is_file() and p.stat().st_size > 0

    def is_loaded(self) -> bool:
        return self._model is not None

    def _ensure_sd21_configs(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> Path:
        """Write exact SD 2.1 architecture JSON configs + local CLIP tokenizer for 100% offline loading."""
        import json
        from airtestry.core.paths import IMAGE_DIFFUSION_MODELS_DIR

        cfg_dir = self.sd21_config_dir()

        # 1. Architecture JSONs (100% self-contained, zero network needed)
        configs: dict[str, dict[str, Any]] = {
            "unet/config.json": {
                "_class_name": "UNet2DConditionModel",
                "act_fn": "silu",
                "attention_head_dim": [5, 10, 20, 20],
                "block_out_channels": [320, 640, 1280, 1280],
                "center_input_sample": False,
                "cross_attention_dim": 1024,
                "down_block_types": [
                    "CrossAttnDownBlock2D",
                    "CrossAttnDownBlock2D",
                    "CrossAttnDownBlock2D",
                    "DownBlock2D",
                ],
                "downsample_padding": 1,
                "dual_cross_attention": False,
                "flip_sin_to_cos": True,
                "freq_shift": 0,
                "in_channels": 4,
                "layers_per_block": 2,
                "mid_block_scale_factor": 1,
                "norm_eps": 1e-05,
                "norm_num_groups": 32,
                "num_class_embeds": None,
                "only_cross_attention": False,
                "out_channels": 4,
                "sample_size": 64,
                "up_block_types": [
                    "UpBlock2D",
                    "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D",
                ],
                "upcast_attention": False,
                "use_linear_projection": True,
            },
            "vae/config.json": {
                "_class_name": "AutoencoderKL",
                "act_fn": "silu",
                "block_out_channels": [128, 256, 512, 512],
                "down_block_types": [
                    "DownEncoderBlock2D",
                    "DownEncoderBlock2D",
                    "DownEncoderBlock2D",
                    "DownEncoderBlock2D",
                ],
                "in_channels": 3,
                "latent_channels": 4,
                "layers_per_block": 2,
                "norm_num_groups": 32,
                "out_channels": 3,
                "sample_size": 512,
                "scaling_factor": 0.18215,
                "up_block_types": [
                    "UpDecoderBlock2D",
                    "UpDecoderBlock2D",
                    "UpDecoderBlock2D",
                    "UpDecoderBlock2D",
                ],
            },
            "text_encoder/config.json": {
                "architectures": ["CLIPTextModel"],
                "attention_dropout": 0.0,
                "bos_token_id": 0,
                "dropout": 0.0,
                "eos_token_id": 2,
                "hidden_act": "gelu",
                "hidden_size": 1024,
                "initializer_factor": 1.0,
                "initializer_range": 0.02,
                "intermediate_size": 4096,
                "layer_norm_eps": 1e-05,
                "max_position_embeddings": 77,
                "model_type": "clip_text_model",
                "num_attention_heads": 16,
                "num_hidden_layers": 23,
                "pad_token_id": 1,
                "projection_dim": 512,
                "vocab_size": 49408,
            },
            "scheduler/scheduler_config.json": {
                "_class_name": "DDIMScheduler",
                "beta_end": 0.012,
                "beta_schedule": "scaled_linear",
                "beta_start": 0.00085,
                "clip_sample": False,
                "num_train_timesteps": 1000,
                "prediction_type": "v_prediction",
                "rescale_betas_zero_snr": True,
                "set_alpha_to_one": False,
                "steps_offset": 1,
                "timestep_spacing": "trailing",
                "trained_betas": None,
            },
        }
        for rel_path, payload in configs.items():
            target = cfg_dir / rel_path
            if not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        # 2. Standard 49408-token OpenAI CLIP BPE tokenizer (copy from local SDXL Turbo if present, else fetch)
        tok_dir = cfg_dir / "tokenizer"
        if not (tok_dir / "vocab.json").is_file() or not (tok_dir / "merges.txt").is_file():
            tok_dir.mkdir(parents=True, exist_ok=True)
            copied = False
            for local_cand in (
                IMAGE_DIFFUSION_MODELS_DIR / "sdxl-turbo" / "tokenizer_2",
                IMAGE_DIFFUSION_MODELS_DIR / "sdxl-turbo" / "tokenizer",
            ):
                if (local_cand / "vocab.json").is_file() and (local_cand / "merges.txt").is_file():
                    for fname in ("vocab.json", "merges.txt", "tokenizer_config.json", "special_tokens_map.json"):
                        src_f = local_cand / fname
                        if src_f.is_file():
                            shutil.copy2(src_f, tok_dir / fname)
                    copied = True
                    break

            if not copied:
                if status_cb:
                    status_cb("Downloading SD 2.1 CLIP tokenizer (~1.4 MB)...")
                from huggingface_hub import snapshot_download

                with capture_tqdm_progress(progress_cb):
                    snapshot_download(
                        repo_id=self._SD21_CONFIG_REPO,
                        local_dir=str(cfg_dir),
                        allow_patterns=["tokenizer/*"],
                    )
        return cfg_dir

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        if self._model is not None:
            return

        if not self.is_downloaded():
            raise FileNotFoundError(
                "Ubisoft CHORD weights (chord_v1.safetensors) are not installed.\n"
                "Open the Models tab -> 3D GEN -> Ubisoft CHORD (Image → PBR) to download and import it."
            )

        if not (self._VENDOR_DIR / "chord").is_dir():
            raise RuntimeError(f"CHORD source code not found at {self._VENDOR_DIR}.")

        vendor_str = str(self._VENDOR_DIR)
        if vendor_str not in sys.path:
            sys.path.insert(0, vendor_str)

        sd21_dir = self._ensure_sd21_configs(status_cb=status_cb, progress_cb=progress_cb)

        if status_cb:
            status_cb("Loading Ubisoft CHORD v1 onto GPU...")
        if progress_cb:
            progress_cb(0, 0, "Loading Ubisoft CHORD v1...")

        from omegaconf import OmegaConf

        from chord import ChordModel
        from chord.io import load_torch_file

        config = OmegaConf.load(self._VENDOR_DIR / "config" / "chord.yaml")
        config.model.stable_diffusion.hf_key = str(sd21_dir)

        model = ChordModel(config)
        state_dict = load_torch_file(str(self.checkpoint_path()), device=torch.device("cpu"))
        # transformers 5.x flattened CLIPTextModel's inner `text_model.` prefix
        if not hasattr(model.model.sd.text_encoder, "text_model"):
            state_dict = {
                k.replace("model.sd.text_encoder.text_model.", "model.sd.text_encoder.", 1): v
                for k, v in state_dict.items()
            }
        model.load_state_dict(state_dict)
        del state_dict
        model.eval()
        if self._device.type == "cuda":
            # Keep Flash/SDPA active (do NOT enable_attention_slicing, which disables SDPA
            # and materializes 16384x16384 attention matrices at 1024x1024).
            model.to(device=self._device, dtype=torch.bfloat16)
            try:
                model.model.sd.vae.enable_tiling()
            except Exception:  # noqa: BLE001
                pass
        else:
            model.to(self._device)
        self._model = model

        if status_cb:
            status_cb("Ubisoft CHORD v1 ready.")

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def infer(
        self,
        request: GeometryRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GeometryResult:
        if not self.is_loaded():
            self.load(status_cb=status_cb, progress_cb=progress_cb)

        assert self._model is not None
        from torchvision.transforms import v2

        from chord.io import create_img

        if status_cb:
            status_cb("Estimating PBR maps (BaseColor, Normal, Roughness, Metalness)...")
        if progress_cb:
            progress_cb(1, 3, "Running CHORD decomposition...")

        src_rgb = request.image.convert("RGB")
        ori_w, ori_h = src_rgb.size
        img_arr = np.asarray(src_rgb, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1).to(self._device)
        x = v2.Resize(size=(1024, 1024), antialias=True)(img_tensor).unsqueeze(0)

        with torch.no_grad():
            if self._device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    output = self._model(x)
            else:
                output = self._model(x)

        if progress_cb:
            progress_cb(2, 3, "Generating Height map & 3D PBR material preview...")

        # Determine target output resolution
        if request.pbr_resolution > 0:
            target_w = target_h = int(request.pbr_resolution)
        else:
            target_w, target_h = ori_w, ori_h

        pbr_maps: dict[str, Image.Image] = {}
        for key in ("basecolor", "normal", "roughness", "metalness"):
            if key not in output:
                continue
            tensor = output[key].detach().float().cpu().clamp(0.0, 1.0)
            pil_map = create_img(tensor)
            if pil_map.size != (target_w, target_h):
                pil_map = pil_map.resize((target_w, target_h), Image.Resampling.LANCZOS)
            pbr_maps[key] = pil_map

        # Compute Height / Displacement from Normal map
        if "normal" in pbr_maps:
            pbr_maps["height"] = _normal_to_height(pbr_maps["normal"])

        if "basecolor" not in pbr_maps:
            pbr_maps["basecolor"] = src_rgb

        verts, norms, uvs, faces, basecolor, mr_image, normal_rgb, glb_path = build_pbr_preview_bundle(
            pbr_maps=pbr_maps,
            shape=request.pbr_preview_shape,
            uv_repeat=1.0,
        )
        colors = np.ones((len(verts), 3), dtype=np.float32)

        if progress_cb:
            progress_cb(3, 3, "CHORD PBR material ready.")

        return GeometryResult(
            vertices=verts,
            colors=colors,
            normals=norms,
            faces=faces,
            normal_preview=normal_rgb,
            uvs=uvs,
            texture_image=basecolor,
            metallic_roughness_image=mr_image,
            glb_path=glb_path,
            pbr_maps=pbr_maps,
        )

"""8 GB VRAM-safe UltraTex 2K multi-view PBR texture baker for TRELLIS.2 3D meshes.

Runs as an optional Stage-2 texture upgrade right after TRELLIS.2 generates a UV-mapped
.glb mesh:
1. Renders 6 canonical orthographic G-buffers (world position + camera-space normals).
2. Runs Qwen3-8B prompt encoding on CPU, then FLUX.2-Klein-Base-9B + UltraTex LoRAs
   (Albedo + optional Metallic/Roughness) with block-level CPU offloading (< 6 GB VRAM)
   and UltraTex's Foreground-Aware VAE decoder.
3. Projects the 6 generated views onto the mesh's UV atlas with normal-angle weighting
   and seam dilation, writing a fresh 2K PBR .glb and releasing all RAM & VRAM.
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image
import torch

from airtestry.backends.imagediffusion.base import ProgressCallback, StatusCallback
from airtestry.core.cancellation import cancel_controller
from airtestry.core.paths import GEOMETRY_MODELS_DIR, PROJECT_ROOT

ULTRATEX_VENDOR_DIR: Path = PROJECT_ROOT / "third_party" / "UltraTex"
ULTRATEX_MODELS_DIR: Path = GEOMETRY_MODELS_DIR / "ultratex"


def ultratex_missing_components() -> list[str]:
    """Return list of missing UltraTex checkpoint components under models/_geometry/ultratex/."""
    missing: list[str] = []
    if not (ULTRATEX_MODELS_DIR / "flux2" / "lora" / "dit_lora.safetensors").is_file():
        missing.append("UltraTex Albedo LoRA (flux2/lora/dit_lora.safetensors)")
    if not (ULTRATEX_MODELS_DIR / "flux2" / "decoder.pt").is_file():
        missing.append("UltraTex FG-Aware Decoder (flux2/decoder.pt)")
    if not (ULTRATEX_MODELS_DIR / "base" / "flux2" / "flux-2-klein-base-9b.safetensors").is_file():
        missing.append("FLUX.2-Klein-Base-9B (base/flux2/flux-2-klein-base-9b.safetensors)")
    if not (ULTRATEX_MODELS_DIR / "base" / "flux2" / "ae.safetensors").is_file():
        missing.append("FLUX.2 AutoEncoder (base/flux2/ae.safetensors)")
    qwen_dir = ULTRATEX_MODELS_DIR / "base" / "flux2" / "qwen3-8b"
    if not (qwen_dir.is_dir() and any(qwen_dir.glob("*.safetensors"))):
        missing.append("Qwen3-8B Text Encoder (base/flux2/qwen3-8b/)")
    return missing


def is_ultratex_adapters_downloaded() -> bool:
    return (
        (ULTRATEX_MODELS_DIR / "flux2" / "lora" / "dit_lora.safetensors").is_file()
        and (ULTRATEX_MODELS_DIR / "flux2" / "decoder.pt").is_file()
    )


def is_ultratex_backbone_downloaded() -> bool:
    return (
        (ULTRATEX_MODELS_DIR / "base" / "flux2" / "flux-2-klein-base-9b.safetensors").is_file()
        and (ULTRATEX_MODELS_DIR / "base" / "flux2" / "ae.safetensors").is_file()
    )


def is_ultratex_qwen_downloaded() -> bool:
    qwen_dir = ULTRATEX_MODELS_DIR / "base" / "flux2" / "qwen3-8b"
    return qwen_dir.is_dir() and any(qwen_dir.glob("*.safetensors"))


def is_ultratex_ready() -> bool:
    return len(ultratex_missing_components()) == 0


def _ensure_sdpa_sparse_fallback() -> None:
    """Provide a pure-PyTorch SDPA fallback if Triton is unavailable on Windows."""
    try:
        import triton  # noqa: F401
        return
    except ImportError:
        pass

    import types
    import torch.nn.functional as F

    stub_kernel = types.ModuleType("ultratex.sparse_attention.kernel")

    class _SDPAAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, sparse_map, lut, real_topk, BLKQ, BLKK):
            return F.scaled_dot_product_attention(q, k, v)

    stub_kernel._attention = _SDPAAttention
    sys.modules["ultratex.sparse_attention.kernel"] = stub_kernel


def _orthographic_view_matrices() -> list[tuple[np.ndarray, np.ndarray]]:
    """Return 6 canonical orthographic camera (R_world_to_cam, view_dir_world) pairs.

    Order matches UltraTex's 2x3 atlas layout:
    row1 = [0: front, 1: right, 3: left], row2 = [2: back, 4: top, 5: bottom].
    """
    specs = [
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),    # 0: front (+Z)
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),    # 1: right (+X)
        (np.array([0.0, 0.0, -1.0]), np.array([0.0, 1.0, 0.0])),   # 2: back (-Z)
        (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),   # 3: left (-X)
        (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0])),   # 4: top (+Y)
        (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),   # 5: bottom (-Y)
    ]
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for eye_dir, up_hint in specs:
        z_cam = eye_dir / np.linalg.norm(eye_dir)  # camera looks along -z_cam
        x_cam = np.cross(up_hint, z_cam)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        R = np.stack([x_cam, y_cam, z_cam], axis=0).astype(np.float32)  # world -> cam
        out.append((R, z_cam.astype(np.float32)))
    return out


def _render_mesh_gbuffers(
    verts: np.ndarray,
    norms: np.ndarray,
    faces: np.ndarray,
    view_res: int = 512,
) -> tuple[list[Image.Image], list[Image.Image], np.ndarray, float]:
    """Rasterize 6 orthographic world-position & camera-normal views (RGBA) cleanly on CPU."""
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    extent = max(float((vmax - vmin).max()), 1e-4)
    # Normalize mesh into [-0.45, +0.45] cube (UltraTex canonical space)
    v_norm = ((verts - center) / extent * 0.90).astype(np.float32)

    views = _orthographic_view_matrices()
    pos_imgs: list[Image.Image] = []
    nrm_imgs: list[Image.Image] = []

    f = faces.astype(np.int32)
    tri_pos_world = (v_norm[f].mean(axis=1) + 0.5).clip(0.0, 1.0)  # (F, 3)

    for R, _vdir in views:
        v_cam = v_norm @ R.T  # (V, 3)
        n_cam = norms @ R.T
        n_cam /= np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-6)

        tri_cam = v_cam[f]  # (F, 3, 3)
        tri_z = tri_cam[:, :, 2].mean(axis=1)
        tri_nrm = (n_cam[f].mean(axis=1) * 0.5 + 0.5).clip(0.0, 1.0)

        # Painter's algorithm (back-to-front by camera Z) for clean crisp G-buffers
        order = np.argsort(tri_z)
        # Map [-0.5, +0.5] -> [0, view_res-1]
        px = np.round((tri_cam[:, :, 0] + 0.5) * (view_res - 1)).astype(np.int32)
        py = np.round((0.5 - tri_cam[:, :, 1]) * (view_res - 1)).astype(np.int32)
        polys = np.stack([px, py], axis=-1)

        pos_buf = np.zeros((view_res, view_res, 4), dtype=np.uint8)
        nrm_buf = np.zeros((view_res, view_res, 4), dtype=np.uint8)
        pos_u8 = (tri_pos_world * 255.0).round().astype(np.uint8)
        nrm_u8 = (tri_nrm * 255.0).round().astype(np.uint8)

        for idx in order:
            poly = polys[idx]
            pc = pos_u8[idx]
            nc = nrm_u8[idx]
            cv2.fillConvexPoly(pos_buf, poly, (int(pc[0]), int(pc[1]), int(pc[2]), 255))
            cv2.fillConvexPoly(nrm_buf, poly, (int(nc[0]), int(nc[1]), int(nc[2]), 255))

        pos_imgs.append(Image.fromarray(pos_buf, mode="RGBA"))
        nrm_imgs.append(Image.fromarray(nrm_buf, mode="RGBA"))

    return pos_imgs, nrm_imgs, center.astype(np.float32), extent


def _concat_atlas(views: list[Image.Image]) -> Image.Image:
    """Pack 6 RGBA views onto white background in UltraTex's 2x3 atlas [0,1,3 / 2,4,5]."""
    rgb_arrs: list[np.ndarray] = []
    for im in views:
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        rgb_arrs.append(np.asarray(bg, dtype=np.uint8))
    row1 = np.concatenate([rgb_arrs[0], rgb_arrs[1], rgb_arrs[3]], axis=1)
    row2 = np.concatenate([rgb_arrs[2], rgb_arrs[4], rgb_arrs[5]], axis=1)
    return Image.fromarray(np.concatenate([row1, row2], axis=0), mode="RGB")


def _split_atlas(atlas: Image.Image) -> list[Image.Image]:
    """Split UltraTex's 2x3 output atlas back into views [0, 1, 2, 3, 4, 5]."""
    w, h = atlas.size
    cw, ch = w // 3, h // 2
    v0 = atlas.crop((0, 0, cw, ch))
    v1 = atlas.crop((cw, 0, 2 * cw, ch))
    v3 = atlas.crop((2 * cw, 0, 3 * cw, ch))
    v2 = atlas.crop((0, ch, cw, 2 * ch))
    v4 = atlas.crop((cw, ch, 2 * cw, 2 * ch))
    v5 = atlas.crop((2 * cw, ch, 3 * cw, 2 * ch))
    return [v0, v1, v2, v3, v4, v5]


def _bake_views_to_uv(
    verts: np.ndarray,
    norms: np.ndarray,
    uvs: np.ndarray,
    faces: np.ndarray,
    views_rgb: list[Image.Image],
    center: np.ndarray,
    extent: float,
    tex_size: int = 2048,
) -> Image.Image:
    """Normal-weighted multi-view back-projection onto UV atlas + seamless border dilation."""
    v_norm = ((verts - center) / extent * 0.90).astype(np.float32)
    cam_views = _orthographic_view_matrices()
    view_arrs = [np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0 for im in views_rgb]
    vh, vw = view_arrs[0].shape[:2]

    # Rasterize world position & normal into UV space via fast OpenCV triangle fill
    uv_pos = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    uv_nrm = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    uv_mask = np.zeros((tex_size, tex_size), dtype=np.uint8)

    f = faces.astype(np.int32)
    tri_uv = uvs[f]  # (F, 3, 2)
    ux = np.clip(np.round(tri_uv[:, :, 0] * (tex_size - 1)), 0, tex_size - 1).astype(np.int32)
    uy = np.clip(np.round((1.0 - tri_uv[:, :, 1]) * (tex_size - 1)), 0, tex_size - 1).astype(np.int32)
    uv_polys = np.stack([ux, uy], axis=-1)

    tri_p = v_norm[f].mean(axis=1)
    tri_n = norms[f].mean(axis=1)
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=-1, keepdims=True), 1e-6)

    for idx in range(len(f)):
        poly = uv_polys[idx]
        p = tri_p[idx]
        n = tri_n[idx]
        cv2.fillConvexPoly(uv_pos, poly, (float(p[0]), float(p[1]), float(p[2])))
        cv2.fillConvexPoly(uv_nrm, poly, (float(n[0]), float(n[1]), float(n[2])))
        cv2.fillConvexPoly(uv_mask, poly, 255)

    valid = uv_mask > 0
    acc_rgb = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    acc_w = np.zeros((tex_size, tex_size, 1), dtype=np.float32)

    pts_v = uv_pos[valid]  # (K, 3)
    nrm_v = uv_nrm[valid]  # (K, 3)

    for (R, view_dir), v_img in zip(cam_views, view_arrs):
        cos_ang = np.clip(pts_v @ view_dir * 0.0 + nrm_v @ view_dir, 0.0, 1.0)
        weight = (cos_ang ** 4)[:, None]
        p_cam = pts_v @ R.T
        sx = np.clip(np.round((p_cam[:, 0] + 0.5) * (vw - 1)), 0, vw - 1).astype(np.int32)
        sy = np.clip(np.round((0.5 - p_cam[:, 1]) * (vh - 1)), 0, vh - 1).astype(np.int32)
        sampled = v_img[sy, sx]
        acc_rgb[valid] += sampled * weight
        acc_w[valid] += weight

    # Normalize & dilate seams cleanly via nearest-valid EDT
    filled = valid & (acc_w[..., 0] > 1e-5)
    out = np.zeros((tex_size, tex_size, 3), dtype=np.float32)
    out[filled] = acc_rgb[filled] / acc_w[filled]
    if np.any(filled) and not np.all(filled):
        from scipy.ndimage import distance_transform_edt

        _, nearest = distance_transform_edt(~filled, return_indices=True)
        out[~filled] = out[nearest[0][~filled], nearest[1][~filled]]

    return Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")


def _run_ultratex_diffusion(
    pos_atlas: Image.Image,
    nrm_atlas: Image.Image,
    ref_image: Image.Image,
    lora_path: Path,
    decoder_ckpt: Path,
    task: str = "albedo",
    num_steps: int = 12,
    status_cb: StatusCallback | None = None,
    progress_cb: ProgressCallback | None = None,
) -> Image.Image:
    """Run UltraTex FLUX.2-Klein-Base-9B + LoRA + FG-Aware Decoder in 8 GB Low-VRAM mode."""
    if not ULTRATEX_VENDOR_DIR.is_dir():
        raise RuntimeError(
            f"UltraTex source repository not found at {ULTRATEX_VENDOR_DIR}. "
            "Clone https://github.com/yiboz2001/UltraTex into third_party/UltraTex."
        )

    vendor_str = str(ULTRATEX_VENDOR_DIR)
    if vendor_str not in sys.path:
        sys.path.insert(0, vendor_str)

    _ensure_sdpa_sparse_fallback()

    # Point UltraTex env vars to Airtestry's local models/_geometry/ultratex/ directory
    os.environ["KLEIN_9B_BASE_MODEL_PATH"] = str(
        ULTRATEX_MODELS_DIR / "base" / "flux2" / "flux-2-klein-base-9b.safetensors"
    )
    os.environ["AE_MODEL_PATH"] = str(ULTRATEX_MODELS_DIR / "base" / "flux2" / "ae.safetensors")
    os.environ["QWEN3_8B_PATH"] = str(ULTRATEX_MODELS_DIR / "base" / "flux2" / "qwen3-8b")

    from accelerate import PartialState
    from diffusers.hooks import apply_group_offloading
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from ultratex.backbones.flux2.model import configure_sparse_attention
    from ultratex.backbones.flux2.sampling import batched_prc_img, batched_prc_txt
    from ultratex.backbones.flux2.util import load_ae, load_flow_model, load_text_encoder
    import train_flux2

    # Initialize accelerate PartialState so train_flux2's accelerate logger works cleanly
    PartialState()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu = torch.device("cpu")

    # 1. Text encoding with on-disk prompt cache (skips loading 16 GB Qwen3-8B on repeat runs!)
    prompt_text = (
        "high resolution PBR metallic roughness texture map, multi-view consistent"
        if task == "mr"
        else "high resolution 2K PBR albedo texture map, multi-view consistent, sharp details"
    )
    cache_path = ULTRATEX_MODELS_DIR / f"prompt_cache_{task}.pt"
    if cache_path.is_file():
        if status_cb:
            status_cb(f"UltraTex ({task}): loading cached prompt embeddings...")
        cached = torch.load(str(cache_path), map_location="cpu", weights_only=True)
        txt_cond = cached["cond"].to(device=device, dtype=torch.bfloat16)
        txt_uncond = cached["uncond"].to(device=device, dtype=torch.bfloat16)
    else:
        if status_cb:
            status_cb(f"UltraTex ({task}): encoding prompt (one-time, cached for future runs)...")
        cancel_controller.raise_if_cancelled()
        text_encoder = load_text_encoder("flux.2-klein-base-9b", device=cpu)
        text_encoder.requires_grad_(False).eval()
        if torch.cuda.is_available():
            te_target = getattr(text_encoder, "model", text_encoder)
            apply_group_offloading(
                te_target,
                onload_device=device,
                offload_device=cpu,
                offload_type="leaf_level",
                non_blocking=True,
                low_cpu_mem_usage=True,
            )
        with torch.inference_mode():
            txt_cond = text_encoder([prompt_text]).to(device=device, dtype=torch.bfloat16)
            txt_uncond = text_encoder([""]).to(device=device, dtype=torch.bfloat16)
        try:
            torch.save({"cond": txt_cond.cpu(), "uncond": txt_uncond.cpu()}, str(cache_path))
        except Exception:  # noqa: BLE001
            pass
        del text_encoder
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    cancel_controller.raise_if_cancelled()

    # 2. Encode condition atlases + reference image with FLUX.2 AutoEncoder
    if status_cb:
        status_cb(f"UltraTex ({task}): encoding G-buffers & reference image...")
    ae = load_ae("flux.2-klein-base-9b", device=device)
    train_flux2.load_decoder_checkpoint(ae, str(decoder_ckpt))
    ae.requires_grad_(False).eval()

    def _pil_to_tensor_fp32(im: Image.Image) -> torch.Tensor:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)

    ref_sq = ref_image.convert("RGB").resize((pos_atlas.height // 2, pos_atlas.height // 2), Image.Resampling.LANCZOS)
    with torch.inference_mode():
        z_pos = train_flux2.encode_grid(_pil_to_tensor_fp32(pos_atlas), ae, rows=2, cols=3)
        z_nrm = train_flux2.encode_grid(_pil_to_tensor_fp32(nrm_atlas), ae, rows=2, cols=3)
        z_ref = ae.encode(_pil_to_tensor_fp32(ref_sq))
    ae.to(cpu)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cancel_controller.raise_if_cancelled()

    # 3. Load FLUX.2-Klein-Base-9B + UltraTex LoRA with block-level CPU offloading (< 6 GB VRAM)
    if status_cb:
        status_cb(f"UltraTex ({task}): loading FLUX.2-Klein-9B + LoRA (8 GB offload)...")
    model = load_flow_model("flux.2-klein-base-9b", device=cpu)
    # Use native PyTorch SDPA (Flash/Memory-Efficient) instead of Triton sparse attention
    # so Windows + Blackwell sm_120 runs cleanly with zero Triton JIT compilation issues.
    configure_sparse_attention(enabled=False)
    lora_cfg = LoraConfig(r=64, lora_alpha=64, target_modules=["qkv", "proj", "linear1", "linear2"])
    model = get_peft_model(model, lora_cfg)
    state = load_file(str(lora_path), device="cpu")
    model.load_state_dict(state, strict=False)
    del state
    # Unwrap PeftModel back to raw Flux2 so block_level offloading splits double_blocks/single_blocks!
    model = model.merge_and_unload()
    model.requires_grad_(False).eval()

    if torch.cuda.is_available():
        # UltraTex's Flux2.forward() calls block.forward_kv_extract() directly (bypassing
        # block.__call__), so leaf_level hooks ensure every Linear/Norm onloads cleanly
        # while low_cpu_mem_usage=True avoids Windows 18.5 GB cudaHostAlloc OOM.
        apply_group_offloading(
            model,
            onload_device=device,
            offload_device=cpu,
            offload_type="leaf_level",
            non_blocking=True,
            low_cpu_mem_usage=True,
        )

    # 4. Flow-matching denoising loop with step-level progress & cancellation
    with torch.inference_mode():
        x = torch.randn_like(z_pos)
        img_tokens, img_ids = batched_prc_img(x)

        pos_tokens, pos_ids = batched_prc_img(z_pos)
        pos_ids = pos_ids.clone()
        pos_ids[..., 0] = 10

        nrm_tokens, nrm_ids = batched_prc_img(z_nrm)
        nrm_ids = nrm_ids.clone()
        nrm_ids[..., 0] = 20

        ref_tokens, ref_ids = batched_prc_img(z_ref)
        ref_ids = ref_ids.clone()
        ref_ids[..., 0] = 30

        cond_tokens = torch.cat([pos_tokens, nrm_tokens, ref_tokens], dim=1).to(dtype=torch.bfloat16)
        cond_ids = torch.cat([pos_ids, nrm_ids, ref_ids], dim=1)
        txt_c, txt_c_ids = batched_prc_txt(txt_cond)
        txt_u, txt_u_ids = batched_prc_txt(txt_uncond)

        img_tokens = img_tokens.to(dtype=torch.bfloat16)
        timesteps = train_flux2.uno_schedule(num_steps, img_tokens.shape[1])
        guidance = 4.0
        for step_idx in range(num_steps):
            cancel_controller.raise_if_cancelled()
            if progress_cb:
                progress_cb(step_idx + 1, num_steps, f"UltraTex {task} denoising ({step_idx + 1}/{num_steps})")
            t_curr = timesteps[step_idx]
            t_prev = timesteps[step_idx + 1]
            t_vec = torch.full((1,), t_curr, device=device, dtype=torch.bfloat16)
            full_x = torch.cat([img_tokens, cond_tokens], dim=1)
            full_ids = torch.cat([img_ids, cond_ids], dim=1)

            pred_c = model(
                x=full_x,
                x_ids=full_ids,
                timesteps=t_vec,
                ctx=txt_c,
                ctx_ids=txt_c_ids,
                guidance=None,
            )[:, : img_tokens.shape[1]]
            pred_u = model(
                x=full_x,
                x_ids=full_ids,
                timesteps=t_vec,
                ctx=txt_u,
                ctx_ids=txt_u_ids,
                guidance=None,
            )[:, : img_tokens.shape[1]]
            pred = pred_u + guidance * (pred_c - pred_u)
            img_tokens = (img_tokens.float() + (t_prev - t_curr) * pred.float()).to(dtype=torch.bfloat16)

        # Unpack latent tokens back to (1, C, H, W)
        b, c, lh, lw = z_pos.shape
        z_out = img_tokens.float().transpose(1, 2).reshape(b, c, lh, lw)

    # Free DiT completely before decoding
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if status_cb:
        status_cb(f"UltraTex ({task}): decoding 2K views (FG-aware VAE)...")
    ae.to(device)
    with torch.inference_mode():
        # Decode each of the 6 tiles individually to match UltraTex semantics & stay inside 8 GB VRAM
        decoded_rows = []
        for latent_row in torch.chunk(z_out, 2, dim=-2):
            decoded_tiles = [ae.decode(tile) for tile in torch.chunk(latent_row, 3, dim=-1)]
            decoded_rows.append(torch.cat(decoded_tiles, dim=-1))
        dec = torch.cat(decoded_rows, dim=-2).float().clamp(-1.0, 1.0)
        dec_u8 = ((dec[0].permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).round().astype(np.uint8)
    del ae, z_out
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return Image.fromarray(dec_u8, mode="RGB")


def run_ultratex_retexture(
    glb_path: Path,
    reference_image: Image.Image,
    texture_size: int = 2048,
    status_cb: StatusCallback | None = None,
    progress_cb: ProgressCallback | None = None,
) -> Path:
    """Upgrade a TRELLIS.2 .glb mesh with UltraTex 2K PBR Albedo (+ optional Metallic/Roughness)."""
    missing = ultratex_missing_components()
    if missing:
        raise FileNotFoundError(
            "UltraTex weights are missing:\n- "
            + "\n- ".join(missing)
            + "\n\nOpen Models -> 3D GEN to download/import the UltraTex components."
        )

    import trimesh

    if status_cb:
        status_cb("UltraTex: loading TRELLIS.2 mesh & rasterizing 6-view G-buffers...")
    loaded = trimesh.load(str(glb_path))
    mesh = loaded.dump(concatenate=True) if isinstance(loaded, trimesh.Scene) else loaded
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    norms = np.asarray(mesh.vertex_normals, dtype=np.float32)
    raw_uv = getattr(mesh.visual, "uv", None)
    if raw_uv is None or len(raw_uv) != len(verts):
        raise RuntimeError("TRELLIS.2 mesh has no UV coordinates for UltraTex baking.")
    uvs = np.asarray(raw_uv[:, :2], dtype=np.float32)

    view_res = 512 if texture_size <= 1024 else 768
    pos_views, nrm_views, center, extent = _render_mesh_gbuffers(verts, norms, faces, view_res=view_res)
    pos_atlas = _concat_atlas(pos_views)
    nrm_atlas = _concat_atlas(nrm_views)

    albedo_lora = ULTRATEX_MODELS_DIR / "flux2" / "lora" / "dit_lora.safetensors"
    decoder_ckpt = ULTRATEX_MODELS_DIR / "flux2" / "decoder.pt"
    albedo_atlas = _run_ultratex_diffusion(
        pos_atlas,
        nrm_atlas,
        reference_image,
        lora_path=albedo_lora,
        decoder_ckpt=decoder_ckpt,
        task="albedo",
        status_cb=status_cb,
        progress_cb=progress_cb,
    )

    if status_cb:
        status_cb("UltraTex: baking 2K Albedo onto mesh UV atlas...")
    albedo_tex = _bake_views_to_uv(
        verts, norms, uvs, faces, _split_atlas(albedo_atlas), center, extent, tex_size=max(1024, texture_size)
    )

    mr_tex = getattr(getattr(mesh.visual, "material", None), "metallicRoughnessTexture", None)
    mr_lora = ULTRATEX_MODELS_DIR / "flux2_mr" / "lora" / "dit_lora.safetensors"
    if mr_lora.is_file():
        mr_atlas = _run_ultratex_diffusion(
            pos_atlas,
            nrm_atlas,
            reference_image,
            lora_path=mr_lora,
            decoder_ckpt=decoder_ckpt,
            task="mr",
            status_cb=status_cb,
            progress_cb=progress_cb,
        )
        if status_cb:
            status_cb("UltraTex: baking 2K Metallic/Roughness onto mesh UV atlas...")
        mr_tex = _bake_views_to_uv(
            verts, norms, uvs, faces, _split_atlas(mr_atlas), center, extent, tex_size=max(1024, texture_size)
        )

    mat = trimesh.visual.material.PBRMaterial(
        name="UltraTex_PBR",
        baseColorTexture=albedo_tex,
        metallicRoughnessTexture=mr_tex,
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    out_mesh = trimesh.Trimesh(
        vertices=verts,
        faces=faces,
        vertex_normals=norms,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=mat),
        process=False,
    )
    out_mesh.export(str(glb_path))
    return glb_path

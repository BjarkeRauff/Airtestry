"""MoGe-2 (ViT-L Normal) monocular 3D geometry estimation backend."""

from __future__ import annotations

import gc
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from airtestry.backends.geometry.base import (
    BaseGeometryModel,
    GeometryRequest,
    GeometryResult,
)
from airtestry.backends.geometry.registry import GeometryRegistry
from airtestry.backends.imagediffusion.base import ProgressCallback, StatusCallback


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


def _depth_to_preview(depth: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Convert metric depth map into a clean high-contrast studio grayscale preview."""
    valid = mask & np.isfinite(depth) & (depth > 0)
    vis = np.zeros(depth.shape, dtype=np.uint8)
    if np.any(valid):
        inv = np.zeros_like(depth, dtype=np.float32)
        inv[valid] = 1.0 / np.maximum(depth[valid], 1e-4)
        lo = float(np.percentile(inv[valid], 2))
        hi = float(np.percentile(inv[valid], 98))
        span = max(hi - lo, 1e-6)
        norm = np.clip((inv - lo) / span, 0.0, 1.0)
        vis[valid] = (norm[valid] * 255.0).round().astype(np.uint8)
    rgb = np.stack([vis, vis, vis], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def _normals_to_preview(normals: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Convert surface normals in [-1, 1] into a standard RGB normal map preview."""
    n = normals.astype(np.float32).copy()
    # Flip Y/Z from OpenCV (+Y down, +Z forward) to standard OpenGL normal map (+Y up, +Z out)
    n[..., 1] = -n[..., 1]
    n[..., 2] = -n[..., 2]
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.divide(n, np.maximum(norm, 1e-6))
    rgb = ((n * 0.5 + 0.5).clip(0.0, 1.0) * 255.0).round().astype(np.uint8)
    rgb[~mask] = (20, 22, 27)
    return Image.fromarray(rgb, mode="RGB")


def _edge_snap_depth(
    depth: np.ndarray,
    mask: np.ndarray,
    edge_threshold: float = 0.05,
    snap_passes: int = 6,
) -> np.ndarray:
    """Snap blurred fg/bg silhouette ramp pixels onto their nearest stable plateau depth (log-space)."""
    d = depth.astype(np.float32).copy()
    valid = mask & np.isfinite(d) & (d > 1e-4)
    if not np.any(valid):
        return d

    d_safe = np.where(valid, d, 1.0)
    marked = np.zeros_like(valid, dtype=bool)

    # Detect relative depth jumps > edge_threshold along horizontal & vertical neighbors
    h_valid = valid[:, :-1] & valid[:, 1:]
    h_rel = np.abs(d_safe[:, :-1] - d_safe[:, 1:]) / np.maximum(np.minimum(d_safe[:, :-1], d_safe[:, 1:]), 1e-4)
    h_jump = h_valid & (h_rel > edge_threshold)
    marked[:, :-1] |= h_jump
    marked[:, 1:] |= h_jump

    v_valid = valid[:-1, :] & valid[1:, :]
    v_rel = np.abs(d_safe[:-1, :] - d_safe[1:, :]) / np.maximum(np.minimum(d_safe[:-1, :], d_safe[1:, :]), 1e-4)
    v_jump = v_valid & (v_rel > edge_threshold)
    marked[:-1, :] |= v_jump
    marked[1:, :] |= v_jump

    if not np.any(marked):
        return d

    # Iteratively snap marked edge pixels to the nearest stable plateau neighbor (closest in log depth)
    stable = valid & (~marked)
    snapped = d_safe.copy()
    log_orig = np.log(np.maximum(d_safe, 1e-4))

    for _ in range(max(1, snap_passes)):
        pending = marked & (~stable)
        if not np.any(pending):
            break

        best_dist = np.full_like(snapped, np.inf, dtype=np.float32)
        best_val = snapped.copy()
        found_any = np.zeros_like(pending, dtype=bool)

        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy = slice(max(0, -dy), snapped.shape[0] - max(0, dy))
            sx = slice(max(0, -dx), snapped.shape[1] - max(0, dx))
            ny = slice(max(0, dy), snapped.shape[0] - max(0, -dy))
            nx = slice(max(0, dx), snapped.shape[1] - max(0, -dx))

            nb_stable = stable[ny, nx] & pending[sy, sx]
            if not np.any(nb_stable):
                continue
            nb_val = snapped[ny, nx]
            dist = np.abs(log_orig[sy, sx] - np.log(np.maximum(nb_val, 1e-4)))
            better = nb_stable & (dist < best_dist[sy, sx])
            best_dist[sy, sx] = np.where(better, dist, best_dist[sy, sx])
            best_val[sy, sx] = np.where(better, nb_val, best_val[sy, sx])
            found_any[sy, sx] |= better

        if not np.any(found_any):
            break
        snapped[found_any] = best_val[found_any]
        stable[found_any] = True

    return np.where(valid, snapped, depth)


def _remove_small_face_components(
    faces: np.ndarray,
    num_vertices: int,
    min_faces: int = 32,
) -> np.ndarray:
    """Remove tiny disconnected floating triangle fragments caused by noisy depth edges."""
    if len(faces) == 0 or min_faces <= 1:
        return faces
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    rows = np.concatenate([f0, f1, f2, f1, f2, f0])
    cols = np.concatenate([f1, f2, f0, f0, f1, f2])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(num_vertices, num_vertices))
    n_comp, labels = connected_components(adj, directed=False)
    if n_comp <= 1:
        return faces

    face_comp = labels[f0]
    counts = np.bincount(face_comp, minlength=n_comp)
    keep_comp = counts >= min_faces
    if not np.any(keep_comp):
        return faces
    return faces[keep_comp[face_comp]]


def _build_backfill_layer(
    rays_gl: np.ndarray,
    cols: np.ndarray,
    d_safe: np.ndarray,
    valid: np.ndarray,
    edge_threshold: float,
    margin_px: int = 28,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a second-layer occlusion backfill mesh extending far-side background edges behind foregrounds."""
    from scipy.ndimage import binary_dilation, distance_transform_edt, uniform_filter

    gh, gw = d_safe.shape
    far_seed = np.zeros((gh, gw), dtype=bool)
    jump_tol = max(edge_threshold, 0.06)

    # 1. Identify far-side pixels along every depth discontinuity (never seed from foreground!)
    h_valid = valid[:, :-1] & valid[:, 1:]
    h_rel = np.abs(d_safe[:, :-1] - d_safe[:, 1:]) / np.maximum(np.minimum(d_safe[:, :-1], d_safe[:, 1:]), 1e-4)
    h_jump = h_valid & (h_rel > jump_tol)
    far_seed[:, :-1] |= h_jump & (d_safe[:, :-1] > d_safe[:, 1:])
    far_seed[:, 1:] |= h_jump & (d_safe[:, 1:] > d_safe[:, :-1])

    v_valid = valid[:-1, :] & valid[1:, :]
    v_rel = np.abs(d_safe[:-1, :] - d_safe[1:, :]) / np.maximum(np.minimum(d_safe[:-1, :], d_safe[1:, :]), 1e-4)
    v_jump = v_valid & (v_rel > jump_tol)
    far_seed[:-1, :] |= v_jump & (d_safe[:-1, :] > d_safe[1:, :])
    far_seed[1:, :] |= v_jump & (d_safe[1:, :] > d_safe[:-1, :])

    # Also seed from valid pixels bordering invalid holes
    if np.any(~valid):
        near_hole = binary_dilation(~valid, iterations=1) & valid
        far_seed |= near_hole

    if not np.any(far_seed):
        empty_v = np.zeros((0, 3), dtype=np.float32)
        return empty_v, empty_v, empty_v, np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    # 2. Exact Euclidean nearest-seed propagation (far faster than JS BFS, C-speed in SciPy)
    dist_px, (ny, nx) = distance_transform_edt(~far_seed, return_distances=True, return_indices=True)

    # Active backfill region: within margin_px of a far-side seed, either behind foreground or in a hole
    prop_depth = d_safe[ny, nx].astype(np.float32)
    prop_col = cols[ny, nx].astype(np.float32)

    # Slight collar (3px) on the far side itself hides hairline cracks; push back 1.5%..5.5% to avoid z-fighting
    behind_fg = valid & (prop_depth > d_safe * (1.0 + jump_tol * 0.5))
    in_hole = ~valid
    on_collar = valid & (dist_px <= 3.0) & (np.abs(prop_depth - d_safe) / np.maximum(d_safe, 1e-4) <= jump_tol)

    bf_mask = (dist_px <= float(margin_px)) & (behind_fg | in_hole | on_collar)
    if not np.any(bf_mask):
        empty_v = np.zeros((0, 3), dtype=np.float32)
        return empty_v, empty_v, empty_v, np.zeros((0, 2), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)

    # Smooth propagated disparity (1/z) gently so extended background sheets flow cleanly
    disp = np.where(bf_mask, 1.0 / np.maximum(prop_depth, 1e-4), 0.0).astype(np.float32)
    w_sum = uniform_filter(bf_mask.astype(np.float32), size=5)
    disp_smooth = np.where(w_sum > 1e-4, uniform_filter(disp, size=5) / np.maximum(w_sum, 1e-4), disp)
    bf_depth = 1.0 / np.maximum(disp_smooth, 1e-4)

    # Push slightly deeper than main surface to guarantee zero z-fighting
    ramp = np.clip(dist_px / 12.0, 0.0, 1.0).astype(np.float32)
    bf_depth = bf_depth * (1.015 + 0.04 * ramp)
    # Never let backfill poke in front of valid foreground pixels
    bf_depth = np.where(valid, np.maximum(bf_depth, d_safe * 1.015), bf_depth)

    # Reconstruct 3D GL points along original pixel rays
    bf_pts = rays_gl * bf_depth[..., None]

    # Smooth propagated colors slightly inside backfill region
    bf_cols = prop_col.copy()
    for ch in range(3):
        c_masked = np.where(bf_mask, prop_col[..., ch], 0.0).astype(np.float32)
        bf_cols[..., ch] = np.where(
            w_sum > 1e-4,
            uniform_filter(c_masked, size=3) / np.maximum(w_sum, 1e-4),
            prop_col[..., ch],
        )

    # Triangulate backfill grid (skip huge discontinuities between unrelated background regions)
    grid_idx = np.arange(gh * gw, dtype=np.uint32).reshape(gh, gw)
    i00, i10, i01, i11 = grid_idx[:-1, :-1], grid_idx[1:, :-1], grid_idx[:-1, 1:], grid_idx[1:, 1:]
    m00, m10, m01, m11 = bf_mask[:-1, :-1], bf_mask[1:, :-1], bf_mask[:-1, 1:], bf_mask[1:, 1:]
    d00, d10, d01, d11 = bf_depth[:-1, :-1], bf_depth[1:, :-1], bf_depth[:-1, 1:], bf_depth[1:, 1:]

    bf_tol = max(jump_tol * 2.0, 0.18)
    t1_keep = m00 & m10 & m01 & (
        (np.maximum(np.maximum(d00, d10), d01) - np.minimum(np.minimum(d00, d10), d01))
        / np.maximum(np.minimum(np.minimum(d00, d10), d01), 1e-4)
        < bf_tol
    )
    t2_keep = m10 & m11 & m01 & (
        (np.maximum(np.maximum(d10, d11), d01) - np.minimum(np.minimum(d10, d11), d01))
        / np.maximum(np.minimum(np.minimum(d10, d11), d01), 1e-4)
        < bf_tol
    )

    f1 = np.stack([i00[t1_keep], i10[t1_keep], i01[t1_keep]], axis=-1)
    f2 = np.stack([i10[t2_keep], i11[t2_keep], i01[t2_keep]], axis=-1)
    faces_grid = np.concatenate([f1, f2], axis=0) if (len(f1) or len(f2)) else np.zeros((0, 3), dtype=np.uint32)
    if len(faces_grid) == 0:
        empty_v = np.zeros((0, 3), dtype=np.float32)
        empty_uv = np.zeros((0, 2), dtype=np.float32)
        return empty_v, empty_v, empty_v, empty_uv, np.zeros((0, 3), dtype=np.uint32)

    flat_mask = bf_mask.reshape(-1)
    valid_indices = np.flatnonzero(flat_mask)
    remap = np.full(gh * gw, -1, dtype=np.int64)
    remap[valid_indices] = np.arange(len(valid_indices), dtype=np.int64)

    verts = bf_pts.reshape(-1, 3)[valid_indices].astype(np.float32)
    vcols = bf_cols.reshape(-1, 3)[valid_indices].clip(0.0, 1.0).astype(np.float32)
    vnrms = np.zeros_like(verts, dtype=np.float32)
    vnrms[:, 2] = 1.0
    rows_bf = (valid_indices // gw).astype(np.float32)
    cols_bf = (valid_indices % gw).astype(np.float32)
    vuvs = np.stack([(cols_bf + 0.5) / gw, 1.0 - (rows_bf + 0.5) / gh], axis=-1).astype(np.float32)
    faces = remap[faces_grid].astype(np.uint32)
    return verts, vcols, vnrms, vuvs, faces


def _build_filtered_mesh(
    points: np.ndarray,
    colors: np.ndarray,
    normals: np.ndarray | None,
    depth: np.ndarray,
    mask: np.ndarray,
    edge_threshold: float,
    max_side: int,
    edge_snap: bool = True,
    backfill: bool = True,
    backfill_margin: int = 28,
    fill_sky: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate the pixel grid into a clean 3D mesh with EdgeSnap, Occlusion Backfill & fragment cleanup."""
    h, w = depth.shape
    step = max(1, int(math.ceil(max(h, w) / max(64, max_side))))

    pts = points[::step, ::step].astype(np.float32)
    cols = colors[::step, ::step].astype(np.float32)
    d = depth[::step, ::step].astype(np.float32)
    m = mask[::step, ::step] & np.isfinite(d) & (d > 1e-4) & np.all(np.isfinite(pts), axis=-1)

    # Unit-Z pixel rays in OpenGL space (+X right, +Y up, -Z forward) so depth changes move strictly along camera rays
    gh, gw = d.shape
    rays_gl = np.zeros((gh, gw, 3), dtype=np.float32)
    valid_z = np.where(m, np.maximum(pts[..., 2], 1e-4), 1.0)
    rays_gl[..., 0] = np.where(m, pts[..., 0] / valid_z, 0.0)
    rays_gl[..., 1] = np.where(m, -pts[..., 1] / valid_z, 0.0)
    rays_gl[..., 2] = -1.0

    # Estimate pinhole rays for invalid pixels (needed for sky backdrop & hole backfill)
    if np.any(~m) and np.any(m):
        ys, xs = np.mgrid[0:gh, 0:gw].astype(np.float32)
        vy, vx = ys[m], xs[m]
        rx_v, ry_v = rays_gl[m, 0], rays_gl[m, 1]
        # Simple linear fit rx = a*x + b, ry = c*y + d
        if len(vx) >= 16:
            ax, bx = np.polyfit(vx, rx_v, 1)
            ay, by = np.polyfit(vy, ry_v, 1)
            rays_gl[~m, 0] = (ax * xs[~m] + bx).astype(np.float32)
            rays_gl[~m, 1] = (ay * ys[~m] + by).astype(np.float32)
            rays_gl[~m, 2] = -1.0

    # Optional Sky / Masked Backdrop fill
    if fill_sky and np.any(~m) and np.any(m):
        sky_z = max(float(np.percentile(d[m], 98)) * 1.8, 10.0)
        d = np.where(m, d, sky_z).astype(np.float32)
        m = np.ones_like(m, dtype=bool)

    # Optional EdgeSnap (removes blurred depth ramps at fg/bg silhouettes)
    if edge_snap and np.any(m):
        d = _edge_snap_depth(d, m, edge_threshold=edge_threshold, snap_passes=6)

    d_safe = np.where(m, d, 0.0)
    pts_gl = rays_gl * d_safe[..., None]

    if normals is not None:
        nrm = normals[::step, ::step].astype(np.float32).copy()
        nrm[..., 1] = -nrm[..., 1]
        nrm[..., 2] = -nrm[..., 2]
    else:
        nrm = np.zeros_like(pts_gl, dtype=np.float32)
        nrm[..., 2] = 1.0

    grid_idx = np.arange(gh * gw, dtype=np.uint32).reshape(gh, gw)

    # Quad corners
    i00 = grid_idx[:-1, :-1]
    i10 = grid_idx[1:, :-1]
    i01 = grid_idx[:-1, 1:]
    i11 = grid_idx[1:, 1:]

    m00, m10, m01, m11 = m[:-1, :-1], m[1:, :-1], m[:-1, 1:], m[1:, 1:]
    d00, d10, d01, d11 = d_safe[:-1, :-1], d_safe[1:, :-1], d_safe[:-1, 1:], d_safe[1:, 1:]

    # Triangle 1: (i00, i10, i01)
    t1_valid = m00 & m10 & m01
    t1_min = np.minimum(np.minimum(d00, d10), d01)
    t1_max = np.maximum(np.maximum(d00, d10), d01)
    t1_keep = t1_valid & ((t1_max - t1_min) / np.maximum(t1_min, 1e-4) < edge_threshold)

    # Triangle 2: (i10, i11, i01)
    t2_valid = m10 & m11 & m01
    t2_min = np.minimum(np.minimum(d10, d11), d01)
    t2_max = np.maximum(np.maximum(d10, d11), d01)
    t2_keep = t2_valid & ((t2_max - t2_min) / np.maximum(t2_min, 1e-4) < edge_threshold)

    f1 = np.stack([i00[t1_keep], i10[t1_keep], i01[t1_keep]], axis=-1)
    f2 = np.stack([i10[t2_keep], i11[t2_keep], i01[t2_keep]], axis=-1)
    faces_grid = np.concatenate([f1, f2], axis=0) if (len(f1) or len(f2)) else np.zeros((0, 3), dtype=np.uint32)

    # Compact to only valid vertices
    flat_mask = m.reshape(-1)
    remap = np.full(gh * gw, -1, dtype=np.int64)
    valid_indices = np.flatnonzero(flat_mask)
    remap[valid_indices] = np.arange(len(valid_indices), dtype=np.int64)

    vertices = pts_gl.reshape(-1, 3)[valid_indices]
    vertex_colors = cols.reshape(-1, 3)[valid_indices]
    vertex_normals = nrm.reshape(-1, 3)[valid_indices]
    rows_v = (valid_indices // gw).astype(np.float32)
    cols_v = (valid_indices % gw).astype(np.float32)
    vertex_uvs = np.stack(
        [(cols_v + 0.5) / gw, 1.0 - (rows_v + 0.5) / gh], axis=-1
    ).astype(np.float32)

    if len(faces_grid) > 0:
        faces = remap[faces_grid].astype(np.uint32)
        faces = _remove_small_face_components(faces, len(vertices), min_faces=32)
    else:
        faces = np.zeros((0, 3), dtype=np.uint32)

    # Optional Occlusion Backfill layer (extends far-side background smoothly behind foreground edges)
    if backfill and len(vertices) > 0:
        bf_v, bf_c, bf_n, bf_uv, bf_f = _build_backfill_layer(
            rays_gl=rays_gl,
            cols=cols,
            d_safe=d_safe,
            valid=m,
            edge_threshold=edge_threshold,
            margin_px=max(4, int(backfill_margin)),
        )
        if len(bf_v) > 0 and len(bf_f) > 0:
            offset = np.uint32(len(vertices))
            vertices = np.concatenate([vertices, bf_v], axis=0)
            vertex_colors = np.concatenate([vertex_colors, bf_c], axis=0)
            vertex_normals = np.concatenate([vertex_normals, bf_n], axis=0)
            vertex_uvs = np.concatenate([vertex_uvs, bf_uv], axis=0)
            faces = np.concatenate([faces, bf_f + offset], axis=0)

    return vertices, vertex_colors, vertex_normals, vertex_uvs, faces


@GeometryRegistry.register
class MoGe2Model(BaseGeometryModel):
    """Microsoft MoGe-2 (ViT-L Normal) loaded from models/_geometry/moge-2-vitl-normal/."""

    model_id = "moge_2_vitl_normal"
    display_name = "MoGe-2 (ViT-L Normal)"
    repo_id = "Ruicheng/moge-2-vitl-normal"
    local_subdir = "moge-2-vitl-normal"
    description = "Metric 3D point cloud / mesh, depth map, and dense surface normals from a single image"
    model_order = 20
    supports_depth_normal_maps = True
    supports_trellis_options = False
    action_label = "Estimate 3D Geometry"

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"

    def is_loaded(self) -> bool:
        return self._model is not None

    def _find_checkpoint(self) -> Path | None:
        if not self.local_dir.is_dir():
            return None
        for name in ("model.pt", "model.safetensors"):
            candidate = self.local_dir / name
            if candidate.is_file():
                return candidate
        for pattern in ("*.pt", "*.safetensors"):
            files = sorted(self.local_dir.glob(pattern))
            if files:
                return files[0]
        return None

    def is_downloaded(self) -> bool:
        return self._find_checkpoint() is not None

    def verify_local_weights(self) -> Path:
        self.local_dir.mkdir(parents=True, exist_ok=True)
        ckpt = self._find_checkpoint()
        if ckpt is not None:
            return ckpt
        raise FileNotFoundError(
            f"Local weights for {self.display_name} were not found.\n\n"
            f"Download from: https://huggingface.co/{self.repo_id}/tree/main\n"
            f"Place model.pt inside:\n{self.local_dir}"
        )

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        if self._model is not None:
            return

        ckpt = self.verify_local_weights()

        try:
            import torch
            from moge.model.v2 import MoGeModel
        except ImportError as exc:
            raise RuntimeError(
                "moge is not installed in the active environment. "
                "Install via: pip install git+https://github.com/microsoft/MoGe.git"
            ) from exc

        _emit(status_cb, f"Loading {self.display_name}...")
        _emit_progress(progress_cb, 0, 0, "Loading MoGe-2 weights")

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        model = MoGeModel.from_pretrained(str(ckpt)).to(self._device)
        model.eval()
        self._model = model
        _emit(status_cb, f"{self.display_name} ready")

    def infer(
        self,
        request: GeometryRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GeometryResult:
        if self._model is None:
            self.load(status_cb=status_cb, progress_cb=progress_cb)

        import torch

        _emit(status_cb, "Estimating 3D geometry, depth & normals...")
        _emit_progress(progress_cb, 1, 3, "Running MoGe-2 inference")

        rgb = request.image.convert("RGB")
        img_np = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(img_np).permute(2, 0, 1).to(self._device)

        with torch.inference_mode():
            output = self._model.infer(
                tensor,
                resolution_level=request.resolution_level,
                use_fp16=(self._device == "cuda"),
            )

        _emit(status_cb, "Building depth-filtered 3D mesh...")
        _emit_progress(progress_cb, 2, 3, "Reconstructing 3D mesh")

        points = output["points"].detach().float().cpu().numpy()
        depth = output["depth"].detach().float().cpu().numpy()
        mask = output["mask"].detach().bool().cpu().numpy()
        normal_t = output.get("normal")
        normals = normal_t.detach().float().cpu().numpy() if normal_t is not None else None

        fov_x_deg: float | None = None
        intrinsics_t = output.get("intrinsics")
        if intrinsics_t is not None:
            intr = intrinsics_t.detach().float().cpu().numpy()
            fx = float(intr[0, 0])
            if fx > 1e-6:
                fov_x_deg = math.degrees(2.0 * math.atan(0.5 / fx))

        vertices, vertex_colors, vertex_normals, vertex_uvs, faces = _build_filtered_mesh(
            points=points,
            colors=img_np,
            normals=normals,
            depth=depth,
            mask=mask,
            edge_threshold=request.edge_threshold,
            max_side=request.max_mesh_side,
            edge_snap=request.moge_edge_snap,
            backfill=request.moge_backfill,
            backfill_margin=request.moge_backfill_margin,
            fill_sky=request.moge_fill_sky,
        )

        depth_preview = _depth_to_preview(depth, mask)
        normal_preview = (
            _normals_to_preview(normals, mask)
            if normals is not None
            else depth_preview.copy()
        )

        _emit_progress(progress_cb, 3, 3, "Complete")
        return GeometryResult(
            vertices=vertices,
            colors=vertex_colors,
            normals=vertex_normals,
            faces=faces,
            uvs=vertex_uvs,
            texture_image=request.image.convert("RGB"),
            depth_preview=depth_preview,
            normal_preview=normal_preview,
            raw_depth=depth,
            valid_mask=mask,
            fov_x_deg=fov_x_deg,
        )

    def unload(self) -> None:
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

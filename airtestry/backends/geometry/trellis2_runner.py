"""Standalone TRELLIS.2 CLI worker executed inside Airtestry/.venv_trellis2/.

Runs stage-offloaded low-VRAM 360° 3D asset generation and emits structured
JSON progress lines prefixed with ``AIRTESTRY_EVENT:`` so the Qt UI can update
its progress bar live without blocking or sharing PyTorch ABIs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Prevent sibling `airtestry/backends/geometry/trellis2.py` from shadowing the
# installed `trellis2` package inside `.venv_trellis2/Lib/site-packages/`.
_SCRIPT_DIR = os.path.normcase(os.path.abspath(str(Path(__file__).resolve().parent)))
sys.path = [
    p for p in sys.path if os.path.normcase(os.path.abspath(p or ".")) != _SCRIPT_DIR
]

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")
os.environ["TRELLIS_NO_REMBG"] = "1"

EVENT_PREFIX = "AIRTESTRY_EVENT:"


def emit_event(kind: str, **payload) -> None:
    msg = {"type": kind, **payload}
    print(f"{EVENT_PREFIX}{json.dumps(msg)}", flush=True)


def emit_status(message: str) -> None:
    emit_event("status", message=message)


def emit_progress(current: int, total: int, label: str = "") -> None:
    emit_event("progress", current=int(current), total=int(total), label=label)


def _install_tqdm_hook():
    try:
        from tqdm.std import tqdm as std_tqdm
    except ImportError:
        return None

    orig_update = std_tqdm.update
    orig_display = std_tqdm.display

    def _emit_bar(bar_self) -> None:
        total = getattr(bar_self, "total", None)
        current = getattr(bar_self, "n", 0)
        desc = (getattr(bar_self, "desc", None) or "").strip().rstrip(":")
        if total and total > 0:
            emit_progress(int(current), int(total), desc)

    def wrapped_update(bar_self, n=1):
        res = orig_update(bar_self, n)
        _emit_bar(bar_self)
        return res

    def wrapped_display(bar_self, *args, **kwargs):
        res = orig_display(bar_self, *args, **kwargs)
        _emit_bar(bar_self)
        return res

    std_tqdm.update = wrapped_update
    std_tqdm.display = wrapped_display
    return (std_tqdm, orig_update, orig_display)


def _restore_tqdm_hook(saved) -> None:
    if saved is None:
        return
    std_tqdm, orig_update, orig_display = saved
    std_tqdm.update = orig_update
    std_tqdm.display = orig_display


def _remove_background_local(image):
    """Remove background cleanly via rembg -> RGBA with alpha mask."""
    from rembg import remove

    rgba = remove(image.convert("RGB"))
    if rgba.mode != "RGBA":
        rgba = rgba.convert("RGBA")
    return rgba


def _ground_and_freeze_mesh(mesh_or_scene):
    """Bake transforms, center X/Z, place Y-min on Y=0 grid, and freeze pivot at world (0,0,0)."""
    import numpy as np
    import trimesh

    if isinstance(mesh_or_scene, trimesh.Scene):
        # Bake any existing scene node transforms into geometry vertices first
        baked_geoms = []
        for node_name in list(mesh_or_scene.graph.nodes_geometry):
            tf, geom_name = mesh_or_scene.graph[node_name]
            geom = mesh_or_scene.geometry.get(geom_name)
            if isinstance(geom, trimesh.Trimesh) and len(geom.vertices) > 0:
                g = geom.copy()
                if tf is not None and not np.allclose(tf, np.eye(4)):
                    g.apply_transform(tf)
                baked_geoms.append((geom_name, g))
        if not baked_geoms:
            return mesh_or_scene
        all_v = np.concatenate([g.vertices for _, g in baked_geoms], axis=0)
        finite_v = all_v[np.isfinite(all_v).all(axis=1)]
        if len(finite_v) == 0:
            return mesh_or_scene
        vmin = finite_v.min(axis=0)
        vmax = finite_v.max(axis=0)
        offset = np.array(
            [0.5 * (vmin[0] + vmax[0]), vmin[1], 0.5 * (vmin[2] + vmax[2])],
            dtype=np.float64,
        )
        new_scene = trimesh.Scene()
        for name, g in baked_geoms:
            v_clean = np.nan_to_num(g.vertices, nan=0.0, posinf=0.0, neginf=0.0)
            g.vertices = (v_clean - offset).astype(np.float32)
            new_scene.add_geometry(g, node_name=name, geom_name=name, transform=np.eye(4))
        return new_scene

    if isinstance(mesh_or_scene, trimesh.Trimesh) and len(mesh_or_scene.vertices) > 0:
        v_raw = np.asarray(mesh_or_scene.vertices, dtype=np.float64)
        finite_v = v_raw[np.isfinite(v_raw).all(axis=1)]
        if len(finite_v) == 0:
            return mesh_or_scene
        vmin = finite_v.min(axis=0)
        vmax = finite_v.max(axis=0)
        offset = np.array(
            [0.5 * (vmin[0] + vmax[0]), vmin[1], 0.5 * (vmin[2] + vmax[2])],
            dtype=np.float64,
        )
        v_clean = np.nan_to_num(v_raw, nan=0.0, posinf=0.0, neginf=0.0)
        mesh_or_scene.vertices = (v_clean - offset).astype(np.float32)
    return mesh_or_scene


def main() -> int:
    parser = argparse.ArgumentParser(description="Airtestry standalone TRELLIS.2 runner")
    parser.add_argument("--input", required=True, help="Input image path")
    parser.add_argument("--output-glb", required=True, help="Output .glb file path")
    parser.add_argument("--model-dir", required=True, help="Local TRELLIS.2 model directory")
    parser.add_argument(
        "--pipeline-type",
        default="512",
        choices=["512", "1024", "1024_cascade", "1536_cascade"],
    )
    parser.add_argument("--rembg", action="store_true", help="Automatically remove background")
    parser.add_argument("--no-texture", action="store_true", help="Skip PBR texture baking (geometry only)")
    parser.add_argument(
        "--mesh-mode",
        default="watertight",
        choices=["watertight", "single_wall", "watertight_cull"],
        help="Mesh extraction mode: watertight (DC), single_wall (no remesh), or watertight_cull (DC + flood-fill)",
    )
    parser.add_argument(
        "--cull-grid-res",
        type=int,
        default=160,
        help="Voxel grid resolution for watertight_cull exterior flood-fill (e.g. 128, 160, 224, 256)",
    )
    parser.add_argument("--texture-size", type=int, default=1024)
    parser.add_argument("--decimation-target", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import numpy as np
    from PIL import Image
    import torch
    import trimesh
    import o_voxel
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    # Guard against xformers dispatching Hopper (sm_90) flash3 kernels on Blackwell (sm_120)
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
        try:
            import xformers.ops as xops

            if hasattr(xops.fmha, "flash3") and hasattr(xops.fmha.flash3, "FwOp"):
                xops.fmha.flash3.FwOp.is_available = classmethod(lambda cls: False)
        except Exception:  # noqa: BLE001
            pass

    # Fallback for Windows flex_gemm wheel that omits flex_gemm.kernels.triton
    try:
        import types
        import flex_gemm.kernels as _fg_kernels

        if not hasattr(_fg_kernels, "triton"):
            def _indice_weighed_sum_fwd(feats, indices, weight):
                idx_i32 = (
                    indices.view(torch.int32)
                    if indices.dtype == torch.uint32
                    else indices.to(torch.int32)
                )
                valid = (idx_i32 >= 0) & (idx_i32 < feats.shape[0])
                safe_idx = idx_i32.clamp(0, max(feats.shape[0] - 1, 0)).long()
                w = (weight * valid.to(weight.dtype)).to(feats.dtype)
                m, _ = safe_idx.shape
                c = feats.shape[1]
                out = torch.zeros((m, c), device=feats.device, dtype=feats.dtype)
                chunk = 262144
                for start in range(0, m, chunk):
                    end = min(start + chunk, m)
                    gathered = feats[safe_idx[start:end]]
                    out[start:end] = (gathered * w[start:end].unsqueeze(-1)).sum(dim=1)
                return out

            _fg_kernels.triton = types.SimpleNamespace(
                indice_weighed_sum_fwd=_indice_weighed_sum_fwd
            )
    except Exception:  # noqa: BLE001
        pass

    input_path = Path(args.input)
    output_glb = Path(args.output_glb)
    model_dir = Path(args.model_dir)
    output_glb.parent.mkdir(parents=True, exist_ok=True)

    rembg_dir = model_dir / "rembg"
    if rembg_dir.is_dir():
        os.environ["U2NET_HOME"] = str(rembg_dir)

    emit_status("Preparing input image...")
    emit_progress(0, 0, "Preparing input image")
    with Image.open(input_path) as img:
        pil_img = img.copy()

    # If user requested background removal, run local rembg first so TRELLIS.2
    # receives a clean RGBA cutout (without needing gated briaai/RMBG-2.0).
    preprocess_in_pipeline = True
    if args.rembg and pil_img.mode != "RGBA":
        emit_status("Removing background...")
        emit_progress(0, 0, "Removing background")
        try:
            pil_img = _remove_background_local(pil_img)
        except Exception as exc:  # noqa: BLE001
            emit_status(f"rembg fallback ({exc}); using pipeline preprocessor...")
    elif not args.rembg:
        preprocess_in_pipeline = False
        pil_img = pil_img.convert("RGB")

    emit_status("Loading TRELLIS.2 pipeline (low-VRAM mode)...")
    emit_progress(0, 0, "Loading TRELLIS.2 pipeline")

    saved_hook = _install_tqdm_hook()
    try:
        pipeline = Trellis2ImageTo3DPipeline.from_pretrained(str(model_dir))
        pipeline.low_vram = True
        if torch.cuda.is_available():
            pipeline.cuda()

        emit_status(f"Generating 360° 3D asset ({args.pipeline_type})...")
        emit_progress(0, 0, f"Running TRELLIS.2 ({args.pipeline_type})")

        outputs = pipeline.run(
            pil_img,
            num_samples=1,
            seed=args.seed,
            preprocess_image=preprocess_in_pipeline,
            pipeline_type=args.pipeline_type,
        )
        mesh = outputs[0]

        # Ensure mesh stays within rasterizer triangle limit
        if hasattr(mesh, "simplify"):
            mesh.simplify(16777216)

        def _safe_fill_raw_mesh(m, max_hole_perimeter: float = 0.5) -> None:
            """Close raw Flexible Dual Grid pinholes safely before Dual Contouring."""
            if not hasattr(m, "fill_holes"):
                return
            try:
                v_bak = m.vertices.clone()
                f_bak = m.faces.clone()
                m.fill_holes(max_hole_perimeter=max_hole_perimeter)
                v_new = m.vertices
                valid_v = torch.isfinite(v_new).all(dim=-1) & (
                    v_new.abs().max(dim=-1).values < 5.0
                )
                if not bool(valid_v.all()):
                    valid_f = valid_v[m.faces.long()].all(dim=-1)
                    if int(valid_f.sum()) > 0:
                        m.faces = m.faces[valid_f]
                        m.vertices = torch.where(
                            valid_v.unsqueeze(-1), v_new, torch.zeros_like(v_new)
                        )
                    else:
                        m.vertices, m.faces = v_bak, f_bak
            except Exception:  # noqa: BLE001
                pass

        # Seal raw FDG pinholes first so Dual Contouring separates outer & inner shells
        _safe_fill_raw_mesh(mesh, max_hole_perimeter=0.5)

        if args.no_texture:
            emit_status(f"Decimating ({args.decimation_target:,} tris) & exporting GLB...")
            emit_progress(0, 0, "Exporting geometry GLB")
            if hasattr(mesh, "simplify") and args.decimation_target > 0:
                mesh.simplify(args.decimation_target)
            verts = mesh.vertices.detach().cpu().numpy().astype(np.float32)
            faces = mesh.faces.detach().cpu().numpy().astype(np.uint32)
            # Rotate from Z-up to Y-up for consistent 3D viewer orientation
            rot = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
            verts = verts @ rot.T
            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            tm = _ground_and_freeze_mesh(tm)
            tm.export(str(output_glb))
        else:
            emit_status(f"Baking PBR textures ({args.texture_size}px) & exporting GLB...")
            emit_progress(0, 0, f"Baking {args.texture_size}px PBR textures")

            # Hook remesh_narrow_band_dc to strip completely disconnected negative-volume
            # interior cavity shells on GPU before simplification. Only whole closed
            # negative-volume shells are removed, so the exterior surface stays 100%
            # watertight with zero holes.
            import cumesh

            _orig_dc = cumesh.remeshing.remesh_narrow_band_dc
            _orig_unify = cumesh.CuMesh.unify_face_orientations

            def _dc_strip_neg_shells(*dc_args, **dc_kwargs):
                rv, rf = _orig_dc(*dc_args, **dc_kwargs)
                try:
                    cm = cumesh.CuMesh()
                    cm.init(rv, rf)
                    cm.get_connected_components()
                    num_comps, comp_ids = cm.read_connected_components()
                    if num_comps > 1:
                        v0 = rv[rf[:, 0]]
                        v1 = rv[rf[:, 1]]
                        v2 = rv[rf[:, 2]]
                        tri_vol = (v0 * torch.linalg.cross(v1, v2, dim=-1)).sum(dim=-1) / 6.0
                        comp_vols = torch.zeros(
                            num_comps, device=rv.device, dtype=torch.float64
                        )
                        comp_vols.scatter_add_(0, comp_ids.long(), tri_vol.double())
                        keep_comp = comp_vols > 0.0
                        if bool(keep_comp.any()) and not bool(keep_comp.all()):
                            keep_faces = keep_comp[comp_ids.long()]
                            rf_ext = rf[keep_faces]
                            used_v, inv = torch.unique(rf_ext.reshape(-1), return_inverse=True)
                            rv = rv[used_v].contiguous()
                            rf = inv.reshape(-1, 3).to(torch.int32).contiguous()
                except Exception:  # noqa: BLE001
                    pass
                return rv, rf

            def _unify_and_cull_interior(cm_self, *u_args, **u_kwargs):
                res = _orig_unify(cm_self, *u_args, **u_kwargs)
                try:
                    from scipy.ndimage import binary_fill_holes

                    rv, rf = cm_self.read()
                    if len(rf) == 0:
                        return res
                    grid_res = max(64, min(320, int(args.cull_grid_res)))
                    bmin = rv.min(dim=0).values - 0.04
                    bmax = rv.max(dim=0).values + 0.04
                    extent = (bmax - bmin).max().clamp(min=1e-3)
                    step = (extent / (grid_res - 2)).item()
                    origin = 0.5 * (bmin + bmax) - 0.5 * extent

                    bvh_dc = cumesh.cuBVH(rv, rf)
                    lin = torch.linspace(
                        0.0, float(extent.item()), grid_res, device=rv.device
                    )
                    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
                    pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3) + origin
                    dists = torch.empty(pts.shape[0], device=rv.device, dtype=torch.float32)
                    chunk = 1_500_000
                    for i in range(0, pts.shape[0], chunk):
                        dists[i : i + chunk] = bvh_dc.unsigned_distance(pts[i : i + chunk])[0]
                    del pts, bvh_dc
                    occ = (
                        (dists <= (step * 1.25))
                        .reshape(grid_res, grid_res, grid_res)
                        .cpu()
                        .numpy()
                    )
                    del dists
                    solid = binary_fill_holes(occ)
                    exterior_air = torch.from_numpy(~solid).to(rv.device)

                    v0 = rv[rf[:, 0]]
                    v1 = rv[rf[:, 1]]
                    v2 = rv[rf[:, 2]]
                    centroids = (v0 + v1 + v2) / 3.0
                    fn = torch.linalg.cross(v1 - v0, v2 - v0, dim=-1)
                    fn = fn / fn.norm(dim=-1, keepdim=True).clamp(min=1e-8)

                    keep_faces = torch.zeros(len(rf), dtype=torch.bool, device=rv.device)
                    for mult in (1.5, 2.5):
                        probe = centroids + fn * (step * mult)
                        idx = ((probe - origin) / extent * (grid_res - 1)).round().long()
                        idx = idx.clamp(0, grid_res - 1)
                        keep_faces |= exterior_air[idx[:, 0], idx[:, 1], idx[:, 2]]

                    if 0 < int(keep_faces.sum()) < len(rf):
                        rf_ext = rf[keep_faces]
                        used_v, inv = torch.unique(rf_ext.reshape(-1), return_inverse=True)
                        rv_clean = rv[used_v].contiguous()
                        rf_clean = inv.reshape(-1, 3).to(torch.int32).contiguous()
                        cm_self.init(rv_clean, rf_clean)
                        # Seal any small seam rings left where the interior wall met a pinhole
                        cm_self.get_edges()
                        cm_self.get_boundary_info()
                        if cm_self.num_boundaries > 0:
                            cm_self.get_vertex_edge_adjacency()
                            cm_self.get_vertex_boundary_adjacency()
                            cm_self.get_manifold_boundary_adjacency()
                            cm_self.read_manifold_boundary_adjacency()
                            cm_self.get_boundary_connected_components()
                            cm_self.get_boundary_loops()
                            if cm_self.num_boundary_loops > 0:
                                v_bak, f_bak = cm_self.read()
                                cm_self.fill_holes(max_hole_perimeter=0.25)
                                v_f, f_f = cm_self.read()
                                valid_v = torch.isfinite(v_f).all(dim=-1) & (
                                    v_f.abs().max(dim=-1).values < 5.0
                                )
                                if not bool(valid_v.all()):
                                    cm_self.init(v_bak, f_bak)
                except Exception:  # noqa: BLE001
                    pass
                return res

            def _unify_with_hole_fill(cm_self, *u_args, **u_kwargs):
                try:
                    for _ in range(2):
                        cm_self.get_edges()
                        cm_self.get_boundary_info()
                        if cm_self.num_boundaries == 0:
                            break
                        cm_self.get_vertex_edge_adjacency()
                        cm_self.get_vertex_boundary_adjacency()
                        cm_self.get_manifold_boundary_adjacency()
                        cm_self.read_manifold_boundary_adjacency()
                        cm_self.get_boundary_connected_components()
                        cm_self.get_boundary_loops()
                        if cm_self.num_boundary_loops == 0:
                            break
                        v_bak, f_bak = cm_self.read()
                        cm_self.fill_holes(max_hole_perimeter=0.35)
                        v_new, f_new = cm_self.read()
                        valid_v = torch.isfinite(v_new).all(dim=-1) & (
                            v_new.abs().max(dim=-1).values < 5.0
                        )
                        if not bool(valid_v.all()):
                            valid_f = valid_v[f_new.long()].all(dim=-1)
                            if int(valid_f.sum()) > 0:
                                v_clean = torch.where(
                                    valid_v.unsqueeze(-1), v_new, torch.zeros_like(v_new)
                                )
                                cm_self.init(v_clean, f_new[valid_f])
                            else:
                                cm_self.init(v_bak, f_bak)
                                break
                except Exception:  # noqa: BLE001
                    pass
                return _orig_unify(cm_self, *u_args, **u_kwargs)

            use_remesh = args.mesh_mode != "single_wall"
            if use_remesh:
                cumesh.remeshing.remesh_narrow_band_dc = _dc_strip_neg_shells
                if args.mesh_mode == "watertight_cull":
                    cumesh.CuMesh.unify_face_orientations = _unify_and_cull_interior
            else:
                cumesh.CuMesh.unify_face_orientations = _unify_with_hole_fill

            try:
                glb_kwargs = dict(
                    vertices=mesh.vertices,
                    faces=mesh.faces,
                    attr_volume=mesh.attrs,
                    coords=mesh.coords,
                    attr_layout=mesh.layout,
                    voxel_size=mesh.voxel_size,
                    aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                    decimation_target=args.decimation_target,
                    texture_size=args.texture_size,
                    remesh=use_remesh,
                    verbose=False,
                )
                if use_remesh:
                    glb_kwargs["remesh_band"] = 1
                    glb_kwargs["remesh_project"] = 0
                glb = o_voxel.postprocess.to_glb(**glb_kwargs)
            finally:
                cumesh.remeshing.remesh_narrow_band_dc = _orig_dc
                cumesh.CuMesh.unify_face_orientations = _orig_unify

            glb = _ground_and_freeze_mesh(glb)
            glb.export(str(output_glb))

        emit_progress(1, 1, "Complete")
        emit_event("done", glb_path=str(output_glb))
        return 0
    finally:
        _restore_tqdm_hook(saved_hook)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        emit_event("error", message=str(exc))
        raise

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
        vmin = all_v.min(axis=0)
        vmax = all_v.max(axis=0)
        offset = np.array(
            [0.5 * (vmin[0] + vmax[0]), vmin[1], 0.5 * (vmin[2] + vmax[2])],
            dtype=np.float64,
        )
        new_scene = trimesh.Scene()
        for name, g in baked_geoms:
            g.vertices = (g.vertices - offset).astype(np.float32)
            new_scene.add_geometry(g, node_name=name, geom_name=name, transform=np.eye(4))
        return new_scene

    if isinstance(mesh_or_scene, trimesh.Trimesh) and len(mesh_or_scene.vertices) > 0:
        vmin = mesh_or_scene.vertices.min(axis=0)
        vmax = mesh_or_scene.vertices.max(axis=0)
        offset = np.array(
            [0.5 * (vmin[0] + vmax[0]), vmin[1], 0.5 * (vmin[2] + vmax[2])],
            dtype=np.float64,
        )
        mesh_or_scene.vertices = (mesh_or_scene.vertices - offset).astype(np.float32)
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
            glb = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=mesh.layout,
                voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=args.decimation_target,
                texture_size=args.texture_size,
                remesh=False,
                verbose=False,
            )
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

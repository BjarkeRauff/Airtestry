"""Standalone TRELLIS.2 360° 3D asset generator backend managed via Airtestry/.venv_trellis2/."""

from __future__ import annotations

import atexit
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

from airtestry.backends.geometry.base import (
    BaseGeometryModel,
    GeometryRequest,
    GeometryResult,
)
from airtestry.backends.geometry.registry import GeometryRegistry
from airtestry.backends.imagediffusion.base import ProgressCallback, StatusCallback
from airtestry.core.paths import PROJECT_ROOT, TRELLIS2_VENV_PYTHON

EVENT_PREFIX = "AIRTESTRY_EVENT:"
_STAGING_FILES: set[Path] = set()


def _cleanup_staging_files() -> None:
    for path in list(_STAGING_FILES):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        _STAGING_FILES.discard(path)


atexit.register(_cleanup_staging_files)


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


def _load_glb_as_geometry_result(glb_path: Path) -> GeometryResult:
    """Load a PBR .glb into vertex/face/color/normal buffers for Viewport3D preview."""
    import trimesh

    loaded = trimesh.load(str(glb_path))
    if isinstance(loaded, trimesh.Scene):
        meshes = [
            g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0
        ]
        if not meshes:
            raise RuntimeError(f"Generated GLB contains no mesh geometry: {glb_path}")
        mesh = trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    else:
        raise RuntimeError(f"Unexpected geometry type loaded from GLB: {type(loaded).__name__}")

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
    if len(normals) != len(vertices):
        normals = np.zeros_like(vertices, dtype=np.float32)

    # Extract full-resolution PBR textures (Albedo + Metallic/Roughness) & UV coordinates
    uvs: np.ndarray | None = None
    texture_image: Image.Image | None = None
    metallic_roughness_image: Image.Image | None = None
    try:
        visual = mesh.visual
        raw_uv = getattr(visual, "uv", None)
        mat = getattr(visual, "material", None)
        tex = getattr(mat, "baseColorTexture", None) if mat is not None else None
        if tex is None and mat is not None:
            tex = getattr(mat, "image", None)
        mr_tex = getattr(mat, "metallicRoughnessTexture", None) if mat is not None else None
        if raw_uv is not None and len(raw_uv) == len(vertices) and isinstance(tex, Image.Image):
            uvs = np.asarray(raw_uv[:, :2], dtype=np.float32)
            texture_image = tex.convert("RGB")
            if isinstance(mr_tex, Image.Image):
                metallic_roughness_image = mr_tex.convert("RGB")
    except Exception:  # noqa: BLE001
        uvs = None
        texture_image = None
        metallic_roughness_image = None

    # Fallback vertex colors (used for Points mode or meshes without UV textures)
    colors: np.ndarray | None = None
    try:
        visual = mesh.visual
        if hasattr(visual, "to_color"):
            color_vis = visual.to_color()
            vc = np.asarray(color_vis.vertex_colors, dtype=np.float32)
            if vc.ndim == 2 and vc.shape[0] == len(vertices) and vc.shape[1] >= 3:
                colors = (vc[:, :3] / 255.0).clip(0.0, 1.0)
    except Exception:  # noqa: BLE001
        colors = None

    if colors is None:
        colors = np.full((len(vertices), 3), 0.78, dtype=np.float32)

    return GeometryResult(
        vertices=vertices,
        colors=colors,
        normals=normals,
        faces=faces,
        uvs=uvs,
        texture_image=texture_image,
        metallic_roughness_image=metallic_roughness_image,
        glb_path=glb_path,
    )


def _resolve_trellis2_python() -> Path | None:
    """Return the Python executable to run TRELLIS.2, checking .venv_trellis2 then active .venv."""
    if TRELLIS2_VENV_PYTHON.is_file():
        return TRELLIS2_VENV_PYTHON
    if (
        importlib.util.find_spec("trellis2") is not None
        and importlib.util.find_spec("o_voxel") is not None
    ):
        return Path(sys.executable)
    return None


@GeometryRegistry.register
class Trellis2Model(BaseGeometryModel):
    """Microsoft TRELLIS.2 360° textured 3D asset generator (standalone Airtestry worker)."""

    model_id = "trellis_2"
    display_name = "TRELLIS.2 (360° Asset)"
    repo_id = "microsoft/TRELLIS.2-4B"
    local_subdir = "trellis2"
    description = "Full 360° watertight 3D mesh & PBR texture generation from a single image"
    model_order = 10
    supports_depth_normal_maps = False
    supports_trellis_options = True
    action_label = "Generate 3D Asset"

    def is_downloaded(self) -> bool:
        if _resolve_trellis2_python() is None:
            return False
        if not (self.local_dir / "pipeline.json").is_file():
            return False
        ckpts_dir = self.local_dir / "ckpts"
        return ckpts_dir.is_dir() and any(ckpts_dir.glob("*.safetensors"))

    def is_loaded(self) -> bool:
        # Subprocess worker releases 100% of VRAM automatically after every run
        return False

    def verify_local_weights(self) -> None:
        self.local_dir.mkdir(parents=True, exist_ok=True)
        if _resolve_trellis2_python() is None:
            raise FileNotFoundError(
                f"Airtestry's TRELLIS.2 worker environment is missing:\n"
                f"{TRELLIS2_VENV_PYTHON}\n"
                f"(or install trellis2 + o_voxel directly into your active .venv).\n\n"
                f"See models/_geometry/README.md for setup instructions."
            )
        if not (self.local_dir / "pipeline.json").is_file():
            raise FileNotFoundError(
                f"Local weights for {self.display_name} were not found.\n\n"
                f"Download from: https://huggingface.co/{self.repo_id}/tree/main\n"
                f"Place pipeline.json and ckpts/ inside:\n{self.local_dir}"
            )

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        self.verify_local_weights()
        _emit(status_cb, f"{self.display_name} worker ready")

    def infer(
        self,
        request: GeometryRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GeometryResult:
        self.verify_local_weights()

        # Clean up any previous unsaved temporary staging GLB before generating a new one
        _cleanup_staging_files()

        runner_script = Path(__file__).with_name("trellis2_runner.py")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_glb = Path(tempfile.gettempdir()) / f"airtestry_trellis2_{timestamp}.glb"
        _STAGING_FILES.add(output_glb)

        with tempfile.TemporaryDirectory(prefix="airtestry_trellis2_") as tmp_dir:
            input_path = Path(tmp_dir) / "input.png"
            request.image.save(input_path)

            worker_python = _resolve_trellis2_python() or TRELLIS2_VENV_PYTHON
            cmd = [
                str(worker_python),
                "-u",
                str(runner_script),
                "--input",
                str(input_path),
                "--output-glb",
                str(output_glb),
                "--model-dir",
                str(self.local_dir),
                "--pipeline-type",
                request.pipeline_type,
                "--texture-size",
                str(request.texture_size),
                "--decimation-target",
                str(request.decimation_target),
                "--seed",
                str(request.seed),
            ]
            if request.remove_background:
                cmd.append("--rembg")
            if not request.generate_texture:
                cmd.append("--no-texture")
            cmd.extend(["--mesh-mode", request.trellis_mesh_mode])
            cmd.extend(["--cull-grid-res", str(request.trellis_cull_grid_res)])

            _emit(status_cb, "Launching TRELLIS.2 worker...")
            _emit_progress(progress_cb, 0, 0, "Starting TRELLIS.2 worker")

            popen_kwargs = (
                {"creationflags": subprocess.CREATE_NO_WINDOW}
                if sys.platform == "win32"
                else {}
            )
            # Isolate .venv_trellis2 from any host PYTHONPATH/PYTHONHOME (e.g. a studio
            # PyTorch 2.15 environment) so CUDA extensions strictly load .venv_trellis2's torch.
            from airtestry.core.settings import flush_vram, get_vram_limit_percent

            flush_vram()
            worker_env = os.environ.copy()
            worker_env["AIRTESTRY_VRAM_LIMIT_PCT"] = str(get_vram_limit_percent())
            if worker_python == TRELLIS2_VENV_PYTHON:
                worker_env.pop("PYTHONPATH", None)
                worker_env.pop("PYTHONHOME", None)
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **popen_kwargs,
            )

            from airtestry.core.cancellation import cancel_controller

            def _kill_proc() -> None:
                try:
                    if proc.poll() is None:
                        proc.terminate()
                except Exception:  # noqa: BLE001
                    pass

            tail_lines: list[str] = []
            last_error: str | None = None

            cancel_controller.register_hook(_kill_proc)
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    cancel_controller.raise_if_cancelled()
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith(EVENT_PREFIX):
                        try:
                            evt = json.loads(line[len(EVENT_PREFIX) :])
                        except json.JSONDecodeError:
                            continue
                        etype = evt.get("type")
                        if etype == "status":
                            _emit(status_cb, str(evt.get("message", "")))
                        elif etype == "progress":
                            _emit_progress(
                                progress_cb,
                                int(evt.get("current", 0)),
                                int(evt.get("total", 0)),
                                str(evt.get("label", "")),
                            )
                        elif etype == "error":
                            last_error = str(evt.get("message", "Unknown TRELLIS.2 error"))
                    else:
                        tail_lines.append(line)
                        if len(tail_lines) > 25:
                            tail_lines.pop(0)

                rc = proc.wait()
                cancel_controller.raise_if_cancelled()
            finally:
                cancel_controller.unregister_hook(_kill_proc)
                if proc.poll() is None:
                    proc.kill()
            if rc != 0:
                details = last_error or "\n".join(tail_lines[-10:]) or f"Exit code {rc}"
                raise RuntimeError(f"TRELLIS.2 generation failed:\n{details}")

        if not output_glb.is_file():
            raise RuntimeError("TRELLIS.2 completed but no .glb file was produced.")

        if request.use_ultratex:
            from airtestry.backends.geometry.ultratex_baker import run_ultratex_retexture

            _emit(status_cb, "Starting UltraTex 2K PBR texture pass (8 GB low-VRAM)...")
            run_ultratex_retexture(
                glb_path=output_glb,
                reference_image=request.image,
                texture_size=max(1024, request.texture_size),
                status_cb=status_cb,
                progress_cb=progress_cb,
            )

        _emit(status_cb, "Loading 3D mesh into viewport...")
        result = _load_glb_as_geometry_result(output_glb)
        _emit_progress(progress_cb, 1, 1, "Complete")
        return result

    def unload(self) -> None:
        # Subprocess already exits and releases all VRAM
        pass

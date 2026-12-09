"""Base abstractions for 3D geometry & asset generation backends (MoGe-2, TRELLIS.2, etc.)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from airtestry.backends.imagediffusion.base import ProgressCallback, StatusCallback
from airtestry.core.paths import GEOMETRY_MODELS_DIR


@dataclass(slots=True)
class GeometryRequest:
    """Parameters for a single 3D geometry estimation or 360° asset generation run."""

    image: Image.Image

    # MoGe-2 options
    resolution_level: int = 9
    edge_threshold: float = 0.05
    max_mesh_side: int = 512
    moge_edge_snap: bool = True
    moge_backfill: bool = True
    moge_backfill_margin: int = 28
    moge_fill_sky: bool = False

    # TRELLIS.2 options
    pipeline_type: str = "512"  # "512" (8 GB friendly) or "1024_cascade"
    remove_background: bool = True
    generate_texture: bool = True
    texture_size: int = 1024
    decimation_target: int = 200_000
    use_ultratex: bool = False
    trellis_mesh_mode: str = "watertight_cull"  # "watertight_cull" | "watertight" | "single_wall" | "raw_no_remesh"
    trellis_cull_grid_res: int = 48
    seed: int = 42

    # Ubisoft CHORD Image-to-PBR options
    pbr_preview_shape: str = "sphere"  # "sphere" | "plane" | "cube"
    pbr_resolution: int = 1024         # 0 = original image size, else square px


@dataclass(slots=True)
class GeometryResult:
    """Structured 3D output produced by a 3D Gen backend."""

    # 3D mesh buffers (standard +Y up, -Z forward right-handed coordinates)
    vertices: np.ndarray        # (N, 3) float32
    colors: np.ndarray          # (N, 3) float32 in [0, 1]
    normals: np.ndarray         # (N, 3) float32 in [-1, 1]
    faces: np.ndarray           # (M, 3) uint32 triangle indices

    # Optional 2D map previews (populated by MoGe-2; None for 360° asset generators)
    depth_preview: Image.Image | None = None
    normal_preview: Image.Image | None = None
    raw_depth: np.ndarray | None = None       # (H, W) float32
    valid_mask: np.ndarray | None = None      # (H, W) bool
    fov_x_deg: float | None = None

    # Optional UV coordinates + full-resolution PBR textures for crisp GPU rendering
    uvs: np.ndarray | None = None                         # (N, 2) float32 in [0, 1]
    texture_image: Image.Image | None = None              # Albedo RGB PIL image
    metallic_roughness_image: Image.Image | None = None   # glTF MR texture (G=roughness, B=metallic)

    # Optional pre-baked PBR GLB file path (populated by TRELLIS.2 / CHORD for lossless export)
    glb_path: Path | None = None

    # Optional individual PBR texture maps (populated by Ubisoft CHORD:
    # "basecolor", "normal", "roughness", "metalness", "height")
    pbr_maps: dict[str, Image.Image] | None = None

    def export_mesh(self, output_path: str | Path) -> Path:
        """Export the 3D mesh (preserving full PBR .glb or .fbx + textures) to .glb, .fbx, .obj, or .ply."""
        import trimesh

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Native Binary FBX 7.4 export (+ embedded & sidecar PBR PNG textures)
        if target.suffix.lower() == ".fbx":
            from airtestry.core.fbx_exporter import export_mesh_to_fbx

            tex_dict: dict[str, Image.Image] = {}
            if self.pbr_maps:
                tex_dict.update(self.pbr_maps)
            else:
                if self.texture_image is not None:
                    tex_dict["basecolor"] = self.texture_image
                if self.normal_preview is not None and self.uvs is not None:
                    tex_dict["normal"] = self.normal_preview
                if self.metallic_roughness_image is not None:
                    mr_rgb = self.metallic_roughness_image.convert("RGB")
                    _, r_ch, m_ch = mr_rgb.split()
                    tex_dict["roughness"] = r_ch
                    tex_dict["metalness"] = m_ch

            fbx_path, _saved_tex = export_mesh_to_fbx(
                output_path=target,
                vertices=self.vertices,
                faces=self.faces,
                normals=self.normals if len(self.normals) == len(self.vertices) else None,
                uvs=self.uvs,
                colors=self.colors,
                textures=tex_dict or None,
                mesh_name=target.stem,
            )
            return fbx_path

        # Preserve full UV-mapped PBR .glb directly when exported as .glb
        if (
            self.glb_path is not None
            and self.glb_path.is_file()
            and target.suffix.lower() == ".glb"
        ):
            if self.glb_path.resolve() != target.resolve():
                shutil.copy2(self.glb_path, target)
            return target

        # Convert from full PBR GLB if available and user requested .obj / .ply
        if self.glb_path is not None and self.glb_path.is_file():
            loaded = trimesh.load(str(self.glb_path))
            loaded.export(str(target))
            return target

        vertex_colors = (self.colors.clip(0.0, 1.0) * 255.0).round().astype(np.uint8)
        alpha = np.full((vertex_colors.shape[0], 1), 255, dtype=np.uint8)
        rgba = np.concatenate([vertex_colors, alpha], axis=1)

        if len(self.faces) > 0:
            mesh = trimesh.Trimesh(
                vertices=self.vertices,
                faces=self.faces,
                vertex_normals=self.normals if len(self.normals) == len(self.vertices) else None,
                vertex_colors=rgba,
                process=False,
            )
            mesh.export(str(target))
        else:
            cloud = trimesh.points.PointCloud(vertices=self.vertices, colors=rgba)
            cloud.export(str(target))
        return target


class BaseGeometryModel:
    """Base class for all 3D Gen models managed under models/_geometry/."""

    model_id: str = ""
    display_name: str = "Unnamed 3D Model"
    repo_id: str = ""
    local_subdir: str = ""
    description: str = ""
    model_order: int = 100

    # UI capability flags for the generalized 3D Gen workspace
    supports_depth_normal_maps: bool = False
    supports_trellis_options: bool = False
    supports_pbr_maps: bool = False
    action_label: str = "Generate 3D"

    @property
    def local_dir(self) -> Path:
        return GEOMETRY_MODELS_DIR / (self.local_subdir or self.model_id)

    def is_downloaded(self) -> bool:
        if not self.local_dir.is_dir():
            return False
        return any(self.local_dir.glob("*.pt")) or any(self.local_dir.glob("*.safetensors"))

    def is_loaded(self) -> bool:
        return False

    def load(
        self,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> None:
        raise NotImplementedError

    def infer(
        self,
        request: GeometryRequest,
        status_cb: StatusCallback | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> GeometryResult:
        raise NotImplementedError

    def unload(self) -> None:
        """Release model weights from RAM/VRAM."""

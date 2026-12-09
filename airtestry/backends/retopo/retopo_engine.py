"""Studio auto-retopology engine: Instant Meshes quad remesh, QEM decimation, xatlas UV & PBR texture transfer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from airtestry.core.paths import PROJECT_ROOT

StatusCallback = Callable[[str], None]
ProgressCallback = Callable[[int, int, str], None]

RETOPO_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "retopo"


@dataclass(slots=True)
class RetopoRequest:
    """Parameters for a single auto-retopology job."""

    mesh_path: Path
    method: str = "instant_quad_dominant"  # "instant_quad_dominant" | "instant_pure_quad" | "fast_decimate"
    target_faces: int = 5000
    crease_angle: float = 30.0  # <= 0 disables crease preservation
    smooth_iterations: int = 2
    align_to_boundaries: bool = False
    auto_uv: bool = True
    transfer_textures: bool = True
    texture_size: int = 1024


@dataclass(slots=True)
class SourceMeshInfo:
    """Metadata and extracted geometry/materials of an input 3D mesh."""

    path: Path
    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) uint32
    normals: np.ndarray  # (V, 3) float32
    uvs: np.ndarray | None = None  # (V, 2) float32
    vertex_colors: np.ndarray | None = None  # (V, 3) float32 in [0, 1]
    pbr_maps: dict[str, Image.Image] = field(default_factory=dict)


@dataclass(slots=True)
class RetopoResult:
    """Output of a retopology run (ready for Viewport3D preview and on-demand export)."""

    source_stem: str
    vertices: np.ndarray  # (V, 3) float32 (UV-split if auto_uv)
    normals: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (T, 3) uint32 triangulated for OpenGL/GLB/FBX
    output_glb_path: Path | None = None
    uvs: np.ndarray | None = None  # (V, 2) float32
    quad_vertices: np.ndarray | None = None  # (Vq, 3) float32 pre-triangulation vertices
    quad_faces: np.ndarray | None = None  # (Q, 4) pure quad faces from remesher
    quad_edges: np.ndarray | None = None  # (E, 2) uint32 quad perimeter edges for clean wireframe
    pbr_maps: dict[str, Image.Image] = field(default_factory=dict)
    input_vertices: int = 0
    input_faces: int = 0
    output_vertices: int = 0
    output_faces: int = 0
    is_quad_mesh: bool = False
    is_watertight: bool = False
    elapsed_sec: float = 0.0


def _emit(cb: StatusCallback | None, msg: str) -> None:
    if cb is not None:
        cb(msg)


def _emit_prog(cb: ProgressCallback | None, cur: int, tot: int, label: str = "") -> None:
    if cb is not None:
        cb(cur, tot, label)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals for a triangle mesh."""
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int64)
    normals = np.zeros_like(v, dtype=np.float32)
    if len(f) == 0:
        normals[:, 1] = 1.0
        return normals
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, f[:, 0], fn)
    np.add.at(normals, f[:, 1], fn)
    np.add.at(normals, f[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(lens, 1e-8))
    return normals.astype(np.float32)


def _extract_pbr_maps_from_trimesh(mesh) -> dict[str, Image.Image]:
    """Extract PIL PBR maps (base_color, normal, roughness, metallic) from a trimesh visual."""
    maps: dict[str, Image.Image] = {}
    visual = getattr(mesh, "visual", None)
    if visual is None:
        return maps
    mat = getattr(visual, "material", None)
    if mat is None:
        return maps

    # Base color / diffuse
    bc = getattr(mat, "baseColorTexture", None)
    if bc is None:
        bc = getattr(mat, "image", None)
    if isinstance(bc, Image.Image):
        maps["base_color"] = bc.convert("RGB")

    # Normal map
    nrm = getattr(mat, "normalTexture", None)
    if isinstance(nrm, Image.Image):
        maps["normal"] = nrm.convert("RGB")

    # Metallic-Roughness packed texture (glTF convention: G = roughness, B = metallic)
    mr = getattr(mat, "metallicRoughnessTexture", None)
    if isinstance(mr, Image.Image):
        mr_rgb = mr.convert("RGB")
        _, g_ch, b_ch = mr_rgb.split()
        maps["roughness"] = g_ch
        maps["metallic"] = b_ch

    return maps


def _load_fbx_mesh_info(mesh_path: Path) -> SourceMeshInfo:
    """Load a Binary/ASCII .fbx mesh via PyMeshLab, including UVs and sidecar PBR maps."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(mesh_path))
    if ms.mesh_number() == 0:
        raise ValueError(f"No mesh geometry found in {mesh_path.name}.")
    if ms.mesh_number() > 1:
        try:
            ms.generate_by_merging_visible_meshes()
        except Exception:  # noqa: BLE001
            pass

    m = ms.current_mesh()
    verts = np.asarray(m.vertex_matrix(), dtype=np.float32)
    faces = np.asarray(m.face_matrix(), dtype=np.uint32)
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError(f"FBX mesh {mesh_path.name} is empty.")

    try:
        nrm = np.asarray(m.vertex_normal_matrix(), dtype=np.float32)
        has_valid_nrm = (
            nrm.ndim == 2
            and len(nrm) == len(verts)
            and bool(np.isfinite(nrm).all())
            and float(np.linalg.norm(nrm, axis=-1).mean()) > 1e-3
        )
        normals = nrm if has_valid_nrm else _compute_vertex_normals(verts, faces)
    except Exception:  # noqa: BLE001
        normals = _compute_vertex_normals(verts, faces)

    uvs: np.ndarray | None = None
    try:
        if m.has_vertex_tex_coord():
            uv_arr = np.asarray(m.vertex_tex_coord_matrix(), dtype=np.float32)
            if uv_arr.ndim == 2 and len(uv_arr) == len(verts) and uv_arr.shape[1] >= 2:
                uvs = uv_arr[:, :2].copy()
        elif m.has_wedge_tex_coord():
            w_uv = np.asarray(m.wedge_tex_coord_matrix(), dtype=np.float32)
            if w_uv.ndim == 2 and len(w_uv) == len(faces) * 3 and w_uv.shape[1] >= 2:
                uv_per_v = np.zeros((len(verts), 2), dtype=np.float32)
                uv_per_v[faces.reshape(-1)] = w_uv[:, :2]
                uvs = uv_per_v
    except Exception:  # noqa: BLE001
        uvs = None

    vcols: np.ndarray | None = None
    try:
        if m.has_vertex_color():
            vc = np.asarray(m.vertex_color_matrix(), dtype=np.float32)
            if vc.ndim == 2 and len(vc) == len(verts) and vc.shape[1] >= 3:
                if vc.max() > 1.5:
                    vc = vc / 255.0
                vcols = np.clip(vc[:, :3], 0.0, 1.0)
    except Exception:  # noqa: BLE001
        vcols = None

    # Auto-load sidecar PBR textures next to the .fbx (e.g. <stem>_basecolor.png)
    pbr_maps: dict[str, Image.Image] = {}
    stem = mesh_path.stem
    parent = mesh_path.parent
    sidecar_candidates = (
        ("base_color", ("basecolor", "albedo", "diffuse", "color"), "RGB"),
        ("normal", ("normal", "norm"), "RGB"),
        ("roughness", ("roughness", "rough"), "L"),
        ("metallic", ("metalness", "metallic", "metal"), "L"),
    )
    for map_key, suffixes, mode in sidecar_candidates:
        for suf in suffixes:
            for ext in (".png", ".jpg", ".jpeg", ".tga"):
                cand = parent / f"{stem}_{suf}{ext}"
                if cand.is_file():
                    try:
                        with Image.open(cand) as img:
                            pbr_maps[map_key] = img.convert(mode)
                        break
                    except Exception:  # noqa: BLE001
                        pass
            if map_key in pbr_maps:
                break

    return SourceMeshInfo(
        path=Path(mesh_path),
        vertices=verts,
        faces=faces,
        normals=normals,
        uvs=uvs,
        vertex_colors=vcols,
        pbr_maps=pbr_maps,
    )


def load_source_mesh_info(mesh_path: Path) -> SourceMeshInfo:
    """Load any supported 3D mesh (.fbx/.glb/.gltf/.obj/.ply/.stl) and its PBR maps."""
    mesh_path = Path(mesh_path)
    if mesh_path.suffix.lower() == ".fbx":
        return _load_fbx_mesh_info(mesh_path)

    import trimesh

    loaded = trimesh.load(str(mesh_path), process=False)
    if isinstance(loaded, trimesh.Scene):
        geoms = [
            g for g in loaded.geometry.values()
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0
        ]
        if not geoms:
            raise ValueError(f"No triangle geometry found in {mesh_path.name}.")
        # Pick primary material maps from the largest sub-mesh before concatenating
        primary = max(geoms, key=lambda g: len(g.faces))
        pbr_maps = _extract_pbr_maps_from_trimesh(primary)
        # Apply scene transforms if any
        transformed: list[trimesh.Trimesh] = []
        for node_name in loaded.graph.nodes_geometry:
            tf, geom_name = loaded.graph[node_name]
            g = loaded.geometry.get(geom_name)
            if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0:
                g_copy = g.copy()
                if tf is not None and not np.allclose(tf, np.eye(4)):
                    g_copy.apply_transform(tf)
                transformed.append(g_copy)
        mesh = trimesh.util.concatenate(transformed) if len(transformed) > 1 else (transformed[0] if transformed else primary)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
        pbr_maps = _extract_pbr_maps_from_trimesh(mesh)
    else:
        raise ValueError(f"Unsupported 3D asset type in {mesh_path.name}: {type(loaded).__name__}")

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError(f"Mesh {mesh_path.name} is empty.")

    normals = (
        np.asarray(mesh.vertex_normals, dtype=np.float32)
        if hasattr(mesh, "vertex_normals") and len(mesh.vertex_normals) == len(verts)
        else _compute_vertex_normals(verts, faces)
    )

    uvs: np.ndarray | None = None
    visual = getattr(mesh, "visual", None)
    if visual is not None and hasattr(visual, "uv") and visual.uv is not None:
        uv_arr = np.asarray(visual.uv, dtype=np.float32)
        if uv_arr.ndim == 2 and uv_arr.shape[0] == len(verts) and uv_arr.shape[1] >= 2:
            uvs = uv_arr[:, :2].copy()

    vcols: np.ndarray | None = None
    if visual is not None and hasattr(visual, "vertex_colors") and visual.vertex_colors is not None:
        vc = np.asarray(visual.vertex_colors, dtype=np.float32)
        if vc.ndim == 2 and vc.shape[0] == len(verts) and vc.shape[1] >= 3:
            if vc.max() > 1.5:
                vc = vc / 255.0
            vcols = np.clip(vc[:, :3], 0.0, 1.0)

    return SourceMeshInfo(
        path=Path(mesh_path),
        vertices=verts,
        faces=faces,
        normals=normals,
        uvs=uvs,
        vertex_colors=vcols,
        pbr_maps=pbr_maps,
    )


def _rasterize_uv_positions(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    tex_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize 3D world positions into a (H, W, 3) UV map and boolean coverage mask."""
    h = w = int(tex_size)
    pos_map = np.zeros((h, w, 3), dtype=np.float32)
    mask = np.zeros((h, w), dtype=bool)

    u_px = np.clip(uvs[:, 0], 0.0, 1.0) * (w - 1)
    # Flip V so image row 0 is V=1 (standard GLTF/PIL UV convention)
    v_px = (1.0 - np.clip(uvs[:, 1], 0.0, 1.0)) * (h - 1)

    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        x0, y0 = float(u_px[i0]), float(v_px[i0])
        x1, y1 = float(u_px[i1]), float(v_px[i1])
        x2, y2 = float(u_px[i2]), float(v_px[i2])

        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(w - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(h - 1, int(np.ceil(max(y0, y1, y2))))
        if max_x < min_x or max_y < min_y:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom

        xs = np.arange(min_x, max_x + 1, dtype=np.float32)
        ys = np.arange(min_y, max_y + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        p0, p1, p2 = verts[i0], verts[i1], verts[i2]
        w0i = w0[inside][:, None]
        w1i = w1[inside][:, None]
        w2i = w2[inside][:, None]
        pts = w0i * p0 + w1i * p1 + w2i * p2

        sub_pos = pos_map[min_y : max_y + 1, min_x : max_x + 1]
        sub_mask = mask[min_y : max_y + 1, min_x : max_x + 1]
        sub_pos[inside] = pts
        sub_mask[inside] = True

    return pos_map, mask


def _dilate_texture_gutters(arr: np.ndarray, mask: np.ndarray, radius: int = 6) -> np.ndarray:
    """Fill UV chart padding pixels from nearest valid texel to eliminate seam bleeding."""
    from scipy.ndimage import distance_transform_edt

    if np.all(mask) or not np.any(mask):
        return arr
    dist, (iy, ix) = distance_transform_edt(~mask, return_distances=True, return_indices=True)
    fill = (~mask) & (dist <= float(radius))
    out = arr.copy()
    out[fill] = arr[iy[fill], ix[fill]]
    return out


def _sample_image_uv(img: Image.Image, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized nearest/bilinear lookup of PIL image at normalized UVs in [0, 1]."""
    arr = np.asarray(img)
    ih, iw = arr.shape[:2]
    fx = np.clip(u, 0.0, 1.0) * (iw - 1)
    fy = (1.0 - np.clip(v, 0.0, 1.0)) * (ih - 1)

    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    x1 = np.minimum(x0 + 1, iw - 1)
    y1 = np.minimum(y0 + 1, ih - 1)
    dx = (fx - x0).astype(np.float32)
    dy = (fy - y0).astype(np.float32)

    if arr.ndim == 3:
        dx = dx[:, None]
        dy = dy[:, None]

    c00 = arr[y0, x0].astype(np.float32)
    c10 = arr[y0, x1].astype(np.float32)
    c01 = arr[y1, x0].astype(np.float32)
    c11 = arr[y1, x1].astype(np.float32)

    top = c00 * (1.0 - dx) + c10 * dx
    bot = c01 * (1.0 - dx) + c11 * dx
    val = top * (1.0 - dy) + bot * dy
    return np.clip(np.round(val), 0, 255).astype(np.uint8)


def _closest_point_on_triangles_bary(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact closest-point projection of points onto triangles (A, B, C).

    pts, a, b, c: shape (..., 3) float32.
    Returns (bary (..., 3) float32, dist2 (...) float32).
    """
    ab = b - a
    ac = c - a
    ap = pts - a

    d1 = (ab * ap).sum(axis=-1)
    d2 = (ac * ap).sum(axis=-1)

    bp = pts - b
    d3 = (ab * bp).sum(axis=-1)
    d4 = (ac * bp).sum(axis=-1)

    cp = pts - c
    d5 = (ab * cp).sum(axis=-1)
    d6 = (ac * cp).sum(axis=-1)

    # Start with interior face projection (barycentric via Cramers/dot products)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    w0 = va / safe_denom
    w1 = vb / safe_denom
    w2 = vc / safe_denom

    # Clamp Voronoi vertex & edge regions accurately (Ericson, Real-Time Collision Detection)
    # Vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    # Vertex B
    m_b = (d3 >= 0.0) & (d4 <= d3)
    # Vertex C
    m_c = (d6 >= 0.0) & (d5 <= d6)
    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = d1 / np.where(np.abs(d1 - d3) > 1e-12, d1 - d3, 1.0)
    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = d2 / np.where(np.abs(d2 - d6) > 1e-12, d2 - d6, 1.0)
    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    bc_den = (d4 - d3) + (d5 - d6)
    t_bc = (d4 - d3) / np.where(np.abs(bc_den) > 1e-12, bc_den, 1.0)

    w0 = np.where(m_ab, 1.0 - t_ab, w0)
    w1 = np.where(m_ab, t_ab, w1)
    w2 = np.where(m_ab, 0.0, w2)

    w0 = np.where(m_ac, 1.0 - t_ac, w0)
    w1 = np.where(m_ac, 0.0, w1)
    w2 = np.where(m_ac, t_ac, w2)

    w0 = np.where(m_bc, 0.0, w0)
    w1 = np.where(m_bc, 1.0 - t_bc, w1)
    w2 = np.where(m_bc, t_bc, w2)

    w0 = np.where(m_a, 1.0, w0)
    w1 = np.where(m_a, 0.0, w1)
    w2 = np.where(m_a, 0.0, w2)

    w0 = np.where(m_b, 0.0, w0)
    w1 = np.where(m_b, 1.0, w1)
    w2 = np.where(m_b, 0.0, w2)

    w0 = np.where(m_c, 0.0, w0)
    w1 = np.where(m_c, 0.0, w1)
    w2 = np.where(m_c, 1.0, w2)

    w0 = np.clip(w0, 0.0, 1.0)
    w1 = np.clip(w1, 0.0, 1.0)
    w2 = np.clip(w2, 0.0, 1.0)
    wsum = np.maximum(w0 + w1 + w2, 1e-8)
    w0 /= wsum
    w1 /= wsum
    w2 /= wsum

    proj = w0[..., None] * a + w1[..., None] * b + w2[..., None] * c
    diff = pts - proj
    dist2 = (diff * diff).sum(axis=-1)
    bary = np.stack([w0, w1, w2], axis=-1).astype(np.float32)
    return bary, dist2.astype(np.float32)


def _transfer_pbr_textures(
    src: SourceMeshInfo,
    dst_verts: np.ndarray,
    dst_faces: np.ndarray,
    dst_uvs: np.ndarray,
    tex_size: int,
    status_cb: StatusCallback | None = None,
) -> dict[str, Image.Image]:
    """Re-bake PBR maps (or vertex colors) from the high-poly source via exact barycentric triangle projection."""
    from scipy.spatial import cKDTree

    has_src_maps = bool(src.pbr_maps) and src.uvs is not None
    has_src_vcols = src.vertex_colors is not None
    if not has_src_maps and not has_src_vcols:
        return {}

    _emit(status_cb, f"Transferring PBR textures ({tex_size}×{tex_size}, barycentric)...")
    pos_map, mask = _rasterize_uv_positions(dst_verts, dst_faces, dst_uvs, tex_size)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return {}
    query_pts = pos_map[ys, xs]

    src_v = src.vertices
    src_f = src.faces
    tri_a = src_v[src_f[:, 0]]
    tri_b = src_v[src_f[:, 1]]
    tri_c = src_v[src_f[:, 2]]
    centroids = (tri_a + tri_b + tri_c) / 3.0

    k_cand = min(6, len(src_f))
    tree = cKDTree(centroids)

    n_q = len(query_pts)
    best_face = np.empty(n_q, dtype=np.int64)
    best_bary = np.empty((n_q, 3), dtype=np.float32)

    # Chunked exact closest-triangle barycentric projection (keeps RAM low even at 2048x2048)
    chunk_size = 96_000
    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        pts_c = query_pts[start:end]
        _, cand_idx = tree.query(pts_c, k=k_cand, workers=-1)
        if k_cand == 1:
            cand_idx = cand_idx[:, None]
        bary_k, dist2_k = _closest_point_on_triangles_bary(
            pts_c[:, None, :],
            tri_a[cand_idx],
            tri_b[cand_idx],
            tri_c[cand_idx],
        )
        pick = np.argmin(dist2_k, axis=1)
        rows = np.arange(end - start)
        best_face[start:end] = cand_idx[rows, pick]
        best_bary[start:end] = bary_k[rows, pick]

    baked_maps: dict[str, Image.Image] = {}

    if has_src_maps and src.uvs is not None:
        src_uv = src.uvs
        f_hit = src_f[best_face]
        hit_uvs = (
            best_bary[:, 0:1] * src_uv[f_hit[:, 0]]
            + best_bary[:, 1:2] * src_uv[f_hit[:, 1]]
            + best_bary[:, 2:3] * src_uv[f_hit[:, 2]]
        )
        hit_u = hit_uvs[:, 0]
        hit_v = hit_uvs[:, 1]

        for map_key, src_img in src.pbr_maps.items():
            sampled = _sample_image_uv(src_img, hit_u, hit_v)
            if sampled.ndim == 2:
                canvas = np.zeros((tex_size, tex_size, sampled.shape[1]), dtype=np.uint8)
                if map_key == "normal":
                    canvas[:, :] = (128, 128, 255)
                canvas[ys, xs] = sampled
                canvas = _dilate_texture_gutters(canvas, mask, radius=6)
                baked_maps[map_key] = Image.fromarray(canvas, mode="RGB")
            else:
                default_val = 200 if map_key == "roughness" else 0
                canvas = np.full((tex_size, tex_size), default_val, dtype=np.uint8)
                canvas[ys, xs] = sampled
                canvas = _dilate_texture_gutters(canvas, mask, radius=6)
                baked_maps[map_key] = Image.fromarray(canvas, mode="L")
    elif has_src_vcols and src.vertex_colors is not None:
        src_vc = src.vertex_colors
        f_hit = src_f[best_face]
        hit_col = (
            best_bary[:, 0:1] * src_vc[f_hit[:, 0]]
            + best_bary[:, 1:2] * src_vc[f_hit[:, 1]]
            + best_bary[:, 2:3] * src_vc[f_hit[:, 2]]
        )
        hit_rgb = np.clip(np.round(hit_col * 255.0), 0, 255).astype(np.uint8)
        canvas = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
        canvas[ys, xs] = hit_rgb
        canvas = _dilate_texture_gutters(canvas, mask, radius=6)
        baked_maps["base_color"] = Image.fromarray(canvas, mode="RGB")

    return baked_maps


def _save_retopo_glb(
    out_path: Path,
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None,
    pbr_maps: dict[str, Image.Image],
) -> None:
    """Export retopologized mesh + PBR maps to a glTF 2.0 binary (.glb)."""
    import trimesh
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    out_path.parent.mkdir(parents=True, exist_ok=True)
    visual = None
    if uvs is not None and pbr_maps:
        mr_img = None
        if "roughness" in pbr_maps or "metallic" in pbr_maps:
            ref = pbr_maps.get("roughness") or pbr_maps.get("metallic")
            assert ref is not None
            sz = ref.size
            r_ch = Image.new("L", sz, 255)
            g_ch = pbr_maps["roughness"].convert("L").resize(sz) if "roughness" in pbr_maps else Image.new("L", sz, 200)
            b_ch = pbr_maps["metallic"].convert("L").resize(sz) if "metallic" in pbr_maps else Image.new("L", sz, 0)
            mr_img = Image.merge("RGB", (r_ch, g_ch, b_ch))

        mat = PBRMaterial(
            baseColorTexture=pbr_maps.get("base_color"),
            normalTexture=pbr_maps.get("normal"),
            metallicRoughnessTexture=mr_img,
            metallicFactor=1.0 if "metallic" in pbr_maps else 0.0,
            roughnessFactor=1.0 if "roughness" in pbr_maps else 0.7,
        )
        visual = TextureVisuals(uv=uvs, material=mat)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, visual=visual, process=False)
    mesh.export(str(out_path))


def export_retopo_mesh(result: RetopoResult, out_path: Path) -> Path:
    """Export RetopoResult to .glb, .obj (preserving true quads!), or .fbx."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = out_path.suffix.lower()

    if ext == ".glb" or ext == ".gltf":
        _save_retopo_glb(out_path, result.vertices, result.faces, result.uvs, result.pbr_maps)
        return out_path

    if ext == ".obj":
        # Preserve native quad topology when available!
        lines: list[str] = ["# Exported by Airtestry Retopo\n"]
        use_quads = (
            result.is_quad_mesh
            and result.quad_vertices is not None
            and result.quad_faces is not None
            and result.quad_faces.ndim == 2
            and result.quad_faces.shape[1] == 4
        )
        if use_quads and result.quad_vertices is not None and result.quad_faces is not None:
            for vx, vy, vz in result.quad_vertices:
                lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")
            for f0, f1, f2, f3 in result.quad_faces:
                lines.append(f"f {int(f0)+1} {int(f1)+1} {int(f2)+1} {int(f3)+1}\n")
        else:
            for vx, vy, vz in result.vertices:
                lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}\n")
            if result.uvs is not None:
                for u, v in result.uvs:
                    lines.append(f"vt {u:.6f} {v:.6f}\n")
                for f0, f1, f2 in result.faces:
                    i0, i1, i2 = int(f0) + 1, int(f1) + 1, int(f2) + 1
                    lines.append(f"f {i0}/{i0} {i1}/{i1} {i2}/{i2}\n")
            else:
                for f0, f1, f2 in result.faces:
                    lines.append(f"f {int(f0)+1} {int(f1)+1} {int(f2)+1}\n")
        out_path.write_text("".join(lines), encoding="utf-8")
        return out_path

    if ext == ".fbx":
        from airtestry.core.fbx_exporter import export_mesh_to_fbx

        use_quads = (
            result.is_quad_mesh
            and result.quad_vertices is not None
            and result.quad_faces is not None
            and result.quad_faces.ndim == 2
            and result.quad_faces.shape[1] == 4
        )
        if use_quads and result.quad_vertices is not None and result.quad_faces is not None:
            # Export true 4-vertex pure quads to FBX!
            export_mesh_to_fbx(
                output_path=out_path,
                vertices=result.quad_vertices,
                faces=result.quad_faces,
                normals=None,
                uvs=None,
                textures=result.pbr_maps or None,
            )
        else:
            export_mesh_to_fbx(
                output_path=out_path,
                vertices=result.vertices,
                faces=result.faces,
                normals=result.normals,
                uvs=result.uvs,
                textures=result.pbr_maps or None,
            )
        return out_path

    raise ValueError(f"Unsupported export format: {ext} (supported: .glb, .obj, .fbx)")


def _parse_obj_polygons(obj_path: Path) -> tuple[np.ndarray, list[list[int]]]:
    """Parse vertices and raw polygon index lists (preserving 4-vertex quads) from an OBJ file."""
    verts: list[list[float]] = []
    polys: list[list[int]] = []
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx: list[int] = []
                for tok in parts:
                    v_str = tok.split("/")[0]
                    if v_str:
                        vi = int(v_str)
                        idx.append(vi - 1 if vi > 0 else len(verts) + vi)
                if len(idx) >= 3:
                    polys.append(idx)
    return np.asarray(verts, dtype=np.float32), polys


def retopologize_mesh(
    request: RetopoRequest,
    status_cb: StatusCallback | None = None,
    progress_cb: ProgressCallback | None = None,
) -> RetopoResult:
    """Run auto-retopology, optional xatlas UV unwrapping, and PBR texture re-baking."""
    import time

    t0 = time.perf_counter()
    _emit(status_cb, f"Loading {request.mesh_path.name}...")
    _emit_prog(progress_cb, 1, 5, "Loading source mesh")

    src = load_source_mesh_info(request.mesh_path)
    in_v = len(src.vertices)
    in_f = len(src.faces)
    target_f = max(200, int(request.target_faces))

    # Weld UV-seam duplicate vertices & remove degenerate/duplicate faces before remeshing!
    # Unwelded GLB UV seams look like open boundary cracks to Instant Meshes and cause holes.
    import trimesh

    clean_mesh = trimesh.Trimesh(vertices=src.vertices, faces=src.faces, process=True)
    clean_mesh.merge_vertices(merge_tex=True, merge_norm=True)
    clean_mesh.update_faces(clean_mesh.nondegenerate_faces())
    clean_mesh.update_faces(clean_mesh.unique_faces())
    clean_mesh.remove_unreferenced_vertices()

    # If the source mesh still has open cracks / non-manifold edges (common in raw AI 3D meshes),
    # run PyMeshLab Screened Poisson watertight reconstruction before Instant Meshes so
    # Instant Meshes sees a 100% manifold, crack-free surface instead of tearing holes.
    if not clean_mesh.is_watertight and request.method in ("instant_quad_dominant", "instant_pure_quad"):
        try:
            import pymeshlab

            _emit(status_cb, "Repairing input cracks (watertight Poisson pre-remesh)...")
            ms_pre = pymeshlab.MeshSet()
            ms_pre.add_mesh(
                pymeshlab.Mesh(
                    clean_mesh.vertices.astype(np.float64),
                    clean_mesh.faces.astype(np.int32),
                    v_normals_matrix=np.asarray(clean_mesh.vertex_normals, dtype=np.float64),
                )
            )
            ms_pre.generate_surface_reconstruction_screened_poisson(depth=9, preclean=True)
            cm = ms_pre.current_mesh()
            if cm.face_number() > 0:
                clean_mesh = trimesh.Trimesh(
                    vertices=cm.vertex_matrix().astype(np.float32),
                    faces=cm.face_matrix().astype(np.int32),
                    process=False,
                )
        except Exception:  # noqa: BLE001
            pass

    # Cap pre-Instant-Meshes input mesh to <= 120K tris and remove degenerate faces so
    # Instant Meshes stays fast and avoids its known C++ solver stalls on huge/degenerate meshes.
    if request.method in ("instant_quad_dominant", "instant_pure_quad"):
        try:
            v_pre = np.ascontiguousarray(clean_mesh.vertices, dtype=np.float32)
            f_pre = np.ascontiguousarray(clean_mesh.faces, dtype=np.int32)
            # Drop any zero-area / degenerate triangles
            v0 = v_pre[f_pre[:, 0]]
            v1 = v_pre[f_pre[:, 1]]
            v2 = v_pre[f_pre[:, 2]]
            areas = np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
            valid = np.isfinite(areas) & (areas > 1e-12)
            if not bool(valid.all()) and int(valid.sum()) > 0:
                f_pre = f_pre[valid]
                clean_mesh = trimesh.Trimesh(vertices=v_pre, faces=f_pre, process=False)

            max_im_input = 150_000
            if len(clean_mesh.faces) > max_im_input:
                import fast_simplification

                _emit(
                    status_cb,
                    f"Optimizing input mesh ({len(clean_mesh.faces):,} → {max_im_input:,} tris)...",
                )
                v_dec, f_dec = fast_simplification.simplify(
                    np.ascontiguousarray(clean_mesh.vertices, dtype=np.float32),
                    np.ascontiguousarray(clean_mesh.faces, dtype=np.int32),
                    target_count=max_im_input,
                )
                if len(f_dec) > 0:
                    clean_mesh = trimesh.Trimesh(
                        vertices=np.asarray(v_dec, dtype=np.float32),
                        faces=np.asarray(f_dec, dtype=np.int32),
                        process=False,
                    )
        except Exception:  # noqa: BLE001
            pass

    clean_verts = np.ascontiguousarray(clean_mesh.vertices, dtype=np.float32)
    clean_faces = np.ascontiguousarray(clean_mesh.faces, dtype=np.int32)

    is_quad = False
    quad_verts: np.ndarray | None = None
    quad_faces: np.ndarray | None = None
    raw_quad_edges: np.ndarray | None = None

    if request.method in ("instant_quad_dominant", "instant_pure_quad"):
        import json
        import subprocess
        import sys
        import tempfile
        import time

        from airtestry.core.cancellation import cancel_controller

        pure_quad = request.method == "instant_pure_quad"
        label = "Instant Meshes (Pure Quads)" if pure_quad else "Instant Meshes (Quad-Dominant)"
        _emit(status_cb, f"Running {label} → ~{target_f:,} faces...")
        _emit_prog(progress_cb, 2, 5, label)

        # Instant Meshes subdivides by 4x in Step 9 when pure_quad=True
        im_target = max(100, target_f // 4) if pure_quad else target_f

        def _run_im_subprocess(
            in_path: Path,
            out_path: Path,
            *,
            extrinsic: bool,
            deterministic: bool,
            timeout_s: float = 120.0,
        ) -> bool:
            cfg = {
                "in_obj": str(in_path),
                "out_obj": str(out_path),
                "target_face_count": int(im_target),
                "rosy": 4,
                "posy": 4,
                "crease_angle": float(request.crease_angle) if request.crease_angle > 0 else -1.0,
                "extrinsic": bool(extrinsic),
                "align_to_boundaries": bool(request.align_to_boundaries),
                "smooth_iterations": max(0, int(request.smooth_iterations)),
                "pure_quad": bool(pure_quad),
                "deterministic": bool(deterministic),
            }
            runner_code = (
                "import json, sys, pyinstantmeshes; "
                "c = json.loads(sys.argv[1]); "
                "pyinstantmeshes.remesh_file("
                "c['in_obj'], c['out_obj'], "
                "target_face_count=c['target_face_count'], "
                "rosy=c['rosy'], posy=c['posy'], "
                "crease_angle=c['crease_angle'], "
                "extrinsic=c['extrinsic'], "
                "align_to_boundaries=c['align_to_boundaries'], "
                "smooth_iterations=c['smooth_iterations'], "
                "pure_quad=c['pure_quad'], "
                "deterministic=c['deterministic'])"
            )
            err_path = out_path.with_suffix(".err.txt")
            popen_kwargs = (
                {"creationflags": subprocess.CREATE_NO_WINDOW}
                if sys.platform == "win32"
                else {}
            )
            with open(err_path, "wb") as err_f:
                proc = subprocess.Popen(
                    [sys.executable, "-c", runner_code, json.dumps(cfg)],
                    stdout=subprocess.DEVNULL,
                    stderr=err_f,
                    **popen_kwargs,
                )
                t_start = time.monotonic()
                last_beat = 0.0
                while proc.poll() is None:
                    if cancel_controller.is_cancelled():
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        cancel_controller.raise_if_cancelled()
                    elapsed = time.monotonic() - t_start
                    if elapsed - last_beat >= 2.0:
                        last_beat = elapsed
                        _emit(status_cb, f"Running {label} → ~{target_f:,} faces ({int(elapsed)}s)...")
                    if elapsed > timeout_s:
                        proc.terminate()
                        try:
                            proc.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        return False
                    time.sleep(0.15)
            if proc.returncode != 0:
                err_txt = ""
                if err_path.is_file():
                    err_txt = err_path.read_text(encoding="utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"Instant Meshes failed (code {proc.returncode})"
                    + (f": {err_txt[-300:]}" if err_txt else "")
                )
            return out_path.is_file() and out_path.stat().st_size > 0

        # Use remesh_file in a cancelable subprocess so Esc works immediately and
        # native 4-vertex pure quads are read directly from the output OBJ.
        with tempfile.TemporaryDirectory(prefix="airtestry_im_") as td:
            in_obj = Path(td) / "in.obj"
            out_obj = Path(td) / "out.obj"
            clean_mesh.export(str(in_obj))

            ok = _run_im_subprocess(in_obj, out_obj, extrinsic=True, deterministic=False)
            if not ok:
                _emit(status_cb, f"{label} stalled — retrying with intrinsic solver...")
                ok = _run_im_subprocess(
                    in_obj, out_obj, extrinsic=False, deterministic=False, timeout_s=90.0
                )
            if not ok:
                raise RuntimeError(
                    "Instant Meshes timed out on this mesh. Try adjusting Target Faces "
                    "or using Fast QEM Decimation."
                )
            remesh_verts, raw_polys = _parse_obj_polygons(out_obj)

        if len(remesh_verts) == 0 or len(raw_polys) == 0:
            raise RuntimeError("Instant Meshes returned an empty mesh. Try increasing Target Faces.")

        quad_list = [p for p in raw_polys if len(p) == 4]
        tri_list: list[list[int]] = []
        edge_list: list[tuple[int, int]] = []
        for p in raw_polys:
            k = len(p)
            for j in range(k):
                edge_list.append((p[j], p[(j + 1) % k]))
            # Fan-triangulate for OpenGL / xatlas / GLB
            for j in range(1, k - 1):
                tri_list.append([p[0], p[j], p[j + 1]])

        tri_faces = np.asarray(tri_list, dtype=np.uint32)
        work_verts = remesh_verts
        raw_quad_edges = np.asarray(edge_list, dtype=np.uint32) if edge_list else None

        if len(quad_list) == len(raw_polys) and len(quad_list) > 0:
            is_quad = True
            quad_verts = remesh_verts
            quad_faces = np.asarray(quad_list, dtype=np.int32)
            out_face_count = len(quad_list)
        elif len(quad_list) > 0:
            is_quad = True
            quad_verts = remesh_verts
            quad_faces = np.asarray(quad_list, dtype=np.int32)
            out_face_count = len(raw_polys)
        else:
            out_face_count = len(tri_faces)
    else:
        import fast_simplification

        _emit(status_cb, f"Running Fast QEM Decimation → ~{target_f:,} tris...")
        _emit_prog(progress_cb, 2, 5, "Fast QEM Decimation")

        if target_f >= len(clean_faces):
            work_verts = clean_verts.copy()
            tri_faces = clean_faces.astype(np.uint32)
        else:
            sim_v, sim_f = fast_simplification.simplify(
                clean_verts,
                clean_faces,
                target_count=target_f,
            )
            work_verts = np.asarray(sim_v, dtype=np.float32)
            tri_faces = np.asarray(sim_f, dtype=np.uint32)
        out_face_count = len(tri_faces)

    # Post-remesh hole-closing & non-manifold repair:
    # Close any residual holes that Instant Meshes skipped (degree > 6) while keeping
    # clean quad wireframe edges intact.
    post_mesh = trimesh.Trimesh(vertices=work_verts, faces=tri_faces, process=False)
    is_watertight = bool(post_mesh.is_watertight)
    if not is_watertight:
        repaired_ok = False
        _emit(status_cb, "Repairing post-remesh topology & closing holes...")
        try:
            import subprocess
            import sys
            import tempfile
            import time

            from airtestry.core.cancellation import cancel_controller

            with tempfile.TemporaryDirectory(prefix="airtestry_post_") as td_post:
                in_npz = Path(td_post) / "in.npz"
                out_npz = Path(td_post) / "out.npz"
                np.savez(in_npz, v=work_verts.astype(np.float64), f=tri_faces.astype(np.int32))
                post_code = (
                    "import sys, numpy as np, pymeshlab; "
                    "d = np.load(sys.argv[1]); "
                    "ms = pymeshlab.MeshSet(); "
                    "ms.add_mesh(pymeshlab.Mesh(d['v'], d['f'])); "
                    "ms.meshing_repair_non_manifold_edges(); "
                    "ms.meshing_repair_non_manifold_vertices(); "
                    "ms.meshing_remove_connected_component_by_diameter("
                    "mincomponentdiag=pymeshlab.PercentageValue(5.0)); "
                    "ms.meshing_close_holes(maxholesize=80, selfintersection=False); "
                    "m = ms.current_mesh(); "
                    "np.savez(sys.argv[2], "
                    "v=m.vertex_matrix().astype(np.float32), "
                    "f=m.face_matrix().astype(np.uint32))"
                )
                popen_kwargs = (
                    {"creationflags": subprocess.CREATE_NO_WINDOW}
                    if sys.platform == "win32"
                    else {}
                )
                proc_post = subprocess.Popen(
                    [sys.executable, "-c", post_code, str(in_npz), str(out_npz)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    **popen_kwargs,
                )
                t_post = time.monotonic()
                while proc_post.poll() is None:
                    if cancel_controller.is_cancelled():
                        proc_post.terminate()
                        try:
                            proc_post.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            proc_post.kill()
                        cancel_controller.raise_if_cancelled()
                    if (time.monotonic() - t_post) > 20.0:
                        proc_post.terminate()
                        try:
                            proc_post.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            proc_post.kill()
                        break
                    time.sleep(0.1)

                if proc_post.returncode == 0 and out_npz.is_file():
                    rep = np.load(out_npz)
                    new_v = rep["v"].astype(np.float32)
                    new_f = rep["f"].astype(np.uint32)
                    if len(new_f) > 0:
                        if raw_quad_edges is not None and len(new_v) > 0:
                            from scipy.spatial import cKDTree

                            tree_r = cKDTree(new_v)
                            dists, vmap_r = tree_r.query(work_verts, k=1, workers=-1)
                            e0 = vmap_r[raw_quad_edges[:, 0]]
                            e1 = vmap_r[raw_quad_edges[:, 1]]
                            ok_e = (
                                (e0 != e1)
                                & (dists[raw_quad_edges[:, 0]] < 1e-4)
                                & (dists[raw_quad_edges[:, 1]] < 1e-4)
                            )
                            raw_quad_edges = np.stack([e0[ok_e], e1[ok_e]], axis=1).astype(np.uint32)
                        work_verts = np.ascontiguousarray(new_v, dtype=np.float32)
                        tri_faces = np.ascontiguousarray(new_f, dtype=np.uint32)
                        is_watertight = bool(
                            trimesh.Trimesh(vertices=work_verts, faces=tri_faces, process=False).is_watertight
                        )
                        repaired_ok = True
        except Exception:  # noqa: BLE001
            pass

        if not repaired_ok and not is_quad:
            repaired = trimesh.Trimesh(vertices=work_verts, faces=tri_faces, process=True)
            try:
                trimesh.repair.fill_holes(repaired)
                trimesh.repair.fix_winding(repaired)
            except Exception:  # noqa: BLE001
                pass
            is_watertight = bool(repaired.is_watertight)
            work_verts = np.ascontiguousarray(repaired.vertices, dtype=np.float32)
            tri_faces = np.ascontiguousarray(repaired.faces, dtype=np.uint32)
            out_face_count = len(tri_faces)

    # Auto UV unwrap via xatlas
    uvs: np.ndarray | None = None
    final_verts = work_verts
    final_faces = tri_faces
    final_quad_edges = raw_quad_edges

    if request.auto_uv:
        import xatlas

        _emit(status_cb, "Auto UV unwrapping with xatlas...")
        _emit_prog(progress_cb, 3, 5, "UV Unwrapping (xatlas)")
        vmapping, indices, uv_coords = xatlas.parametrize(
            np.ascontiguousarray(work_verts, dtype=np.float32),
            np.ascontiguousarray(tri_faces, dtype=np.uint32),
        )
        final_verts = work_verts[vmapping].astype(np.float32)
        final_faces = indices.astype(np.uint32)
        uvs = uv_coords.astype(np.float32)
        if raw_quad_edges is not None:
            # Map original vertex indices to a representative UV-split vertex index for clean quad wireframe
            orig_to_new = np.full(len(work_verts), -1, dtype=np.int64)
            orig_to_new[vmapping] = np.arange(len(vmapping), dtype=np.int64)
            e0 = orig_to_new[raw_quad_edges[:, 0]]
            e1 = orig_to_new[raw_quad_edges[:, 1]]
            valid_e = (e0 >= 0) & (e1 >= 0)
            final_quad_edges = np.stack([e0[valid_e], e1[valid_e]], axis=1).astype(np.uint32)

    final_normals = _compute_vertex_normals(final_verts, final_faces)

    # Re-bake PBR textures if requested and UVs exist
    pbr_maps: dict[str, Image.Image] = {}
    if request.transfer_textures and uvs is not None:
        _emit_prog(progress_cb, 4, 5, "Transferring PBR textures")
        pbr_maps = _transfer_pbr_textures(
            src=src,
            dst_verts=final_verts,
            dst_faces=final_faces,
            dst_uvs=uvs,
            tex_size=int(request.texture_size),
            status_cb=status_cb,
        )

    _emit_prog(progress_cb, 5, 5, "Complete")
    elapsed = time.perf_counter() - t0
    return RetopoResult(
        source_stem=request.mesh_path.stem[:40],
        output_glb_path=None,
        vertices=final_verts,
        normals=final_normals,
        faces=final_faces,
        uvs=uvs,
        quad_vertices=quad_verts,
        quad_faces=quad_faces,
        quad_edges=final_quad_edges,
        pbr_maps=pbr_maps,
        input_vertices=in_v,
        input_faces=in_f,
        output_vertices=len(final_verts),
        output_faces=out_face_count,
        is_quad_mesh=is_quad,
        is_watertight=is_watertight,
        elapsed_sec=elapsed,
    )

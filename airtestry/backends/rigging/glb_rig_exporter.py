"""Pure-Python glTF 2.0 Binary (.glb) Skinned Mesh + Skeleton Exporter.

Writes a standards-compliant glTF 2.0 .glb with:
- Full mesh geometry (POSITION, NORMAL, optional TEXCOORD_0, INDICES)
- Per-vertex skinning attributes (JOINTS_0 uint16x4, WEIGHTS_0 float32x4)
- Complete hierarchical bone nodes + ``skins[0]`` + ``inverseBindMatrices``
- Optional embedded PNG PBR baseColor texture

Opens natively with working armature and skin weights in Blender, Unreal Engine 5, Unity, and Godot.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image


def _pad4(data: bytes, pad_byte: bytes = b"\x00") -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def export_skinned_glb(
    out_path: Path,
    vertices: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    joints: np.ndarray,
    parents: np.ndarray,
    skin_weights: np.ndarray | None = None,
    joint_names: list[str] | None = None,
    uvs: np.ndarray | None = None,
    base_color_image: Image.Image | None = None,
) -> Path:
    """Export a rigged character mesh + skeleton to a glTF 2.0 .glb file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    verts = np.ascontiguousarray(vertices, dtype=np.float32)
    norms = np.ascontiguousarray(normals, dtype=np.float32)
    tris = np.ascontiguousarray(faces.reshape(-1), dtype=np.uint32)
    j_pos = np.ascontiguousarray(joints, dtype=np.float32)
    par = np.asarray(parents, dtype=np.int32)
    n_verts = len(verts)
    n_joints = len(j_pos)

    if joint_names is None or len(joint_names) != n_joints:
        joint_names = [f"Bone_{i:02d}" for i in range(n_joints)]

    # Build top-4 JOINTS_0 (uint16x4) and WEIGHTS_0 (float32x4)
    if skin_weights is not None and skin_weights.shape == (n_verts, n_joints):
        w_mat = np.asarray(skin_weights, dtype=np.float32)
        k = min(4, n_joints)
        top_idx = np.argpartition(-w_mat, kth=k - 1, axis=1)[:, :k]
        top_w = np.take_along_axis(w_mat, top_idx, axis=1)
        order = np.argsort(-top_w, axis=1)
        top_idx = np.take_along_axis(top_idx, order, axis=1)
        top_w = np.maximum(np.take_along_axis(top_w, order, axis=1), 0.0)
        w_sum = top_w.sum(axis=1, keepdims=True)
        bad = (w_sum[:, 0] < 1e-6)
        top_w = np.divide(top_w, np.maximum(w_sum, 1e-8))
        if np.any(bad):
            top_idx[bad, :] = 0
            top_w[bad, :] = 0.0
            top_w[bad, 0] = 1.0

        joints_0 = np.zeros((n_verts, 4), dtype=np.uint16)
        weights_0 = np.zeros((n_verts, 4), dtype=np.float32)
        joints_0[:, :k] = top_idx.astype(np.uint16)
        weights_0[:, :k] = top_w.astype(np.float32)
    else:
        joints_0 = np.zeros((n_verts, 4), dtype=np.uint16)
        weights_0 = np.zeros((n_verts, 4), dtype=np.float32)
        weights_0[:, 0] = 1.0

    # Inverse bind matrices: translate by -joint_world_pos (column-major for glTF!)
    ibm = np.zeros((n_joints, 4, 4), dtype=np.float32)
    for i in range(n_joints):
        m = np.eye(4, dtype=np.float32)
        m[0, 3] = -j_pos[i, 0]
        m[1, 3] = -j_pos[i, 1]
        m[2, 3] = -j_pos[i, 2]
        # glTF stores 4x4 matrices in column-major order
        ibm[i] = m.T

    bin_chunks: list[bytes] = []
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    def _append_buffer(raw: bytes, target: int | None = None) -> int:
        offset = sum(len(c) for c in bin_chunks)
        padded = _pad4(raw)
        bin_chunks.append(padded)
        bv: dict = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        bv_idx = len(buffer_views)
        buffer_views.append(bv)
        return bv_idx

    def _add_accessor(
        arr: np.ndarray,
        comp_type: int,
        acc_type: str,
        target: int | None = None,
        include_minmax: bool = False,
    ) -> int:
        bv_idx = _append_buffer(arr.tobytes(), target=target)
        acc: dict = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if include_minmax and len(arr) > 0:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    # 5126 = FLOAT, 5125 = UNSIGNED_INT, 5123 = UNSIGNED_SHORT
    pos_acc = _add_accessor(verts, 5126, "VEC3", target=34962, include_minmax=True)
    nrm_acc = _add_accessor(norms, 5126, "VEC3", target=34962)
    idx_acc = _add_accessor(tris, 5125, "SCALAR", target=34963)
    j0_acc = _add_accessor(joints_0, 5123, "VEC4", target=34962)
    w0_acc = _add_accessor(weights_0, 5126, "VEC4", target=34962)
    ibm_acc = _add_accessor(ibm.reshape(n_joints, 16), 5126, "MAT4")

    attributes: dict[str, int] = {
        "POSITION": pos_acc,
        "NORMAL": nrm_acc,
        "JOINTS_0": j0_acc,
        "WEIGHTS_0": w0_acc,
    }

    images_json: list[dict] = []
    textures_json: list[dict] = []
    materials_json: list[dict] = []

    if uvs is not None and len(uvs) == n_verts:
        # Flip V to glTF top-left origin convention if needed
        uv_gl = np.ascontiguousarray(uvs[:, :2], dtype=np.float32).copy()
        uv_gl[:, 1] = 1.0 - uv_gl[:, 1]
        uv_acc = _add_accessor(uv_gl, 5126, "VEC2", target=34962)
        attributes["TEXCOORD_0"] = uv_acc

        if base_color_image is not None:
            buf = io.BytesIO()
            base_color_image.convert("RGB").save(buf, format="PNG")
            img_bv = _append_buffer(buf.getvalue())
            images_json.append({"bufferView": img_bv, "mimeType": "image/png"})
            textures_json.append({"source": 0})
            materials_json.append(
                {
                    "name": "AirtestryMaterial",
                    "pbrMetallicRoughness": {
                        "baseColorTexture": {"index": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.7,
                    },
                }
            )

    if not materials_json:
        materials_json.append(
            {
                "name": "AirtestryDefault",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.78, 0.80, 0.84, 1.0],
                    "metallicFactor": 0.05,
                    "roughnessFactor": 0.65,
                },
            }
        )

    # Build node hierarchy:
    # Node 0: CharacterMesh (mesh=0, skin=0)
    # Nodes 1..n_joints: Bone nodes (with local translations relative to parent)
    children_map: dict[int, list[int]] = {i: [] for i in range(n_joints)}
    root_bones: list[int] = []
    for i in range(n_joints):
        p = int(par[i])
        if 0 <= p < n_joints and p != i:
            children_map[p].append(i)
        else:
            root_bones.append(i)

    nodes: list[dict] = [{"name": "AirtestryRiggedMesh", "mesh": 0, "skin": 0}]
    joint_node_indices: list[int] = []
    for i in range(n_joints):
        node_idx = 1 + i
        joint_node_indices.append(node_idx)
        p = int(par[i])
        if 0 <= p < n_joints and p != i:
            local_t = j_pos[i] - j_pos[p]
        else:
            local_t = j_pos[i]
        node_dict: dict = {
            "name": joint_names[i],
            "translation": [float(local_t[0]), float(local_t[1]), float(local_t[2])],
        }
        if children_map[i]:
            node_dict["children"] = [1 + c for c in children_map[i]]
        nodes.append(node_dict)

    scene_nodes = [0] + [1 + r for r in root_bones]
    skeleton_root_node = 1 + root_bones[0] if root_bones else 1

    bin_body = b"".join(bin_chunks)
    gltf: dict = {
        "asset": {"version": "2.0", "generator": "Airtestry UniRig Exporter"},
        "scene": 0,
        "scenes": [{"name": "Scene", "nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": [
            {
                "name": "RiggedCharacter",
                "primitives": [
                    {
                        "attributes": attributes,
                        "indices": idx_acc,
                        "material": 0,
                    }
                ],
            }
        ],
        "skins": [
            {
                "name": "UniRigArmature",
                "inverseBindMatrices": ibm_acc,
                "skeleton": skeleton_root_node,
                "joints": joint_node_indices,
            }
        ],
        "materials": materials_json,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_body)}],
    }
    if images_json:
        gltf["images"] = images_json
        gltf["textures"] = textures_json

    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"), b" ")
    bin_bytes = _pad4(bin_body, b"\x00")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)

    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_bytes), 0x004E4942)

    out_path.write_bytes(header + json_hdr + json_bytes + bin_hdr + bin_bytes)
    return out_path

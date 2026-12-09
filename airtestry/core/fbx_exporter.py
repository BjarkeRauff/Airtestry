"""Pure-Python Autodesk FBX 7.4 Binary (.fbx) exporter for 3D meshes + PBR textures.

Compatible with Blender, Unreal Engine, Unity, Maya, 3ds Max, and Houdini with zero
external SDK or binary dependencies.
"""

from __future__ import annotations

import io
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np
from PIL import Image

_FBX_HEADER = b"Kaydara FBX Binary  \x00\x1a\x00"
_FBX_VERSION = 7400
_FBX_NULL_RECORD = b"\x00" * 13
_FBX_FOOTER_ID = bytes.fromhex("fa bc ab 09 d0 c8 d4 66 b1 76 fb 83 1c f7 26 7e")
_FBX_FOOTER_MAGIC = bytes.fromhex("f8 5a 8c 6a de f5 d9 7e ec e9 0c e3 75 8f 29 0b")


class _FBXNode:
    """Single node in an FBX 7.4 binary document tree."""

    __slots__ = ("name", "props", "children", "force_block")

    def __init__(
        self,
        name: str,
        props: list[tuple[str, Any]] | None = None,
        children: list[_FBXNode] | None = None,
        force_block: bool = False,
    ) -> None:
        self.name = name
        self.props: list[tuple[str, Any]] = props or []
        self.children: list[_FBXNode] = children or []
        self.force_block = force_block

    def add(self, child: _FBXNode) -> _FBXNode:
        self.children.append(child)
        return child


def _encode_prop(ptype: str, value: Any) -> bytes:
    code = ptype.encode("ascii")
    if ptype == "I":
        return code + struct.pack("<i", int(value))
    if ptype == "L":
        return code + struct.pack("<q", int(value))
    if ptype == "F":
        return code + struct.pack("<f", float(value))
    if ptype == "D":
        return code + struct.pack("<d", float(value))
    if ptype == "Y":
        return code + struct.pack("<h", int(value))
    if ptype == "C":
        return code + struct.pack("<B", 1 if value else 0)
    if ptype == "S":
        raw = value if isinstance(value, bytes) else str(value).encode("utf-8")
        return code + struct.pack("<I", len(raw)) + raw
    if ptype == "R":
        raw = bytes(value)
        return code + struct.pack("<I", len(raw)) + raw
    if ptype in ("d", "f", "i", "l"):
        dtype_map = {"d": "<f8", "f": "<f4", "i": "<i4", "l": "<i8"}
        arr = np.ascontiguousarray(value, dtype=dtype_map[ptype]).ravel()
        raw = arr.tobytes()
        if len(raw) >= 128:
            comp = zlib.compress(raw, level=6)
            return code + struct.pack("<III", len(arr), 1, len(comp)) + comp
        return code + struct.pack("<III", len(arr), 0, len(raw)) + raw
    raise ValueError(f"Unsupported FBX property type: {ptype}")


def _write_node(buf: io.BytesIO, node: _FBXNode) -> None:
    name_bytes = node.name.encode("utf-8")
    props_bytes = b"".join(_encode_prop(t, v) for t, v in node.props)

    header_pos = buf.tell()
    # Placeholder for (end_offset, num_properties, property_list_len, name_len)
    buf.write(b"\x00" * 13)
    buf.write(name_bytes)
    buf.write(props_bytes)

    if node.children or node.force_block:
        for child in node.children:
            _write_node(buf, child)
        buf.write(_FBX_NULL_RECORD)

    end_offset = buf.tell()
    buf.seek(header_pos)
    buf.write(struct.pack("<IIIB", end_offset, len(node.props), len(props_bytes), len(name_bytes)))
    buf.seek(end_offset)


def _serialize_fbx(root_nodes: list[_FBXNode]) -> bytes:
    buf = io.BytesIO()
    buf.write(_FBX_HEADER)
    buf.write(struct.pack("<I", _FBX_VERSION))
    for node in root_nodes:
        _write_node(buf, node)
    buf.write(_FBX_NULL_RECORD)

    # Standard FBX 7.4 footer required by Autodesk FBX SDK (Maya) / Blender / Unreal:
    # 16B FOOTER_ID + 4B zeros + 0..15B zero pad so version sits on a 16-byte boundary
    # + 4B version (7400) + 120B zeros + 16B FOOTER_MAGIC.
    buf.write(_FBX_FOOTER_ID)
    buf.write(b"\x00" * 4)
    pad = (16 - (buf.tell() % 16)) % 16
    if pad:
        buf.write(b"\x00" * pad)
    buf.write(struct.pack("<I", _FBX_VERSION))
    buf.write(b"\x00" * 120)
    buf.write(_FBX_FOOTER_MAGIC)
    return buf.getvalue()


def _build_maya_preamble(active_take: str = "") -> list[_FBXNode]:
    """Build standard FBX 7.4 header, FileId, CreationTime, Creator, Documents, and References.

    Autodesk's official FBX SDK (Maya, 3ds Max, MotionBuilder) requires ``Documents`` with
    ``RootNode: 0`` and ``References`` to bind scene objects; without them Maya imports nothing.
    """
    header_ext = _FBXNode(
        "FBXHeaderExtension",
        children=[
            _FBXNode("FBXHeaderVersion", [("I", 1003)]),
            _FBXNode("FBXVersion", [("I", _FBX_VERSION)]),
            _FBXNode("EncryptionType", [("I", 0)]),
            _FBXNode(
                "CreationTimeStamp",
                children=[
                    _FBXNode("Version", [("I", 1000)]),
                    _FBXNode("Year", [("I", 2026)]),
                    _FBXNode("Month", [("I", 1)]),
                    _FBXNode("Day", [("I", 1)]),
                    _FBXNode("Hour", [("I", 0)]),
                    _FBXNode("Minute", [("I", 0)]),
                    _FBXNode("Second", [("I", 0)]),
                    _FBXNode("Millisecond", [("I", 0)]),
                ],
            ),
            _FBXNode("Creator", [("S", "Airtestry 3D Art AI Studio")]),
            _FBXNode(
                "SceneInfo",
                [("S", b"GlobalInfo\x00\x01SceneInfo"), ("S", "UserData")],
                children=[
                    _FBXNode("Type", [("S", "UserData")]),
                    _FBXNode("Version", [("I", 100)]),
                    _FBXNode(
                        "MetaData",
                        children=[
                            _FBXNode("Version", [("I", 100)]),
                            _FBXNode("Title", [("S", "")]),
                            _FBXNode("Subject", [("S", "")]),
                            _FBXNode("Author", [("S", "Airtestry")]),
                            _FBXNode("Keywords", [("S", "")]),
                            _FBXNode("Revision", [("S", "")]),
                            _FBXNode("Comment", [("S", "")]),
                        ],
                    ),
                ],
            ),
        ],
    )
    # Exact Autodesk/Blender verified (FileId, CreationTime, FOOTER_ID) triple —
    # Autodesk's official FBX SDK (Maya) validates this triple and rejects mismatched files.
    file_id = _FBXNode("FileId", [("R", bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1"))])
    creation_time = _FBXNode("CreationTime", [("S", "1970-01-01 10:00:00:000")])
    creator = _FBXNode("Creator", [("S", "Airtestry 3D Art AI Studio")])
    documents = _FBXNode(
        "Documents",
        children=[
            _FBXNode("Count", [("I", 1)]),
            _FBXNode(
                "Document",
                [("L", 1000), ("S", "Scene"), ("S", "Scene")],
                children=[
                    _FBXNode(
                        "Properties70",
                        children=[
                            _prop70("SourceObject", "object", "", ""),
                            _prop70("ActiveAnimStackName", "KString", "", "", ("S", active_take)),
                        ],
                    ),
                    _FBXNode("RootNode", [("L", 0)]),
                ],
            ),
        ],
    )
    references = _FBXNode("References", force_block=True)
    return [header_ext, file_id, creation_time, creator, documents, references]


def _fbx_node_property_template() -> _FBXNode:
    """Minimal FbxNode PropertyTemplate expected by Autodesk FBX SDK (Maya)."""
    return _FBXNode(
        "PropertyTemplate",
        [("S", "FbxNode")],
        children=[
            _FBXNode(
                "Properties70",
                children=[
                    _prop70("QuaternionInterpolate", "enum", "", "", ("I", 0)),
                    _prop70("RotationOffset", "Vector3D", "Vector", "", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("RotationPivot", "Vector3D", "Vector", "", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("ScalingOffset", "Vector3D", "Vector", "", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("ScalingPivot", "Vector3D", "Vector", "", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("Lcl Translation", "Lcl Translation", "", "A", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("Lcl Rotation", "Lcl Rotation", "", "A", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("Lcl Scaling", "Lcl Scaling", "", "A", ("D", 1.0), ("D", 1.0), ("D", 1.0)),
                    _prop70("Visibility", "Visibility", "", "A", ("D", 1.0)),
                    _prop70("Visibility Inheritance", "Visibility Inheritance", "", "", ("I", 1)),
                    _prop70("InheritType", "enum", "", "", ("I", 0)),
                    _prop70("Show", "bool", "", "", ("I", 1)),
                    _prop70("RotationOrder", "enum", "", "", ("I", 0)),
                ],
            )
        ],
    )


def _fbx_mesh_property_template() -> _FBXNode:
    """Minimal FbxMesh PropertyTemplate expected by Autodesk FBX SDK (Maya)."""
    return _FBXNode(
        "PropertyTemplate",
        [("S", "FbxMesh")],
        children=[
            _FBXNode(
                "Properties70",
                children=[
                    _prop70("Color", "ColorRGB", "Color", "", ("D", 0.8), ("D", 0.8), ("D", 0.8)),
                    _prop70("BBoxMin", "Vector3D", "Vector", "", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("BBoxMax", "Vector3D", "Vector", "", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("Primary Visibility", "bool", "", "", ("I", 1)),
                    _prop70("Casts Shadows", "bool", "", "", ("I", 1)),
                    _prop70("Receive Shadows", "bool", "", "", ("I", 1)),
                ],
            )
        ],
    )


def _prop70(name: str, ptype: str, subtype: str, flags: str, *values: tuple[str, Any]) -> _FBXNode:
    props: list[tuple[str, Any]] = [
        ("S", name),
        ("S", ptype),
        ("S", subtype),
        ("S", flags),
        *values,
    ]
    return _FBXNode("P", props)


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def export_mesh_to_fbx(
    output_path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    colors: np.ndarray | None = None,
    textures: dict[str, Image.Image] | None = None,
    mesh_name: str = "AirtestryMesh",
) -> tuple[Path, list[Path]]:
    """Export a 3D mesh (+ embedded & sidecar PBR PNG textures) as Autodesk FBX 7.4 Binary.

    Parameters
    ----------
    textures:
        Optional dict with any of: ``"basecolor"``, ``"normal"``, ``"roughness"``,
        ``"metalness"``, ``"height"``. Each map is saved alongside the ``.fbx`` as
        ``<stem>_<key>.png`` AND embedded inside the FBX ``Video`` node so Blender,
        Unreal, Unity, and Maya import textures automatically.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) == 0:
        raise ValueError("Cannot export empty vertex array to FBX.")
    if tris.ndim != 2 or tris.shape[1] not in (3, 4) or len(tris) == 0:
        raise ValueError("FBX export requires triangle (Nx3) or quad (Nx4) faces.")

    # Convert meters -> centimeters (standard FBX 1 unit = 1 cm)
    verts_cm = verts * 100.0

    # FBX PolygonVertexIndex encodes end-of-polygon index as bitwise complement (-idx - 1)
    poly_idx = tris.copy()
    poly_idx[:, -1] = -(poly_idx[:, -1] + 1)

    # Save sidecar PNG textures next to the .fbx and prepare FBX Video/Texture nodes
    tex_channel_map = (
        ("basecolor", "DiffuseColor"),
        ("normal", "NormalMap"),
        ("roughness", "Roughness"),
        ("metalness", "Metalness"),
        ("height", "Bump"),
    )
    saved_textures: list[Path] = []
    tex_entries: list[tuple[str, str, Path, bytes]] = []
    if textures:
        for key, fbx_prop in tex_channel_map:
            img = textures.get(key)
            if img is None:
                continue
            tex_file = target.parent / f"{target.stem}_{key}.png"
            rgb_or_l = img.convert("RGB") if key in ("basecolor", "normal") else img.convert("L")
            png_bytes = _pil_to_png_bytes(rgb_or_l)
            tex_file.write_bytes(png_bytes)
            saved_textures.append(tex_file)
            tex_entries.append((key, fbx_prop, tex_file, png_bytes))

    # Deterministic 64-bit FBX object IDs
    geom_id = 100001
    model_id = 100002
    mat_id = 100003
    next_id = 100100

    # --- Header & GlobalSettings ---
    preamble = _build_maya_preamble(active_take="")
    global_settings = _FBXNode(
        "GlobalSettings",
        children=[
            _FBXNode("Version", [("I", 1000)]),
            _FBXNode(
                "Properties70",
                children=[
                    _prop70("UpAxis", "int", "Integer", "", ("I", 1)),
                    _prop70("UpAxisSign", "int", "Integer", "", ("I", 1)),
                    _prop70("FrontAxis", "int", "Integer", "", ("I", 2)),
                    _prop70("FrontAxisSign", "int", "Integer", "", ("I", 1)),
                    _prop70("CoordAxis", "int", "Integer", "", ("I", 0)),
                    _prop70("CoordAxisSign", "int", "Integer", "", ("I", 1)),
                    _prop70("OriginalUpAxis", "int", "Integer", "", ("I", 1)),
                    _prop70("OriginalUpAxisSign", "int", "Integer", "", ("I", 1)),
                    _prop70("UnitScaleFactor", "double", "Number", "", ("D", 1.0)),
                    _prop70("OriginalUnitScaleFactor", "double", "Number", "", ("D", 1.0)),
                ],
            ),
        ],
    )

    # --- Definitions ---
    def_children = [
        _FBXNode("Version", [("I", 100)]),
        _FBXNode("Count", [("I", 4 + len(tex_entries) * 2)]),
        _FBXNode("ObjectType", [("S", "GlobalSettings")], [_FBXNode("Count", [("I", 1)])]),
        _FBXNode(
            "ObjectType",
            [("S", "Geometry")],
            [_FBXNode("Count", [("I", 1)]), _fbx_mesh_property_template()],
        ),
        _FBXNode(
            "ObjectType",
            [("S", "Model")],
            [_FBXNode("Count", [("I", 1)]), _fbx_node_property_template()],
        ),
        _FBXNode("ObjectType", [("S", "Material")], [_FBXNode("Count", [("I", 1)])]),
    ]
    if tex_entries:
        def_children.append(
            _FBXNode("ObjectType", [("S", "Texture")], [_FBXNode("Count", [("I", len(tex_entries))])])
        )
        def_children.append(
            _FBXNode("ObjectType", [("S", "Video")], [_FBXNode("Count", [("I", len(tex_entries))])])
        )
    definitions = _FBXNode("Definitions", children=def_children)

    # --- Geometry Node ---
    geom_children: list[_FBXNode] = [
        _FBXNode("Properties70", force_block=True),
        _FBXNode("GeometryVersion", [("I", 124)]),
        _FBXNode("Vertices", [("d", verts_cm)]),
        _FBXNode("PolygonVertexIndex", [("i", poly_idx)]),
    ]
    layer_elements: list[_FBXNode] = []

    if normals is not None and len(normals) == len(verts):
        nrm_f64 = np.asarray(normals, dtype=np.float64)
        geom_children.append(
            _FBXNode(
                "LayerElementNormal",
                [("I", 0)],
                children=[
                    _FBXNode("Version", [("I", 101)]),
                    _FBXNode("Name", [("S", "")]),
                    _FBXNode("MappingInformationType", [("S", "ByVertice")]),
                    _FBXNode("ReferenceInformationType", [("S", "Direct")]),
                    _FBXNode("Normals", [("d", nrm_f64)]),
                ],
            )
        )
        layer_elements.append(
            _FBXNode(
                "LayerElement",
                children=[
                    _FBXNode("Type", [("S", "LayerElementNormal")]),
                    _FBXNode("TypedIndex", [("I", 0)]),
                ],
            )
        )

    if uvs is not None and len(uvs) == len(verts):
        uv_f64 = np.asarray(uvs[:, :2], dtype=np.float64)
        uv_idx = tris.ravel().astype(np.int32)
        geom_children.append(
            _FBXNode(
                "LayerElementUV",
                [("I", 0)],
                children=[
                    _FBXNode("Version", [("I", 101)]),
                    _FBXNode("Name", [("S", "UVMap")]),
                    _FBXNode("MappingInformationType", [("S", "ByPolygonVertex")]),
                    _FBXNode("ReferenceInformationType", [("S", "IndexToDirect")]),
                    _FBXNode("UV", [("d", uv_f64)]),
                    _FBXNode("UVIndex", [("i", uv_idx)]),
                ],
            )
        )
        layer_elements.append(
            _FBXNode(
                "LayerElement",
                children=[
                    _FBXNode("Type", [("S", "LayerElementUV")]),
                    _FBXNode("TypedIndex", [("I", 0)]),
                ],
            )
        )

    if colors is not None and len(colors) == len(verts) and not tex_entries:
        rgba = np.ones((len(verts), 4), dtype=np.float64)
        rgba[:, :3] = np.clip(np.asarray(colors, dtype=np.float64), 0.0, 1.0)
        geom_children.append(
            _FBXNode(
                "LayerElementColor",
                [("I", 0)],
                children=[
                    _FBXNode("Version", [("I", 101)]),
                    _FBXNode("Name", [("S", "Col")]),
                    _FBXNode("MappingInformationType", [("S", "ByVertice")]),
                    _FBXNode("ReferenceInformationType", [("S", "Direct")]),
                    _FBXNode("Colors", [("d", rgba)]),
                ],
            )
        )
        layer_elements.append(
            _FBXNode(
                "LayerElement",
                children=[
                    _FBXNode("Type", [("S", "LayerElementColor")]),
                    _FBXNode("TypedIndex", [("I", 0)]),
                ],
            )
        )

    geom_children.append(
        _FBXNode(
            "LayerElementMaterial",
            [("I", 0)],
            children=[
                _FBXNode("Version", [("I", 101)]),
                _FBXNode("Name", [("S", "")]),
                _FBXNode("MappingInformationType", [("S", "AllSame")]),
                _FBXNode("ReferenceInformationType", [("S", "IndexToDirect")]),
                _FBXNode("Materials", [("i", np.array([0], dtype=np.int32))]),
            ],
        )
    )
    layer_elements.append(
        _FBXNode(
            "LayerElement",
            children=[
                _FBXNode("Type", [("S", "LayerElementMaterial")]),
                _FBXNode("TypedIndex", [("I", 0)]),
            ],
        )
    )
    geom_children.append(
        _FBXNode("Layer", [("I", 0)], children=[_FBXNode("Version", [("I", 100)]), *layer_elements])
    )

    geom_node = _FBXNode(
        "Geometry",
        [("L", geom_id), ("S", f"{mesh_name}\x00\x01Geometry".encode("utf-8")), ("S", "Mesh")],
        children=geom_children,
    )

    model_node = _FBXNode(
        "Model",
        [("L", model_id), ("S", f"{mesh_name}\x00\x01Model".encode("utf-8")), ("S", "Mesh")],
        children=[
            _FBXNode("Version", [("I", 232)]),
            _FBXNode(
                "Properties70",
                children=[
                    _prop70("Lcl Translation", "Lcl Translation", "", "A", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("Lcl Rotation", "Lcl Rotation", "", "A", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                    _prop70("Lcl Scaling", "Lcl Scaling", "", "A", ("D", 1.0), ("D", 1.0), ("D", 1.0)),
                ],
            ),
            _FBXNode("MultiLayer", [("I", 0)]),
            _FBXNode("MultiTake", [("I", 0)]),
            _FBXNode("Shading", [("C", True)]),
            _FBXNode("Culling", [("S", "CullingOff")]),
        ],
    )

    mat_node = _FBXNode(
        "Material",
        [("L", mat_id), ("S", b"AirtestryPBR\x00\x01Material"), ("S", "")],
        children=[
            _FBXNode("Version", [("I", 102)]),
            _FBXNode("ShadingModel", [("S", "phong")]),
            _FBXNode("MultiLayer", [("I", 0)]),
            _FBXNode(
                "Properties70",
                children=[
                    _prop70("DiffuseColor", "Color", "", "A", ("D", 0.8), ("D", 0.8), ("D", 0.8)),
                    _prop70("SpecularColor", "Color", "", "A", ("D", 0.2), ("D", 0.2), ("D", 0.2)),
                    _prop70("Shininess", "Number", "", "A", ("D", 20.0)),
                    _prop70("Opacity", "Number", "", "A", ("D", 1.0)),
                ],
            ),
        ],
    )

    objects_children: list[_FBXNode] = [geom_node, model_node, mat_node]
    connections_children: list[_FBXNode] = [
        _FBXNode("C", [("S", "OO"), ("L", model_id), ("L", 0)]),
        _FBXNode("C", [("S", "OO"), ("L", geom_id), ("L", model_id)]),
        _FBXNode("C", [("S", "OO"), ("L", mat_id), ("L", model_id)]),
    ]

    # Attach Texture + embedded Video nodes for each PBR map
    for key, fbx_prop, tex_file, png_bytes in tex_entries:
        vid_id = next_id
        tex_id = next_id + 1
        next_id += 2
        rel_name = tex_file.name
        abs_name = str(tex_file.resolve())

        vid_node = _FBXNode(
            "Video",
            [("L", vid_id), ("S", f"{key}_video\x00\x01Video".encode("utf-8")), ("S", "Clip")],
            children=[
                _FBXNode("Type", [("S", "Clip")]),
                _FBXNode(
                    "Properties70",
                    children=[_prop70("Path", "KString", "XRefUrl", "", ("S", abs_name))],
                ),
                _FBXNode("UseMipMap", [("I", 0)]),
                _FBXNode("Filename", [("S", abs_name)]),
                _FBXNode("RelativeFilename", [("S", rel_name)]),
                _FBXNode("Content", [("R", png_bytes)]),
            ],
        )
        tex_node = _FBXNode(
            "Texture",
            [("L", tex_id), ("S", f"{key}_tex\x00\x01Texture".encode("utf-8")), ("S", "")],
            children=[
                _FBXNode("Type", [("S", "TextureVideoClip")]),
                _FBXNode("Version", [("I", 202)]),
                _FBXNode("TextureName", [("S", f"{key}_tex\x00\x01Texture".encode("utf-8"))]),
                _FBXNode(
                    "Properties70",
                    children=[
                        _prop70("UVSet", "KString", "", "", ("S", "UVMap")),
                        _prop70("UseMaterial", "bool", "", "", ("I", 1)),
                    ],
                ),
                _FBXNode("Media", [("S", f"{key}_video\x00\x01Video".encode("utf-8"))]),
                _FBXNode("FileName", [("S", abs_name)]),
                _FBXNode("RelativeFilename", [("S", rel_name)]),
                _FBXNode("ModelUVTranslation", [("D", 0.0), ("D", 0.0)]),
                _FBXNode("ModelUVScaling", [("D", 1.0), ("D", 1.0)]),
                _FBXNode("Texture_Alpha_Source", [("S", "None")]),
            ],
        )
        objects_children.append(vid_node)
        objects_children.append(tex_node)
        connections_children.append(_FBXNode("C", [("S", "OO"), ("L", vid_id), ("L", tex_id)]))
        connections_children.append(_FBXNode("C", [("S", "OP"), ("L", tex_id), ("L", mat_id), ("S", fbx_prop)]))
        # Also connect standard Stingray/Maya PBR sockets so Blender & Maya auto-wire Roughness/Metallic
        if key == "roughness":
            connections_children.append(
                _FBXNode("C", [("S", "OP"), ("L", tex_id), ("L", mat_id), ("S", "Maya|roughness")])
            )
        elif key == "metalness":
            connections_children.append(
                _FBXNode("C", [("S", "OP"), ("L", tex_id), ("L", mat_id), ("S", "Maya|metallic")])
            )

    fbx_bytes = _serialize_fbx(
        [
            *preamble[:4],
            global_settings,
            *preamble[4:],
            definitions,
            _FBXNode("Objects", children=objects_children, force_block=True),
            _FBXNode("Connections", children=connections_children, force_block=True),
            _FBXNode("Takes", children=[_FBXNode("Current", [("S", "")])]),
        ]
    )
    target.write_bytes(fbx_bytes)
    return target, saved_textures


# ── Animated 3D Skeleton FBX 7.4 Binary Exporter (Animation & Mocap) ──

_FBX_KTIME_PER_SEC = 46186158000


def _rotmat_to_euler_xyz_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Convert a 3x3 rotation matrix to XYZ extrinsic/intrinsic Euler angles in degrees."""
    sy = float(np.clip(R[0, 2], -1.0, 1.0))
    y = float(np.arcsin(sy))
    if abs(sy) < 0.99999:
        x = float(np.arctan2(-R[1, 2], R[2, 2]))
        z = float(np.arctan2(-R[0, 1], R[0, 0]))
    else:
        x = float(np.arctan2(R[2, 1], R[1, 1]))
        z = 0.0
    return (float(np.degrees(x)), float(np.degrees(y)), float(np.degrees(z)))


def _align_vec_rotmat(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Shortest-arc 3x3 rotation matrix mapping unit vector src -> dst."""
    a = src / max(float(np.linalg.norm(src)), 1e-8)
    b = dst / max(float(np.linalg.norm(dst)), 1e-8)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 0.99999:
        return np.eye(3, dtype=np.float64)
    if c < -0.99999:
        ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            ortho = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        axis = np.cross(a, ortho)
        axis /= max(float(np.linalg.norm(axis)), 1e-8)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + 2.0 * (K @ K)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / max(s * s, 1e-12))


def export_skeleton_to_fbx(
    output_path: str | Path,
    joints: np.ndarray,
    parents: list[int] | np.ndarray,
    joint_names: list[str] | None = None,
    fps: float = 30.0,
    take_name: str = "AirtestryTake",
    camera: Any | None = None,
) -> Path:
    """Export an animated 3D skeleton ``joints`` (T, J, 3) (+Y up, meters) to Binary FBX 7.4."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(joints, dtype=np.float64)
    if pts.ndim != 3 or pts.shape[0] == 0 or pts.shape[1] == 0:
        raise ValueError("Cannot export empty skeleton animation to FBX.")

    n_frames, n_joints, _ = pts.shape
    parent_list = [int(p) for p in parents]
    if len(parent_list) != n_joints:
        raise ValueError(f"parents length ({len(parent_list)}) != joints ({n_joints})")
    names = (
        list(joint_names)
        if joint_names and len(joint_names) == n_joints
        else [f"Joint_{i:02d}" for i in range(n_joints)]
    )

    # Convert meters -> centimeters (standard FBX unit)
    pts_cm = pts * 100.0
    children_map: list[list[int]] = [[] for _ in range(n_joints)]
    root_idx = 0
    for j, p in enumerate(parent_list):
        if 0 <= p < n_joints and p != j:
            children_map[p].append(j)
        else:
            root_idx = j

    # Frame-0 rest bone offsets in cm
    rest_offsets = np.zeros((n_joints, 3), dtype=np.float64)
    rest_offsets[root_idx] = pts_cm[0, root_idx]
    for j in range(n_joints):
        p = parent_list[j]
        if 0 <= p < n_joints and p != j:
            rest_offsets[j] = pts_cm[0, j] - pts_cm[0, p]

    # Compute per-frame global & local rotations for every non-leaf joint via child direction alignment
    local_eulers = np.zeros((n_frames, n_joints, 3), dtype=np.float32)
    root_trans = pts_cm[:, root_idx, :].astype(np.float32)

    for f in range(n_frames):
        global_R = [np.eye(3, dtype=np.float64) for _ in range(n_joints)]
        # Traverse joints top-down (BFS from root)
        queue = [root_idx]
        visited = {root_idx}
        while queue:
            j = queue.pop(0)
            p = parent_list[j]
            parent_R = global_R[p] if (0 <= p < n_joints and p != j) else np.eye(3, dtype=np.float64)
            kids = children_map[j]
            if kids:
                # Primary bone direction from rest pose vs current frame (average over children if branching)
                rest_dir = np.mean([rest_offsets[c] for c in kids], axis=0)
                pose_dir = np.mean([pts_cm[f, c] - pts_cm[f, j] for c in kids], axis=0)
                if np.linalg.norm(rest_dir) > 1e-4 and np.linalg.norm(pose_dir) > 1e-4:
                    rest_in_parent = parent_R @ rest_dir
                    delta_R = _align_vec_rotmat(rest_in_parent, pose_dir)
                    global_R[j] = delta_R @ parent_R
                else:
                    global_R[j] = parent_R
            else:
                global_R[j] = parent_R

            local_R = parent_R.T @ global_R[j]
            local_eulers[f, j] = _rotmat_to_euler_xyz_deg(local_R)
            for c in kids:
                if c not in visited:
                    visited.add(c)
                    queue.append(c)

    # Unwrap Euler angles across frames to prevent 360° gimbal-flip pops
    local_eulers = np.degrees(np.unwrap(np.radians(local_eulers), axis=0)).astype(np.float32)

    fps_val = max(1.0, float(fps))
    dt_ticks = int(round(_FBX_KTIME_PER_SEC / fps_val))
    key_times = np.arange(n_frames, dtype=np.int64) * dt_ticks
    stop_time = int(key_times[-1]) if n_frames > 1 else dt_ticks

    # Object IDs
    stack_id = 200001
    layer_id = 200002
    model_ids = [300000 + j for j in range(n_joints)]
    attr_ids = [400000 + j for j in range(n_joints)]
    next_id = 500000

    objects: list[_FBXNode] = []
    connections: list[_FBXNode] = []

    # AnimationStack + AnimationLayer
    objects.append(
        _FBXNode(
            "AnimationStack",
            [("L", stack_id), ("S", f"{take_name}\x00\x01AnimStack".encode("utf-8")), ("S", "")],
            children=[
                _FBXNode(
                    "Properties70",
                    children=[
                        _prop70("LocalStop", "KTime", "Time", "", ("L", stop_time)),
                        _prop70("ReferenceStop", "KTime", "Time", "", ("L", stop_time)),
                    ],
                )
            ],
        )
    )
    objects.append(
        _FBXNode(
            "AnimationLayer",
            [("L", layer_id), ("S", b"BaseLayer\x00\x01AnimLayer"), ("S", "")],
            force_block=True,
        )
    )
    connections.append(_FBXNode("C", [("S", "OO"), ("L", layer_id), ("L", stack_id)]))

    # Skeleton LimbNode models + NodeAttributes
    for j in range(n_joints):
        jname = names[j]
        mid = model_ids[j]
        aid = attr_ids[j]
        off = rest_offsets[j]
        node_type = "Root" if j == root_idx else "LimbNode"

        objects.append(
            _FBXNode(
                "NodeAttribute",
                [("L", aid), ("S", f"{jname}\x00\x01NodeAttribute".encode("utf-8")), ("S", "LimbNode")],
                children=[
                    _FBXNode("TypeFlags", [("S", "Skeleton")]),
                    _FBXNode("Properties70", children=[_prop70("Size", "double", "Number", "", ("D", 1.0))]),
                ],
            )
        )
        objects.append(
            _FBXNode(
                "Model",
                [("L", mid), ("S", f"{jname}\x00\x01Model".encode("utf-8")), ("S", node_type)],
                children=[
                    _FBXNode("Version", [("I", 232)]),
                    _FBXNode(
                        "Properties70",
                        children=[
                            _prop70(
                                "Lcl Translation", "Lcl Translation", "", "A",
                                ("D", float(off[0])), ("D", float(off[1])), ("D", float(off[2])),
                            ),
                            _prop70("Lcl Rotation", "Lcl Rotation", "", "A", ("D", 0.0), ("D", 0.0), ("D", 0.0)),
                            _prop70("Lcl Scaling", "Lcl Scaling", "", "A", ("D", 1.0), ("D", 1.0), ("D", 1.0)),
                        ],
                    ),
                    _FBXNode("MultiLayer", [("I", 0)]),
                    _FBXNode("MultiTake", [("I", 0)]),
                    _FBXNode("Shading", [("C", True)]),
                    _FBXNode("Culling", [("S", "CullingOff")]),
                ],
            )
        )
        connections.append(_FBXNode("C", [("S", "OO"), ("L", aid), ("L", mid)]))
        p = parent_list[j]
        parent_obj_id = model_ids[p] if (0 <= p < n_joints and p != j) else 0
        connections.append(_FBXNode("C", [("S", "OO"), ("L", mid), ("L", parent_obj_id)]))

    def _add_anim_vec3(model_id: int, prop_name: str, short_name: str, values: np.ndarray) -> None:
        nonlocal next_id
        cn_id = next_id
        next_id += 1
        objects.append(
            _FBXNode(
                "AnimationCurveNode",
                [("L", cn_id), ("S", f"{short_name}\x00\x01AnimCurveNode".encode("utf-8")), ("S", "")],
                children=[
                    _FBXNode(
                        "Properties70",
                        children=[
                            _prop70("d|X", "Number", "", "A", ("D", float(values[0, 0]))),
                            _prop70("d|Y", "Number", "", "A", ("D", float(values[0, 1]))),
                            _prop70("d|Z", "Number", "", "A", ("D", float(values[0, 2]))),
                        ],
                    )
                ],
            )
        )
        connections.append(_FBXNode("C", [("S", "OO"), ("L", cn_id), ("L", layer_id)]))
        connections.append(_FBXNode("C", [("S", "OP"), ("L", cn_id), ("L", model_id), ("S", prop_name)]))

        for axis_i, axis_prop in enumerate(("d|X", "d|Y", "d|Z")):
            cid = next_id
            next_id += 1
            vals_f32 = np.ascontiguousarray(values[:, axis_i], dtype=np.float32)
            objects.append(
                _FBXNode(
                    "AnimationCurve",
                    [("L", cid), ("S", b"\x00\x01AnimCurve"), ("S", "")],
                    children=[
                        _FBXNode("Default", [("D", float(vals_f32[0]))]),
                        _FBXNode("KeyVer", [("I", 4008)]),
                        _FBXNode("KeyTime", [("l", key_times)]),
                        _FBXNode("KeyValueFloat", [("f", vals_f32)]),
                        _FBXNode("KeyAttrFlags", [("i", np.array([24836], dtype=np.int32))]),
                        _FBXNode("KeyAttrDataFloat", [("f", np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32))]),
                        _FBXNode("KeyAttrRefCount", [("i", np.array([n_frames], dtype=np.int32))]),
                    ],
                )
            )
            connections.append(_FBXNode("C", [("S", "OP"), ("L", cid), ("L", cn_id), ("S", axis_prop)]))

    # Animate root translation + every joint's local XYZ rotation
    _add_anim_vec3(model_ids[root_idx], "Lcl Translation", "T", root_trans)
    for j in range(n_joints):
        if children_map[j]:
            _add_anim_vec3(model_ids[j], "Lcl Rotation", "R", local_eulers[:, j, :])

    # Optional animated mocap camera (FBX Camera looks along +X, +Y up, +Z right)
    if camera is not None and getattr(camera, "positions", None) is not None and getattr(camera, "rotations", None) is not None:
        cam_pos_m = np.asarray(camera.positions, dtype=np.float64)
        cam_rot = np.asarray(camera.rotations, dtype=np.float64)
        if cam_pos_m.ndim == 2 and len(cam_pos_m) > 0 and cam_rot.ndim == 3:
            cam_trans = np.zeros((n_frames, 3), dtype=np.float32)
            cam_eulers = np.zeros((n_frames, 3), dtype=np.float32)
            for f in range(n_frames):
                fi = min(f, len(cam_pos_m) - 1, len(cam_rot) - 1)
                cam_trans[f] = (cam_pos_m[fi] * 100.0).astype(np.float32)
                R_c2w = cam_rot[fi]
                # Map FBX camera local (+X fwd, +Y up, +Z right) -> OpenCV (+Z fwd, -Y up, +X right)
                R_fbx_cam = np.column_stack([R_c2w[:, 2], -R_c2w[:, 1], R_c2w[:, 0]])
                cam_eulers[f] = _rotmat_to_euler_xyz_deg(R_fbx_cam)
            cam_eulers = np.degrees(np.unwrap(np.radians(cam_eulers), axis=0)).astype(np.float32)

            cam_model_id = next_id
            next_id += 1
            cam_attr_id = next_id
            next_id += 1

            focal_mm = float(getattr(camera, "focal_length_mm", 35.0))
            fov_y = float(getattr(camera, "fov_y_deg", 45.0))
            img_w = max(1, int(getattr(camera, "image_width", 1920)))
            img_h = max(1, int(getattr(camera, "image_height", 1080)))
            film_w_in = 36.0 / 25.4
            film_h_in = (36.0 * (img_h / float(img_w))) / 25.4

            objects.append(
                _FBXNode(
                    "NodeAttribute",
                    [("L", cam_attr_id), ("S", b"MocapCamera\x00\x01NodeAttribute"), ("S", "Camera")],
                    children=[
                        _FBXNode("TypeFlags", [("S", "Camera")]),
                        _FBXNode("GeometryVersion", [("I", 124)]),
                        _FBXNode(
                            "Properties70",
                            children=[
                                _prop70("FocalLength", "Number", "", "A", ("D", focal_mm)),
                                _prop70("FilmWidth", "double", "Number", "", ("D", film_w_in)),
                                _prop70("FilmHeight", "double", "Number", "", ("D", film_h_in)),
                                _prop70("FieldOfView", "FieldOfView", "", "A", ("D", fov_y)),
                                _prop70("FieldOfViewY", "FieldOfViewY", "", "A", ("D", fov_y)),
                                _prop70("CameraProjectionType", "enum", "", "", ("I", 0)),
                                _prop70("NearPlane", "double", "Number", "", ("D", 10.0)),
                                _prop70("FarPlane", "double", "Number", "", ("D", 10000.0)),
                            ],
                        ),
                    ],
                )
            )
            objects.append(
                _FBXNode(
                    "Model",
                    [("L", cam_model_id), ("S", b"MocapCamera\x00\x01Model"), ("S", "Camera")],
                    children=[
                        _FBXNode("Version", [("I", 232)]),
                        _FBXNode(
                            "Properties70",
                            children=[
                                _prop70(
                                    "Lcl Translation", "Lcl Translation", "", "A",
                                    ("D", float(cam_trans[0, 0])),
                                    ("D", float(cam_trans[0, 1])),
                                    ("D", float(cam_trans[0, 2])),
                                ),
                                _prop70(
                                    "Lcl Rotation", "Lcl Rotation", "", "A",
                                    ("D", float(cam_eulers[0, 0])),
                                    ("D", float(cam_eulers[0, 1])),
                                    ("D", float(cam_eulers[0, 2])),
                                ),
                                _prop70("Lcl Scaling", "Lcl Scaling", "", "A", ("D", 1.0), ("D", 1.0), ("D", 1.0)),
                            ],
                        ),
                        _FBXNode("Shading", [("C", True)]),
                        _FBXNode("Culling", [("S", "CullingOff")]),
                    ],
                )
            )
            connections.append(_FBXNode("C", [("S", "OO"), ("L", cam_attr_id), ("L", cam_model_id)]))
            connections.append(_FBXNode("C", [("S", "OO"), ("L", cam_model_id), ("L", 0)]))
            _add_anim_vec3(cam_model_id, "Lcl Translation", "T", cam_trans)
            _add_anim_vec3(cam_model_id, "Lcl Rotation", "R", cam_eulers)

    # Count object types for Definitions
    type_counts: dict[str, int] = {}
    for obj in objects:
        type_counts[obj.name] = type_counts.get(obj.name, 0) + 1

    preamble = _build_maya_preamble(active_take=take_name)
    global_settings = _FBXNode(
        "GlobalSettings",
        children=[
            _FBXNode("Version", [("I", 1000)]),
            _FBXNode(
                "Properties70",
                children=[
                    _prop70("UpAxis", "int", "Integer", "", ("I", 1)),
                    _prop70("UpAxisSign", "int", "Integer", "", ("I", 1)),
                    _prop70("FrontAxis", "int", "Integer", "", ("I", 2)),
                    _prop70("FrontAxisSign", "int", "Integer", "", ("I", 1)),
                    _prop70("CoordAxis", "int", "Integer", "", ("I", 0)),
                    _prop70("CoordAxisSign", "int", "Integer", "", ("I", 1)),
                    _prop70("UnitScaleFactor", "double", "Number", "", ("D", 1.0)),
                    _prop70("TimeMode", "enum", "", "", ("I", 6)),  # 30 fps default
                    _prop70("CustomFrameRate", "double", "Number", "", ("D", fps_val)),
                ],
            ),
        ],
    )
    def_children = [
        _FBXNode("Version", [("I", 100)]),
        _FBXNode("Count", [("I", 1 + sum(type_counts.values()))]),
        _FBXNode("ObjectType", [("S", "GlobalSettings")], [_FBXNode("Count", [("I", 1)])]),
    ]
    for tname, cnt in type_counts.items():
        ot_kids = [_FBXNode("Count", [("I", cnt)])]
        if tname == "Model":
            ot_kids.append(_fbx_node_property_template())
        def_children.append(_FBXNode("ObjectType", [("S", tname)], ot_kids))

    takes_node = _FBXNode(
        "Takes",
        children=[
            _FBXNode("Current", [("S", take_name)]),
            _FBXNode(
                "Take",
                [("S", take_name)],
                children=[
                    _FBXNode("FileName", [("S", f"{take_name}.tak")]),
                    _FBXNode("LocalTime", [("L", 0), ("L", stop_time)]),
                    _FBXNode("ReferenceTime", [("L", 0), ("L", stop_time)]),
                ],
            ),
        ],
    )

    fbx_bytes = _serialize_fbx(
        [
            *preamble[:4],
            global_settings,
            *preamble[4:],
            _FBXNode("Definitions", children=def_children),
            _FBXNode("Objects", children=objects, force_block=True),
            _FBXNode("Connections", children=connections, force_block=True),
            takes_node,
        ]
    )
    target.write_bytes(fbx_bytes)
    return target

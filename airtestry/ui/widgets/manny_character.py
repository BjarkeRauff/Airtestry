"""LBS-skinned UE5 Manny 3D character mesh driven by Kimodo (SOMA-77/30) or ExMR (SMPL-X 55/22)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from airtestry.core.paths import PROJECT_ROOT

MANNY_NPZ_PATH: Path = PROJECT_ROOT / "assets" / "characters" / "manny.npz"

# 19 body bones + 30 finger phalanges (3 segments x 5 fingers x 2 hands) = 49 canonical bones
_BODY_BONES: tuple[str, ...] = (
    "pelvis",       # 0
    "spine1",       # 1
    "chest",        # 2
    "neck",         # 3
    "head",         # 4
    "l_clavicle",   # 5
    "l_upperarm",   # 6
    "l_lowerarm",   # 7
    "l_hand",       # 8
    "r_clavicle",   # 9
    "r_upperarm",   # 10
    "r_lowerarm",   # 11
    "r_hand",       # 12
    "l_thigh",      # 13
    "l_calf",       # 14
    "l_foot",       # 15
    "r_thigh",      # 16
    "r_calf",       # 17
    "r_foot",       # 18
)

_FINGER_ORDER: tuple[str, ...] = ("index", "middle", "ring", "pinky", "thumb")
_FINGER_BONES: tuple[str, ...] = tuple(
    f"{side}_{finger}_{seg}"
    for side in ("l", "r")
    for finger in _FINGER_ORDER
    for seg in (1, 2, 3)
)
CANONICAL_BONES: tuple[str, ...] = _BODY_BONES + _FINGER_BONES
BONE_IDX: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_BONES)}
NUM_CANONICAL = len(CANONICAL_BONES)

# Exact UE5 Manny sparse joint IDs (1..79) -> 49 canonical bone indices
_MANNY_JOINT_TO_CANONICAL: dict[int, int] = {
    1: BONE_IDX["pelvis"],
    2: BONE_IDX["spine1"], 3: BONE_IDX["spine1"], 4: BONE_IDX["spine1"],
    5: BONE_IDX["chest"], 6: BONE_IDX["chest"],
    7: BONE_IDX["neck"], 8: BONE_IDX["neck"],
    9: BONE_IDX["head"],
    10: BONE_IDX["l_clavicle"],
    11: BONE_IDX["l_upperarm"], 35: BONE_IDX["l_upperarm"], 36: BONE_IDX["l_upperarm"],
    12: BONE_IDX["l_lowerarm"], 13: BONE_IDX["l_lowerarm"], 14: BONE_IDX["l_lowerarm"],
    15: BONE_IDX["l_hand"],
    # Left fingers (metacarpals stay with palm/hand, phalanges 1..3 articulate)
    16: BONE_IDX["l_hand"], 17: BONE_IDX["l_index_1"], 18: BONE_IDX["l_index_2"], 19: BONE_IDX["l_index_3"],
    20: BONE_IDX["l_hand"], 21: BONE_IDX["l_middle_1"], 22: BONE_IDX["l_middle_2"], 23: BONE_IDX["l_middle_3"],
    24: BONE_IDX["l_thumb_1"], 25: BONE_IDX["l_thumb_2"], 26: BONE_IDX["l_thumb_3"],
    27: BONE_IDX["l_hand"], 28: BONE_IDX["l_pinky_1"], 29: BONE_IDX["l_pinky_2"], 30: BONE_IDX["l_pinky_3"],
    31: BONE_IDX["l_hand"], 32: BONE_IDX["l_ring_1"], 33: BONE_IDX["l_ring_2"], 34: BONE_IDX["l_ring_3"],
    37: BONE_IDX["r_clavicle"],
    38: BONE_IDX["r_upperarm"], 62: BONE_IDX["r_upperarm"], 63: BONE_IDX["r_upperarm"],
    39: BONE_IDX["r_lowerarm"], 40: BONE_IDX["r_lowerarm"], 41: BONE_IDX["r_lowerarm"],
    42: BONE_IDX["r_hand"],
    # Right fingers
    43: BONE_IDX["r_hand"], 44: BONE_IDX["r_pinky_1"], 45: BONE_IDX["r_pinky_2"], 46: BONE_IDX["r_pinky_3"],
    47: BONE_IDX["r_hand"], 48: BONE_IDX["r_ring_1"], 49: BONE_IDX["r_ring_2"], 50: BONE_IDX["r_ring_3"],
    51: BONE_IDX["r_hand"], 52: BONE_IDX["r_middle_1"], 53: BONE_IDX["r_middle_2"], 54: BONE_IDX["r_middle_3"],
    55: BONE_IDX["r_hand"], 56: BONE_IDX["r_index_1"], 57: BONE_IDX["r_index_2"], 58: BONE_IDX["r_index_3"],
    59: BONE_IDX["r_thumb_1"], 60: BONE_IDX["r_thumb_2"], 61: BONE_IDX["r_thumb_3"],
    # Legs
    72: BONE_IDX["l_thigh"], 78: BONE_IDX["l_thigh"], 79: BONE_IDX["l_thigh"],
    73: BONE_IDX["l_calf"], 76: BONE_IDX["l_calf"], 77: BONE_IDX["l_calf"],
    74: BONE_IDX["l_foot"], 75: BONE_IDX["l_foot"],
    64: BONE_IDX["r_thigh"], 70: BONE_IDX["r_thigh"], 71: BONE_IDX["r_thigh"],
    65: BONE_IDX["r_calf"], 68: BONE_IDX["r_calf"], 69: BONE_IDX["r_calf"],
    66: BONE_IDX["r_foot"], 67: BONE_IDX["r_foot"],
}

# Rest-pose body anchors of UE5 Manny in Airtestry (+Y up, +Z forward, meters)
_MANNY_BIND_BODY: dict[str, tuple[float, float, float]] = {
    "pelvis":      ( 0.000, 0.960,  0.015),
    "spine1":      ( 0.000, 1.120,  0.025),
    "chest":       ( 0.000, 1.380,  0.015),
    "neck":        ( 0.000, 1.560, -0.015),
    "head":        ( 0.000, 1.670,  0.020),
    "head_top":    ( 0.000, 1.800,  0.020),
    "l_clavicle":  ( 0.060, 1.440, -0.020),
    "l_shoulder":  ( 0.170, 1.430, -0.030),
    "l_elbow":     ( 0.345, 1.215, -0.020),
    "l_wrist":     ( 0.480, 1.035,  0.155),
    "l_hand_end":  ( 0.525, 0.965,  0.220),
    "r_clavicle":  (-0.060, 1.440, -0.020),
    "r_shoulder":  (-0.170, 1.430, -0.030),
    "r_elbow":     (-0.345, 1.215, -0.020),
    "r_wrist":     (-0.480, 1.035,  0.155),
    "r_hand_end":  (-0.525, 0.965,  0.220),
    "l_hip":       ( 0.095, 0.910,  0.020),
    "l_knee":      ( 0.130, 0.490,  0.025),
    "l_ankle":     ( 0.145, 0.075, -0.010),
    "l_toe":       ( 0.160, 0.018,  0.175),
    "r_hip":       (-0.095, 0.910,  0.020),
    "r_knee":      (-0.130, 0.490,  0.025),
    "r_ankle":     (-0.145, 0.075, -0.010),
    "r_toe":       (-0.160, 0.018,  0.175),
}

# UE5 Manny joint IDs for the 3 phalanges of each finger (used to compute exact bind-pose centroids)
_MANNY_FINGER_JIDS: dict[str, tuple[int, int, int]] = {
    "l_index":  (17, 18, 19),
    "l_middle": (21, 22, 23),
    "l_ring":   (32, 33, 34),
    "l_pinky":  (28, 29, 30),
    "l_thumb":  (24, 25, 26),
    "r_index":  (56, 57, 58),
    "r_middle": (52, 53, 54),
    "r_ring":   (48, 49, 50),
    "r_pinky":  (44, 45, 46),
    "r_thumb":  (59, 60, 61),
}


def _norm(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-6 else fallback


def _make_frame(primary: np.ndarray, hint_x: np.ndarray) -> np.ndarray:
    """Build a right-handed orthonormal 3x3 rotation matrix with Y=primary and X aligned to hint_x."""
    y = _norm(primary, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    z = np.cross(hint_x, y)
    if float(np.linalg.norm(z)) < 1e-5:
        alt = (
            np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if abs(y[2]) < 0.9
            else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        )
        z = np.cross(alt, y)
    z = _norm(z, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _compute_canonical_frames(
    j: dict[str, np.ndarray],
    fingers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (R[49,3,3], t[49,3]) orthonormal frames for body + all 30 finger phalanges."""
    R = np.zeros((NUM_CANONICAL, 3, 3), dtype=np.float32)
    t = np.zeros((NUM_CANONICAL, 3), dtype=np.float32)

    pelvis_x = _norm(j["l_hip"] - j["r_hip"], np.array([1.0, 0.0, 0.0], dtype=np.float32))
    chest_x = _norm(j["l_shoulder"] - j["r_shoulder"], pelvis_x)
    torso_up = _norm(j["chest"] - j["pelvis"], np.array([0.0, 1.0, 0.0], dtype=np.float32))
    torso_fwd = _norm(np.cross(torso_up, chest_x), np.array([0.0, 0.0, 1.0], dtype=np.float32))

    # Spine & head
    R[0], t[0] = _make_frame(j["spine1"] - j["pelvis"], pelvis_x), j["pelvis"]
    R[1], t[1] = _make_frame(j["chest"] - j["spine1"], 0.5 * (pelvis_x + chest_x)), j["spine1"]
    R[2], t[2] = _make_frame(j["neck"] - j["chest"], chest_x), j["chest"]
    R[3], t[3] = _make_frame(j["head"] - j["neck"], chest_x), j["neck"]
    R[4], t[4] = _make_frame(j["head_top"] - j["head"], chest_x), j["head"]

    # Arms: orient hands using true palm across vector (index -> pinky) when fingers exist!
    l_palm_x = torso_fwd
    r_palm_x = torso_fwd
    l_hand_dir = j["l_hand_end"] - j["l_wrist"]
    r_hand_dir = j["r_hand_end"] - j["r_wrist"]
    if fingers:
        if "l_index" in fingers and "l_pinky" in fingers:
            l_palm_x = _norm(fingers["l_index"][0] - fingers["l_pinky"][0], torso_fwd)
        if "l_middle" in fingers:
            l_hand_dir = fingers["l_middle"][0] - j["l_wrist"]
        if "r_index" in fingers and "r_pinky" in fingers:
            r_palm_x = _norm(fingers["r_index"][0] - fingers["r_pinky"][0], torso_fwd)
        if "r_middle" in fingers:
            r_hand_dir = fingers["r_middle"][0] - j["r_wrist"]

    # Left arm
    R[5], t[5] = _make_frame(j["l_shoulder"] - j["l_clavicle"], torso_fwd), j["l_clavicle"]
    R[6], t[6] = _make_frame(j["l_elbow"] - j["l_shoulder"], torso_fwd), j["l_shoulder"]
    R[7], t[7] = _make_frame(j["l_wrist"] - j["l_elbow"], l_palm_x), j["l_elbow"]
    R[8], t[8] = _make_frame(l_hand_dir, l_palm_x), j["l_wrist"]

    # Right arm
    R[9], t[9] = _make_frame(j["r_shoulder"] - j["r_clavicle"], torso_fwd), j["r_clavicle"]
    R[10], t[10] = _make_frame(j["r_elbow"] - j["r_shoulder"], torso_fwd), j["r_shoulder"]
    R[11], t[11] = _make_frame(j["r_wrist"] - j["r_elbow"], r_palm_x), j["r_elbow"]
    R[12], t[12] = _make_frame(r_hand_dir, r_palm_x), j["r_wrist"]

    # Left & Right legs
    R[13], t[13] = _make_frame(j["l_knee"] - j["l_hip"], pelvis_x), j["l_hip"]
    R[14], t[14] = _make_frame(j["l_ankle"] - j["l_knee"], pelvis_x), j["l_knee"]
    R[15], t[15] = _make_frame(j["l_toe"] - j["l_ankle"], pelvis_x), j["l_ankle"]

    R[16], t[16] = _make_frame(j["r_knee"] - j["r_hip"], pelvis_x), j["r_hip"]
    R[17], t[17] = _make_frame(j["r_ankle"] - j["r_knee"], pelvis_x), j["r_knee"]
    R[18], t[18] = _make_frame(j["r_toe"] - j["r_ankle"], pelvis_x), j["r_ankle"]

    # 30 Finger phalanges (fall back cleanly to parent hand frame if finger joints aren't present)
    for side in ("l", "r"):
        hand_idx = BONE_IDX[f"{side}_hand"]
        palm_x = l_palm_x if side == "l" else r_palm_x
        for finger in _FINGER_ORDER:
            fkey = f"{side}_{finger}"
            pts = fingers.get(fkey) if fingers else None
            if pts is not None:
                p0, p1, p2, p3 = pts
                R[BONE_IDX[f"{fkey}_1"]], t[BONE_IDX[f"{fkey}_1"]] = _make_frame(p1 - p0, palm_x), p0
                R[BONE_IDX[f"{fkey}_2"]], t[BONE_IDX[f"{fkey}_2"]] = _make_frame(p2 - p1, palm_x), p1
                R[BONE_IDX[f"{fkey}_3"]], t[BONE_IDX[f"{fkey}_3"]] = _make_frame(p3 - p2, palm_x), p2
            else:
                for seg in (1, 2, 3):
                    bi = BONE_IDX[f"{fkey}_{seg}"]
                    R[bi], t[bi] = R[hand_idx], t[hand_idx]

    return R, t


def _finger_chain(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, tip: np.ndarray | None = None):
    if tip is None:
        tip = p2 + (p2 - p1) * 0.75
    return (p0, p1, p2, tip)


def _extract_anchors_from_frame(
    frame: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] | None:
    """Extract body + finger anchors from Kimodo SOMA-77, SOMA-30, or ExMR SMPL-X 55/22."""
    n = len(frame)

    if n == 77:
        # Kimodo SOMASkeleton77 layout (full body + 10 fingers)
        neck = 0.5 * (frame[4] + frame[5])
        head = frame[6]
        body = {
            "pelvis": frame[0],
            "spine1": 0.5 * (frame[1] + frame[2]),
            "chest": frame[3],
            "neck": neck,
            "head": head,
            "head_top": frame[7],
            "l_clavicle": frame[11],
            "l_shoulder": frame[12],
            "l_elbow": frame[13],
            "l_wrist": frame[14],
            "l_hand_end": frame[25],  # LeftHandMiddle2
            "r_clavicle": frame[39],
            "r_shoulder": frame[40],
            "r_elbow": frame[41],
            "r_wrist": frame[42],
            "r_hand_end": frame[53],  # RightHandMiddle2
            "l_hip": frame[67],
            "l_knee": frame[68],
            "l_ankle": frame[69],
            "l_toe": frame[70],
            "r_hip": frame[72],
            "r_knee": frame[73],
            "r_ankle": frame[74],
            "r_toe": frame[75],
        }
        fingers = {
            "l_thumb":  _finger_chain(frame[15], frame[16], frame[17], frame[18]),
            "l_index":  _finger_chain(frame[20], frame[21], frame[22], frame[23]),
            "l_middle": _finger_chain(frame[25], frame[26], frame[27], frame[28]),
            "l_ring":   _finger_chain(frame[30], frame[31], frame[32], frame[33]),
            "l_pinky":  _finger_chain(frame[35], frame[36], frame[37], frame[38]),
            "r_thumb":  _finger_chain(frame[43], frame[44], frame[45], frame[46]),
            "r_index":  _finger_chain(frame[48], frame[49], frame[50], frame[51]),
            "r_middle": _finger_chain(frame[53], frame[54], frame[55], frame[56]),
            "r_ring":   _finger_chain(frame[58], frame[59], frame[60], frame[61]),
            "r_pinky":  _finger_chain(frame[63], frame[64], frame[65], frame[66]),
        }
        return body, fingers

    if n == 30:
        # Kimodo SOMASkeleton30 layout
        neck = 0.5 * (frame[4] + frame[5])
        head = frame[6]
        head_up = _norm(head - neck, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        body = {
            "pelvis": frame[0],
            "spine1": 0.5 * (frame[1] + frame[2]),
            "chest": frame[3],
            "neck": neck,
            "head": head,
            "head_top": head + head_up * 0.14,
            "l_clavicle": frame[10],
            "l_shoulder": frame[11],
            "l_elbow": frame[12],
            "l_wrist": frame[13],
            "l_hand_end": frame[15],
            "r_clavicle": frame[16],
            "r_shoulder": frame[17],
            "r_elbow": frame[18],
            "r_wrist": frame[19],
            "r_hand_end": frame[21],
            "l_hip": frame[22],
            "l_knee": frame[23],
            "l_ankle": frame[24],
            "l_toe": frame[25],
            "r_hip": frame[26],
            "r_knee": frame[27],
            "r_ankle": frame[28],
            "r_toe": frame[29],
        }
        return body, {}

    if n >= 22:
        # ExMR SMPL-X 55 (or 22 body-only) layout
        neck = frame[12]
        head = frame[15]
        head_up = _norm(head - neck, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        l_hand_dir = _norm(frame[20] - frame[18], np.array([1.0, -1.0, 0.0], dtype=np.float32))
        r_hand_dir = _norm(frame[21] - frame[19], np.array([-1.0, -1.0, 0.0], dtype=np.float32))
        body = {
            "pelvis": frame[0],
            "spine1": 0.5 * (frame[3] + frame[6]),
            "chest": frame[9],
            "neck": neck,
            "head": head,
            "head_top": head + head_up * 0.14,
            "l_clavicle": frame[13],
            "l_shoulder": frame[16],
            "l_elbow": frame[18],
            "l_wrist": frame[20],
            "l_hand_end": frame[28] if n >= 55 else (frame[20] + l_hand_dir * 0.12),
            "r_clavicle": frame[14],
            "r_shoulder": frame[17],
            "r_elbow": frame[19],
            "r_wrist": frame[21],
            "r_hand_end": frame[43] if n >= 55 else (frame[21] + r_hand_dir * 0.12),
            "l_hip": frame[1],
            "l_knee": frame[4],
            "l_ankle": frame[7],
            "l_toe": frame[10],
            "r_hip": frame[2],
            "r_knee": frame[5],
            "r_ankle": frame[8],
            "r_toe": frame[11],
        }
        fingers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        if n >= 55:
            fingers = {
                "l_index":  _finger_chain(frame[25], frame[26], frame[27]),
                "l_middle": _finger_chain(frame[28], frame[29], frame[30]),
                "l_pinky":  _finger_chain(frame[31], frame[32], frame[33]),
                "l_ring":   _finger_chain(frame[34], frame[35], frame[36]),
                "l_thumb":  _finger_chain(frame[37], frame[38], frame[39]),
                "r_index":  _finger_chain(frame[40], frame[41], frame[42]),
                "r_middle": _finger_chain(frame[43], frame[44], frame[45]),
                "r_pinky":  _finger_chain(frame[46], frame[47], frame[48]),
                "r_ring":   _finger_chain(frame[49], frame[50], frame[51]),
                "r_thumb":  _finger_chain(frame[52], frame[53], frame[54]),
            }
        return body, fingers

    return None


class MannyCharacter:
    """Loaded UE5 Manny mesh with 49-bone (body + 10 fingers) LBS weights for real-time animation."""

    def __init__(self, npz_path: Path = MANNY_NPZ_PATH) -> None:
        data = np.load(npz_path)
        v_raw = np.asarray(data["vertices"], dtype=np.float32)
        # Convert Z-up cm (-Y forward) -> Airtestry +Y up, +Z forward meters
        self.rest_verts = np.ascontiguousarray(
            np.stack([v_raw[:, 0], v_raw[:, 2], -v_raw[:, 1]], axis=-1) / 100.0,
            dtype=np.float32,
        )
        self.faces = np.ascontiguousarray(data["triangles"], dtype=np.uint32)
        self.rest_normals = self._compute_vertex_normals(self.rest_verts, self.faces)

        n_verts = len(self.rest_verts)
        sp_idx = np.asarray(data["indices"], dtype=np.int32)
        sp_w = np.asarray(data["weights"], dtype=np.float32)

        # Compute exact weighted rest centroids for every Manny finger joint
        bind_fingers: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for fkey, (j1, j2, j3) in _MANNY_FINGER_JIDS.items():
            pts = []
            for jid in (j1, j2, j3):
                m = sp_idx[:, 1] == jid
                if np.any(m):
                    ws = sp_w[m][:, None]
                    c = (self.rest_verts[sp_idx[m, 0]] * ws).sum(axis=0) / max(float(ws.sum()), 1e-6)
                    pts.append(c.astype(np.float32))
            if len(pts) == 3:
                bind_fingers[fkey] = _finger_chain(pts[0], pts[1], pts[2])

        # Collapse Manny's 74 sparse skinning weights into 49 canonical bones (top-4 per vertex)
        dense_w = np.zeros((n_verts, NUM_CANONICAL), dtype=np.float32)
        mapped_bones = np.array(
            [_MANNY_JOINT_TO_CANONICAL.get(int(j), 0) for j in sp_idx[:, 1]],
            dtype=np.int32,
        )
        np.add.at(dense_w, (sp_idx[:, 0], mapped_bones), sp_w)

        top4_idx = np.argpartition(dense_w, -4, axis=1)[:, -4:]
        row_arange = np.arange(n_verts)[:, None]
        top4_w = dense_w[row_arange, top4_idx]
        w_sum = top4_w.sum(axis=1, keepdims=True)
        zero_mask = w_sum[:, 0] < 1e-6
        if np.any(zero_mask):
            top4_idx[zero_mask] = 0
            top4_w[zero_mask, 0] = 1.0
            w_sum[zero_mask] = 1.0
        self.lbs_idx = np.ascontiguousarray(top4_idx, dtype=np.int32)
        self.lbs_w = np.ascontiguousarray(top4_w / w_sum, dtype=np.float32)

        # Precompute bind-pose canonical bone frames (body + all 30 finger phalanges)
        bind_body = {k: np.array(v, dtype=np.float32) for k, v in _MANNY_BIND_BODY.items()}
        self._bind_R, self._bind_t = _compute_canonical_frames(bind_body, bind_fingers)
        self._bind_height = float(self.rest_verts[:, 1].max() - self.rest_verts[:, 1].min())

    @staticmethod
    def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
        f = faces.astype(np.int64, copy=False)
        v0 = verts[f[:, 0]]
        v1 = verts[f[:, 1]]
        v2 = verts[f[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0).astype(np.float32)
        acc = np.zeros_like(verts, dtype=np.float32)
        np.add.at(acc, f[:, 0], fn)
        np.add.at(acc, f[:, 1], fn)
        np.add.at(acc, f[:, 2], fn)
        lens = np.maximum(np.linalg.norm(acc, axis=-1, keepdims=True), 1e-8)
        return np.ascontiguousarray(acc / lens, dtype=np.float32)

    def skin_frame(self, joints_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Deform Manny's 48.7k vertices & normals to match a single posed joint frame."""
        extracted = _extract_anchors_from_frame(joints_frame)
        if extracted is None:
            return None
        anchors, fingers = extracted

        pose_R, pose_t = _compute_canonical_frames(anchors, fingers)

        # Match Manny's height scale cleanly to the subject's skeleton height
        leg_h = float(
            np.linalg.norm(anchors["l_hip"] - anchors["l_knee"])
            + np.linalg.norm(anchors["l_knee"] - anchors["l_ankle"])
        )
        spine_h = float(np.linalg.norm(anchors["head"] - anchors["pelvis"]))
        subj_h = max(0.8, leg_h + spine_h + 0.22)
        scale = float(np.clip(subj_h / max(self._bind_height, 1.0), 0.55, 1.45))

        rot_delta = np.einsum("bij,bkj->bik", pose_R, self._bind_R)  # (49, 3, 3)
        M = rot_delta * scale
        t = pose_t - np.einsum("bij,bj->bi", M, self._bind_t)  # (49, 3)

        v = self.rest_verts
        n = self.rest_normals
        out_v = np.zeros_like(v)
        out_n = np.zeros_like(n)
        for k in range(4):
            w = self.lbs_w[:, k : k + 1]
            bi = self.lbs_idx[:, k]
            out_v += w * (np.einsum("nij,nj->ni", M[bi], v) + t[bi])
            out_n += w * np.einsum("nij,nj->ni", rot_delta[bi], n)

        n_len = np.maximum(np.linalg.norm(out_n, axis=-1, keepdims=True), 1e-8)
        out_n /= n_len
        return np.ascontiguousarray(out_v, dtype=np.float32), np.ascontiguousarray(out_n, dtype=np.float32)


_MANNY_SINGLETON: MannyCharacter | None = None


def get_manny_character() -> MannyCharacter | None:
    """Return the cached MannyCharacter instance if assets/characters/manny.npz exists."""
    global _MANNY_SINGLETON
    if _MANNY_SINGLETON is None and MANNY_NPZ_PATH.is_file():
        _MANNY_SINGLETON = MannyCharacter(MANNY_NPZ_PATH)
    return _MANNY_SINGLETON

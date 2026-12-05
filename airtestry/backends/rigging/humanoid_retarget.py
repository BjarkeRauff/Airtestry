"""Humanoid skeleton detection and Kimodo idle animation retargeting for UniRig."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path

import numpy as np

from airtestry.core.paths import PROJECT_ROOT

KIMODO_IDLE_ASSET_PATH = PROJECT_ROOT / "assets" / "animations" / "kimodo_idle.npz"


@dataclass(slots=True)
class HumanoidMapping:
    """Result of geometric humanoid topology detection on an unlabeled 3D skeleton."""

    is_humanoid: bool
    confidence: float  # 0.0 .. 1.0
    summary: str
    up_axis: int = 1  # 1 = Y-up, 2 = Z-up
    # Semantic role -> UniRig bone index
    roles: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class IdleMotionClip:
    """Seamlessly looping humanoid idle motion (delta rotations + absolute limb target directions)."""

    fps: float
    num_frames: int
    source_label: str  # "Kimodo-SOMA-RP" | "Procedural Idle"
    # role -> (T, 3, 3) float32 relative delta rotation matrices in Y-up character space
    delta_rots: dict[str, np.ndarray]
    # role -> (T, 3) float32 unit world-space bone directions (used to lower T-pose/A-pose arms into idle stance)
    target_dirs: dict[str, np.ndarray]
    # (T, 3) float32 normalized root bob/sway offset (in fractions of character height)
    root_bob: np.ndarray


def _rot_between(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Compute minimal 3x3 rotation matrix aligning unit vector v1 -> unit vector v2."""
    a = np.asarray(v1, dtype=np.float64)
    b = np.asarray(v2, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return np.eye(3, dtype=np.float32)
    a /= na
    b /= nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.99999:
        return np.eye(3, dtype=np.float32)
    if dot < -0.99999:
        # 180 deg around an orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= max(np.linalg.norm(axis), 1e-8)
        return (2.0 * np.outer(axis, axis) - np.eye(3)).astype(np.float32)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    axis /= max(s, 1e-8)
    angle = math.acos(dot)
    c = math.cos(angle)
    sn = math.sin(angle)
    k = np.array(
        [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
        dtype=np.float64,
    )
    return (np.eye(3) + sn * k + (1.0 - c) * (k @ k)).astype(np.float32)


def _axis_angle_rot(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a /= max(np.linalg.norm(a), 1e-8)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    return (np.eye(3) + s * k + (1.0 - c) * (k @ k)).astype(np.float32)


def detect_humanoid_rig(joints: np.ndarray, parents: np.ndarray) -> HumanoidMapping:
    """Analyze an arbitrary 3D bone hierarchy and detect if it is humanoid.

    Uses spatial proportions, bilateral symmetry, and tree connectivity so it works
    even when UniRig outputs generic bone names (Bone_00, Bone_01, ...).
    """
    j = np.asarray(joints, dtype=np.float32)
    par = np.asarray(parents, dtype=np.int32)
    n = len(j)
    if n < 10:
        return HumanoidMapping(
            is_humanoid=False,
            confidence=0.0,
            summary=f"Non-humanoid ({n} bones — too few for a humanoid rig)",
        )

    extents = j.max(axis=0) - j.min(axis=0)
    # Determine up-axis (Y-up is standard for glTF/TRELLIS.2/UniRig; allow Z-up if clearly taller in Z)
    up_axis = 2 if (extents[2] > extents[1] * 1.25 and extents[2] > extents[0] * 1.1) else 1
    lat_axis = 0

    height = float(extents[up_axis])
    width = float(extents[lat_axis])
    if height < 1e-4:
        return HumanoidMapping(False, 0.0, "Non-humanoid (degenerate skeleton height)")

    # Normalize coordinates: h_norm in [0, 1] bottom->top, x_norm centered around 0
    y_min = float(j[:, up_axis].min())
    x_center = float(np.median(j[:, lat_axis]))
    h_norm = (j[:, up_axis] - y_min) / height
    x_norm = (j[:, lat_axis] - x_center) / max(height, 1e-4)

    children: list[list[int]] = [[] for _ in range(n)]
    roots: list[int] = []
    for i in range(n):
        p = int(par[i])
        if 0 <= p < n and p != i:
            children[p].append(i)
        else:
            roots.append(i)

    def _subtree(node: int) -> list[int]:
        out: list[int] = []
        stack = [node]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            out.append(cur)
            stack.extend(children[cur])
        return out

    roles: dict[str, int] = {}

    # 1. Pelvis / Root: central bone around mid-height (30%..65%)
    center_candidates = [i for i in range(n) if abs(x_norm[i]) < 0.14 and 0.30 <= h_norm[i] <= 0.65]
    if roots and roots[0] in center_candidates:
        pelvis = roots[0]
    elif center_candidates:
        pelvis = min(center_candidates, key=lambda i: abs(h_norm[i] - 0.50) + abs(x_norm[i]))
    else:
        pelvis = roots[0] if roots else 0
    roles["pelvis"] = pelvis

    # 2. Central spine -> chest -> head chain (bones near center line above pelvis)
    central_upper = sorted(
        [i for i in range(n) if i != pelvis and abs(x_norm[i]) < 0.14 and h_norm[i] > h_norm[pelvis] + 0.04],
        key=lambda i: h_norm[i],
    )
    has_spine = len(central_upper) >= 2
    if central_upper:
        roles["head"] = central_upper[-1]
        if len(central_upper) >= 3:
            roles["spine"] = central_upper[0]
            roles["chest"] = central_upper[len(central_upper) // 2]
        elif len(central_upper) == 2:
            roles["spine"] = central_upper[0]
            roles["chest"] = central_upper[0]

    # 3. Left & Right Arms: lateral bones in upper torso band (h_norm >= 0.45, |x_norm| >= 0.09)
    # Standard +Z-facing character convention: character's Left is +X, Right is -X (matches Kimodo/glTF)
    left_arm_pts = [i for i in range(n) if x_norm[i] >= 0.09 and h_norm[i] >= 0.45]
    right_arm_pts = [i for i in range(n) if x_norm[i] <= -0.09 and h_norm[i] >= 0.45]

    def _pick_arm_chain(cands: list[int], sign: float) -> tuple[int | None, int | None]:
        if len(cands) < 2:
            return None, None
        # Sort by distance from centerline (shoulder/upper arm closer, forearm/hand further)
        ordered = sorted(cands, key=lambda i: abs(x_norm[i]))
        # Prefer bones whose parent is closer to centerline / higher up
        upper = ordered[0]
        fore = ordered[min(1, len(ordered) - 1)]
        # If upper has a child in cands, pick that child as forearm
        for ch in children[upper]:
            if ch in cands:
                fore = ch
                break
        return upper, fore

    l_ua, l_fa = _pick_arm_chain(left_arm_pts, -1.0)
    r_ua, r_fa = _pick_arm_chain(right_arm_pts, 1.0)
    if l_ua is not None:
        roles["L_upper_arm"] = l_ua
    if l_fa is not None and l_fa != l_ua:
        roles["L_forearm"] = l_fa
    if r_ua is not None:
        roles["R_upper_arm"] = r_ua
    if r_fa is not None and r_fa != r_ua:
        roles["R_forearm"] = r_fa

    # 4. Left & Right Legs: lateral bones below pelvis (h_norm < pelvis - 0.03) reaching toward bottom
    pelvis_h = float(h_norm[pelvis])
    left_leg_pts = [i for i in range(n) if x_norm[i] >= 0.03 and h_norm[i] < pelvis_h - 0.03]
    right_leg_pts = [i for i in range(n) if x_norm[i] <= -0.03 and h_norm[i] < pelvis_h - 0.03]

    def _pick_leg_chain(cands: list[int]) -> tuple[int | None, int | None]:
        if len(cands) < 2:
            return None, None
        ordered = sorted(cands, key=lambda i: -h_norm[i])  # top (thigh) -> bottom (foot)
        thigh = ordered[0]
        shin = ordered[min(1, len(ordered) - 1)]
        for ch in children[thigh]:
            if ch in cands:
                shin = ch
                break
        return thigh, shin

    l_th, l_sh = _pick_leg_chain(left_leg_pts)
    r_th, r_sh = _pick_leg_chain(right_leg_pts)
    if l_th is not None:
        roles["L_thigh"] = l_th
    if l_sh is not None and l_sh != l_th:
        roles["L_shin"] = l_sh
    if r_th is not None:
        roles["R_thigh"] = r_th
    if r_sh is not None and r_sh != r_th:
        roles["R_shin"] = r_sh

    # Score humanoid likelihood
    score = 0.0
    found_parts: list[str] = []
    if has_spine and "head" in roles and h_norm[roles["head"]] >= 0.78:
        score += 0.30
        found_parts.append("spine/head")
    elif "head" in roles:
        score += 0.15

    has_l_arm = "L_upper_arm" in roles
    has_r_arm = "R_upper_arm" in roles
    if has_l_arm and has_r_arm:
        # Check bilateral height symmetry of arms
        arm_sym = 1.0 - min(1.0, abs(float(h_norm[roles["L_upper_arm"]] - h_norm[roles["R_upper_arm"]])) * 4.0)
        score += 0.25 + 0.10 * arm_sym
        found_parts.append("2 arms")

    has_l_leg = "L_thigh" in roles and min(h_norm[i] for i in left_leg_pts) <= 0.18
    has_r_leg = "R_thigh" in roles and min(h_norm[i] for i in right_leg_pts) <= 0.18
    if has_l_leg and has_r_leg:
        leg_sym = 1.0 - min(1.0, abs(float(h_norm[roles["L_thigh"]] - h_norm[roles["R_thigh"]])) * 4.0)
        score += 0.25 + 0.10 * leg_sym
        found_parts.append("2 legs")

    # Reject overly flat/wide non-humanoid shapes (e.g. quadrupedal tables/vehicles)
    aspect_ok = height >= width * 0.55
    is_humanoid = bool(
        score >= 0.70 and aspect_ok and has_l_arm and has_r_arm and has_l_leg and has_r_leg
    )

    if is_humanoid:
        summary = f"Humanoid detected ({int(round(score * 100))}% — {', '.join(found_parts)})"
    else:
        missing = []
        if not (has_spine and "head" in roles):
            missing.append("upright spine/head")
        if not (has_l_arm and has_r_arm):
            missing.append("symmetric arms")
        if not (has_l_leg and has_r_leg):
            missing.append("symmetric legs")
        if not aspect_ok:
            missing.append("upright proportions")
        reason = ", ".join(missing) if missing else "low symmetry"
        summary = f"Non-humanoid rig ({int(round(score * 100))}% — missing {reason})"

    return HumanoidMapping(
        is_humanoid=is_humanoid,
        confidence=min(1.0, score),
        summary=summary,
        up_axis=up_axis,
        roles=roles,
    )


def _make_seamless_loop(seq: np.ndarray, blend_frames: int = 12) -> np.ndarray:
    """Blend the tail of a motion sequence smoothly back into frame 0 for seamless looping."""
    t = len(seq)
    b = min(blend_frames, t // 4)
    if b <= 1:
        return seq
    out = seq.copy()
    alpha = np.linspace(0.0, 1.0, b, dtype=np.float32)
    while alpha.ndim < seq.ndim:
        alpha = alpha[:, None]
    out[-b:] = out[-b:] * (1.0 - alpha) + out[0:1] * alpha
    return out


def _build_procedural_idle(fps: float = 30.0, num_frames: int = 120) -> IdleMotionClip:
    """Fallback smooth humanoid breathing + weight-shift idle clip if Kimodo NPZ is absent."""
    t_arr = np.linspace(0.0, 2.0 * math.pi, num_frames, endpoint=False)
    delta_rots: dict[str, np.ndarray] = {}

    def _seq(axis: list[float], amp_deg: float, freq: float = 1.0, phase: float = 0.0) -> np.ndarray:
        ax = np.array(axis, dtype=np.float32)
        mats = [
            _axis_angle_rot(ax, math.radians(amp_deg * math.sin(freq * th + phase)))
            for th in t_arr
        ]
        return np.stack(mats, axis=0)

    delta_rots["spine"] = _seq([0, 0, 1], 2.2, freq=1.0)
    delta_rots["chest"] = _seq([1, 0, 0], 2.5, freq=2.0)
    delta_rots["head"] = _seq([0, 1, 0], 4.0, freq=1.0, phase=0.5)
    delta_rots["L_upper_arm"] = _seq([0, 0, 1], 3.0, freq=2.0, phase=0.2)
    delta_rots["R_upper_arm"] = _seq([0, 0, 1], -3.0, freq=2.0, phase=0.2)
    delta_rots["L_forearm"] = _seq([1, 0, 0], 2.5, freq=1.0, phase=0.6)
    delta_rots["R_forearm"] = _seq([1, 0, 0], -2.5, freq=1.0, phase=0.6)

    target_dirs: dict[str, np.ndarray] = {
        "L_upper_arm": np.tile(np.array([0.24, -0.96, -0.05], dtype=np.float32), (num_frames, 1)),
        "R_upper_arm": np.tile(np.array([-0.24, -0.96, -0.05], dtype=np.float32), (num_frames, 1)),
        "L_forearm": np.tile(np.array([0.12, -0.98, 0.14], dtype=np.float32), (num_frames, 1)),
        "R_forearm": np.tile(np.array([-0.12, -0.98, 0.14], dtype=np.float32), (num_frames, 1)),
    }

    root_bob = np.zeros((num_frames, 3), dtype=np.float32)
    root_bob[:, 0] = 0.012 * np.sin(t_arr)
    root_bob[:, 1] = 0.008 * np.sin(2.0 * t_arr)
    return IdleMotionClip(
        fps=fps,
        num_frames=num_frames,
        source_label="Procedural Idle",
        delta_rots=delta_rots,
        target_dirs=target_dirs,
        root_bob=root_bob,
    )


def load_kimodo_idle_clip(npz_path: Path = KIMODO_IDLE_ASSET_PATH) -> IdleMotionClip:
    """Load the saved Kimodo-SOMA-RP idle NPZ and extract seamless retargetable delta rotations."""
    if not npz_path.is_file():
        return _build_procedural_idle()

    try:
        data = np.load(str(npz_path), allow_pickle=True)
        posed = np.asarray(data["posed_joints"], dtype=np.float32)  # (T, J, 3)
        names = [str(n) for n in data["joint_names"].tolist()]
        fps = float(data["fps"]) if "fps" in data else 30.0
    except Exception:  # noqa: BLE001
        return _build_procedural_idle()

    if posed.ndim != 3 or len(posed) < 10:
        return _build_procedural_idle()

    name_to_idx = {n: i for i, n in enumerate(names)}
    # Blend posed joints into a seamless loop first
    posed_loop = _make_seamless_loop(posed, blend_frames=14)
    t_len = len(posed_loop)

    # SOMASkeleton77 segment pairs (start_joint, end_joint) -> semantic role
    soma_segments: dict[str, tuple[str, str]] = {
        "spine": ("Hips", "Spine2"),
        "chest": ("Spine2", "Neck1"),
        "head": ("Neck1", "Head"),
        "L_upper_arm": ("LeftArm", "LeftForeArm"),
        "L_forearm": ("LeftForeArm", "LeftHand"),
        "R_upper_arm": ("RightArm", "RightForeArm"),
        "R_forearm": ("RightForeArm", "RightHand"),
        "L_thigh": ("LeftLeg", "LeftShin"),
        "L_shin": ("LeftShin", "LeftFoot"),
        "R_thigh": ("RightLeg", "RightShin"),
        "R_shin": ("RightShin", "RightFoot"),
    }

    delta_rots: dict[str, np.ndarray] = {}
    target_dirs: dict[str, np.ndarray] = {}
    for role, (a_name, b_name) in soma_segments.items():
        ia = name_to_idx.get(a_name)
        ib = name_to_idx.get(b_name)
        if ia is None or ib is None:
            continue
        vecs = posed_loop[:, ib] - posed_loop[:, ia]  # (T, 3)
        norms = np.maximum(np.linalg.norm(vecs, axis=-1, keepdims=True), 1e-6)
        unit_vecs = (vecs / norms).astype(np.float32)
        target_dirs[role] = unit_vecs
        ref_vec = unit_vecs[0]
        mats = np.stack([_rot_between(ref_vec, unit_vecs[f]) for f in range(t_len)], axis=0)
        delta_rots[role] = mats

    if not delta_rots:
        return _build_procedural_idle()

    hips_idx = name_to_idx.get("Hips", 0)
    char_h = max(0.5, float(posed_loop[0, :, 1].max() - posed_loop[0, :, 1].min()))
    hips_pos = posed_loop[:, hips_idx]
    root_bob = ((hips_pos - hips_pos[0:1]) / char_h).astype(np.float32)

    return IdleMotionClip(
        fps=fps,
        num_frames=t_len,
        source_label="Kimodo-SOMA-RP Idle",
        delta_rots=delta_rots,
        target_dirs=target_dirs,
        root_bob=root_bob,
    )


def compute_idle_pose_for_frame(
    mapping: HumanoidMapping,
    clip: IdleMotionClip,
    frame_idx: int,
    bind_joints: np.ndarray,
    parents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute forward-kinematics (world_rots (J,3,3), posed_joints (J,3)) for an idle frame.

    Uses absolute target direction alignment for arm/forearm chains so T-pose or A-pose rigs
    automatically lower their arms to the relaxed Kimodo idle stance at their sides.
    """
    f = int(frame_idx) % max(1, clip.num_frames)
    n_j = len(bind_joints)
    par = np.asarray(parents, dtype=np.int32)

    # Reverse map: bone_idx -> semantic role
    bone_to_role = {idx: role for role, idx in mapping.roles.items()}

    # Build children list so we know each bone's bind-pose pointing direction
    children: list[list[int]] = [[] for _ in range(n_j)]
    for i in range(n_j):
        p = int(par[i])
        if 0 <= p < n_j and p != i:
            children[p].append(i)

    # Compute topological depth
    depth = np.zeros(n_j, dtype=np.int32)
    for i in range(n_j):
        d = 0
        cur = int(par[i])
        guard = 0
        while 0 <= cur < n_j and guard < n_j:
            d += 1
            cur = int(par[cur])
            guard += 1
        depth[i] = d

    order = np.argsort(depth)
    height = float(bind_joints[:, mapping.up_axis].max() - bind_joints[:, mapping.up_axis].min())
    bob = clip.root_bob[f] * height
    if mapping.up_axis == 2:
        bob = np.array([bob[0], bob[2], bob[1]], dtype=np.float32)

    # Roles that should align to the Kimodo pose's absolute limb direction (lowers T-pose arms!)
    abs_align_roles = {"L_upper_arm", "L_forearm", "R_upper_arm", "R_forearm"}

    world_rot = [np.eye(3, dtype=np.float32) for _ in range(n_j)]
    world_pos = [bind_joints[i].copy() for i in range(n_j)]

    for idx in order:
        i = int(idx)
        p = int(par[i])
        role = bone_to_role.get(i)

        if p < 0 or p >= n_j or p == i:
            local_delta = (
                clip.delta_rots[role][f]
                if (role and role in clip.delta_rots)
                else np.eye(3, dtype=np.float32)
            )
            world_rot[i] = local_delta
            world_pos[i] = bind_joints[i] + bob
            continue

        offset = bind_joints[i] - bind_joints[p]
        world_pos[i] = world_pos[p] + (world_rot[p] @ offset)

        if role in abs_align_roles and role in clip.target_dirs and children[i]:
            # Compute bind-pose direction of this bone toward its child(ren)
            child_center = bind_joints[children[i]].mean(axis=0)
            bind_dir = child_center - bind_joints[i]
            b_norm = float(np.linalg.norm(bind_dir))
            if b_norm > 1e-5:
                cur_dir = world_rot[p] @ (bind_dir / b_norm)
                tgt = clip.target_dirs[role][f].copy()
                if mapping.up_axis == 2:
                    tgt = np.array([tgt[0], tgt[2], tgt[1]], dtype=np.float32)
                align_r = _rot_between(cur_dir, tgt)
                world_rot[i] = align_r @ world_rot[p]
            else:
                world_rot[i] = world_rot[p]
        else:
            local_delta = (
                clip.delta_rots[role][f]
                if (role and role in clip.delta_rots)
                else np.eye(3, dtype=np.float32)
            )
            world_rot[i] = world_rot[p] @ local_delta

    return np.stack(world_rot, axis=0).astype(np.float32), np.stack(world_pos, axis=0).astype(np.float32)

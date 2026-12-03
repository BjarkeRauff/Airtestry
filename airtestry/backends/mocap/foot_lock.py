"""Fast CPU foot-locking and ground-plane motion correction for monocular mocap."""

from __future__ import annotations

import numpy as np

from airtestry.backends.mocap.base import FootLockSettings

FOOT_LOCK_PRESETS: dict[str, dict[str, float]] = {
    "weak": {
        "confidence": 0.75,
        "release": 0.70,
        "min_sec": 0.06,
        "ramp_sec": 0.16,
        "strength": 0.60,
        "gap_sec": 0.0,
        "max_vel": 0.45,
    },
    "normal": {
        "confidence": 0.65,
        "release": 0.60,
        "min_sec": 0.06,
        "ramp_sec": 0.10,
        "strength": 1.00,
        "gap_sec": 0.02,
        "max_vel": 0.55,
    },
    "strong": {
        "confidence": 0.58,
        "release": 0.48,
        "min_sec": 0.05,
        "ramp_sec": 0.06,
        "strength": 1.00,
        "gap_sec": 0.08,
        "max_vel": 0.65,
    },
}


def _find_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return list of [start, end) contiguous True intervals in a 1D boolean array."""
    segments: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i + 1
            while j < n and mask[j]:
                j += 1
            segments.append((i, j))
            i = j
        else:
            i += 1
    return segments


def _hysteresis_contacts(
    probs: np.ndarray,
    foot_speed: np.ndarray,
    fps: float,
    cfg: dict[str, float],
) -> np.ndarray:
    """Compute a clean 1D boolean stance mask with hysteresis, gap bridging, and min-length filtering."""
    n = len(probs)
    mask = np.zeros(n, dtype=bool)
    hi = cfg["confidence"]
    lo = cfg["release"]
    max_vel = cfg["max_vel"]

    active = False
    for t in range(n):
        p = float(probs[t])
        v = float(foot_speed[t])
        if active:
            if p < lo or v > max_vel * 1.4:
                active = False
        else:
            if p >= hi and v <= max_vel:
                active = True
        mask[t] = active

    # Bridge brief grounded dropouts
    gap_frames = int(round(cfg["gap_sec"] * fps))
    if gap_frames > 0:
        segs = _find_segments(mask)
        for (_, e1), (s2, _) in zip(segs, segs[1:]):
            if s2 - e1 <= gap_frames:
                mask[e1:s2] = True

    # Filter out micro-glitches shorter than min_sec
    min_frames = max(1, int(round(cfg["min_sec"] * fps)))
    for s, e in _find_segments(mask):
        if e - s < min_frames:
            mask[s:e] = False

    return mask


def _solve_two_bone_ik(
    hip: np.ndarray,
    knee: np.ndarray,
    ankle: np.ndarray,
    target_ankle: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytical 2-bone leg IK keeping the knee in the original hip-knee-ankle plane."""
    v1 = knee - hip
    v2 = ankle - knee
    l1 = float(np.linalg.norm(v1))
    l2 = float(np.linalg.norm(v2))
    if l1 < 1e-5 or l2 < 1e-5:
        return knee.copy(), target_ankle.copy()

    to_target = target_ankle - hip
    dist = float(np.linalg.norm(to_target))
    max_reach = (l1 + l2) * 0.998
    min_reach = abs(l1 - l2) + 1e-4

    if dist < 1e-5:
        return knee.copy(), ankle.copy()

    dir_ht = to_target / dist
    clamped_dist = min(max(dist, min_reach), max_reach)
    new_ankle = hip + dir_ht * clamped_dist

    # Preserve original knee bend direction orthogonal to hip->target
    bend = knee - hip
    bend_proj = bend - np.dot(bend, dir_ht) * dir_ht
    bend_norm = float(np.linalg.norm(bend_proj))
    if bend_norm < 1e-5:
        # Fallback: forward (+Z)
        bend_proj = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        bend_proj = bend_proj - np.dot(bend_proj, dir_ht) * dir_ht
        bend_norm = max(float(np.linalg.norm(bend_proj)), 1e-5)
    bend_dir = bend_proj / bend_norm

    cos_angle = np.clip((l1 * l1 + clamped_dist * clamped_dist - l2 * l2) / (2.0 * l1 * clamped_dist), -1.0, 1.0)
    sin_angle = float(np.sqrt(max(0.0, 1.0 - cos_angle * cos_angle)))
    new_knee = hip + dir_ht * (l1 * cos_angle) + bend_dir * (l1 * sin_angle)
    return new_knee.astype(np.float32), new_ankle.astype(np.float32)


def detect_foot_contacts(
    joints: np.ndarray,
    contact_probs: np.ndarray | None,
    fps: float,
    preset: str = "normal",
    left_ankle_idx: int = 7,
    right_ankle_idx: int = 8,
    left_toe_idx: int = 10,
    right_toe_idx: int = 11,
) -> tuple[np.ndarray, float]:
    """Detect per-frame [left, right] foot-lock booleans and automatic floor height."""
    t_len = joints.shape[0]
    cfg = FOOT_LOCK_PRESETS.get(preset, FOOT_LOCK_PRESETS["normal"])

    # Compute foot horizontal+vertical speeds (m/s)
    l_pos = 0.5 * (joints[:, left_ankle_idx] + joints[:, left_toe_idx])
    r_pos = 0.5 * (joints[:, right_ankle_idx] + joints[:, right_toe_idx])

    def _speed(pos: np.ndarray) -> np.ndarray:
        if len(pos) < 2:
            return np.zeros(len(pos), dtype=np.float32)
        diff = np.linalg.norm(np.diff(pos, axis=0), axis=-1) * float(fps)
        return np.concatenate([diff[:1], diff]).astype(np.float32)

    l_spd = _speed(l_pos)
    r_spd = _speed(r_pos)

    if contact_probs is not None and contact_probs.shape[0] == t_len and contact_probs.shape[1] >= 4:
        # ExMR static_conf_logits columns: [L_ankle, L_toe, R_ankle, R_toe, L_wrist, R_wrist]
        l_prob = np.maximum(contact_probs[:, 0], contact_probs[:, 1])
        r_prob = np.maximum(contact_probs[:, 2], contact_probs[:, 3])
    else:
        # Kinematic fallback when model doesn't emit contact logits
        l_prob = np.clip(1.0 - l_spd / 0.8, 0.0, 1.0)
        r_prob = np.clip(1.0 - r_spd / 0.8, 0.0, 1.0)

    l_mask = _hysteresis_contacts(l_prob, l_spd, fps, cfg)
    r_mask = _hysteresis_contacts(r_prob, r_spd, fps, cfg)
    contacts = np.stack([l_mask, r_mask], axis=-1)  # (T, 2)

    # Estimate floor Y from lowest foot joint across all planted frames
    planted_y: list[np.ndarray] = []
    if np.any(l_mask):
        planted_y.append(np.minimum(joints[l_mask, left_ankle_idx, 1], joints[l_mask, left_toe_idx, 1]))
    if np.any(r_mask):
        planted_y.append(np.minimum(joints[r_mask, right_ankle_idx, 1], joints[r_mask, right_toe_idx, 1]))

    if planted_y:
        floor_y = float(np.median(np.concatenate(planted_y)))
    else:
        all_feet_y = np.minimum(joints[:, left_toe_idx, 1], joints[:, right_toe_idx, 1])
        floor_y = float(np.percentile(all_feet_y, 5))

    return contacts, floor_y


def apply_foot_locking(
    raw_joints: np.ndarray,
    contact_probs: np.ndarray | None,
    fps: float,
    settings: FootLockSettings,
    left_hip_idx: int = 1,
    right_hip_idx: int = 2,
    left_knee_idx: int = 4,
    right_knee_idx: int = 5,
    left_ankle_idx: int = 7,
    right_ankle_idx: int = 8,
    left_toe_idx: int = 10,
    right_toe_idx: int = 11,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply smooth foot-locking & floor anchoring to (T, J, 3) joints.

    Returns (corrected_joints, foot_contacts_Tx2, active_floor_y).
    """
    contacts, auto_floor_y = detect_foot_contacts(
        raw_joints,
        contact_probs,
        fps=fps,
        preset=settings.preset,
        left_ankle_idx=left_ankle_idx,
        right_ankle_idx=right_ankle_idx,
        left_toe_idx=left_toe_idx,
        right_toe_idx=right_toe_idx,
    )
    floor_y = auto_floor_y if settings.auto_floor else float(settings.floor_y)

    if not settings.enabled:
        return raw_joints.copy(), contacts, floor_y

    cfg = FOOT_LOCK_PRESETS.get(settings.preset, FOOT_LOCK_PRESETS["normal"])
    strength = float(cfg["strength"])
    ramp = max(1, int(round(cfg["ramp_sec"] * fps)))

    corrected = raw_joints.astype(np.float32).copy()
    t_len = corrected.shape[0]

    # Step 1: Gentle vertical root alignment during planted frames so the character doesn't float/sink
    root_dy = np.zeros(t_len, dtype=np.float32)
    for t in range(t_len):
        ys: list[float] = []
        if contacts[t, 0]:
            ys.append(float(min(corrected[t, left_ankle_idx, 1], corrected[t, left_toe_idx, 1])))
        if contacts[t, 1]:
            ys.append(float(min(corrected[t, right_ankle_idx, 1], corrected[t, right_toe_idx, 1])))
        if ys:
            root_dy[t] = (floor_y - min(ys)) * strength

    # Smooth root_dy across frames with a small box filter so transitions are butter-smooth
    if t_len >= 5:
        k = min(9, max(3, ramp * 2 + 1))
        kernel = np.ones(k, dtype=np.float32) / float(k)
        root_dy = np.convolve(np.pad(root_dy, k // 2, mode="edge"), kernel, mode="valid")[:t_len]
    corrected[:, :, 1] += root_dy[:, None]

    # Step 2: Per-foot stance anchoring + 2-bone analytical leg IK
    sides = (
        (0, left_hip_idx, left_knee_idx, left_ankle_idx, left_toe_idx),
        (1, right_hip_idx, right_knee_idx, right_ankle_idx, right_toe_idx),
    )

    for col, hip_i, knee_i, ankle_i, toe_i in sides:
        ankle_deltas = np.zeros((t_len, 3), dtype=np.float32)
        weights = np.zeros(t_len, dtype=np.float32)

        for s, e in _find_segments(contacts[:, col]):
            # Anchor XZ at stance median; keep ankle height above floor_y based on ankle-toe offset
            seg_ankle = corrected[s:e, ankle_i]
            seg_toe = corrected[s:e, toe_i]
            anchor_xz = np.median(seg_ankle[:, [0, 2]], axis=0)
            toe_clearance = np.maximum(0.0, seg_ankle[:, 1] - seg_toe[:, 1])
            target_ankle_y = floor_y + float(np.median(toe_clearance))

            for t in range(s, e):
                target = np.array([anchor_xz[0], target_ankle_y, anchor_xz[1]], dtype=np.float32)
                ankle_deltas[t] = (target - corrected[t, ankle_i]) * strength
                weights[t] = 1.0

            # Smooth ramp-in before s and ramp-out after e
            for r in range(1, ramp + 1):
                w = 0.5 * (1.0 + np.cos(np.pi * r / (ramp + 1)))
                if s - r >= 0 and weights[s - r] < w:
                    ankle_deltas[s - r] = ankle_deltas[s] * w
                    weights[s - r] = w
                if e - 1 + r < t_len and weights[e - 1 + r] < w:
                    ankle_deltas[e - 1 + r] = ankle_deltas[e - 1] * w
                    weights[e - 1 + r] = w

        # Apply 2-bone leg IK wherever ankle_deltas is non-zero
        for t in range(t_len):
            if weights[t] <= 1e-4:
                continue
            orig_ankle = corrected[t, ankle_i].copy()
            orig_toe_offset = corrected[t, toe_i] - orig_ankle
            target_ankle = orig_ankle + ankle_deltas[t]
            new_knee, new_ankle = _solve_two_bone_ik(
                corrected[t, hip_i],
                corrected[t, knee_i],
                orig_ankle,
                target_ankle,
            )
            corrected[t, knee_i] = new_knee
            corrected[t, ankle_i] = new_ankle
            new_toe = new_ankle + orig_toe_offset
            # Prevent toe from dipping below the correction floor during contact
            if contacts[t, col] and new_toe[1] < floor_y:
                new_toe[1] = floor_y
            corrected[t, toe_i] = new_toe

    return corrected, contacts, floor_y

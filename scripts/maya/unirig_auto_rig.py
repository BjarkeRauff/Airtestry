"""Airtestry UniRig Auto-Rig Creator for Autodesk Maya (PySide6/PySide2 + maya.cmds).

Builds a fast, clean, animator-ready control rig on top of any imported UniRig
(.fbx / .glb) character in Maya:
  - PySide UI (supports both Maya 2025+ PySide6 and Maya 2020-2024 PySide2)
  - Required Geometry & Skeleton Root inputs with one-click '<< Selected' pickers
  - 3-tier root controller hierarchy: master_ctrl -> superRoot_ctrl -> root_ctrl
  - All controls built as clean 3D cube shapes auto-scaled to rig height & bone lengths
  - Full uniform scaling across master_ctrl, superRoot_ctrl, and root_ctrl (including IK!)
  - Automatic limb detection (L/R Arms & L/R Legs) with IK/FK switching + Pole Vectors
  - Clean Outliner hierarchy:
        <rig_name>
        ├── ctrl_grp
        ├── ik_systems_grp  (hidden)
        ├── skel_grp        (hidden, inheritsTransform = Off)
        └── geo_grp         (inheritsTransform = Off)

Usage in Maya Script Editor (Python tab):
    import sys
    sys.path.append(r"C:/Users/bjark/_projects/Airtestry/scripts/maya")
    import unirig_auto_rig
    unirig_auto_rig.show_ui()
"""

from __future__ import annotations

import math
from typing import Any

import maya.cmds as cmds

try:
    from PySide6 import QtCore, QtWidgets
    from shiboken6 import wrapInstance
except ImportError:  # Maya 2020-2024
    from PySide2 import QtCore, QtWidgets  # type: ignore[no-redef]
    from shiboken2 import wrapInstance  # type: ignore[no-redef]

try:
    import maya.OpenMayaUI as omui
except ImportError:
    omui = None


# Maya viewport wireframe override color indices
COLOR_YELLOW = 17      # Center / Master / Spine / Head
COLOR_CYAN = 18        # SuperRoot
COLOR_ORANGE = 21      # Root (COG / Pelvis)
COLOR_BLUE = 6         # Left FK
COLOR_LIGHT_BLUE = 15  # Left IK / Pole Vector
COLOR_RED = 13         # Right FK
COLOR_PINK = 20        # Right IK / Pole Vector


# ---------------------------------------------------------------------------
# Vector & Geometry Helpers (pure Python, zero external dependencies)
# ---------------------------------------------------------------------------

def _vsub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vmul(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def _vlen(a: tuple[float, float, float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _vnorm(a: tuple[float, float, float]) -> tuple[float, float, float]:
    length = _vlen(a)
    if length < 1e-6:
        return (0.0, 1.0, 0.0)
    return (a[0] / length, a[1] / length, a[2] / length)


def _vdot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return _vlen(_vsub(a, b))


def _jpos(joint: str) -> tuple[float, float, float]:
    pos = cmds.xform(joint, query=True, worldSpace=True, translation=True)
    return (float(pos[0]), float(pos[1]), float(pos[2]))


def _short_name(node: str) -> str:
    return node.split("|")[-1].split(":")[-1]


# ---------------------------------------------------------------------------
# NURBS Cube Control Shape Builders
# ---------------------------------------------------------------------------

def _set_color(node: str, color_idx: int) -> None:
    shapes = cmds.listRelatives(node, shapes=True, fullPath=True) or [node]
    for shp in shapes:
        cmds.setAttr(f"{shp}.overrideEnabled", 1)
        cmds.setAttr(f"{shp}.overrideColor", int(color_idx))


def _create_cube_ctrl(
    name: str,
    size_x: float,
    size_y: float | None = None,
    size_z: float | None = None,
    color: int = COLOR_YELLOW,
) -> str:
    """Create a clean 3D wireframe cube/box NURBS curve control."""
    hx = max(0.002, float(size_x) * 0.5)
    hy = max(0.002, float(size_y if size_y is not None else size_x) * 0.5)
    hz = max(0.002, float(size_z if size_z is not None else size_x) * 0.5)
    pts = [
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz), (-hx, -hy, -hz),
        (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz),
        (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz),
    ]
    ctrl = cmds.curve(name=name, degree=1, point=pts)
    _set_color(ctrl, color)
    return ctrl


def _wrap_offset_group(ctrl: str) -> str:
    """Wrap ctrl in a zeroed _grp transform at ctrl's current world transform."""
    grp = cmds.group(empty=True, name=f"{ctrl}_grp")
    cmds.matchTransform(grp, ctrl, position=True, rotation=True, scale=False)
    cmds.parent(ctrl, grp)
    cmds.setAttr(f"{ctrl}.translate", 0, 0, 0)
    cmds.setAttr(f"{ctrl}.rotate", 0, 0, 0)
    cmds.setAttr(f"{ctrl}.scale", 1, 1, 1)
    return grp


# ---------------------------------------------------------------------------
# Skeleton Discovery & Limb Detection
# ---------------------------------------------------------------------------

def _collect_hierarchy(root_joint: str) -> tuple[list[str], dict[str, str | None], dict[str, list[str]]]:
    """Return ordered joints (top-down BFS), parent map, and children map (full DAG paths)."""
    joints: list[str] = []
    parent_map: dict[str, str | None] = {root_joint: None}
    children_map: dict[str, list[str]] = {}
    queue = [root_joint]
    while queue:
        cur = queue.pop(0)
        joints.append(cur)
        kids = cmds.listRelatives(cur, children=True, type="joint", fullPath=True) or []
        children_map[cur] = kids
        for k in kids:
            parent_map[k] = cur
            queue.append(k)
    return joints, parent_map, children_map


def _bone_length(
    jnt: str,
    parent_map: dict[str, str | None],
    children_map: dict[str, list[str]],
    fallback: float,
) -> float:
    p0 = _jpos(jnt)
    kids = children_map.get(jnt, [])
    if kids:
        avg_dist = sum(_dist(p0, _jpos(k)) for k in kids) / len(kids)
        if avg_dist > 1e-4:
            return avg_dist
    par = parent_map.get(jnt)
    if par is not None:
        d = _dist(p0, _jpos(par))
        if d > 1e-4:
            return d * 0.75
    return fallback


def _detect_limbs(
    joints: list[str],
    parent_map: dict[str, str | None],
    children_map: dict[str, list[str]],
    positions: dict[str, tuple[float, float, float]],
) -> dict[str, tuple[str, str, str]]:
    """Detect 3-joint limb chains (upper, mid, end) for L_Arm, R_Arm, L_Leg, R_Leg.

    Uses spatial proportions & connectivity so it works on both named skeletons
    (Mixamo/SMPL-X) and unlabeled UniRig skeletons (Bone_00, Bone_01, ...).
    """
    if len(joints) < 10:
        return {}

    ys = [p[1] for p in positions.values()]
    xs = [p[0] for p in positions.values()]
    min_y, max_y = min(ys), max(ys)
    height = max(max_y - min_y, 1e-4)
    sorted_x = sorted(xs)
    x_center = sorted_x[len(sorted_x) // 2]

    h_norm = {j: (positions[j][1] - min_y) / height for j in joints}
    x_norm = {j: (positions[j][0] - x_center) / height for j in joints}

    pelvis_h = h_norm[joints[0]]
    center_mid = [j for j in joints if abs(x_norm[j]) < 0.12 and 0.30 <= h_norm[j] <= 0.65]
    if center_mid:
        pelvis_j = min(center_mid, key=lambda j: abs(h_norm[j] - 0.50) + abs(x_norm[j]))
        pelvis_h = h_norm[pelvis_j]

    def _find_3_chain(cands: list[str], sort_key) -> tuple[str, str, str] | None:
        if len(cands) < 3:
            return None
        cand_set = set(cands)
        ordered = sorted(cands, key=sort_key)
        for upper in ordered:
            mid_cands = [c for c in children_map.get(upper, []) if c in cand_set]
            for mid in mid_cands:
                end_cands = [c for c in children_map.get(mid, []) if c in cand_set]
                if end_cands:
                    end = max(end_cands, key=lambda e: _dist(positions[mid], positions[e]))
                    return (upper, mid, end)
        return None

    limbs: dict[str, tuple[str, str, str]] = {}

    l_arm_cands = [j for j in joints if x_norm[j] >= 0.08 and h_norm[j] >= 0.42]
    r_arm_cands = [j for j in joints if x_norm[j] <= -0.08 and h_norm[j] >= 0.42]
    l_arm = _find_3_chain(l_arm_cands, lambda j: abs(x_norm[j]))
    r_arm = _find_3_chain(r_arm_cands, lambda j: abs(x_norm[j]))
    if l_arm:
        limbs["L_Arm"] = l_arm
    if r_arm:
        limbs["R_Arm"] = r_arm

    l_leg_cands = [j for j in joints if x_norm[j] >= 0.025 and h_norm[j] < pelvis_h - 0.02]
    r_leg_cands = [j for j in joints if x_norm[j] <= -0.025 and h_norm[j] < pelvis_h - 0.02]
    l_leg = _find_3_chain(l_leg_cands, lambda j: -h_norm[j])
    r_leg = _find_3_chain(r_leg_cands, lambda j: -h_norm[j])
    if l_leg:
        limbs["L_Leg"] = l_leg
    if r_leg:
        limbs["R_Leg"] = r_leg

    return limbs


def _compute_pole_vector_pos(
    upper_pos: tuple[float, float, float],
    mid_pos: tuple[float, float, float],
    end_pos: tuple[float, float, float],
    is_leg: bool,
    rig_height: float,
) -> tuple[float, float, float]:
    """Compute a clean Pole Vector world position along the limb's natural bend plane."""
    limb_len = _dist(upper_pos, mid_pos) + _dist(mid_pos, end_pos)
    pv_dist = max(rig_height * 0.18, limb_len * 0.55)

    u_to_e = _vsub(end_pos, upper_pos)
    u_to_m = _vsub(mid_pos, upper_pos)
    seg_len_sq = _vdot(u_to_e, u_to_e)
    proj = upper_pos if seg_len_sq < 1e-6 else _vadd(upper_pos, _vmul(u_to_e, _vdot(u_to_m, u_to_e) / seg_len_sq))
    bend = _vsub(mid_pos, proj)

    if _vlen(bend) > max(limb_len * 0.02, 1e-4):
        direction = _vnorm(bend)
    else:
        direction = (0.0, 0.0, 1.0) if is_leg else (0.0, 0.0, -1.0)

    return _vadd(mid_pos, _vmul(direction, pv_dist))


# ---------------------------------------------------------------------------
# Main Rig Builder
# ---------------------------------------------------------------------------

def build_unirig_control_rig(
    geo_node: str,
    root_joint: str,
    rig_name: str = "UniRig",
    enable_ik_fk: bool = True,
    ctrl_scale: float = 1.0,
) -> dict[str, Any]:
    """Build a complete Maya control rig with clean Outliner hierarchy and full root scaling.

    Outliner layout:
        <rig_name>
        ├── ctrl_grp
        ├── ik_systems_grp  (hidden)
        ├── skel_grp        (hidden, inheritsTransform = Off)
        └── geo_grp         (inheritsTransform = Off)
    """
    if not geo_node or not cmds.objExists(geo_node):
        raise RuntimeError("Please specify a valid Geometry node or group.")
    if not root_joint or not cmds.objExists(root_joint):
        raise RuntimeError("Please specify a valid Skeleton Root joint.")

    geo_long = cmds.ls(geo_node, long=True)[0]
    root_jnt_orig = cmds.ls(root_joint, long=True)[0]
    if cmds.nodeType(root_jnt_orig) != "joint":
        raise RuntimeError(f"Skeleton input '{root_joint}' must be a Maya joint.")

    clean_name = rig_name.strip() or "UniRig"

    cmds.undoInfo(openChunk=True, chunkName="BuildUniRigControlRig")
    try:
        # ------------------------------------------------------------------
        # 0. Top-Level Rig Hierarchy (<rig_name> -> ctrl_grp, ik_systems_grp, skel_grp, geo_grp)
        # ------------------------------------------------------------------
        rig_grp = cmds.group(empty=True, name=clean_name)
        ctrl_grp = cmds.group(empty=True, name="ctrl_grp", parent=rig_grp)
        ik_grp = cmds.group(empty=True, name="ik_systems_grp", parent=rig_grp)
        skel_grp = cmds.group(empty=True, name="skel_grp", parent=rig_grp)
        geo_grp = cmds.group(empty=True, name="geo_grp", parent=rig_grp)

        cmds.setAttr(f"{ik_grp}.visibility", 0)
        cmds.setAttr(f"{skel_grp}.inheritsTransform", 0)
        cmds.setAttr(f"{skel_grp}.visibility", 0)
        cmds.setAttr(f"{geo_grp}.inheritsTransform", 0)

        # Reparent skeleton root into skel_grp and geometry into geo_grp
        root_jnt = cmds.parent(root_jnt_orig, skel_grp)[0]
        root_jnt = cmds.ls(root_jnt, long=True)[0]
        cmds.parent(geo_long, geo_grp)

        # Collect full joint hierarchy AFTER reparenting so all DAG paths are current
        joints, parent_map, children_map = _collect_hierarchy(root_jnt)
        positions = {j: _jpos(j) for j in joints}

        xs = [p[0] for p in positions.values()]
        ys = [p[1] for p in positions.values()]
        zs = [p[2] for p in positions.values()]
        min_y, max_y = min(ys), max(ys)
        rig_height = max(max_y - min_y, 0.01)
        rig_width = max(max(xs) - min(xs), rig_height * 0.25)
        center_x = 0.5 * (min(xs) + max(xs))
        center_z = 0.5 * (min(zs) + max(zs))
        s = max(0.1, float(ctrl_scale))

        # ------------------------------------------------------------------
        # 1. Three-Tier Root Controllers (Cube Shapes):
        #    master_ctrl -> superRoot_ctrl -> root_ctrl
        # ------------------------------------------------------------------
        master_w = max(rig_height * 0.62, rig_width * 0.95) * s
        master_h = max(rig_height * 0.03, 0.02 * s)
        master_ctrl = _create_cube_ctrl(
            "master_ctrl", size_x=master_w, size_y=master_h, size_z=master_w, color=COLOR_YELLOW
        )
        cmds.xform(master_ctrl, worldSpace=True, translation=(center_x, min_y + master_h * 0.5, center_z))
        master_grp = _wrap_offset_group(master_ctrl)
        cmds.parent(master_grp, ctrl_grp)

        super_w = master_w * 0.78
        super_h = master_h * 0.9
        super_ctrl = _create_cube_ctrl(
            "superRoot_ctrl", size_x=super_w, size_y=super_h, size_z=super_w, color=COLOR_CYAN
        )
        cmds.xform(super_ctrl, worldSpace=True, translation=(center_x, min_y + super_h * 0.5, center_z))
        super_grp = _wrap_offset_group(super_ctrl)
        cmds.parent(super_grp, master_ctrl)

        root_pos = positions[root_jnt]
        root_size = max(rig_height * 0.14, rig_width * 0.22) * s
        root_ctrl = _create_cube_ctrl(
            "root_ctrl", size_x=root_size, size_y=root_size, size_z=root_size, color=COLOR_ORANGE
        )
        cmds.xform(root_ctrl, worldSpace=True, translation=root_pos)
        root_grp = _wrap_offset_group(root_ctrl)
        cmds.parent(root_grp, super_ctrl)

        # Drive the skeleton root joint from root_ctrl (inherits master & superRoot transforms too)
        cmds.parentConstraint(root_ctrl, root_jnt, maintainOffset=True)
        cmds.scaleConstraint(root_ctrl, root_jnt, maintainOffset=True)

        joint_to_ctrl: dict[str, str] = {root_jnt: root_ctrl}

        # ------------------------------------------------------------------
        # 2. Detect Limbs for IK/FK Switching
        # ------------------------------------------------------------------
        limbs = _detect_limbs(joints, parent_map, children_map, positions) if enable_ik_fk else {}
        limb_joint_set: set[str] = set()
        for chain in limbs.values():
            limb_joint_set.update(chain)

        def _side_color(jnt: str, is_ik: bool = False) -> int:
            dx = positions[jnt][0] - center_x
            if dx > rig_height * 0.03:
                return COLOR_LIGHT_BLUE if is_ik else COLOR_BLUE
            if dx < -rig_height * 0.03:
                return COLOR_PINK if is_ik else COLOR_RED
            return COLOR_YELLOW

        def _make_fk_cube_ctrl(jnt: str, suffix: str = "_ctrl", parent_ctrl: str | None = None) -> tuple[str, str]:
            blen = _bone_length(jnt, parent_map, children_map, rig_height * 0.08)
            sz = max(rig_height * 0.035, min(rig_height * 0.16, blen * 0.52)) * s
            ctrl_name = f"{_short_name(jnt)}{suffix}"
            ctrl = _create_cube_ctrl(ctrl_name, size_x=sz, size_y=sz, size_z=sz, color=_side_color(jnt))
            cmds.matchTransform(ctrl, jnt, position=True, rotation=True, scale=False)
            grp = _wrap_offset_group(ctrl)
            if parent_ctrl:
                cmds.parent(grp, parent_ctrl)
            return ctrl, grp

        # ------------------------------------------------------------------
        # 3. Build FK Cube Controls for Non-Limb Joints (Spine, Neck, Head, Clavicles, etc.)
        #    Skip leaf / end joints (no child joints).
        # ------------------------------------------------------------------
        for jnt in joints[1:]:
            if jnt in limb_joint_set or not children_map.get(jnt):
                continue
            par = parent_map.get(jnt)
            parent_ctrl = joint_to_ctrl.get(par) if par else root_ctrl
            if parent_ctrl is None:
                continue
            ctrl, _grp = _make_fk_cube_ctrl(jnt, suffix="_ctrl", parent_ctrl=parent_ctrl)
            cmds.orientConstraint(ctrl, jnt, maintainOffset=True)
            joint_to_ctrl[jnt] = ctrl

        # ------------------------------------------------------------------
        # 4. Build IK/FK Systems for Detected Limbs (with Full Root Scaling!)
        # ------------------------------------------------------------------
        built_limbs: list[str] = []
        for limb_name, (upper_jnt, mid_jnt, end_jnt) in limbs.items():
            is_leg = "Leg" in limb_name
            is_left = limb_name.startswith("L_")
            fk_color = COLOR_BLUE if is_left else COLOR_RED
            ik_color = COLOR_LIGHT_BLUE if is_left else COLOR_PINK

            par_jnt = parent_map.get(upper_jnt)
            attach_ctrl = joint_to_ctrl.get(par_jnt, root_ctrl) if par_jnt else root_ctrl

            # Add IK/FK blend attribute on root_ctrl (0 = FK, 1 = IK)
            attr_name = f"{limb_name}_IK_FK"
            if not cmds.attributeQuery(attr_name, node=root_ctrl, exists=True):
                cmds.addAttr(
                    root_ctrl,
                    longName=attr_name,
                    attributeType="double",
                    minValue=0.0,
                    maxValue=1.0,
                    defaultValue=1.0 if is_leg else 0.0,
                    keyable=True,
                )
            switch_attr = f"{root_ctrl}.{attr_name}"

            rev_node = cmds.createNode("reverse", name=f"{limb_name}_ikfk_rev")
            cmds.connectAttr(switch_attr, f"{rev_node}.inputX", force=True)

            # --- FK Cube Chain ---
            fk_root_grp = cmds.group(empty=True, name=f"{limb_name}_FK_grp", parent=attach_ctrl)
            fk_ctrls: list[str] = []
            prev_fk = fk_root_grp
            for jnt in (upper_jnt, mid_jnt, end_jnt):
                blen = _bone_length(jnt, parent_map, children_map, rig_height * 0.09)
                sz = max(rig_height * 0.042, min(rig_height * 0.14, blen * 0.46)) * s
                c = _create_cube_ctrl(f"{_short_name(jnt)}_fk_ctrl", size_x=sz, size_y=sz, size_z=sz, color=fk_color)
                cmds.matchTransform(c, jnt, position=True, rotation=True, scale=False)
                g = _wrap_offset_group(c)
                cmds.parent(g, prev_fk)
                fk_ctrls.append(c)
                prev_fk = c

            # --- IK Duplicate Joint Chain (hidden in ik_systems_grp) ---
            # Parent-constrained to attach_ctrl AND scale-constrained to root_ctrl so scaling
            # master_ctrl, superRoot_ctrl, OR root_ctrl scales the IK joints identically!
            ik_chain_grp = cmds.group(empty=True, name=f"{limb_name}_ik_chain_grp", parent=ik_grp)
            cmds.xform(ik_chain_grp, worldSpace=True, translation=positions[upper_jnt])
            cmds.parentConstraint(attach_ctrl, ik_chain_grp, maintainOffset=True)
            cmds.scaleConstraint(root_ctrl, ik_chain_grp, maintainOffset=True)

            ik_jnts: list[str] = []
            prev_ik: str | None = ik_chain_grp
            for jnt in (upper_jnt, mid_jnt, end_jnt):
                cmds.select(clear=True)
                dup = cmds.joint(name=f"{_short_name(jnt)}_ik_jnt")
                cmds.matchTransform(dup, jnt, position=True, rotation=True, scale=False)
                cmds.makeIdentity(dup, apply=True, rotate=True)
                cmds.parent(dup, prev_ik)
                ik_jnts.append(dup)
                prev_ik = dup

            ik_handle, _eff = cmds.ikHandle(
                name=f"{limb_name}_ikHandle",
                startJoint=ik_jnts[0],
                endEffector=ik_jnts[2],
                solver="ikRPsolver",
            )
            cmds.parent(ik_handle, ik_grp)

            # --- IK Controls Group ---
            # Placed under ctrl_grp (NOT super_ctrl) so we can:
            #   1. parentConstraint to super_ctrl (IK feet/hands stay planted when root_ctrl moves/rotates)
            #   2. scaleConstraint to root_ctrl (scaling master_ctrl, superRoot_ctrl, OR root_ctrl
            #      scales IK controls around the root pivot with ZERO double-scaling!)
            ik_ctrl_parent = cmds.group(empty=True, name=f"{limb_name}_IK_grp", parent=ctrl_grp)
            cmds.xform(ik_ctrl_parent, worldSpace=True, translation=root_pos)
            cmds.parentConstraint(super_ctrl, ik_ctrl_parent, maintainOffset=True)
            cmds.scaleConstraint(root_ctrl, ik_ctrl_parent, maintainOffset=True)

            ik_size = max(
                rig_height * 0.065,
                _bone_length(mid_jnt, parent_map, children_map, rig_height * 0.12) * 0.34,
            ) * s
            ik_ctrl = _create_cube_ctrl(f"{limb_name}_ik_ctrl", size_x=ik_size, size_y=ik_size, size_z=ik_size, color=ik_color)
            cmds.xform(ik_ctrl, worldSpace=True, translation=positions[end_jnt])
            if not is_leg:
                cmds.matchTransform(ik_ctrl, end_jnt, position=False, rotation=True, scale=False)
            ik_ctrl_grp = _wrap_offset_group(ik_ctrl)
            cmds.parent(ik_ctrl_grp, ik_ctrl_parent)

            cmds.pointConstraint(ik_ctrl, ik_handle, maintainOffset=True)
            cmds.orientConstraint(ik_ctrl, ik_jnts[2], maintainOffset=True)

            # Pole Vector Cube Controller
            pv_pos = _compute_pole_vector_pos(
                positions[upper_jnt], positions[mid_jnt], positions[end_jnt], is_leg=is_leg, rig_height=rig_height
            )
            pv_sz = rig_height * 0.042 * s
            pv_ctrl = _create_cube_ctrl(f"{limb_name}_pv_ctrl", size_x=pv_sz, size_y=pv_sz, size_z=pv_sz, color=ik_color)
            cmds.xform(pv_ctrl, worldSpace=True, translation=pv_pos)
            pv_grp = _wrap_offset_group(pv_ctrl)
            cmds.parent(pv_grp, ik_ctrl_parent)
            cmds.poleVectorConstraint(pv_ctrl, ik_handle)

            # Blend each bound limb joint between FK ctrl and IK joint
            for idx, jnt in enumerate((upper_jnt, mid_jnt, end_jnt)):
                oc = cmds.orientConstraint(fk_ctrls[idx], ik_jnts[idx], jnt, maintainOffset=True)[0]
                cmds.setAttr(f"{oc}.interpType", 2)  # Shortest-path quaternion interpolation
                w_attrs = cmds.orientConstraint(oc, query=True, weightAliasList=True)
                cmds.connectAttr(f"{rev_node}.outputX", f"{oc}.{w_attrs[0]}", force=True)
                cmds.connectAttr(switch_attr, f"{oc}.{w_attrs[1]}", force=True)

            # Auto-toggle FK vs IK control visibility
            fk_vis = cmds.createNode("condition", name=f"{limb_name}_fk_vis_cond")
            cmds.setAttr(f"{fk_vis}.operation", 4)  # Less Than
            cmds.setAttr(f"{fk_vis}.secondTerm", 0.99)
            cmds.setAttr(f"{fk_vis}.colorIfTrueR", 1.0)
            cmds.setAttr(f"{fk_vis}.colorIfFalseR", 0.0)
            cmds.connectAttr(switch_attr, f"{fk_vis}.firstTerm", force=True)
            cmds.connectAttr(f"{fk_vis}.outColorR", f"{fk_root_grp}.visibility", force=True)

            ik_vis = cmds.createNode("condition", name=f"{limb_name}_ik_vis_cond")
            cmds.setAttr(f"{ik_vis}.operation", 2)  # Greater Than
            cmds.setAttr(f"{ik_vis}.secondTerm", 0.01)
            cmds.setAttr(f"{ik_vis}.colorIfTrueR", 1.0)
            cmds.setAttr(f"{ik_vis}.colorIfFalseR", 0.0)
            cmds.connectAttr(switch_attr, f"{ik_vis}.firstTerm", force=True)
            cmds.connectAttr(f"{ik_vis}.outColorR", f"{ik_ctrl_parent}.visibility", force=True)

            # Follow anchor on end_jnt so fingers/toes follow both IK & FK + root scale
            end_anchor = cmds.group(empty=True, name=f"{_short_name(end_jnt)}_follow_grp", parent=ctrl_grp)
            cmds.parentConstraint(end_jnt, end_anchor, maintainOffset=False)
            cmds.scaleConstraint(root_ctrl, end_anchor, maintainOffset=True)
            joint_to_ctrl[end_jnt] = end_anchor
            joint_to_ctrl[upper_jnt] = fk_ctrls[0]
            joint_to_ctrl[mid_jnt] = fk_ctrls[1]
            built_limbs.append(limb_name)

        # ------------------------------------------------------------------
        # 5. Build FK Cube Controls for Downstream Children (Fingers, Toes, etc.)
        #    Skip leaf / end joints (no child joints).
        # ------------------------------------------------------------------
        for jnt in joints[1:]:
            if jnt in joint_to_ctrl or not children_map.get(jnt):
                continue
            par = parent_map.get(jnt)
            parent_ctrl = joint_to_ctrl.get(par, root_ctrl) if par else root_ctrl
            ctrl, _grp = _make_fk_cube_ctrl(jnt, suffix="_ctrl", parent_ctrl=parent_ctrl)
            cmds.orientConstraint(ctrl, jnt, maintainOffset=True)
            joint_to_ctrl[jnt] = ctrl

        cmds.select(master_ctrl, replace=True)
        print(
            f"[Airtestry UniRig] Built rig '{rig_grp}' ({len(joints)} joints, "
            f"height={rig_height:.2f}, IK/FK limbs: {', '.join(built_limbs) or 'None'}). "
            "Use root_ctrl attributes to switch limbs between FK (0) and IK (1)."
        )
        return {
            "rig_group": rig_grp,
            "ctrl_grp": ctrl_grp,
            "skel_grp": skel_grp,
            "geo_grp": geo_grp,
            "master_ctrl": master_ctrl,
            "superRoot_ctrl": super_ctrl,
            "root_ctrl": root_ctrl,
            "ik_fk_limbs": built_limbs,
            "joint_count": len(joints),
        }
    finally:
        cmds.undoInfo(closeChunk=True)


# ---------------------------------------------------------------------------
# PySide Maya Tool Window
# ---------------------------------------------------------------------------

_UI_INSTANCE: QtWidgets.QDialog | None = None


def _get_maya_main_window() -> QtWidgets.QWidget | None:
    if omui is None:
        return None
    ptr = omui.MQtUtil.mainWindow()
    if ptr is None:
        return None
    return wrapInstance(int(ptr), QtWidgets.QWidget)


class UniRigBuilderDialog(QtWidgets.QDialog):
    """PySide dialog for building an Airtestry UniRig control rig in Maya."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AirtestryUniRigBuilderDialog")
        self.setWindowTitle("Airtestry — UniRig Control Rig Builder")
        self.setMinimumWidth(400)
        self.setWindowFlags(self.windowFlags() & ~QtCore.Qt.WindowContextHelpButtonHint)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        header = QtWidgets.QLabel("Assign the character's Geometry and Skeleton Root joint, then build the rig.")
        header.setWordWrap(True)
        layout.addWidget(header)

        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(8)

        # Rig Name
        form.addWidget(QtWidgets.QLabel("Rig Name:"), 0, 0)
        self.rig_name_edit = QtWidgets.QLineEdit("UniRig")
        self.rig_name_edit.setToolTip("Top-level Outliner group name containing ctrl_grp, skel_grp, and geo_grp.")
        form.addWidget(self.rig_name_edit, 0, 1, 1, 2)

        # Geo Input (required)
        form.addWidget(QtWidgets.QLabel("Geometry*:"), 1, 0)
        self.geo_edit = QtWidgets.QLineEdit()
        self.geo_edit.setPlaceholderText("Select mesh or geo group...")
        self.geo_edit.setToolTip("Mesh or geometry group to place under geo_grp (inheritsTransform = Off).")
        self.geo_pick_btn = QtWidgets.QPushButton("<< Selected")
        self.geo_pick_btn.setToolTip("Fill with currently selected mesh or transform in Maya.")
        self.geo_pick_btn.clicked.connect(self._pick_geo)
        form.addWidget(self.geo_edit, 1, 1)
        form.addWidget(self.geo_pick_btn, 1, 2)

        # Skeleton Root Input (required)
        form.addWidget(QtWidgets.QLabel("Skeleton Root*:"), 2, 0)
        self.skel_edit = QtWidgets.QLineEdit()
        self.skel_edit.setPlaceholderText("Select root joint...")
        self.skel_edit.setToolTip("Root joint of the imported UniRig skeleton (placed under hidden skel_grp).")
        self.skel_pick_btn = QtWidgets.QPushButton("<< Selected")
        self.skel_pick_btn.setToolTip("Fill with currently selected root joint in Maya.")
        self.skel_pick_btn.clicked.connect(self._pick_skeleton)
        form.addWidget(self.skel_edit, 2, 1)
        form.addWidget(self.skel_pick_btn, 2, 2)

        # Control Scale
        form.addWidget(QtWidgets.QLabel("Control Scale:"), 3, 0)
        scale_row = QtWidgets.QHBoxLayout()
        scale_row.setContentsMargins(0, 0, 0, 0)
        self.scale_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.scale_slider.setRange(25, 300)
        self.scale_slider.setValue(100)
        self.scale_slider.setToolTip("Global multiplier for all auto-scaled cube control shapes.")
        self.scale_spin = QtWidgets.QDoubleSpinBox()
        self.scale_spin.setRange(0.25, 3.00)
        self.scale_spin.setSingleStep(0.05)
        self.scale_spin.setDecimals(2)
        self.scale_spin.setValue(1.00)
        self.scale_slider.valueChanged.connect(lambda v: self.scale_spin.setValue(v / 100.0))
        self.scale_spin.valueChanged.connect(lambda v: self.scale_slider.setValue(int(round(v * 100))))
        scale_row.addWidget(self.scale_slider, stretch=1)
        scale_row.addWidget(self.scale_spin)
        form.addLayout(scale_row, 3, 1, 1, 2)

        layout.addLayout(form)

        # IK/FK Toggle
        self.ikfk_cb = QtWidgets.QCheckBox("Create IK / FK Switches for Arms & Legs (on root_ctrl)")
        self.ikfk_cb.setChecked(True)
        self.ikfk_cb.setToolTip("Auto-detects L/R Arms and L/R Legs and builds IK RP solvers, Pole Vectors, and FK chains.")
        layout.addWidget(self.ikfk_cb)

        self.status_lbl = QtWidgets.QLabel("")
        self.status_lbl.setWordWrap(True)
        layout.addWidget(self.status_lbl)

        # Build button
        self.build_btn = QtWidgets.QPushButton("Build Control Rig")
        self.build_btn.setMinimumHeight(34)
        self.build_btn.setStyleSheet(
            "QPushButton { background-color: #3B73B8; color: #FFFFFF; font-weight: bold; border-radius: 4px; }"
            "QPushButton:hover { background-color: #4A84CC; }"
            "QPushButton:disabled { background-color: #3A3F4B; color: #8A93A2; }"
        )
        self.build_btn.clicked.connect(self._on_build)
        layout.addWidget(self.build_btn)

        self.geo_edit.textChanged.connect(self._update_build_enabled)
        self.skel_edit.textChanged.connect(self._update_build_enabled)
        self._update_build_enabled()

    def _update_build_enabled(self) -> None:
        ready = bool(self.geo_edit.text().strip()) and bool(self.skel_edit.text().strip())
        self.build_btn.setEnabled(ready)

    def _pick_geo(self) -> None:
        sel = cmds.ls(selection=True, transforms=True, long=True) or []
        non_joints = [s for s in sel if cmds.nodeType(s) != "joint"]
        if not non_joints:
            self.status_lbl.setText("Select a mesh or geometry group first.")
            return
        self.geo_edit.setText(non_joints[0])
        self.status_lbl.setText("")

    def _pick_skeleton(self) -> None:
        sel = cmds.ls(selection=True, type="joint", long=True) or []
        if not sel:
            self.status_lbl.setText("Select the skeleton root joint first.")
            return
        self.skel_edit.setText(sel[0])
        self.status_lbl.setText("")

    def _on_build(self) -> None:
        rig_name = self.rig_name_edit.text().strip() or "UniRig"
        geo = self.geo_edit.text().strip()
        skel = self.skel_edit.text().strip()
        try:
            res = build_unirig_control_rig(
                geo_node=geo,
                root_joint=skel,
                rig_name=rig_name,
                enable_ik_fk=self.ikfk_cb.isChecked(),
                ctrl_scale=float(self.scale_spin.value()),
            )
            limbs = ", ".join(res["ik_fk_limbs"]) or "None"
            self.status_lbl.setText(
                f"Built '{res['rig_group']}' ({res['joint_count']} joints • IK/FK: {limbs})."
            )
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "UniRig Build Error", str(exc))
            self.status_lbl.setText(f"Error: {exc}")


def show_ui() -> UniRigBuilderDialog:
    """Open the PySide UniRig Control Rig Builder window inside Maya."""
    global _UI_INSTANCE
    if _UI_INSTANCE is not None:
        try:
            _UI_INSTANCE.close()
            _UI_INSTANCE.deleteLater()
        except Exception:  # noqa: BLE001
            pass
    _UI_INSTANCE = UniRigBuilderDialog(parent=_get_maya_main_window())
    _UI_INSTANCE.show()
    return _UI_INSTANCE

"""OpenGL 3D Rig Viewport: displays character mesh, X-Ray bone hierarchy, and live LBS test-pose."""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtOpenGLWidgets import QOpenGLWidget


def _rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _rot_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


class RigViewport3D(QOpenGLWidget):
    """Interactive OpenGL 3D viewport for inspecting UniRig skeletons, X-Ray bones, and LBS test poses."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(400, 360)

        self._bind_verts: np.ndarray | None = None
        self._posed_verts: np.ndarray | None = None
        self._normals: np.ndarray | None = None
        self._faces: np.ndarray | None = None
        self._bind_joints: np.ndarray | None = None
        self._posed_joints: np.ndarray | None = None
        self._parents: np.ndarray | None = None
        self._skin_weights: np.ndarray | None = None
        self._top_idx: np.ndarray | None = None
        self._top_w: np.ndarray | None = None

        self._center = np.zeros(3, dtype=np.float32)
        self._radius: float = 1.0

        self._display_mode: str = "xray"  # "xray" | "both" | "rig" | "mesh"
        self._pose_deg: float = 0.0

        # Orbit camera
        self._yaw: float = 25.0
        self._pitch: float = 15.0
        self._distance: float = 2.8
        self._pan = np.zeros(3, dtype=np.float32)
        self._last_pos: QPointF | None = None
        self._drag_btn = Qt.MouseButton.NoButton

    def set_mesh_only(
        self,
        vertices: np.ndarray,
        normals: np.ndarray,
        faces: np.ndarray,
    ) -> None:
        self._bind_verts = np.ascontiguousarray(vertices, dtype=np.float32)
        self._posed_verts = self._bind_verts.copy()
        self._normals = np.ascontiguousarray(normals, dtype=np.float32)
        self._faces = np.ascontiguousarray(faces, dtype=np.uint32)
        self._bind_joints = None
        self._posed_joints = None
        self._parents = None
        self._skin_weights = None
        self._pose_deg = 0.0
        self._fit_camera(self._bind_verts)
        self.update()

    def set_rigged_mesh(
        self,
        vertices: np.ndarray,
        normals: np.ndarray,
        faces: np.ndarray,
        joints: np.ndarray,
        parents: np.ndarray,
        skin_weights: np.ndarray | None = None,
    ) -> None:
        self._bind_verts = np.ascontiguousarray(vertices, dtype=np.float32)
        self._posed_verts = self._bind_verts.copy()
        self._normals = np.ascontiguousarray(normals, dtype=np.float32)
        self._faces = np.ascontiguousarray(faces, dtype=np.uint32)
        self._bind_joints = np.ascontiguousarray(joints, dtype=np.float32)
        self._posed_joints = self._bind_joints.copy()
        self._parents = np.asarray(parents, dtype=np.int32)
        self._skin_weights = (
            np.asarray(skin_weights, dtype=np.float32) if skin_weights is not None else None
        )
        self._precompute_top4_weights()
        self._pose_deg = 0.0
        self._fit_camera(self._bind_verts)
        self.update()

    def _precompute_top4_weights(self) -> None:
        self._top_idx = None
        self._top_w = None
        if self._skin_weights is None or self._bind_joints is None:
            return
        n_j = len(self._bind_joints)
        if self._skin_weights.shape != (len(self._bind_verts), n_j):
            return
        k = min(4, n_j)
        top_idx = np.argpartition(-self._skin_weights, kth=k - 1, axis=1)[:, :k]
        top_w = np.take_along_axis(self._skin_weights, top_idx, axis=1)
        top_w = np.maximum(top_w, 0.0)
        top_w = top_w / np.maximum(top_w.sum(axis=1, keepdims=True), 1e-8)
        self._top_idx = top_idx.astype(np.int32)
        self._top_w = top_w.astype(np.float32)

    def reset_to_bind_pose(self) -> None:
        if self._bind_verts is not None:
            self._posed_verts = self._bind_verts.copy()
        if self._bind_joints is not None:
            self._posed_joints = self._bind_joints.copy()
        self.update()

    def apply_pose_transforms(self, world_rots: np.ndarray, posed_joints: np.ndarray) -> None:
        """Apply external forward-kinematics (world_rots (J,3,3), posed_joints (J,3)) via LBS."""
        if self._bind_verts is None or self._bind_joints is None:
            return
        self._posed_joints = np.ascontiguousarray(posed_joints, dtype=np.float32)
        if self._top_idx is not None and self._top_w is not None:
            rots = np.asarray(world_rots, dtype=np.float32)
            bind_j = self._bind_joints
            deformed = np.zeros_like(self._bind_verts)
            k = self._top_idx.shape[1]
            for slot in range(k):
                j_ids = self._top_idx[:, slot]
                w_s = self._top_w[:, slot : slot + 1]
                diff = self._bind_verts - bind_j[j_ids]
                rot_v = np.einsum("vij,vj->vi", rots[j_ids], diff) + self._posed_joints[j_ids]
                deformed += w_s * rot_v
            self._posed_verts = np.ascontiguousarray(deformed, dtype=np.float32)
        self.update()

    def set_display_mode(self, mode: str) -> None:
        self._display_mode = mode
        self.update()

    def set_test_pose_degrees(self, degrees: float) -> None:
        self._pose_deg = float(degrees)
        self._apply_test_pose()
        self.update()

    def _fit_camera(self, pts: np.ndarray) -> None:
        if len(pts) == 0:
            return
        vmin = pts.min(axis=0)
        vmax = pts.max(axis=0)
        self._center = ((vmin + vmax) * 0.5).astype(np.float32)
        self._radius = max(0.05, float(np.linalg.norm(vmax - vmin) * 0.5))
        self._distance = self._radius * 2.8
        self._pan[:] = 0.0

    def _apply_test_pose(self) -> None:
        if self._bind_verts is None or self._bind_joints is None or self._parents is None:
            return
        if abs(self._pose_deg) < 1e-3:
            self._posed_verts = self._bind_verts.copy()
            self._posed_joints = self._bind_joints.copy()
            return

        n_j = len(self._bind_joints)
        par = self._parents
        rad = math.radians(self._pose_deg)

        # Compute hierarchical depth for gentle progressive bend on non-root bones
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

        # Forward kinematics: build 4x4 world transform per joint in topological order
        order = np.argsort(depth)
        world_rot = [np.eye(3, dtype=np.float32) for _ in range(n_j)]
        world_pos = [self._bind_joints[i].copy() for i in range(n_j)]

        for idx in order:
            i = int(idx)
            p = int(par[i])
            # Gentle alternating sway/bend based on bone X side & depth
            local_r = np.eye(3, dtype=np.float32)
            if p >= 0:
                side = 1.0 if self._bind_joints[i, 0] >= self._center[0] else -1.0
                scale_a = 0.25 if depth[i] <= 2 else 0.18
                local_r = _rot_z(rad * scale_a * side) @ _rot_x(rad * 0.12)
                world_rot[i] = world_rot[p] @ local_r
                offset = self._bind_joints[i] - self._bind_joints[p]
                world_pos[i] = world_pos[p] + (world_rot[p] @ offset)

        posed_j = np.stack(world_pos, axis=0).astype(np.float32)
        rots = np.stack(world_rot, axis=0).astype(np.float32)
        self.apply_pose_transforms(rots, posed_j)

    # ── OpenGL rendering ──────────────────────────────────────────────

    def initializeGL(self) -> None:
        from OpenGL import GL

        GL.glClearColor(0.08, 0.09, 0.12, 1.0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, [2.0, 4.0, 3.0, 0.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, [0.95, 0.96, 1.0, 1.0])
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, [0.28, 0.30, 0.36, 1.0])

    def resizeGL(self, w: int, h: int) -> None:
        from OpenGL import GL

        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def paintGL(self) -> None:
        from OpenGL import GL, GLU

        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        # Recompute projection every frame so large cm-scale FBX meshes never clip past the far plane
        w = max(1, self.width())
        h = max(1, self.height())
        near_p = max(0.005, min(self._radius, self._distance) * 0.01)
        far_p = max(100.0, self._radius * 80.0, self._distance * 20.0)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GLU.gluPerspective(42.0, w / float(h), near_p, far_p)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()

        yaw_r = math.radians(self._yaw)
        pitch_r = math.radians(self._pitch)
        target = self._center + self._pan
        eye = target + np.array(
            [
                self._distance * math.cos(pitch_r) * math.sin(yaw_r),
                self._distance * math.sin(pitch_r),
                self._distance * math.cos(pitch_r) * math.cos(yaw_r),
            ],
            dtype=np.float32,
        )
        GLU.gluLookAt(
            float(eye[0]), float(eye[1]), float(eye[2]),
            float(target[0]), float(target[1]), float(target[2]),
            0.0, 1.0, 0.0,
        )

        # Subtle ground grid
        self._draw_grid()

        # Draw 3D character mesh
        if self._display_mode != "rig" and self._posed_verts is not None and self._faces is not None:
            GL.glEnable(GL.GL_LIGHTING)
            alpha = 0.48 if (self._display_mode == "xray" and self._posed_joints is not None) else 1.0
            if alpha < 1.0:
                GL.glDepthMask(GL.GL_FALSE)
            GL.glColor4f(0.74, 0.78, 0.85, alpha)
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, self._posed_verts)
            if self._normals is not None:
                GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
                GL.glNormalPointer(GL.GL_FLOAT, 0, self._normals)
            GL.glDrawElements(GL.GL_TRIANGLES, self._faces.size, GL.GL_UNSIGNED_INT, self._faces)
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
            if self._normals is not None:
                GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
            if alpha < 1.0:
                GL.glDepthMask(GL.GL_TRUE)

        # Draw rigged skeleton overlay
        if self._display_mode != "mesh" and self._posed_joints is not None and self._parents is not None:
            GL.glDisable(GL.GL_LIGHTING)
            if self._display_mode in ("xray", "both"):
                GL.glDisable(GL.GL_DEPTH_TEST)

            # Bones
            GL.glLineWidth(3.0)
            GL.glBegin(GL.GL_LINES)
            for i, p in enumerate(self._parents):
                p_idx = int(p)
                if 0 <= p_idx < len(self._posed_joints) and p_idx != i:
                    a = self._posed_joints[p_idx]
                    b = self._posed_joints[i]
                    GL.glColor4f(0.22, 0.82, 0.98, 0.95)
                    GL.glVertex3f(float(a[0]), float(a[1]), float(a[2]))
                    GL.glColor4f(0.98, 0.72, 0.25, 0.95)
                    GL.glVertex3f(float(b[0]), float(b[1]), float(b[2]))
            GL.glEnd()

            # Joints
            GL.glPointSize(9.0)
            GL.glBegin(GL.GL_POINTS)
            for i, j in enumerate(self._posed_joints):
                if int(self._parents[i]) < 0:
                    GL.glColor4f(0.20, 0.95, 0.55, 1.0)  # Root joint in emerald
                else:
                    GL.glColor4f(1.0, 0.85, 0.30, 1.0)
                GL.glVertex3f(float(j[0]), float(j[1]), float(j[2]))
            GL.glEnd()

            if self._display_mode in ("xray", "both"):
                GL.glEnable(GL.GL_DEPTH_TEST)

    def _draw_grid(self) -> None:
        from OpenGL import GL

        GL.glDisable(GL.GL_LIGHTING)
        GL.glLineWidth(1.0)
        y = float(self._center[1] - self._radius)
        extent = max(0.5, self._radius * 2.0)
        step = extent / 5.0
        GL.glColor4f(0.22, 0.25, 0.32, 0.45)
        GL.glBegin(GL.GL_LINES)
        for i in range(-5, 6):
            v = i * step
            GL.glVertex3f(float(self._center[0] - extent), y, float(self._center[2] + v))
            GL.glVertex3f(float(self._center[0] + extent), y, float(self._center[2] + v))
            GL.glVertex3f(float(self._center[0] + v), y, float(self._center[2] - extent))
            GL.glVertex3f(float(self._center[0] + v), y, float(self._center[2] + extent))
        GL.glEnd()

    # ── Mouse controls ────────────────────────────────────────────────

    def mousePressEvent(self, event) -> None:
        self._last_pos = event.position()
        self._drag_btn = event.button()

    def mouseMoveEvent(self, event) -> None:
        if self._last_pos is None:
            return
        dx = event.position().x() - self._last_pos.x()
        dy = event.position().y() - self._last_pos.y()
        self._last_pos = event.position()

        if self._drag_btn == Qt.MouseButton.LeftButton:
            self._yaw -= dx * 0.5
            self._pitch = max(-85.0, min(85.0, self._pitch + dy * 0.5))
            self.update()
        elif self._drag_btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            scale = self._distance * 0.002
            yaw_r = math.radians(self._yaw)
            right = np.array([math.cos(yaw_r), 0.0, -math.sin(yaw_r)], dtype=np.float32)
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            self._pan += (-dx * scale) * right + (dy * scale) * up
            self.update()

    def mouseReleaseEvent(self, _event) -> None:
        self._last_pos = None
        self._drag_btn = Qt.MouseButton.NoButton

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        factor = 0.88 if delta > 0 else 1.14
        self._distance = max(self._radius * 0.4, min(self._radius * 20.0, self._distance * factor))
        self.update()

"""GPU-accelerated OpenGL 3D skeleton animation viewport with timeline playback controls."""

from __future__ import annotations

import ctypes
import math

import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPen,
    QSurfaceFormat,
    QWheelEvent,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from airtestry.ui.widgets.viewport_3d import _look_at, _perspective

LEFT_FOOT_COLOR = "#56b6a7"   # Teal (matches RGBMoCap L foot)
RIGHT_FOOT_COLOR = "#c78f5f"  # Amber (matches RGBMoCap R foot)
FLOOR_PLANE_COLOR = "#e8b66b" # Warm gold correction floor
ACTOR_BONE_PALETTE: tuple[tuple[float, float, float], ...] = (
    (0.34, 0.62, 0.98),  # Person #1: Studio Blue
    (0.24, 0.81, 0.56),  # Person #2: Emerald
    (0.96, 0.45, 0.71),  # Person #3: Coral Pink
    (0.98, 0.75, 0.14),  # Person #4: Gold
    (0.65, 0.55, 0.98),  # Person #5: Violet
    (0.22, 0.74, 0.97),  # Person #6: Cyan
)


class _FootContactTrackBar(QWidget):
    """Compact L/R foot-lock interval bar synced beneath the timeline slider."""

    seek_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._contacts: np.ndarray | None = None  # (T, 2) bool
        self._current_frame: int = 0
        self._dragging: bool = False
        self.setFixedHeight(28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Foot-lock contact intervals (Teal = Left Foot, Amber = Right Foot). Click to seek.")
        self.hide()

    def set_contacts(self, contacts: np.ndarray | None) -> None:
        if contacts is None or contacts.ndim != 2 or contacts.shape[0] == 0 or contacts.shape[1] < 2:
            self._contacts = None
            self.hide()
        else:
            self._contacts = contacts.astype(bool)
            self.show()
        self.update()

    def set_frame(self, frame_idx: int) -> None:
        self._current_frame = max(0, frame_idx)
        self.update()

    def _frame_from_x(self, x: float) -> int:
        if self._contacts is None or len(self._contacts) <= 1:
            return 0
        label_w = 54.0
        track_w = max(1.0, self.width() - label_w - 8.0)
        frac = max(0.0, min(1.0, (x - label_w) / track_w))
        return int(round(frac * (len(self._contacts) - 1)))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._contacts is not None:
            self._dragging = True
            self.seek_requested.emit(self._frame_from_x(event.position().x()))
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._contacts is not None:
            self.seek_requested.emit(self._frame_from_x(event.position().x()))
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False
        event.accept()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        if self._contacts is None or len(self._contacts) == 0:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        label_w = 54.0
        track_x = label_w
        track_w = max(1.0, w - label_w - 8.0)
        n = len(self._contacts)

        painter.fillRect(0, 0, w, h, QColor("#151820"))

        rows = (
            (0, "L Foot", QColor(LEFT_FOOT_COLOR), 3, 9),
            (1, "R Foot", QColor(RIGHT_FOOT_COLOR), 15, 9),
        )
        font = QFont("Segoe UI", 8)
        painter.setFont(font)

        for col, label, color, y, rh in rows:
            painter.setPen(color)
            painter.drawText(QRectF(6, y - 1, label_w - 10, rh + 2), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, label)

            # Background rail
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#222632"))
            painter.drawRoundedRect(QRectF(track_x, y, track_w, rh), 3, 3)

            # Draw contiguous locked segments
            mask = self._contacts[:, col]
            painter.setBrush(color)
            i = 0
            while i < n:
                if mask[i]:
                    j = i + 1
                    while j < n and mask[j]:
                        j += 1
                    x0 = track_x + (i / max(1, n)) * track_w
                    x1 = track_x + (j / max(1, n)) * track_w
                    painter.drawRoundedRect(QRectF(x0, y, max(2.5, x1 - x0), rh), 2.5, 2.5)
                    i = j
                else:
                    i += 1

        # Playhead indicator
        px = track_x + (self._current_frame / max(1, n - 1)) * track_w
        painter.setPen(QPen(QColor("#F0F4FA"), 1.5))
        painter.drawLine(int(round(px)), 1, int(round(px)), h - 1)
        painter.end()


class _SkeletonGLCanvas(QOpenGLWidget):
    """QOpenGLWidget rendering studio ground grid, root trail, and animated 3D skeleton."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        fmt = QSurfaceFormat()
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)

        self.setMinimumSize(300, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Orbit camera state
        self._yaw: float = 28.0
        self._pitch: float = -18.0
        self._distance: float = 4.2
        self._target = np.array([0.0, 0.9, 0.0], dtype=np.float32)
        self._last_mouse: QPoint | None = None
        self._drag_mode: str = ""

        # Animation data: joints (T, J, 3) float32 (+Y up), parents (J,) int32
        self._joints: np.ndarray | None = None
        self._extra_joints: list[np.ndarray] = []
        self._bones: list[tuple[int, int]] = []
        self._children_count: dict[int, int] = {}
        self._display_mode: str = "character"  # "character" | "skeleton" | "both"
        self._current_frame: int = 0
        self._manny = None
        self._manny_ebo: int | None = None
        self._manny_vbo_v: int | None = None
        self._manny_vbo_n: int | None = None
        self._manny_cache_key: tuple[int, int] | None = None
        self._manny_cached_frames: list[tuple[np.ndarray, np.ndarray]] = []
        self._motion_gen_id: int = 0
        self._y_shift: float = 0.0
        self._xz_shift: tuple[float, float] = (0.0, 0.0)

        # Optional foot-locking & floor-plane indicators (used by Mocap workspace)
        self._foot_contacts: np.ndarray | None = None  # (T, 2) bool
        self._foot_indices: tuple[int, int, int, int] = (7, 8, 10, 11)  # (l_ankle, r_ankle, l_toe, r_toe)
        self._floor_y: float = 0.0
        self._show_foot_indicators: bool = True

        # Customizable empty placeholder text
        self._empty_title: str = "3D Animation Viewport"
        self._empty_hint: str = (
            "Enter a motion prompt and click Generate Animation.\n"
            "Left-drag to orbit • Right/Middle-drag to pan • Scroll to zoom"
        )
        self._camera_track = None
        self._use_recorded_camera: bool = False

    @property
    def has_motion(self) -> bool:
        return self._joints is not None and self._joints.ndim == 3 and len(self._joints) > 0

    @property
    def frame_count(self) -> int:
        return int(self._joints.shape[0]) if self.has_motion and self._joints is not None else 0

    def set_motion(
        self,
        joints: np.ndarray,
        parents: list[int] | np.ndarray,
        extra_joints: list[np.ndarray] | None = None,
        preserve_camera: bool = False,
    ) -> None:
        """Load primary motion ``joints`` (T, J, 3) (+Y up), optional extra actors, and parent indices."""
        pts = np.asarray(joints, dtype=np.float32)
        if pts.ndim != 3 or pts.shape[0] == 0 or pts.shape[1] == 0:
            self.clear_motion()
            return

        # Shift floor to Y=0 based on minimum joint height across primary clip
        min_y = float(np.min(pts[:, :, 1]))
        self._y_shift = min_y
        pts = pts.copy()
        pts[:, :, 1] -= min_y

        # Center X/Z around frame 0 root of primary actor (applied identically to extra actors)
        root0 = pts[0, 0].copy()
        self._xz_shift = (float(root0[0]), float(root0[2]))
        pts[:, :, 0] -= root0[0]
        pts[:, :, 2] -= root0[2]

        shifted_extras: list[np.ndarray] = []
        for ex in (extra_joints or []):
            ep = np.asarray(ex, dtype=np.float32)
            if ep.ndim == 3 and ep.shape[0] > 0 and ep.shape[1] == pts.shape[1]:
                ep = ep.copy()
                ep[:, :, 1] -= min_y
                ep[:, :, 0] -= root0[0]
                ep[:, :, 2] -= root0[2]
                shifted_extras.append(ep)

        self._joints = pts
        self._extra_joints = shifted_extras
        self._bones = [
            (int(p), j)
            for j, p in enumerate(parents)
            if p is not None and 0 <= int(p) < pts.shape[1] and int(p) != j
        ]
        ccount: dict[int, int] = {}
        for p_idx, _c_idx in self._bones:
            ccount[p_idx] = ccount.get(p_idx, 0) + 1
        self._children_count = ccount
        self._motion_gen_id += 1
        self._manny_cache_key = None
        self._manny_cached_frames = []
        self._current_frame = min(self._current_frame, len(pts) - 1) if preserve_camera else 0
        if not preserve_camera:
            self.reset_camera()
        self.update()

    def set_empty_placeholder(self, title: str, hint: str) -> None:
        self._empty_title = title
        self._empty_hint = hint
        self.update()

    def set_foot_contacts(
        self,
        contacts: np.ndarray | None,
        floor_y: float = 0.0,
        foot_indices: tuple[int, int, int, int] = (7, 8, 10, 11),
        show_indicators: bool = True,
    ) -> None:
        self._foot_contacts = None if contacts is None else contacts.astype(bool)
        self._floor_y = float(floor_y) - self._y_shift
        self._foot_indices = foot_indices
        self._show_foot_indicators = bool(show_indicators)
        self.update()

    def set_show_foot_indicators(self, show: bool) -> None:
        self._show_foot_indicators = bool(show)
        self.update()

    def set_camera_track(self, camera_track) -> None:
        self._camera_track = camera_track
        if camera_track is None:
            self._use_recorded_camera = False
        self.update()

    def set_use_recorded_camera(self, enabled: bool) -> None:
        self._use_recorded_camera = bool(enabled) and (self._camera_track is not None)
        self.update()

    def set_display_mode(self, mode: str) -> None:
        if mode in ("character", "skeleton", "both"):
            self._display_mode = mode
            self.update()

    def clear_motion(self) -> None:
        self._joints = None
        self._bones = []
        self._foot_contacts = None
        self._current_frame = 0
        self.update()

    def set_frame(self, frame_idx: int) -> None:
        if not self.has_motion:
            return
        self._current_frame = max(0, min(frame_idx, self.frame_count - 1))
        self.update()

    def reset_camera(self) -> None:
        self._yaw = 28.0
        self._pitch = -18.0
        self._distance = 4.2
        if self.has_motion and self._joints is not None:
            mid = self._joints[0].mean(axis=0)
            self._target = np.array([float(mid[0]), max(0.8, float(mid[1])), float(mid[2])], dtype=np.float32)
        else:
            self._target = np.array([0.0, 0.9, 0.0], dtype=np.float32)
        self.update()

    def _camera_eye(self) -> np.ndarray:
        yaw_r = math.radians(self._yaw)
        pitch_r = math.radians(self._pitch)
        x = self._distance * math.cos(pitch_r) * math.sin(yaw_r)
        y = self._distance * math.sin(-pitch_r)
        z = self._distance * math.cos(pitch_r) * math.cos(yaw_r)
        return self._target + np.array([x, y, z], dtype=np.float32)

    def initializeGL(self) -> None:
        from OpenGL import GL

        GL.glClearColor(0.071, 0.075, 0.086, 1.0)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

    def resizeGL(self, w: int, h: int) -> None:
        from OpenGL import GL

        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def _draw_grid_and_axes(self) -> None:
        from OpenGL import GL

        extent = 5
        step = 0.5
        GL.glLineWidth(1.0)
        GL.glBegin(GL.GL_LINES)
        GL.glColor4f(0.16, 0.18, 0.22, 0.85)
        n = int(extent / step)
        for i in range(-n, n + 1):
            c = i * step
            GL.glVertex3f(c, 0.0, -extent)
            GL.glVertex3f(c, 0.0, extent)
            GL.glVertex3f(-extent, 0.0, c)
            GL.glVertex3f(extent, 0.0, c)

        axis_len = 0.65
        GL.glColor3f(0.85, 0.28, 0.32)
        GL.glVertex3f(0.0, 0.002, 0.0)
        GL.glVertex3f(axis_len, 0.002, 0.0)
        GL.glColor3f(0.28, 0.78, 0.45)
        GL.glVertex3f(0.0, 0.002, 0.0)
        GL.glVertex3f(0.0, axis_len, 0.0)
        GL.glColor3f(0.30, 0.55, 0.96)
        GL.glVertex3f(0.0, 0.002, 0.0)
        GL.glVertex3f(0.0, 0.002, axis_len)
        GL.glEnd()

    def _draw_foot_ring(self, x: float, y: float, z: float, rgb: tuple[float, float, float]) -> None:
        from OpenGL import GL

        r_fill = 0.11
        r_ring = 0.145
        segs = 28
        # Translucent filled contact disc on the floor
        GL.glBegin(GL.GL_TRIANGLE_FAN)
        GL.glColor4f(rgb[0], rgb[1], rgb[2], 0.36)
        GL.glVertex3f(x, y, z)
        for i in range(segs + 1):
            ang = 2.0 * math.pi * i / segs
            GL.glVertex3f(x + r_fill * math.cos(ang), y, z + r_fill * math.sin(ang))
        GL.glEnd()

        # Crisp outer ring
        GL.glLineWidth(2.4)
        GL.glBegin(GL.GL_LINE_LOOP)
        GL.glColor4f(rgb[0], rgb[1], rgb[2], 0.95)
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            GL.glVertex3f(x + r_ring * math.cos(ang), y + 0.002, z + r_ring * math.sin(ang))
        GL.glEnd()

    def _draw_correction_floor(self, cx: float, cy: float, cz: float) -> None:
        from OpenGL import GL

        half = 0.95
        # Subtle warm amber translucent correction floor plane
        GL.glBegin(GL.GL_QUADS)
        GL.glColor4f(0.91, 0.71, 0.42, 0.09)
        GL.glVertex3f(cx - half, cy, cz - half)
        GL.glVertex3f(cx + half, cy, cz - half)
        GL.glVertex3f(cx + half, cy, cz + half)
        GL.glVertex3f(cx - half, cy, cz + half)
        GL.glEnd()

        GL.glLineWidth(1.4)
        GL.glBegin(GL.GL_LINE_LOOP)
        GL.glColor4f(0.91, 0.71, 0.42, 0.55)
        GL.glVertex3f(cx - half, cy + 0.001, cz - half)
        GL.glVertex3f(cx + half, cy + 0.001, cz - half)
        GL.glVertex3f(cx + half, cy + 0.001, cz + half)
        GL.glVertex3f(cx - half, cy + 0.001, cz + half)
        GL.glEnd()

    def _draw_sphere(self, center: np.ndarray, radius: float, scale_y: float = 1.0, segs: int = 12, rings: int = 8) -> None:
        from OpenGL import GL

        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        for r in range(rings):
            phi0 = math.pi * r / rings
            phi1 = math.pi * (r + 1) / rings
            sp0, cp0 = math.sin(phi0), math.cos(phi0)
            sp1, cp1 = math.sin(phi1), math.cos(phi1)
            GL.glBegin(GL.GL_QUAD_STRIP)
            for s in range(segs + 1):
                th = 2.0 * math.pi * s / segs
                ct, st = math.cos(th), math.sin(th)
                nx0, ny0, nz0 = sp0 * ct, cp0, sp0 * st
                nx1, ny1, nz1 = sp1 * ct, cp1, sp1 * st
                GL.glNormal3f(nx0, ny0, nz0)
                GL.glVertex3f(cx + radius * nx0, cy + radius * scale_y * ny0, cz + radius * nz0)
                GL.glNormal3f(nx1, ny1, nz1)
                GL.glVertex3f(cx + radius * nx1, cy + radius * scale_y * ny1, cz + radius * nz1)
            GL.glEnd()

    def _draw_tapered_limb(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        r0: float,
        r1: float,
        segs: int = 12,
    ) -> None:
        from OpenGL import GL

        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 1e-4:
            return
        axis = d / length
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(axis, ref))) > 0.92:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(axis, ref)
        u /= max(float(np.linalg.norm(u)), 1e-6)
        v = np.cross(axis, u)

        GL.glBegin(GL.GL_QUAD_STRIP)
        for s in range(segs + 1):
            ang = 2.0 * math.pi * s / segs
            ca, sa = math.cos(ang), math.sin(ang)
            n = u * ca + v * sa
            q0 = p0 + n * r0
            q1 = p1 + n * r1
            GL.glNormal3f(float(n[0]), float(n[1]), float(n[2]))
            GL.glVertex3f(float(q0[0]), float(q0[1]), float(q0[2]))
            GL.glVertex3f(float(q1[0]), float(q1[1]), float(q1[2]))
        GL.glEnd()

    def _ensure_manny_gl(self) -> bool:
        from OpenGL import GL
        from airtestry.ui.widgets.manny_character import get_manny_character

        if self._manny is None:
            self._manny = get_manny_character()
        if self._manny is None:
            return False
        if self._manny_ebo is None:
            self._manny_ebo = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._manny_ebo)
            GL.glBufferData(
                GL.GL_ELEMENT_ARRAY_BUFFER,
                self._manny.faces.nbytes,
                self._manny.faces,
                GL.GL_STATIC_DRAW,
            )
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
            self._manny_vbo_v = int(GL.glGenBuffers(1))
            self._manny_vbo_n = int(GL.glGenBuffers(1))
        return True

    def _draw_manny_mesh(
        self,
        verts: np.ndarray,
        normals: np.ndarray,
        body_rgb: tuple[float, float, float],
    ) -> None:
        from OpenGL import GL

        assert self._manny is not None and self._manny_ebo is not None
        assert self._manny_vbo_v is not None and self._manny_vbo_n is not None

        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_LIGHT1)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glEnable(GL.GL_NORMALIZE)
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glShadeModel(GL.GL_SMOOTH)

        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (2.8, 4.5, 3.2, 0.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (1.05, 1.00, 0.94, 1.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPECULAR, (0.45, 0.45, 0.48, 1.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, (0.22, 0.24, 0.28, 1.0))

        GL.glLightfv(GL.GL_LIGHT1, GL.GL_POSITION, (-3.0, 2.2, -2.6, 0.0))
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_DIFFUSE, (0.38, 0.46, 0.62, 1.0))
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_SPECULAR, (0.20, 0.24, 0.32, 1.0))

        GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (0.32, 0.32, 0.36, 1.0))
        GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 42.0)

        GL.glDisable(GL.GL_BLEND)
        GL.glColor3f(body_rgb[0], body_rgb[1], body_rgb[2])

        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._manny_vbo_v)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts.nbytes, verts, GL.GL_DYNAMIC_DRAW)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, ctypes.c_void_p(0))

        GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._manny_vbo_n)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, normals.nbytes, normals, GL.GL_DYNAMIC_DRAW)
        GL.glNormalPointer(GL.GL_FLOAT, 0, ctypes.c_void_p(0))

        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._manny_ebo)
        GL.glDrawElements(
            GL.GL_TRIANGLES,
            int(self._manny.faces.size),
            GL.GL_UNSIGNED_INT,
            ctypes.c_void_p(0),
        )

        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnable(GL.GL_BLEND)

        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_LIGHT0)
        GL.glDisable(GL.GL_LIGHT1)
        GL.glDisable(GL.GL_COLOR_MATERIAL)
        GL.glDisable(GL.GL_NORMALIZE)

    def _draw_mannequin(
        self,
        frame: np.ndarray,
        body_rgb: tuple[float, float, float],
        joint_rgb: tuple[float, float, float],
    ) -> None:
        """Render a shaded 3D articulated studio mannequin driven directly by joint positions."""
        from OpenGL import GL

        if len(frame) == 0 or not self._bones:
            return

        min_y = float(np.min(frame[:, 1]))
        max_y = float(np.max(frame[:, 1]))
        char_h = max(0.8, max_y - min_y)
        s = char_h / 1.70
        root = frame[0]
        head_idx = int(np.argmax(frame[:, 1]))

        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_LIGHT1)
        GL.glEnable(GL.GL_COLOR_MATERIAL)
        GL.glEnable(GL.GL_NORMALIZE)
        GL.glColorMaterial(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE)
        GL.glShadeModel(GL.GL_SMOOTH)

        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (2.8, 4.5, 3.2, 0.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (1.05, 1.00, 0.94, 1.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPECULAR, (0.45, 0.45, 0.45, 1.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_AMBIENT, (0.22, 0.24, 0.28, 1.0))

        GL.glLightfv(GL.GL_LIGHT1, GL.GL_POSITION, (-3.0, 2.2, -2.6, 0.0))
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_DIFFUSE, (0.38, 0.46, 0.62, 1.0))
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_SPECULAR, (0.20, 0.24, 0.32, 1.0))

        GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (0.28, 0.28, 0.30, 1.0))
        GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 36.0)

        GL.glColor3f(body_rgb[0], body_rgb[1], body_rgb[2])
        for p_idx, c_idx in self._bones:
            p0 = frame[p_idx]
            p1 = frame[c_idx]
            length = float(np.linalg.norm(p1 - p0))
            if length < 0.015 * s:
                continue

            p_kids = self._children_count.get(p_idx, 0)
            c_kids = self._children_count.get(c_idx, 0)
            mid_y = 0.5 * (float(p0[1]) + float(p1[1])) - min_y
            horiz_dist = float(np.hypot(0.5 * (p0[0] + p1[0]) - root[0], 0.5 * (p0[2] + p1[2]) - root[2]))

            if c_idx == head_idx:
                r_neck = 0.044 * s
                self._draw_tapered_limb(p0, p1, r_neck, r_neck * 0.92, segs=12)
                head_center = p1 + (p1 - p0) * 0.28
                self._draw_sphere(head_center, 0.095 * s, scale_y=1.18, segs=14, rings=10)
                continue

            if (p_idx == 0 or c_kids >= 2) and horiz_dist < 0.16 * s and mid_y > 0.42 * char_h:
                r0 = 0.098 * s if p_idx == 0 else 0.108 * s
                r1 = 0.118 * s if c_kids >= 2 else 0.096 * s
            elif p_kids >= 2 and c_kids >= 1 and length < 0.24 * s:
                r0 = 0.078 * s
                r1 = 0.062 * s
            elif c_kids == 0:
                r0 = min(0.036 * s, length * 0.34)
                r1 = min(0.026 * s, length * 0.24)
            elif mid_y < 0.52 * char_h:
                r0 = 0.068 * s if mid_y > 0.28 * char_h else 0.050 * s
                r1 = 0.052 * s if mid_y > 0.28 * char_h else 0.036 * s
            else:
                r0 = 0.048 * s if length > 0.22 * s else 0.040 * s
                r1 = 0.038 * s if length > 0.22 * s else 0.030 * s

            self._draw_tapered_limb(p0, p1, r0, r1, segs=12)

        GL.glColor3f(joint_rgb[0], joint_rgb[1], joint_rgb[2])
        for j_idx in range(len(frame)):
            if j_idx == head_idx:
                continue
            kids = self._children_count.get(j_idx, 0)
            if j_idx == 0:
                r_j = 0.092 * s
            elif kids >= 2:
                r_j = 0.082 * s
            elif kids == 1:
                r_j = 0.046 * s if (float(frame[j_idx, 1]) - min_y) < 0.52 * char_h else 0.038 * s
            else:
                r_j = 0.025 * s
            self._draw_sphere(frame[j_idx], r_j, segs=10, rings=7)

        GL.glDisable(GL.GL_LIGHTING)
        GL.glDisable(GL.GL_LIGHT0)
        GL.glDisable(GL.GL_LIGHT1)
        GL.glDisable(GL.GL_COLOR_MATERIAL)
        GL.glDisable(GL.GL_NORMALIZE)

    def paintGL(self) -> None:
        from OpenGL import GL

        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glClearDepth(1.0)
        GL.glClearColor(0.071, 0.075, 0.086, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        w = max(1, self.width())
        h = max(1, self.height())
        if self._use_recorded_camera and self._camera_track is not None and self.has_motion:
            fi = min(self._current_frame, len(self._camera_track.positions) - 1)
            eye = self._camera_track.positions[fi].astype(np.float32).copy()
            eye[0] -= self._xz_shift[0]
            eye[1] -= self._y_shift
            eye[2] -= self._xz_shift[1]
            R = self._camera_track.rotations[fi].astype(np.float32)
            fwd = R[:, 2]
            up = -R[:, 1]
            fov_y = float(getattr(self._camera_track, "fov_y_deg", 45.0))
            proj = _perspective(fov_y, w / h, 0.05, 100.0)
            view = _look_at(eye, eye + fwd, up)
        else:
            proj = _perspective(45.0, w / h, 0.05, 100.0)
            view = _look_at(
                self._camera_eye(),
                self._target,
                np.array([0.0, 1.0, 0.0], dtype=np.float32),
            )

        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixf(proj.T)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadMatrixf(view.T)

        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        self._draw_grid_and_axes()

        if not self.has_motion or self._joints is None:
            return

        # Floor root trajectory trail
        GL.glLineWidth(2.0)
        GL.glBegin(GL.GL_LINE_STRIP)
        GL.glColor4f(0.30, 0.55, 0.96, 0.45)
        for f_idx in range(0, len(self._joints), max(1, len(self._joints) // 180)):
            r = self._joints[f_idx, 0]
            GL.glVertex3f(float(r[0]), 0.01, float(r[2]))
        GL.glEnd()

        # Draw subtle recorded camera frustum gizmo in orbit view
        if not self._use_recorded_camera and self._camera_track is not None:
            fi = min(self._current_frame, len(self._camera_track.positions) - 1)
            c_eye = self._camera_track.positions[fi].astype(np.float32).copy()
            c_eye[0] -= self._xz_shift[0]
            c_eye[1] -= self._y_shift
            c_eye[2] -= self._xz_shift[1]
            R = self._camera_track.rotations[fi].astype(np.float32)
            c_right = R[:, 0]
            c_up = -R[:, 1]
            c_fwd = R[:, 2]
            d = 0.28
            hw = 0.14
            hh = 0.09
            fc = c_eye + c_fwd * d
            c0 = fc - c_right * hw - c_up * hh
            c1 = fc + c_right * hw - c_up * hh
            c2 = fc + c_right * hw + c_up * hh
            c3 = fc - c_right * hw + c_up * hh
            GL.glLineWidth(1.6)
            GL.glBegin(GL.GL_LINES)
            GL.glColor4f(0.96, 0.75, 0.28, 0.85)
            for corner in (c0, c1, c2, c3):
                GL.glVertex3f(float(c_eye[0]), float(c_eye[1]), float(c_eye[2]))
                GL.glVertex3f(float(corner[0]), float(corner[1]), float(corner[2]))
            for a, b in ((c0, c1), (c1, c2), (c2, c3), (c3, c0)):
                GL.glVertex3f(float(a[0]), float(a[1]), float(a[2]))
                GL.glVertex3f(float(b[0]), float(b[1]), float(b[2]))
            GL.glEnd()

        frame = self._joints[self._current_frame]
        l_locked = False
        r_locked = False
        l_ankle, r_ankle, l_toe, r_toe = self._foot_indices

        if (
            self._show_foot_indicators
            and self._foot_contacts is not None
            and self._current_frame < len(self._foot_contacts)
        ):
            l_locked = bool(self._foot_contacts[self._current_frame, 0])
            r_locked = bool(self._foot_contacts[self._current_frame, 1])
            root_pt = frame[0]
            self._draw_correction_floor(float(root_pt[0]), self._floor_y + 0.003, float(root_pt[2]))
            if l_locked and max(l_ankle, l_toe) < len(frame):
                fp = 0.5 * (frame[l_ankle] + frame[l_toe])
                self._draw_foot_ring(float(fp[0]), self._floor_y + 0.005, float(fp[2]), (0.337, 0.714, 0.655))
            if r_locked and max(r_ankle, r_toe) < len(frame):
                fp = 0.5 * (frame[r_ankle] + frame[r_toe])
                self._draw_foot_ring(float(fp[0]), self._floor_y + 0.005, float(fp[2]), (0.780, 0.561, 0.373))

        show_char = self._display_mode in ("character", "both")
        show_skel = self._display_mode in ("skeleton", "both")

        # 3D Character: UE5 Manny LBS-skinned mesh (fallback to capsule mannequin if unavailable)
        if show_char:
            if self._ensure_manny_gl() and self._manny is not None:
                cache_key = (self._motion_gen_id, self._current_frame)
                if self._manny_cache_key != cache_key:
                    skinned: list[tuple[np.ndarray, np.ndarray]] = []
                    primary_sk = self._manny.skin_frame(frame)
                    if primary_sk is not None:
                        skinned.append(primary_sk)
                        for ex_seq in self._extra_joints:
                            f_i = min(self._current_frame, len(ex_seq) - 1)
                            ex_sk = self._manny.skin_frame(ex_seq[f_i])
                            if ex_sk is not None:
                                skinned.append(ex_sk)
                    self._manny_cached_frames = skinned
                    self._manny_cache_key = cache_key

                if self._manny_cached_frames:
                    v0, n0 = self._manny_cached_frames[0]
                    self._draw_manny_mesh(v0, n0, (0.72, 0.75, 0.80))
                    for ex_idx, (vx, nx) in enumerate(self._manny_cached_frames[1:]):
                        rgb = ACTOR_BONE_PALETTE[(ex_idx + 1) % len(ACTOR_BONE_PALETTE)]
                        body_c = (0.45 + 0.35 * rgb[0], 0.45 + 0.35 * rgb[1], 0.45 + 0.35 * rgb[2])
                        self._draw_manny_mesh(vx, nx, body_c)
                else:
                    self._draw_mannequin(frame, (0.68, 0.72, 0.78), (0.28, 0.34, 0.44))
            else:
                self._draw_mannequin(frame, (0.68, 0.72, 0.78), (0.28, 0.34, 0.44))
                for ex_idx, ex_seq in enumerate(self._extra_joints):
                    f_i = min(self._current_frame, len(ex_seq) - 1)
                    rgb = ACTOR_BONE_PALETTE[(ex_idx + 1) % len(ACTOR_BONE_PALETTE)]
                    body_c = (0.45 + 0.35 * rgb[0], 0.45 + 0.35 * rgb[1], 0.45 + 0.35 * rgb[2])
                    joint_c = (0.20 + 0.25 * rgb[0], 0.20 + 0.25 * rgb[1], 0.20 + 0.25 * rgb[2])
                    self._draw_mannequin(ex_seq[f_i], body_c, joint_c)

        # Classic skeleton overlay (x-ray on top when in "both" mode)
        if show_skel:
            if show_char:
                GL.glDisable(GL.GL_DEPTH_TEST)

            # Bones
            GL.glLineWidth(3.2)
            GL.glBegin(GL.GL_LINES)
            GL.glColor3f(0.34, 0.62, 0.98)
            for p_idx, c_idx in self._bones:
                p = frame[p_idx]
                c = frame[c_idx]
                GL.glVertex3f(float(p[0]), float(p[1]), float(p[2]))
                GL.glVertex3f(float(c[0]), float(c[1]), float(c[2]))
            GL.glEnd()

            # Joints (highlight locked feet in teal / amber)
            GL.glEnable(GL.GL_POINT_SMOOTH)
            GL.glPointSize(7.5)
            GL.glBegin(GL.GL_POINTS)
            for j_idx in range(len(frame)):
                pt = frame[j_idx]
                if l_locked and j_idx in (l_ankle, l_toe):
                    GL.glColor3f(0.337, 0.714, 0.655)  # Left foot locked (teal)
                elif r_locked and j_idx in (r_ankle, r_toe):
                    GL.glColor3f(0.780, 0.561, 0.373)  # Right foot locked (amber)
                elif j_idx == 0:
                    GL.glColor3f(0.96, 0.69, 0.25)  # Root joint in warm amber
                else:
                    GL.glColor3f(0.92, 0.94, 0.98)
                GL.glVertex3f(float(pt[0]), float(pt[1]), float(pt[2]))
            GL.glEnd()

            # Extra skeletons for multi-person mocap (distinct colors)
            for ex_idx, ex_seq in enumerate(self._extra_joints):
                f_i = min(self._current_frame, len(ex_seq) - 1)
                ex_frame = ex_seq[f_i]
                rgb = ACTOR_BONE_PALETTE[(ex_idx + 1) % len(ACTOR_BONE_PALETTE)]

                GL.glLineWidth(2.8)
                GL.glBegin(GL.GL_LINES)
                GL.glColor3f(rgb[0], rgb[1], rgb[2])
                for p_idx, c_idx in self._bones:
                    p = ex_frame[p_idx]
                    c = ex_frame[c_idx]
                    GL.glVertex3f(float(p[0]), float(p[1]), float(p[2]))
                    GL.glVertex3f(float(c[0]), float(c[1]), float(c[2]))
                GL.glEnd()

                GL.glPointSize(6.5)
                GL.glBegin(GL.GL_POINTS)
                GL.glColor3f(0.92, 0.94, 0.98)
                for j_idx in range(len(ex_frame)):
                    pt = ex_frame[j_idx]
                    GL.glVertex3f(float(pt[0]), float(pt[1]), float(pt[2]))
                GL.glEnd()

            GL.glDisable(GL.GL_POINT_SMOOTH)
            if show_char:
                GL.glEnable(GL.GL_DEPTH_TEST)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.has_motion:
            # Draw subtle top-left foot-lock HUD pills when active
            if (
                self._show_foot_indicators
                and self._foot_contacts is not None
                and self._current_frame < len(self._foot_contacts)
            ):
                l_on = bool(self._foot_contacts[self._current_frame, 0])
                r_on = bool(self._foot_contacts[self._current_frame, 1])
                painter = QPainter(self)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
                x = 12
                for active, text, col_hex in (
                    (l_on, "● L FOOT LOCK", LEFT_FOOT_COLOR),
                    (r_on, "● R FOOT LOCK", RIGHT_FOOT_COLOR),
                ):
                    rect = QRectF(x, 10, 108, 22)
                    bg = QColor(col_hex) if active else QColor(24, 27, 34, 185)
                    if active:
                        bg.setAlpha(48)
                    painter.setBrush(bg)
                    border = QColor(col_hex) if active else QColor("#323744")
                    painter.setPen(QPen(border, 1.1))
                    painter.drawRoundedRect(rect, 11, 11)
                    painter.setPen(QColor(col_hex) if active else QColor("#666E7E"))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)
                    x += 116
                painter.end()
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        vw, vh = self.width(), self.height()
        card_w = min(380, max(240, vw - 80))
        card_h = 160
        card_rect = QRectF((vw - card_w) / 2, (vh - card_h) / 2, card_w, card_h)

        painter.setBrush(QColor(22, 24, 30, 200))
        painter.setPen(QPen(QColor("#323744"), 1.2, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(card_rect, 12, 12)

        painter.setFont(QFont("Segoe UI", 11, QFont.Weight.DemiBold))
        painter.setPen(QColor("#D0D4DC"))
        painter.drawText(
            QRectF(card_rect.left() + 16, card_rect.top() + 34, card_rect.width() - 32, 26),
            Qt.AlignmentFlag.AlignCenter,
            self._empty_title,
        )

        painter.setFont(QFont("Segoe UI", 9))
        painter.setPen(QColor("#788090"))
        painter.drawText(
            QRectF(card_rect.left() + 24, card_rect.top() + 68, card_rect.width() - 48, 60),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            self._empty_hint,
        )
        painter.end()

    # --- Mouse controls ---

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_mouse = event.position().toPoint()
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = "orbit"
        elif event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._drag_mode = "pan"
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_mouse is None:
            return
        pos = event.position().toPoint()
        dx = pos.x() - self._last_mouse.x()
        dy = pos.y() - self._last_mouse.y()
        self._last_mouse = pos

        if self._drag_mode == "orbit":
            self._yaw -= dx * 0.45
            self._pitch = max(-85.0, min(85.0, self._pitch - dy * 0.45))
            self.update()
        elif self._drag_mode == "pan":
            eye = self._camera_eye()
            fwd = self._target - eye
            fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
            right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            right = right / max(float(np.linalg.norm(right)), 1e-6)
            up = np.cross(right, fwd)
            pan_scale = self._distance * 0.002
            self._target = self._target - right * (dx * pan_scale) + up * (dy * pan_scale)
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_mouse = None
        self._drag_mode = ""
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 0.88 if delta > 0 else 1.14
        self._distance = max(0.8, min(25.0, self._distance * factor))
        self.update()
        event.accept()


class SkeletonViewport3D(QFrame):
    """3D skeleton playback viewport with top export toolbar and bottom timeline scrubber."""

    export_fbx_requested = Signal()
    export_bvh_requested = Signal()
    export_npz_requested = Signal()
    frame_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewportContainer")
        self._fps: float = 30.0
        self._playing: bool = False

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._advance_frame)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Top toolbar
        toolbar = QFrame(self)
        toolbar.setObjectName("viewportToolbar")
        toolbar.setFixedHeight(42)

        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(14, 0, 14, 0)
        tb_layout.setSpacing(8)

        title = QLabel("3D Rig Viewport", toolbar)
        title.setObjectName("viewportTitle")
        tb_layout.addWidget(title)

        self._stats_label = QLabel("No animation", toolbar)
        self._stats_label.setObjectName("panelSubtitle")
        tb_layout.addWidget(self._stats_label)

        tb_layout.addStretch()

        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self.char_btn = self._make_tool_button("Character", "3D articulated studio mannequin", checkable=True)
        self.char_btn.setChecked(True)
        self.skel_btn = self._make_tool_button("Skeleton", "Wireframe bones and joints", checkable=True)
        self.both_btn = self._make_tool_button("Both", "3D mannequin with X-ray skeleton overlay", checkable=True)
        self._mode_group.addButton(self.char_btn)
        self._mode_group.addButton(self.skel_btn)
        self._mode_group.addButton(self.both_btn)

        self.reset_btn = self._make_tool_button("Reset", "Reset 3D camera")
        self.export_fbx_btn = self._make_tool_button("Export FBX...", "Export animated 3D skeleton as .fbx")
        self.export_bvh_btn = self._make_tool_button("Export BVH...", "Export animation as .bvh")
        self.export_npz_btn = self._make_tool_button("Export NPZ...", "Export animation data as .npz")
        self.export_fbx_btn.setEnabled(False)
        self.export_bvh_btn.setEnabled(False)
        self.export_npz_btn.setEnabled(False)

        tb_layout.addWidget(self.char_btn)
        tb_layout.addWidget(self.skel_btn)
        tb_layout.addWidget(self.both_btn)
        tb_layout.addWidget(self.reset_btn)
        tb_layout.addWidget(self.export_fbx_btn)
        tb_layout.addWidget(self.export_bvh_btn)
        tb_layout.addWidget(self.export_npz_btn)
        layout.addWidget(toolbar)

        # Center 3D canvas
        self.canvas = _SkeletonGLCanvas(self)
        layout.addWidget(self.canvas, stretch=1)

        # Bottom timeline playback bar
        timeline = QFrame(self)
        timeline.setObjectName("abSliderBar")
        timeline.setFixedHeight(44)

        tl_layout = QHBoxLayout(timeline)
        tl_layout.setContentsMargins(14, 0, 14, 0)
        tl_layout.setSpacing(10)

        self.play_btn = self._make_tool_button("Play", "Play / Pause animation")
        self.play_btn.setFixedWidth(64)
        self.play_btn.setEnabled(False)
        tl_layout.addWidget(self.play_btn)

        self.loop_btn = self._make_tool_button("Loop", "Loop playback", checkable=True)
        self.loop_btn.setChecked(True)
        tl_layout.addWidget(self.loop_btn)

        self.timeline_slider = QSlider(Qt.Orientation.Horizontal, timeline)
        self.timeline_slider.setObjectName("abSlider")
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.setEnabled(False)
        tl_layout.addWidget(self.timeline_slider, stretch=1)

        self.frame_label = QLabel("0 / 0  •  0.00s", timeline)
        self.frame_label.setObjectName("zoomReadout")
        self.frame_label.setMinimumWidth(120)
        self.frame_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tl_layout.addWidget(self.frame_label)

        layout.addWidget(timeline)

        # Optional L/R foot-lock contact track bar (hidden unless contacts are provided)
        self.contact_track = _FootContactTrackBar(self)
        self.contact_track.seek_requested.connect(self.timeline_slider.setValue)
        layout.addWidget(self.contact_track)

        # Connect signals
        self.char_btn.clicked.connect(lambda: self.canvas.set_display_mode("character"))
        self.skel_btn.clicked.connect(lambda: self.canvas.set_display_mode("skeleton"))
        self.both_btn.clicked.connect(lambda: self.canvas.set_display_mode("both"))
        self.reset_btn.clicked.connect(lambda _c=False: self.canvas.reset_camera())
        self.export_fbx_btn.clicked.connect(lambda _c=False: self.export_fbx_requested.emit())
        self.export_bvh_btn.clicked.connect(lambda _c=False: self.export_bvh_requested.emit())
        self.export_npz_btn.clicked.connect(lambda _c=False: self.export_npz_requested.emit())
        self.play_btn.clicked.connect(lambda _c=False: self.toggle_playback())
        self.timeline_slider.valueChanged.connect(self._on_slider_moved)

    def _make_tool_button(self, text: str, tooltip: str, checkable: bool = False) -> QPushButton:
        btn = QPushButton(text, self)
        btn.setProperty("variant", "viewportTool")
        btn.setToolTip(tooltip)
        btn.setCheckable(checkable)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        return btn

    def set_motion(
        self,
        joints: np.ndarray,
        parents: list[int] | np.ndarray,
        fps: float = 30.0,
        has_bvh: bool = False,
        has_npz: bool = False,
        extra_joints: list[np.ndarray] | None = None,
        preserve_camera: bool = False,
    ) -> None:
        was_playing = self._playing
        prev_frame = self.timeline_slider.value()
        self.stop_playback()
        self._fps = max(1.0, float(fps))
        self.canvas.set_motion(joints, parents, extra_joints=extra_joints, preserve_camera=preserve_camera)

        n_frames = self.canvas.frame_count
        n_joints = int(joints.shape[1]) if n_frames > 0 else 0
        n_actors = 1 + len(self.canvas._extra_joints)
        has_data = n_frames > 0

        self.play_btn.setEnabled(has_data)
        self.timeline_slider.setEnabled(has_data)
        self.timeline_slider.setRange(0, max(0, n_frames - 1))
        target_frame = min(prev_frame, max(0, n_frames - 1)) if preserve_camera else 0
        self.timeline_slider.setValue(target_frame)
        self.export_fbx_btn.setEnabled(has_data)
        self.export_bvh_btn.setEnabled(has_data and has_bvh)
        self.export_npz_btn.setEnabled(has_data and has_npz)

        if has_data:
            dur = n_frames / self._fps
            actor_tag = f"{n_actors} actors • " if n_actors > 1 else ""
            self._stats_label.setText(
                f"{actor_tag}{n_joints} joints • {n_frames} frames • {self._fps:.0f} FPS ({dur:.1f}s)"
            )
            self._update_frame_label(target_frame)
            if not preserve_camera or was_playing:
                self.start_playback()
        else:
            self._stats_label.setText("No animation")
            self.frame_label.setText("0 / 0  •  0.00s")
            self.contact_track.set_contacts(None)

    def set_foot_contacts(
        self,
        contacts: np.ndarray | None,
        floor_y: float = 0.0,
        foot_indices: tuple[int, int, int, int] = (7, 8, 10, 11),
        show_indicators: bool = True,
    ) -> None:
        self.canvas.set_foot_contacts(contacts, floor_y=floor_y, foot_indices=foot_indices, show_indicators=show_indicators)
        self.contact_track.set_contacts(contacts if show_indicators else None)

    def set_show_foot_indicators(self, show: bool) -> None:
        self.canvas.set_show_foot_indicators(show)
        self.contact_track.setVisible(bool(show and self.canvas._foot_contacts is not None))

    def set_camera_track(self, camera_track) -> None:
        self.canvas.set_camera_track(camera_track)

    def set_use_recorded_camera(self, enabled: bool) -> None:
        self.canvas.set_use_recorded_camera(enabled)

    def _update_frame_label(self, frame_idx: int) -> None:
        total = self.canvas.frame_count
        secs = frame_idx / self._fps if self._fps > 0 else 0.0
        self.frame_label.setText(f"{frame_idx + 1} / {total}  •  {secs:.2f}s")

    def _on_slider_moved(self, value: int) -> None:
        self.canvas.set_frame(value)
        self.contact_track.set_frame(value)
        if self.canvas.frame_count > 0:
            self._update_frame_label(value)
        self.frame_changed.emit(value)

    def start_playback(self) -> None:
        if self.canvas.frame_count <= 1:
            return
        self._playing = True
        self.play_btn.setText("Pause")
        self._timer.start(max(10, int(round(1000.0 / self._fps))))

    def stop_playback(self) -> None:
        self._playing = False
        self._timer.stop()
        self.play_btn.setText("Play")

    def toggle_playback(self) -> None:
        if self._playing:
            self.stop_playback()
        else:
            if self.timeline_slider.value() >= self.canvas.frame_count - 1:
                self.timeline_slider.setValue(0)
            self.start_playback()

    def _advance_frame(self) -> None:
        total = self.canvas.frame_count
        if total <= 1:
            self.stop_playback()
            return
        nxt = self.timeline_slider.value() + 1
        if nxt >= total:
            if self.loop_btn.isChecked():
                nxt = 0
            else:
                self.stop_playback()
                return
        self.timeline_slider.setValue(nxt)

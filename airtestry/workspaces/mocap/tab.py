"""Mocap workspace tab — single-video 3D motion capture via ExMR with foot-lock cleanup."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import QRect, Qt, QThread
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from airtestry.backends.mocap import (
    BaseMocapModel,
    DetectedPerson,
    FootLockSettings,
    MocapRegistry,
    MocapRequest,
    MocapResult,
)
from airtestry.backends.mocap.exmr import ExMRMocapModel
from airtestry.core.paths import OUTPUTS_DIR
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.ui.model_availability import sync_model_dropdown
from airtestry.ui.widgets.skeleton_viewport_3d import SkeletonViewport3D
from airtestry.workspaces.mocap.worker import MocapWorker


def _rgb_to_qpixmap(rgb: np.ndarray) -> QPixmap:
    h, w, _ = rgb.shape
    contiguous = np.ascontiguousarray(rgb)
    qimg = QImage(contiguous.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class _SyncVideoPane(QFrame):
    """Lightweight aspect-ratio-preserving video frame pane for side-by-side mocap playback."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(220)
        self._pixmap: QPixmap | None = None
        self._overlay_text: str = ""

    def set_frame(self, pixmap: QPixmap | None, overlay_text: str = "") -> None:
        self._pixmap = pixmap
        self._overlay_text = overlay_text
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0B0E14"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#64748B"))
            font = QFont()
            font.setPointSize(10)
            painter.setFont(font)
            painter.drawText(
                self.rect().adjusted(20, 20, -20, -20),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "Source Video\n\nLoad a video clip to play it side-by-side\nsynced with the 3D mocap playback.",
            )
            painter.end()
            return

        pad = 10
        avail = self.rect().adjusted(pad, pad, -pad, -pad)
        if avail.width() > 4 and avail.height() > 4:
            scaled_sz = self._pixmap.size().scaled(avail.size(), Qt.AspectRatioMode.KeepAspectRatio)
            x = avail.x() + (avail.width() - scaled_sz.width()) // 2
            y = avail.y() + (avail.height() - scaled_sz.height()) // 2
            painter.drawPixmap(QRect(x, y, scaled_sz.width(), scaled_sz.height()), self._pixmap)

        if self._overlay_text:
            font = QFont()
            font.setPointSize(9)
            painter.setFont(font)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(self._overlay_text) + 16
            th = fm.height() + 8
            pill = QRect(self.width() - tw - 12, 12, tw, th)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 23, 42, 195))
            painter.drawRoundedRect(pill, 6, 6)
            painter.setPen(QColor("#E2E8F0"))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, self._overlay_text)

        painter.end()


@WorkspaceRegistry.register
class MocapWorkspaceTab(BaseWorkspaceTab):
    """Single-video 3D motion capture workspace (ExMR + foot locking + 3D/video viewport)."""

    tab_id = "mocap"
    tab_title = "Mocap"
    tab_order = 50
    tab_description = "Reconstruct 3D human motion from a single video using ExMR with foot-locking cleanup and BVH/NPZ export."
    accepts_image_input = False

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

        self._active_model: BaseMocapModel | None = None
        self._worker_thread: QThread | None = None
        self._worker: MocapWorker | None = None
        self._last_result: MocapResult | None = None

        self._video_path: Path | None = None
        self._video_fps: float = 30.0
        self._video_frames: int = 0
        self._video_duration: float = 0.0
        self._first_frame_rgb: np.ndarray | None = None
        self._detected_people: list[DetectedPerson] = []
        self._video_cap = None
        self._last_cap_frame: int = -1

        self._build_ui()
        self._populate_models()
        self._connect_signals()
        self._refresh_model_status()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(2)
        splitter.setChildrenCollapsible(False)

        splitter.addWidget(self._build_control_panel())
        splitter.addWidget(self._build_right_viewport())

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([365, 995])

        root_layout.addWidget(splitter)

    def _build_control_panel(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("controlPanel")
        panel.setMinimumWidth(290)
        panel.setMaximumWidth(520)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        scroll = QScrollArea(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setObjectName("transparentContainer")

        content = QWidget(scroll)
        content.setObjectName("transparentContainer")
        form = QVBoxLayout(content)
        form.setContentsMargins(18, 18, 18, 16)
        form.setSpacing(11)

        # Header
        title = QLabel("Mocap", content)
        title.setObjectName("panelTitle")
        form.addWidget(title)

        subtitle = QLabel("Single-video 3D motion capture with foot-locking cleanup", content)
        subtitle.setObjectName("panelSubtitle")
        subtitle.setWordWrap(True)
        form.addWidget(subtitle)

        # Model selector
        model_lbl = QLabel("MODEL", content)
        model_lbl.setObjectName("sectionLabel")
        form.addWidget(model_lbl)

        self.model_combo = QComboBox(content)
        self.model_combo.setToolTip("Select the local 3D motion capture backend (ExMR whole-body body/hands/feet reconstruction).")
        form.addWidget(self.model_combo)

        self.model_status_label = QLabel("", content)
        self.model_status_label.setObjectName("panelSubtitle")
        self.model_status_label.setWordWrap(True)
        form.addWidget(self.model_status_label)

        # Source video section
        vid_lbl = QLabel("SOURCE VIDEO", content)
        vid_lbl.setObjectName("sectionLabel")
        form.addWidget(vid_lbl)

        vid_btn_row = QHBoxLayout()
        vid_btn_row.setContentsMargins(0, 0, 0, 0)
        vid_btn_row.setSpacing(8)
        self.load_video_btn = QPushButton("Load Video...", content)
        self.load_video_btn.setProperty("variant", "secondary")
        self.load_video_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.detect_people_btn = QPushButton("Detect People", content)
        self.detect_people_btn.setProperty("variant", "secondary")
        self.detect_people_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.detect_people_btn.setEnabled(False)
        vid_btn_row.addWidget(self.load_video_btn, stretch=1)
        vid_btn_row.addWidget(self.detect_people_btn)
        form.addLayout(vid_btn_row)

        self.video_thumb = QLabel("Drop a video file (.mp4 / .mov / .mkv) or click Load Video", content)
        self.video_thumb.setObjectName("resolutionCard")
        self.video_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_thumb.setWordWrap(True)
        self.video_thumb.setFixedHeight(138)
        form.addWidget(self.video_thumb)

        self.video_info_label = QLabel("No video loaded", content)
        self.video_info_label.setObjectName("panelSubtitle")
        self.video_info_label.setWordWrap(True)
        form.addWidget(self.video_info_label)

        # Tracking mode + Person selector
        track_lbl = QLabel("TRACKING MODE", content)
        track_lbl.setObjectName("sectionLabel")
        form.addWidget(track_lbl)

        self.track_mode_combo = QComboBox(content)
        self.track_mode_combo.addItem("Single Person (Pick 1)", userData="single")
        self.track_mode_combo.addItem("Selected People (Checkboxes)", userData="selected")
        self.track_mode_combo.addItem("All People (Auto-Track All)", userData="all")
        self.track_mode_combo.setToolTip("Choose whether to reconstruct 1 chosen person, a checked subset, or every detected person in the video.")
        form.addWidget(self.track_mode_combo)

        self.single_person_row = QWidget(content)
        self.single_person_row.setObjectName("transparentContainer")
        person_row = QHBoxLayout(self.single_person_row)
        person_row.setContentsMargins(0, 0, 0, 0)
        person_row.setSpacing(8)
        person_lbl = QLabel("SUBJECT", self.single_person_row)
        person_lbl.setObjectName("sectionLabel")
        self.person_combo = QComboBox(self.single_person_row)
        self.person_combo.addItem("Auto (Largest Person)", userData=0)
        self.person_combo.setToolTip("Select which detected person to track and reconstruct (click 'Detect People' first to list all subjects).")
        person_row.addWidget(person_lbl)
        person_row.addWidget(self.person_combo, stretch=1)
        form.addWidget(self.single_person_row)

        self.selected_people_list = QListWidget(content)
        self.selected_people_list.setMaximumHeight(96)
        self.selected_people_list.setToolTip(
            "Click 'Detect People' first, then check which people to reconstruct."
        )
        self.selected_people_list.hide()
        form.addWidget(self.selected_people_list)

        range_row = QHBoxLayout()
        range_row.setContentsMargins(0, 0, 0, 0)
        range_row.setSpacing(8)
        start_col = QVBoxLayout()
        start_col.setSpacing(3)
        start_lbl = QLabel("START (SEC)", content)
        start_lbl.setObjectName("sectionLabel")
        self.start_spin = QDoubleSpinBox(content)
        self.start_spin.setRange(0.0, 3600.0)
        self.start_spin.setDecimals(1)
        self.start_spin.setSingleStep(0.5)
        self.start_spin.setValue(0.0)
        self.start_spin.setToolTip("Trim start time in seconds to begin motion capture partway through the video.")
        start_col.addWidget(start_lbl)
        start_col.addWidget(self.start_spin)

        end_col = QVBoxLayout()
        end_col.setSpacing(3)
        self.end_label = QLabel("END (0 = FULL)", content)
        self.end_label.setObjectName("sectionLabel")
        self.end_spin = QDoubleSpinBox(content)
        self.end_spin.setRange(0.0, 3600.0)
        self.end_spin.setDecimals(1)
        self.end_spin.setSingleStep(0.5)
        self.end_spin.setValue(0.0)
        self.end_spin.setSpecialValueText("Full")
        self.end_spin.setToolTip("Trim end time in seconds (leave at 0 / Full to process until the end of the clip).")
        end_col.addWidget(self.end_label)
        end_col.addWidget(self.end_spin)

        range_row.addLayout(start_col, stretch=1)
        range_row.addLayout(end_col, stretch=1)
        form.addLayout(range_row)

        # Camera mode
        cam_lbl = QLabel("CAMERA MODE", content)
        cam_lbl.setObjectName("sectionLabel")
        form.addWidget(cam_lbl)

        cam_row = QHBoxLayout()
        cam_row.setContentsMargins(0, 0, 0, 0)
        cam_row.setSpacing(12)
        self.cam_static_radio = QRadioButton("Static Camera", content)
        self.cam_static_radio.setToolTip("Use when the video was filmed on a tripod or stationary camera (faster and locks world drift).")
        self.cam_moving_radio = QRadioButton("Moving Camera", content)
        self.cam_moving_radio.setToolTip("Runs visual odometry (SimpleVO) to track handheld/panning camera motion in 3D.")
        self.cam_static_radio.setChecked(True)
        self.cam_group = QButtonGroup(content)
        self.cam_group.addButton(self.cam_static_radio)
        self.cam_group.addButton(self.cam_moving_radio)
        cam_row.addWidget(self.cam_static_radio)
        cam_row.addWidget(self.cam_moving_radio)
        cam_row.addStretch()
        form.addLayout(cam_row)

        # Motion smoothing
        self.smooth_checkbox = QCheckBox("Smooth motion (global temporal filter)", content)
        self.smooth_checkbox.setChecked(True)
        self.smooth_checkbox.setToolTip("Applies Gaussian temporal smoothing across frames to reduce high-frequency joint jitter.")
        form.addWidget(self.smooth_checkbox)

        # Motion Correction / Foot Locking section
        corr_lbl = QLabel("MOTION CORRECTION & FOOT LOCKING", content)
        corr_lbl.setObjectName("sectionLabel")
        form.addWidget(corr_lbl)

        self.foot_lock_checkbox = QCheckBox("Enable foot locking && ground cleanup", content)
        self.foot_lock_checkbox.setChecked(True)
        self.foot_lock_checkbox.setToolTip("Pins planted feet to the ground plane to eliminate foot sliding and floating.")
        form.addWidget(self.foot_lock_checkbox)

        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(8)
        preset_lbl = QLabel("Strength", content)
        preset_lbl.setObjectName("panelSubtitle")
        self.preset_combo = QComboBox(content)
        self.preset_combo.addItem("Weak (Gentler lock)", userData="weak")
        self.preset_combo.addItem("Normal (Balanced)", userData="normal")
        self.preset_combo.addItem("Strong (Firm lock)", userData="strong")
        self.preset_combo.setCurrentIndex(1)
        self.preset_combo.setToolTip("Controls how aggressively planted feet are locked to the floor plane.")
        preset_row.addWidget(preset_lbl)
        preset_row.addWidget(self.preset_combo, stretch=1)
        form.addLayout(preset_row)

        floor_row = QHBoxLayout()
        floor_row.setContentsMargins(0, 0, 0, 0)
        floor_row.setSpacing(8)
        self.auto_floor_checkbox = QCheckBox("Auto Floor", content)
        self.auto_floor_checkbox.setChecked(True)
        self.auto_floor_checkbox.setToolTip("Automatically estimates the ground plane Y height from planted foot positions.")
        self.floor_y_spin = QDoubleSpinBox(content)
        self.floor_y_spin.setRange(-2.5, 2.5)
        self.floor_y_spin.setDecimals(3)
        self.floor_y_spin.setSingleStep(0.02)
        self.floor_y_spin.setSuffix(" m")
        self.floor_y_spin.setEnabled(False)
        self.floor_y_spin.setToolTip("Manual ground plane height in meters when Auto Floor is unchecked.")
        floor_row.addWidget(self.auto_floor_checkbox)
        floor_row.addWidget(self.floor_y_spin, stretch=1)
        form.addLayout(floor_row)

        self.show_indicators_checkbox = QCheckBox("Show foot-lock && floor indicators in viewport", content)
        self.show_indicators_checkbox.setChecked(True)
        self.show_indicators_checkbox.setToolTip("Displays teal/amber floor contact rings and timeline bars showing when L/R feet are locked.")
        form.addWidget(self.show_indicators_checkbox)

        self.apply_correction_btn = QPushButton("Apply Foot-Lock Correction", content)
        self.apply_correction_btn.setProperty("variant", "secondary")
        self.apply_correction_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_correction_btn.setEnabled(False)
        self.apply_correction_btn.setToolTip("Re-apply foot locking & floor settings on CPU without re-running ExMR")
        form.addWidget(self.apply_correction_btn)

        self.export_camera_fbx_cb = QCheckBox("Include recorded camera in FBX export", content)
        self.export_camera_fbx_cb.setChecked(True)
        self.export_camera_fbx_cb.setToolTip(
            "Embed the reconstructed 3D camera (animated position, rotation, and focal length) inside exported .fbx files"
        )
        form.addWidget(self.export_camera_fbx_cb)

        form.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll, stretch=1)

        # Fixed footer
        footer = QFrame(panel)
        footer.setObjectName("transparentContainer")
        footer_layout = QVBoxLayout(footer)
        footer_layout.setContentsMargins(18, 10, 18, 18)
        footer_layout.setSpacing(8)

        self.progress_bar = QProgressBar(footer)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.hide()
        footer_layout.addWidget(self.progress_bar)

        self.status_label = QLabel("Ready", footer)
        self.status_label.setObjectName("panelSubtitle")
        self.status_label.setWordWrap(True)
        footer_layout.addWidget(self.status_label)

        self.reconstruct_btn = QPushButton("Reconstruct 3D", footer)
        self.reconstruct_btn.setObjectName("primaryButton")
        self.reconstruct_btn.setMinimumHeight(40)
        self.reconstruct_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        footer_layout.addWidget(self.reconstruct_btn)

        layout.addWidget(footer)
        return panel

    def _build_right_viewport(self) -> QWidget:
        container = QWidget(self)
        v_layout = QVBoxLayout(container)
        v_layout.setContentsMargins(0, 0, 0, 0)
        v_layout.setSpacing(0)

        # Top viewport toolbar (Split Video toggle + Multi-Actor selector + Floor readout)
        bar = QFrame(container)
        bar.setObjectName("viewportToolbar")
        bar.setFixedHeight(38)
        b_layout = QHBoxLayout(bar)
        b_layout.setContentsMargins(14, 0, 14, 0)
        b_layout.setSpacing(8)

        self.split_video_btn = QPushButton("Split Video", bar)
        self.split_video_btn.setProperty("variant", "viewportTool")
        self.split_video_btn.setCheckable(True)
        self.split_video_btn.setChecked(False)
        self.split_video_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.split_video_btn.setToolTip(
            "Split viewport to play the source video on the right side, synced with 3D mocap playback"
        )
        b_layout.addWidget(self.split_video_btn)

        self.camera_view_btn = QPushButton("Camera View", bar)
        self.camera_view_btn.setProperty("variant", "viewportTool")
        self.camera_view_btn.setCheckable(True)
        self.camera_view_btn.setChecked(False)
        self.camera_view_btn.setEnabled(False)
        self.camera_view_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.camera_view_btn.setToolTip(
            "Look through the reconstructed ExMR camera (matches the source video's angle and lens)"
        )
        b_layout.addWidget(self.camera_view_btn)

        self.actor_inspect_combo = QComboBox(bar)
        self.actor_inspect_combo.setToolTip("Select which tracked actor's foot-lock tracks & floor to inspect")
        self.actor_inspect_combo.setMinimumWidth(115)
        self.actor_inspect_combo.hide()
        b_layout.addWidget(self.actor_inspect_combo)

        b_layout.addStretch()

        self.floor_readout_label = QLabel("", bar)
        self.floor_readout_label.setObjectName("panelSubtitle")
        b_layout.addWidget(self.floor_readout_label)
        v_layout.addWidget(bar)

        self.viewport_splitter = QSplitter(Qt.Orientation.Horizontal, container)
        self.viewport_splitter.setHandleWidth(3)
        self.viewport_splitter.setChildrenCollapsible(False)

        self.viewport = SkeletonViewport3D(self.viewport_splitter)
        self.viewport.canvas.set_empty_placeholder(
            "3D Mocap Viewport",
            "Load a single video clip and click Reconstruct 3D.\n"
            "Teal / Amber floor rings & timeline bars show active L/R foot locking.",
        )
        self.video_pane = _SyncVideoPane(self.viewport_splitter)
        self.video_pane.hide()

        self.viewport_splitter.addWidget(self.viewport)
        self.viewport_splitter.addWidget(self.video_pane)
        self.viewport_splitter.setStretchFactor(0, 1)
        self.viewport_splitter.setStretchFactor(1, 1)
        v_layout.addWidget(self.viewport_splitter, stretch=1)
        return container

    def _populate_models(self) -> None:
        sync_model_dropdown(self.model_combo, MocapRegistry.list_models())
        self._refresh_model_status()

    def on_activated(self) -> None:
        if self._worker_thread is None:
            self._populate_models()

    def _connect_signals(self) -> None:
        self.model_combo.currentIndexChanged.connect(self._refresh_model_status)
        self.load_video_btn.clicked.connect(lambda _c=False: self._on_load_video_clicked())
        self.detect_people_btn.clicked.connect(lambda _c=False: self._on_detect_people_clicked())
        self.track_mode_combo.currentIndexChanged.connect(self._on_track_mode_changed)
        self.person_combo.currentIndexChanged.connect(self._redraw_video_thumbnail)
        self.selected_people_list.itemChanged.connect(lambda _it=None: self._redraw_video_thumbnail())
        self.actor_inspect_combo.currentIndexChanged.connect(self._on_inspect_actor_changed)
        self.auto_floor_checkbox.toggled.connect(lambda checked: self.floor_y_spin.setEnabled(not checked))
        self.show_indicators_checkbox.toggled.connect(self.viewport.set_show_foot_indicators)
        self.apply_correction_btn.clicked.connect(lambda _c=False: self._on_apply_correction_clicked())
        self.reconstruct_btn.clicked.connect(lambda _c=False: self._on_reconstruct_clicked())
        self.split_video_btn.toggled.connect(self._on_split_video_toggled)
        self.camera_view_btn.toggled.connect(self.viewport.set_use_recorded_camera)
        self.viewport.frame_changed.connect(self._sync_video_frame)
        self.viewport.export_fbx_requested.connect(self._on_export_fbx)
        self.viewport.export_bvh_requested.connect(self._on_export_bvh)
        self.viewport.export_npz_requested.connect(self._on_export_npz)

    def _selected_model_id(self) -> str:
        data = self.model_combo.currentData()
        return str(data) if data else ""

    def _get_or_create_model(self) -> BaseMocapModel:
        model_id = self._selected_model_id()
        if self._active_model is not None and self._active_model.model_id == model_id:
            return self._active_model
        if self._active_model is not None:
            self._active_model.unload()
        self._active_model = MocapRegistry.create(model_id)
        return self._active_model

    def _refresh_model_status(self) -> None:
        model_id = self._selected_model_id()
        if not model_id:
            self._model_ready = False
            self.model_status_label.setText("No mocap models registered.")
            self.reconstruct_btn.setEnabled(False)
            return
        model = MocapRegistry.create(model_id)
        self._model_ready = model.is_downloaded()
        if isinstance(model, ExMRMocapModel):
            missing = model.missing_components()
            if not missing:
                self.model_status_label.setText("✓ All 6 ExMR model components installed locally.")
                self.reconstruct_btn.setToolTip("")
            else:
                self.model_status_label.setText(
                    f"Missing ({len(missing)}): {', '.join(missing)}. Open Models -> MOCAP to import."
                )
                self.reconstruct_btn.setToolTip("Install missing ExMR weights in the Models tab first")
        else:
            self.model_status_label.setText("✓ Ready" if self._model_ready else "Not installed (see Models tab).")
            self.reconstruct_btn.setToolTip("" if self._model_ready else "Install model in the Models tab first")
        self.reconstruct_btn.setEnabled((self._worker_thread is None) and self._model_ready)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._refresh_model_status()

    # ── Drag & Drop Video ─────────────────────────────────────────────

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in {
                    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v",
                }:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event) -> None:  # type: ignore[override]
        for url in event.mimeData().urls():
            if url.isLocalFile():
                self.load_video(Path(url.toLocalFile()))
                event.acceptProposedAction()
                return

    def _on_load_video_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Source Video",
            str(Path.home()),
            "Video Files (*.mp4 *.mov *.mkv *.avi *.webm *.m4v);;All Files (*.*)",
        )
        if path:
            self.load_video(Path(path))

    def load_video(self, path: Path) -> None:
        import cv2

        if self._video_cap is not None:
            self._video_cap.release()
            self._video_cap = None

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            QMessageBox.critical(self, "Video Error", f"Could not open video file:\n{path}")
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 30.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.release()
            QMessageBox.critical(self, "Video Error", "Could not read the first frame of this video.")
            return

        self._video_cap = cap
        self._last_cap_frame = 0
        self._video_path = path
        self._video_fps = fps
        self._video_frames = frames
        self._video_duration = frames / fps if fps > 0 else 0.0
        self._first_frame_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._detected_people = []

        self.start_spin.setRange(0.0, max(0.0, self._video_duration))
        self.end_spin.setRange(0.0, max(0.0, self._video_duration))
        self.start_spin.setValue(0.0)
        self.end_spin.setValue(0.0)
        self.end_label.setText(f"END (MAX {self._video_duration:.1f}s)")
        self.end_spin.setSpecialValueText(f"Full ({self._video_duration:.1f}s)")

        self.person_combo.clear()
        self.person_combo.addItem("Auto (Largest Person)", userData=0)
        self.selected_people_list.clear()
        self.detect_people_btn.setEnabled(True)
        self.video_info_label.setText(
            f"{path.name}\n{w}×{h} • {fps:.1f} FPS • {frames} frames ({self._video_duration:.1f}s)"
        )
        self._redraw_video_thumbnail()
        self.video_pane.set_frame(
            _rgb_to_qpixmap(self._first_frame_rgb),
            f"Frame 1 / {frames}" if frames > 0 else "Source Video",
        )
        self.status_label.setText(f"Loaded {path.name}")

    def _on_track_mode_changed(self) -> None:
        mode = str(self.track_mode_combo.currentData() or "single")
        self.single_person_row.setVisible(mode == "single")
        self.selected_people_list.setVisible(mode == "selected")
        self._redraw_video_thumbnail()

    def _selected_person_indices(self) -> list[int]:
        mode = str(self.track_mode_combo.currentData() or "single")
        if mode == "selected":
            indices: list[int] = []
            for i in range(self.selected_people_list.count()):
                item = self.selected_people_list.item(i)
                if item.checkState() == Qt.CheckState.Checked:
                    indices.append(int(item.data(Qt.ItemDataRole.UserRole)))
            return indices if indices else [0]
        return [int(self.person_combo.currentData() or 0)]

    def _on_detect_people_clicked(self) -> None:
        if self._first_frame_rgb is None:
            return
        model = self._get_or_create_model()
        if isinstance(model, ExMRMocapModel) and not model.is_yolo_downloaded():
            QMessageBox.information(
                self,
                "YOLO Detector Required",
                "Install/Import the YOLO Person Detector in Models -> MOCAP first.",
            )
            return

        self.status_label.setText("Detecting people on frame 0...")
        try:
            people = model.detect_people(self._first_frame_rgb)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Detection Failed", str(exc))
            return

        self._detected_people = people
        self.person_combo.blockSignals(True)
        self.selected_people_list.blockSignals(True)
        self.person_combo.clear()
        self.selected_people_list.clear()
        if not people:
            self.person_combo.addItem("Auto (No person found on frame 0)", userData=0)
            self.status_label.setText("No person detected on frame 0 (will auto-track across clip).")
        else:
            for p in people:
                label = f"Person #{p.person_id + 1} ({p.confidence * 100:.0f}% conf)"
                self.person_combo.addItem(label, userData=p.person_id)
                item = QListWidgetItem(label, self.selected_people_list)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked)
                item.setData(Qt.ItemDataRole.UserRole, p.person_id)
            self.status_label.setText(f"Detected {len(people)} person(s) on frame 0.")
        self.person_combo.blockSignals(False)
        self.selected_people_list.blockSignals(False)
        self._redraw_video_thumbnail()

    def _redraw_video_thumbnail(self) -> None:
        if self._first_frame_rgb is None:
            return
        pm = _rgb_to_qpixmap(self._first_frame_rgb)
        img_w, img_h = pm.width(), pm.height()
        crop_rect: QRect | None = None

        if self._detected_people:
            mode = str(self.track_mode_combo.currentData() or "single")
            selected_set = (
                {p.person_id for p in self._detected_people}
                if mode == "all"
                else set(self._selected_person_indices())
            )
            selected_people = [p for p in self._detected_people if p.person_id in selected_set]

            # Compute a padded crop around the currently selected person(s) so the
            # user can clearly see who is picked even in wide / crowded shots.
            if selected_people and img_w > 0 and img_h > 0:
                ux1 = min(float(p.bbox_xyxy[0]) for p in selected_people)
                uy1 = min(float(p.bbox_xyxy[1]) for p in selected_people)
                ux2 = max(float(p.bbox_xyxy[2]) for p in selected_people)
                uy2 = max(float(p.bbox_xyxy[3]) for p in selected_people)
                uw = max(1.0, ux2 - ux1)
                uh = max(1.0, uy2 - uy1)

                pad = max(uw, uh) * 0.28
                cx1 = ux1 - pad
                cy1 = uy1 - pad
                cx2 = ux2 + pad
                cy2 = uy2 + pad

                # Match thumbnail aspect ratio softly so the zoomed crop fills the card cleanly
                target_w = max(220, self.video_thumb.width() - 8)
                target_h = max(80, self.video_thumb.height() - 8)
                target_ar = target_w / float(target_h)
                cw = cx2 - cx1
                ch = cy2 - cy1
                if cw / max(ch, 1.0) < target_ar:
                    extra = (ch * target_ar - cw) * 0.5
                    cx1 -= extra
                    cx2 += extra
                else:
                    extra = (cw / target_ar - ch) * 0.5
                    cy1 -= extra
                    cy2 += extra

                ix1 = max(0, int(round(cx1)))
                iy1 = max(0, int(round(cy1)))
                ix2 = min(img_w, int(round(cx2)))
                iy2 = min(img_h, int(round(cy2)))
                if (ix2 - ix1) >= 24 and (iy2 - iy1) >= 24:
                    crop_rect = QRect(ix1, iy1, ix2 - ix1, iy2 - iy1)

            ref_dim = max(crop_rect.width(), crop_rect.height()) if crop_rect is not None else max(img_w, img_h)
            sel_pen_w = max(2, int(round(ref_dim * 0.011)))
            unsel_pen_w = max(1, sel_pen_w // 2)

            painter = QPainter(pm)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            box_colors = ("#3B82F6", "#3ECF8E", "#F472B6", "#FBBF24", "#A78BFA", "#38BDF8")
            for p in self._detected_people:
                is_sel = p.person_id in selected_set
                color = QColor(box_colors[p.person_id % len(box_colors)]) if is_sel else QColor("#64748B")
                painter.setPen(QPen(color, sel_pen_w if is_sel else unsel_pen_w))
                x1, y1, x2, y2 = p.bbox_xyxy
                painter.drawRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
            painter.end()

            if crop_rect is not None:
                pm = pm.copy(crop_rect)

        scaled = pm.scaled(
            max(220, self.video_thumb.width() - 8),
            self.video_thumb.height() - 8,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_thumb.setPixmap(scaled)
        if self._last_result is None and self.video_pane.isVisible():
            self.video_pane.set_frame(pm, "Selected Subject" if crop_rect is not None else "Source Video")

    def _on_split_video_toggled(self, checked: bool) -> None:
        self.video_pane.setVisible(checked)
        if checked:
            total_w = max(480, self.viewport_splitter.width())
            left_w = int(total_w * 0.55)
            self.viewport_splitter.setSizes([left_w, total_w - left_w])
            if self._video_cap is not None:
                cur_f = int(getattr(self.viewport.canvas, "_current_frame", 0))
                self._sync_video_frame(cur_f, force=True)
            elif self._first_frame_rgb is not None:
                self.video_pane.set_frame(_rgb_to_qpixmap(self._first_frame_rgb), "Source Video")

    def _sync_video_frame(self, frame_idx: int, force: bool = False) -> None:
        if not self.video_pane.isVisible() or self._video_cap is None:
            return
        import cv2

        start_f = self._last_result.start_frame if self._last_result is not None else 0
        target_f = max(0, int(start_f) + int(frame_idx))
        if self._video_frames > 0:
            target_f = min(target_f, self._video_frames - 1)

        if not force and target_f == self._last_cap_frame:
            return

        # Sequential read during normal playback avoids costly H.264 keyframe seeks on every tick
        if target_f != self._last_cap_frame + 1:
            self._video_cap.set(cv2.CAP_PROP_POS_FRAMES, target_f)
        ok, bgr = self._video_cap.read()
        if ok and bgr is not None:
            self._last_cap_frame = target_f
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            total_f = self._video_frames if self._video_frames > 0 else target_f + 1
            self.video_pane.set_frame(
                _rgb_to_qpixmap(rgb),
                f"Frame {target_f + 1} / {total_f}",
            )

    # ── Reconstruction & Foot-Lock Correction ─────────────────────────

    def _current_foot_lock_settings(self) -> FootLockSettings:
        return FootLockSettings(
            enabled=self.foot_lock_checkbox.isChecked(),
            preset=str(self.preset_combo.currentData() or "normal"),
            auto_floor=self.auto_floor_checkbox.isChecked(),
            floor_y=float(self.floor_y_spin.value()),
        )

    def _set_busy(self, busy: bool, text: str = "") -> None:
        self.reconstruct_btn.setEnabled((not busy) and getattr(self, "_model_ready", True))
        self.load_video_btn.setEnabled(not busy)
        self.detect_people_btn.setEnabled(not busy and self._first_frame_rgb is not None)
        self.apply_correction_btn.setEnabled(not busy and self._last_result is not None)
        if busy:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.show()
        else:
            self.progress_bar.hide()
        if text:
            self.status_label.setText(text)

    def _on_reconstruct_clicked(self) -> None:
        if self._worker_thread is not None:
            return
        if self._video_path is None:
            QMessageBox.warning(self, "No Video Loaded", "Please load a source video file first.")
            return

        model = self._get_or_create_model()
        if not model.is_downloaded():
            self._refresh_model_status()
            QMessageBox.information(
                self,
                "ExMR Weights Required",
                "Some ExMR weights are not installed in models/_mocap/ yet.\n\n"
                "Open the Models tab -> MOCAP to import your existing weights or download them.",
            )
            return

        # Release GPU models in other tabs before starting 6-stage ExMR pipeline
        win = self.window()
        if isinstance(win, QMainWindow) and hasattr(win, "release_other_workspace_models"):
            win.release_other_workspace_models(self)

        start_val = float(self.start_spin.value())
        end_val = float(self.end_spin.value())
        track_mode = str(self.track_mode_combo.currentData() or "single")
        selected_indices = self._selected_person_indices()
        request = MocapRequest(
            video_path=self._video_path,
            start_sec=start_val if start_val > 0.0 else None,
            end_sec=end_val if end_val > start_val else None,
            track_mode=track_mode,
            person_index=selected_indices[0] if selected_indices else 0,
            person_indices=selected_indices,
            static_camera=self.cam_static_radio.isChecked(),
            smooth_motion=self.smooth_checkbox.isChecked(),
            foot_lock=self._current_foot_lock_settings(),
        )

        self._set_busy(True, "Starting ExMR 3D motion reconstruction...")

        thread = QThread(self)
        worker = MocapWorker(model, request)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.progress.connect(self._on_worker_progress)
        worker.finished.connect(self._on_worker_finished)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(self._cleanup_worker)

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _on_worker_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(min(current, total))
        else:
            self.progress_bar.setRange(0, 0)
        if message:
            self.status_label.setText(message)

    def _display_result(self, result: MocapResult, active_actor_idx: int = 0, preserve_camera: bool = False) -> None:
        self._last_result = result
        tracks = result.tracks

        self.actor_inspect_combo.blockSignals(True)
        self.actor_inspect_combo.clear()
        if len(tracks) > 1:
            for idx, tr in enumerate(tracks):
                self.actor_inspect_combo.addItem(tr.label, userData=idx)
            active_actor_idx = max(0, min(active_actor_idx, len(tracks) - 1))
            self.actor_inspect_combo.setCurrentIndex(active_actor_idx)
            self.actor_inspect_combo.show()
        else:
            self.actor_inspect_combo.hide()
            active_actor_idx = 0
        self.actor_inspect_combo.blockSignals(False)

        if tracks:
            primary = tracks[active_actor_idx]
            extra_joints = [tr.joints for i, tr in enumerate(tracks) if i != active_actor_idx]
            active_joints = primary.joints
            active_contacts = primary.foot_contacts
            active_floor_y = primary.floor_y
            has_bvh = any(tr.bvh_path is not None and tr.bvh_path.is_file() for tr in tracks)
            has_npz = any(tr.npz_path is not None and tr.npz_path.is_file() for tr in tracks)
        else:
            extra_joints = []
            active_joints = result.joints
            active_contacts = result.foot_contacts
            active_floor_y = result.floor_y
            has_bvh = result.bvh_path is not None and result.bvh_path.is_file()
            has_npz = result.npz_path is not None and result.npz_path.is_file()

        self.floor_y_spin.blockSignals(True)
        self.floor_y_spin.setValue(active_floor_y)
        self.floor_y_spin.blockSignals(False)

        self.viewport.set_motion(
            joints=active_joints,
            parents=result.parents,
            fps=result.fps,
            has_bvh=has_bvh,
            has_npz=has_npz,
            extra_joints=extra_joints,
            preserve_camera=preserve_camera,
        )
        self.viewport.set_foot_contacts(
            contacts=active_contacts,
            floor_y=active_floor_y,
            foot_indices=(
                result.left_ankle_idx,
                result.right_ankle_idx,
                result.left_toe_idx,
                result.right_toe_idx,
            ),
            show_indicators=self.show_indicators_checkbox.isChecked(),
        )
        self.viewport.set_camera_track(result.camera)
        has_cam = result.camera is not None
        self.camera_view_btn.setEnabled(has_cam)
        if not has_cam:
            self.camera_view_btn.setChecked(False)
        else:
            self.viewport.set_use_recorded_camera(self.camera_view_btn.isChecked())

        l_pct = float(active_contacts[:, 0].mean() * 100.0) if active_contacts is not None else 0.0
        r_pct = float(active_contacts[:, 1].mean() * 100.0) if active_contacts is not None else 0.0
        self.floor_readout_label.setText(
            f"Floor Y: {active_floor_y:+.3f} m  •  L Lock {l_pct:.0f}%  •  R Lock {r_pct:.0f}%"
        )
        self.apply_correction_btn.setEnabled(True)
        if self.video_pane.isVisible() and self._video_cap is not None:
            cur_f = int(getattr(self.viewport.canvas, "_current_frame", 0))
            self._sync_video_frame(cur_f, force=True)

    def _on_inspect_actor_changed(self, idx: int) -> None:
        if self._last_result is not None and idx >= 0:
            self._display_result(self._last_result, active_actor_idx=idx, preserve_camera=True)

    def _on_worker_finished(self, result: MocapResult) -> None:
        self._display_result(result)
        actors_txt = f" • {result.person_count} actors" if result.person_count > 1 else ""
        self._set_busy(
            False,
            f"Reconstructed {result.frame_count} frames ({result.duration_sec:.1f}s @ {result.fps:.1f} FPS{actors_txt})",
        )

    def _on_worker_failed(self, error_message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        if error_message == CANCELLED_SENTINEL:
            self._set_busy(False, "Cancelled.")
            return
        self._set_busy(False, f"Reconstruction failed: {error_message}")
        QMessageBox.critical(self, "Mocap Reconstruction Failed", error_message)

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._worker_thread is not None:
            self._worker_thread.deleteLater()
            self._worker_thread = None

    def _on_apply_correction_clicked(self) -> None:
        if self._last_result is None:
            return
        model = self._get_or_create_model()
        if isinstance(model, ExMRMocapModel):
            updated = model.reapply_foot_lock(self._last_result, self._current_foot_lock_settings())
            self._display_result(updated)
            state = "enabled" if self.foot_lock_checkbox.isChecked() else "off"
            self.status_label.setText(
                f"Updated foot locking ({state}, {self.preset_combo.currentData()}) • Floor Y {updated.floor_y:+.3f} m"
            )

    # ── Export BVH / NPZ ──────────────────────────────────────────────

    def _default_export_stem(self) -> str:
        base = self._video_path.stem if self._video_path is not None else "exmr_mocap"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{base}_{stamp}"

    def _on_export_fbx(self) -> None:
        if self._last_result is None:
            return
        from airtestry.core.fbx_exporter import export_skeleton_to_fbx

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        export_cam = self._last_result.camera if self.export_camera_fbx_cb.isChecked() else None
        if self._last_result.person_count > 1:
            dest_dir = QFileDialog.getExistingDirectory(
                self,
                f"Select Folder to Export {self._last_result.person_count} FBX Files",
                str(OUTPUTS_DIR),
            )
            if not dest_dir:
                return
            try:
                stem = self._default_export_stem()
                saved: list[Path] = []
                for idx, tr in enumerate(self._last_result.tracks, start=1):
                    out_p = Path(dest_dir) / f"{stem}_person{idx}.fbx"
                    saved.append(
                        export_skeleton_to_fbx(
                            output_path=out_p,
                            joints=tr.joints,
                            parents=self._last_result.parents,
                            joint_names=self._last_result.joint_names,
                            fps=self._last_result.fps,
                            take_name=f"{stem}_person{idx}",
                            camera=export_cam,
                        )
                    )
                self.status_label.setText(f"Exported {len(saved)} FBX files to {Path(dest_dir).name}/")
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "FBX Export Failed", str(exc))
            return

        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export FBX Motion Capture",
            str(OUTPUTS_DIR / f"{self._default_export_stem()}.fbx"),
            "Autodesk FBX Animation (*.fbx);;All Files (*.*)",
        )
        if not dest:
            return
        try:
            saved = export_skeleton_to_fbx(
                output_path=Path(dest),
                joints=self._last_result.joints,
                parents=self._last_result.parents,
                joint_names=self._last_result.joint_names,
                fps=self._last_result.fps,
                take_name=Path(dest).stem,
                camera=export_cam,
            )
            cam_note = " (+ camera)" if export_cam is not None else ""
            self.status_label.setText(f"Exported FBX: {saved.name}{cam_note}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "FBX Export Failed", str(exc))

    def _on_export_bvh(self) -> None:
        if self._last_result is None:
            return
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        if self._last_result.person_count > 1:
            dest_dir = QFileDialog.getExistingDirectory(
                self,
                f"Select Folder to Export {self._last_result.person_count} BVH Files",
                str(OUTPUTS_DIR),
            )
            if not dest_dir:
                return
            try:
                saved = self._last_result.export_all_bvh(Path(dest_dir), self._default_export_stem())
                self.status_label.setText(f"Exported {len(saved)} BVH files to {Path(dest_dir).name}/")
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "BVH Export Failed", str(exc))
            return

        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export BVH Motion Capture",
            str(OUTPUTS_DIR / f"{self._default_export_stem()}.bvh"),
            "BVH Motion Capture (*.bvh);;All Files (*.*)",
        )
        if not dest:
            return
        try:
            saved = self._last_result.export_bvh(Path(dest))
            self.status_label.setText(f"Exported BVH: {saved.name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "BVH Export Failed", str(exc))

    def _on_export_npz(self) -> None:
        if self._last_result is None:
            return
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        if self._last_result.person_count > 1:
            dest_dir = QFileDialog.getExistingDirectory(
                self,
                f"Select Folder to Export {self._last_result.person_count} AMASS NPZ Files",
                str(OUTPUTS_DIR),
            )
            if not dest_dir:
                return
            try:
                saved = self._last_result.export_all_npz(Path(dest_dir), self._default_export_stem())
                self.status_label.setText(f"Exported {len(saved)} NPZ files to {Path(dest_dir).name}/")
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "NPZ Export Failed", str(exc))
            return

        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export AMASS NPZ Motion",
            str(OUTPUTS_DIR / f"{self._default_export_stem()}_amass.npz"),
            "AMASS NumPy Archive (*.npz);;All Files (*.*)",
        )
        if not dest:
            return
        try:
            saved = self._last_result.export_npz(Path(dest))
            self.status_label.setText(f"Exported NPZ: {saved.name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "NPZ Export Failed", str(exc))

    def unload_model(self) -> None:
        if self._active_model is not None and self._active_model.is_loaded:
            self._active_model.unload()

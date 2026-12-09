"""Video Gen workspace tab — local Image-to-Video & Text-to-Video via Wan 2.2 TI2V-5B."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from airtestry.backends.videogen import (
    BaseVideoGenModel,
    VideoGenRegistry,
    VideoGenRequest,
    VideoGenResult,
)
from airtestry.backends.videogen.base import DEFAULT_NEGATIVE_PROMPT
from airtestry.core.paths import OUTPUTS_DIR
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.ui.model_availability import sync_model_dropdown
from airtestry.workspaces.image_gen.worker import pil_to_qimage
from airtestry.workspaces.video_gen.worker import VideoGenWorker

VIDEO_RESOLUTIONS: tuple[tuple[str, int, int], ...] = (
    ("832 × 480 (16:9 • 8 GB Fast)", 832, 480),
    ("480 × 832 (9:16 • Portrait)", 480, 832),
    ("640 × 640 (1:1 • Square)", 640, 640),
    ("1280 × 704 (16:9 • 720p HD)", 1280, 704),
)

VIDEO_LENGTHS: tuple[tuple[str, int], ...] = (
    ("33 frames (~1.4s @ 24 FPS • Fast)", 33),
    ("49 frames (~2.0s @ 24 FPS • Balanced)", 49),
    ("81 frames (~3.4s @ 24 FPS)", 81),
    ("121 frames (~5.0s @ 24 FPS • Long)", 121),
    ("Custom Frame Count...", -1),
)


@WorkspaceRegistry.register
class VideoGenWorkspaceTab(BaseWorkspaceTab):
    """Local Image-to-Video & Text-to-Video workspace powered by Wan 2.2 TI2V-5B."""

    tab_id = "video_gen"
    tab_title = "Video Gen"
    tab_order = 25
    tab_description = "Generate local Image-to-Video and Text-to-Video clips with Wan 2.2 TI2V-5B (8 GB VRAM safe)."
    accepts_image_input = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

        self._active_model: BaseVideoGenModel | None = None
        self._worker_thread: QThread | None = None
        self._worker: VideoGenWorker | None = None
        self._start_image: Image.Image | None = None
        self._last_result: VideoGenResult | None = None
        self._frame_pixmaps: list[QPixmap] = []
        self._playing: bool = False
        self._fps: int = 24

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._advance_frame)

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
        splitter.addWidget(self._build_video_viewport())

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
        title = QLabel("Video Gen", content)
        title.setObjectName("panelTitle")
        form.addWidget(title)

        subtitle = QLabel("Local Image-to-Video & Text-to-Video (MP4 export)", content)
        subtitle.setObjectName("panelSubtitle")
        subtitle.setWordWrap(True)
        form.addWidget(subtitle)

        # Model selector
        model_lbl = QLabel("MODEL", content)
        model_lbl.setObjectName("sectionLabel")
        form.addWidget(model_lbl)

        self.model_combo = QComboBox(content)
        self.model_combo.setToolTip("Select the local video generation model (Text-to-Video or Image-to-Video).")
        form.addWidget(self.model_combo)

        self.model_status_label = QLabel("", content)
        self.model_status_label.setObjectName("panelSubtitle")
        self.model_status_label.setWordWrap(True)
        form.addWidget(self.model_status_label)

        # Start Frame input
        img_header = QHBoxLayout()
        img_header.setContentsMargins(0, 0, 0, 0)
        img_lbl = QLabel("START FRAME (OPTIONAL FOR T2V)", content)
        img_lbl.setObjectName("sectionLabel")
        img_header.addWidget(img_lbl)
        img_header.addStretch()
        form.addLayout(img_header)

        img_btns = QHBoxLayout()
        img_btns.setContentsMargins(0, 0, 0, 0)
        img_btns.setSpacing(8)
        self.load_img_btn = QPushButton("Load Image...", content)
        self.load_img_btn.setProperty("variant", "secondary")
        self.load_img_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_img_btn = QPushButton("Clear", content)
        self.clear_img_btn.setProperty("variant", "secondary")
        self.clear_img_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_img_btn.setEnabled(False)
        img_btns.addWidget(self.load_img_btn, stretch=1)
        img_btns.addWidget(self.clear_img_btn)
        form.addLayout(img_btns)

        self.start_thumb = QLabel("Drop a start image or use 'Send to → Video Gen'\n(Leave empty for Text-to-Video)", content)
        self.start_thumb.setObjectName("resolutionCard")
        self.start_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.start_thumb.setWordWrap(True)
        self.start_thumb.setFixedHeight(112)
        form.addWidget(self.start_thumb)

        self.start_info_label = QLabel("Mode: Text-to-Video (no start frame)", content)
        self.start_info_label.setObjectName("panelSubtitle")
        form.addWidget(self.start_info_label)

        # Prompt
        prompt_lbl = QLabel("MOTION PROMPT", content)
        prompt_lbl.setObjectName("sectionLabel")
        form.addWidget(prompt_lbl)

        self.prompt_edit = QPlainTextEdit(content)
        self.prompt_edit.setPlaceholderText(
            "Describe the camera motion and scene action...\n"
            "e.g. Slow cinematic orbit around the character as wind blows through their coat, soft volumetric lighting."
        )
        self.prompt_edit.setMinimumHeight(88)
        self.prompt_edit.setMaximumHeight(150)
        self.prompt_edit.setToolTip("Describe the camera movement, subject action, lighting, and atmosphere for the video clip.")
        form.addWidget(self.prompt_edit)

        # Negative Prompt (Wan 2.2 CFG)
        neg_header = QHBoxLayout()
        neg_header.setContentsMargins(0, 0, 0, 0)
        neg_lbl = QLabel("NEGATIVE PROMPT", content)
        neg_lbl.setObjectName("sectionLabel")
        neg_header.addWidget(neg_lbl)
        neg_header.addStretch(1)
        self.neg_reset_btn = QPushButton("Reset", content)
        self.neg_reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.neg_reset_btn.setToolTip("Restore recommended Wan 2.2 negative prompt keywords")
        self.neg_reset_btn.setFixedHeight(22)
        self.neg_reset_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #94A3B8; border: 1px solid #2D3548; "
            "border-radius: 4px; padding: 0px 8px; font-size: 11px; }"
            "QPushButton:hover { color: #F8FAFC; border-color: #475569; }"
        )
        neg_header.addWidget(self.neg_reset_btn)
        form.addLayout(neg_header)

        self.neg_prompt_edit = QPlainTextEdit(content)
        self.neg_prompt_edit.setPlainText(DEFAULT_NEGATIVE_PROMPT)
        self.neg_prompt_edit.setPlaceholderText(
            "Keywords to avoid (leave empty to disable negative prompt)..."
        )
        self.neg_prompt_edit.setMinimumHeight(64)
        self.neg_prompt_edit.setMaximumHeight(110)
        self.neg_prompt_edit.setToolTip("Visual artifacts or traits to suppress during classifier-free guidance (leave empty to disable).")
        form.addWidget(self.neg_prompt_edit)

        # Resolution & Length
        res_lbl = QLabel("RESOLUTION", content)
        res_lbl.setObjectName("sectionLabel")
        form.addWidget(res_lbl)

        self.res_combo = QComboBox(content)
        for label, w, h in VIDEO_RESOLUTIONS:
            self.res_combo.addItem(label, userData=(w, h))
        self.res_combo.setToolTip("Output video width and height in pixels. Higher resolutions require more VRAM and time.")
        form.addWidget(self.res_combo)

        len_lbl = QLabel("CLIP LENGTH", content)
        len_lbl.setObjectName("sectionLabel")
        form.addWidget(len_lbl)

        self.len_combo = QComboBox(content)
        for label, frames in VIDEO_LENGTHS:
            self.len_combo.addItem(label, userData=frames)
        self.len_combo.setCurrentIndex(1)  # 49 frames (~2.0s) default
        self.len_combo.setToolTip("Number of frames to generate (at 24 FPS). Choose Custom to enter any 4k+1 frame count.")
        form.addWidget(self.len_combo)

        self.custom_frames_row = QWidget(content)
        self.custom_frames_row.setObjectName("transparentContainer")
        cf_layout = QHBoxLayout(self.custom_frames_row)
        cf_layout.setContentsMargins(0, 0, 0, 0)
        cf_layout.setSpacing(8)
        self.custom_frames_spin = QSpinBox(self.custom_frames_row)
        self.custom_frames_spin.setRange(9, 241)
        self.custom_frames_spin.setSingleStep(4)
        self.custom_frames_spin.setValue(49)
        self.custom_frames_spin.setSuffix(" frames")
        self.custom_frames_spin.setToolTip("Wan uses 4k+1 frames (e.g. 9, 13, 17, 33, 49, 65, 81, 97, 121).")
        self.custom_frames_hint = QLabel("~2.04s @ 24 FPS", self.custom_frames_row)
        self.custom_frames_hint.setObjectName("panelSubtitle")
        cf_layout.addWidget(self.custom_frames_spin, stretch=1)
        cf_layout.addWidget(self.custom_frames_hint)
        self.custom_frames_row.hide()
        form.addWidget(self.custom_frames_row)

        # Steps / Guidance / Seed row
        params_row = QHBoxLayout()
        params_row.setContentsMargins(0, 2, 0, 0)
        params_row.setSpacing(8)

        steps_col = QVBoxLayout()
        steps_col.setSpacing(3)
        s_lbl = QLabel("STEPS", content)
        s_lbl.setObjectName("sectionLabel")
        self.steps_spin = QSpinBox(content)
        self.steps_spin.setRange(10, 50)
        self.steps_spin.setValue(20)
        self.steps_spin.setToolTip("Number of denoising diffusion steps. Higher values improve temporal stability and detail at the cost of speed.")
        steps_col.addWidget(s_lbl)
        steps_col.addWidget(self.steps_spin)

        cfg_col = QVBoxLayout()
        cfg_col.setSpacing(3)
        c_lbl = QLabel("GUIDANCE", content)
        c_lbl.setObjectName("sectionLabel")
        self.cfg_spin = QDoubleSpinBox(content)
        self.cfg_spin.setRange(1.0, 12.0)
        self.cfg_spin.setSingleStep(0.5)
        self.cfg_spin.setDecimals(1)
        self.cfg_spin.setValue(2.5)
        self.cfg_spin.setToolTip("Classifier-Free Guidance scale. Controls how strongly generation adheres to your prompt vs natural motion.")
        cfg_col.addWidget(c_lbl)
        cfg_col.addWidget(self.cfg_spin)

        seed_col = QVBoxLayout()
        seed_col.setSpacing(3)
        sd_lbl = QLabel("SEED (-1)", content)
        sd_lbl.setObjectName("sectionLabel")
        self.seed_spin = QSpinBox(content)
        self.seed_spin.setRange(-1, 2_147_483_647)
        self.seed_spin.setValue(-1)
        self.seed_spin.setToolTip("Random seed for video generation (-1 picks a fresh random seed every run).")
        seed_col.addWidget(sd_lbl)
        seed_col.addWidget(self.seed_spin)

        params_row.addLayout(steps_col, stretch=1)
        params_row.addLayout(cfg_col, stretch=1)
        params_row.addLayout(seed_col, stretch=1)
        form.addLayout(params_row)

        vram_note = QLabel(
            "8 GB VRAM Mode: Uses async leaf-level CPU offloading + tiled 3D VAE. "
            "Wan 2.2 TI2V-5B conditions on 1 start frame (or pure text).",
            content,
        )
        vram_note.setObjectName("panelSubtitle")
        vram_note.setWordWrap(True)
        form.addWidget(vram_note)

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

        self.generate_btn = QPushButton("Generate Video", footer)
        self.generate_btn.setObjectName("primaryButton")
        self.generate_btn.setMinimumHeight(40)
        self.generate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        footer_layout.addWidget(self.generate_btn)

        layout.addWidget(footer)
        return panel

    def _build_video_viewport(self) -> QFrame:
        vp = QFrame(self)
        vp.setObjectName("viewportContainer")
        layout = QVBoxLayout(vp)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Top toolbar
        toolbar = QFrame(vp)
        toolbar.setObjectName("viewportToolbar")
        toolbar.setFixedHeight(42)
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(14, 0, 14, 0)
        tb.setSpacing(8)

        title = QLabel("Video Preview", toolbar)
        title.setObjectName("viewportTitle")
        tb.addWidget(title)

        self.video_stats_label = QLabel("No video generated", toolbar)
        self.video_stats_label.setObjectName("panelSubtitle")
        tb.addWidget(self.video_stats_label)
        tb.addStretch()

        self.send_mocap_btn = QPushButton("Send to Mocap", toolbar)
        self.send_mocap_btn.setProperty("variant", "viewportTool")
        self.send_mocap_btn.setToolTip("Load this generated video directly into the Mocap workspace")
        self.send_mocap_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_mocap_btn.setEnabled(False)
        tb.addWidget(self.send_mocap_btn)

        self.export_mp4_btn = QPushButton("Export MP4...", toolbar)
        self.export_mp4_btn.setProperty("variant", "viewportTool")
        self.export_mp4_btn.setToolTip("Save generated video as .mp4")
        self.export_mp4_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_mp4_btn.setEnabled(False)
        tb.addWidget(self.export_mp4_btn)

        layout.addWidget(toolbar)

        # Center video frame canvas
        self.frame_display = QLabel(
            "Load an optional start image, enter a motion prompt, and click Generate Video.",
            vp,
        )
        self.frame_display.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.frame_display.setStyleSheet("background-color: #121419; color: #788090;")
        layout.addWidget(self.frame_display, stretch=1)

        # Bottom timeline bar
        timeline = QFrame(vp)
        timeline.setObjectName("abSliderBar")
        timeline.setFixedHeight(44)
        tl = QHBoxLayout(timeline)
        tl.setContentsMargins(14, 0, 14, 0)
        tl.setSpacing(10)

        self.play_btn = QPushButton("Play", timeline)
        self.play_btn.setProperty("variant", "viewportTool")
        self.play_btn.setFixedWidth(64)
        self.play_btn.setEnabled(False)
        self.play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        tl.addWidget(self.play_btn)

        self.loop_btn = QPushButton("Loop", timeline)
        self.loop_btn.setProperty("variant", "viewportTool")
        self.loop_btn.setCheckable(True)
        self.loop_btn.setChecked(True)
        self.loop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        tl.addWidget(self.loop_btn)

        self.timeline_slider = QSlider(Qt.Orientation.Horizontal, timeline)
        self.timeline_slider.setObjectName("abSlider")
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.setEnabled(False)
        self.timeline_slider.setToolTip("Scrub through generated video frames.")
        tl.addWidget(self.timeline_slider, stretch=1)

        self.frame_label = QLabel("0 / 0  •  0.00s", timeline)
        self.frame_label.setObjectName("zoomReadout")
        self.frame_label.setMinimumWidth(120)
        self.frame_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tl.addWidget(self.frame_label)

        layout.addWidget(timeline)
        return vp

    def _populate_models(self) -> None:
        sync_model_dropdown(self.model_combo, VideoGenRegistry.list_models())
        self._refresh_model_status()

    def on_activated(self) -> None:
        if self._worker_thread is None:
            self._populate_models()

    def _connect_signals(self) -> None:
        self.model_combo.currentIndexChanged.connect(self._refresh_model_status)
        self.neg_reset_btn.clicked.connect(
            lambda _c=False: self.neg_prompt_edit.setPlainText(DEFAULT_NEGATIVE_PROMPT)
        )
        self.load_img_btn.clicked.connect(lambda _c=False: self._on_load_image_clicked())
        self.clear_img_btn.clicked.connect(lambda _c=False: self._clear_start_image())
        self.len_combo.currentIndexChanged.connect(self._on_length_preset_changed)
        self.custom_frames_spin.valueChanged.connect(self._on_custom_frames_changed)
        self.generate_btn.clicked.connect(lambda _c=False: self._on_generate_clicked())
        self.play_btn.clicked.connect(lambda _c=False: self._toggle_playback())
        self.timeline_slider.valueChanged.connect(self._show_frame)
        self.export_mp4_btn.clicked.connect(lambda _c=False: self._on_export_mp4())
        self.send_mocap_btn.clicked.connect(lambda _c=False: self._on_send_to_mocap())

    def _selected_model_id(self) -> str:
        data = self.model_combo.currentData()
        return str(data) if data else ""

    def _get_or_create_model(self) -> BaseVideoGenModel:
        model_id = self._selected_model_id()
        if self._active_model is not None and self._active_model.model_id == model_id:
            return self._active_model
        if self._active_model is not None:
            self._active_model.unload()
        self._active_model = VideoGenRegistry.create(model_id)
        return self._active_model

    def _refresh_model_status(self) -> None:
        model_id = self._selected_model_id()
        if not model_id:
            self._model_ready = False
            self.model_status_label.setText("No video models registered.")
            self.generate_btn.setEnabled(False)
            return
        model = VideoGenRegistry.create(model_id)
        self._model_ready = model.is_downloaded()
        if self._model_ready:
            self.model_status_label.setText(f"✓ {model.display_name} installed locally.")
            self.generate_btn.setToolTip("")
        else:
            self.model_status_label.setText(
                "Not installed. Open Models -> VIDEO GEN and click Quick Download."
            )
            self.generate_btn.setToolTip("Install a video model in the Models tab first")
        self.generate_btn.setEnabled((self._worker_thread is None) and self._model_ready)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._refresh_model_status()

    # ── Start Frame Input & Send-To Support ───────────────────────────

    def receive_image(self, image: Image.Image, label: str = "Sent Image") -> None:
        self._set_start_image(image, label)

    def _set_start_image(self, image: Image.Image, label: str) -> None:
        self._start_image = image.convert("RGB")
        pm = QPixmap.fromImage(pil_to_qimage(self._start_image))
        scaled = pm.scaled(
            max(220, self.start_thumb.width() - 8),
            self.start_thumb.height() - 8,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.start_thumb.setPixmap(scaled)
        self.start_info_label.setText(
            f"Mode: Image-to-Video • {label} ({self._start_image.width}×{self._start_image.height})"
        )
        self.clear_img_btn.setEnabled(True)

    def _clear_start_image(self) -> None:
        self._start_image = None
        self.start_thumb.clear()
        self.start_thumb.setText("Drop a start image or use 'Send to → Video Gen'\n(Leave empty for Text-to-Video)")
        self.start_info_label.setText("Mode: Text-to-Video (no start frame)")
        self.clear_img_btn.setEnabled(False)

    def _on_load_image_clicked(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Start Frame Image",
            str(Path.home()),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp);;All Files (*.*)",
        )
        if not path:
            return
        try:
            with Image.open(path) as img:
                self._set_start_image(img.convert("RGB"), Path(path).name)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Image Load Error", str(exc))

    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in {
                    ".png", ".jpg", ".jpeg", ".webp", ".bmp",
                }:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event) -> None:  # type: ignore[override]
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = Path(url.toLocalFile())
                try:
                    with Image.open(p) as img:
                        self._set_start_image(img.convert("RGB"), p.name)
                except Exception:  # noqa: BLE001
                    pass
                event.acceptProposedAction()
                return

    # ── Generation Lifecycle ──────────────────────────────────────────

    def _set_busy(self, busy: bool, text: str = "") -> None:
        self.generate_btn.setEnabled((not busy) and getattr(self, "_model_ready", True))
        self.load_img_btn.setEnabled(not busy)
        self.clear_img_btn.setEnabled(not busy and self._start_image is not None)
        self.model_combo.setEnabled(not busy)
        self.neg_prompt_edit.setEnabled(not busy)
        self.neg_reset_btn.setEnabled(not busy)
        if busy:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.show()
        else:
            self.progress_bar.hide()
        if text:
            self.status_label.setText(text)

    def _on_length_preset_changed(self) -> None:
        preset_val = int(self.len_combo.currentData() or 49)
        is_custom = preset_val < 0
        self.custom_frames_row.setVisible(is_custom)
        if not is_custom:
            self.custom_frames_spin.setValue(preset_val)

    def _on_custom_frames_changed(self, value: int) -> None:
        snapped = max(9, ((value - 1) // 4) * 4 + 1)
        secs = snapped / 24.0
        note = f"~{secs:.2f}s @ 24 FPS" if snapped == value else f"→ {snapped}f (~{secs:.2f}s)"
        self.custom_frames_hint.setText(note)

    def _selected_num_frames(self) -> int:
        preset_val = int(self.len_combo.currentData() or 49)
        raw = self.custom_frames_spin.value() if preset_val < 0 else preset_val
        return max(9, ((raw - 1) // 4) * 4 + 1)

    def _on_generate_clicked(self) -> None:
        if self._worker_thread is not None:
            return

        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "Missing Prompt", "Please enter a video motion prompt.")
            return

        model = self._get_or_create_model()
        if not model.is_downloaded():
            self._refresh_model_status()
            QMessageBox.information(
                self,
                "Model Weights Required",
                "Wan 2.2 TI2V-5B is not installed locally yet.\n\n"
                "Open the Models tab -> VIDEO GEN and click Quick Download.",
            )
            return

        win = self.window()
        if isinstance(win, QMainWindow) and hasattr(win, "release_other_workspace_models"):
            win.release_other_workspace_models(self)

        w, h = self.res_combo.currentData() or (832, 480)
        num_frames = self._selected_num_frames()
        seed_val = self.seed_spin.value()

        request = VideoGenRequest(
            prompt=prompt,
            negative_prompt=self.neg_prompt_edit.toPlainText().strip(),
            start_image=self._start_image,
            width=int(w),
            height=int(h),
            num_frames=num_frames,
            fps=24,
            num_inference_steps=self.steps_spin.value(),
            guidance_scale=float(self.cfg_spin.value()),
            seed=None if seed_val < 0 else seed_val,
        )

        self._set_busy(True, "Preparing Wan 2.2 TI2V-5B video pipeline...")

        thread = QThread(self)
        worker = VideoGenWorker(model, request)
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

    def _on_worker_finished(self, result: VideoGenResult) -> None:
        self._set_video_result(result)
        self._set_busy(
            False,
            f"Generated {result.frame_count} frames ({result.duration_sec:.1f}s @ {result.fps} FPS) • Seed {result.seed}",
        )

    def _on_worker_failed(self, error_message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        if error_message == CANCELLED_SENTINEL:
            self._set_busy(False, "Cancelled.")
            return
        self._set_busy(False, f"Video generation failed: {error_message}")
        QMessageBox.critical(self, "Video Generation Failed", error_message)

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._worker_thread is not None:
            self._worker_thread.deleteLater()
            self._worker_thread = None

    # ── Video Playback & Export ───────────────────────────────────────

    def _set_video_result(self, result: VideoGenResult) -> None:
        self._stop_playback()
        self._last_result = result
        self._fps = max(1, int(result.fps))
        self._frame_pixmaps = [QPixmap.fromImage(pil_to_qimage(f)) for f in result.frames]

        n = len(self._frame_pixmaps)
        has_vid = n > 0
        self.play_btn.setEnabled(has_vid)
        self.timeline_slider.setEnabled(has_vid)
        self.timeline_slider.setRange(0, max(0, n - 1))
        self.timeline_slider.setValue(0)
        has_mp4 = result.mp4_path is not None and result.mp4_path.is_file()
        self.export_mp4_btn.setEnabled(has_mp4)
        self.send_mocap_btn.setEnabled(has_mp4)

        if has_vid:
            w, h = result.frames[0].size
            self.video_stats_label.setText(f"{w}×{h} • {n} frames • {self._fps} FPS ({result.duration_sec:.1f}s)")
            self._show_frame(0)
            self._start_playback()

    def _show_frame(self, idx: int) -> None:
        if not self._frame_pixmaps:
            return
        idx = max(0, min(idx, len(self._frame_pixmaps) - 1))
        pm = self._frame_pixmaps[idx]
        scaled = pm.scaled(
            max(160, self.frame_display.width() - 16),
            max(160, self.frame_display.height() - 16),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.frame_display.setPixmap(scaled)
        secs = idx / max(1.0, float(self._fps))
        self.frame_label.setText(f"{idx + 1} / {len(self._frame_pixmaps)}  •  {secs:.2f}s")

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._frame_pixmaps:
            self._show_frame(self.timeline_slider.value())

    def _start_playback(self) -> None:
        if len(self._frame_pixmaps) <= 1:
            return
        self._playing = True
        self.play_btn.setText("Pause")
        self._play_timer.start(max(16, int(round(1000.0 / self._fps))))

    def _stop_playback(self) -> None:
        self._playing = False
        self._play_timer.stop()
        self.play_btn.setText("Play")

    def _toggle_playback(self) -> None:
        if self._playing:
            self._stop_playback()
        else:
            if self.timeline_slider.value() >= len(self._frame_pixmaps) - 1:
                self.timeline_slider.setValue(0)
            self._start_playback()

    def _advance_frame(self) -> None:
        n = len(self._frame_pixmaps)
        if n <= 1:
            self._stop_playback()
            return
        nxt = self.timeline_slider.value() + 1
        if nxt >= n:
            if self.loop_btn.isChecked():
                nxt = 0
            else:
                self._stop_playback()
                return
        self.timeline_slider.setValue(nxt)

    def _on_export_mp4(self) -> None:
        if self._last_result is None:
            return
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export Generated Video",
            str(OUTPUTS_DIR / f"wan22_video_{stamp}.mp4"),
            "MP4 Video (*.mp4);;All Files (*.*)",
        )
        if not dest:
            return
        try:
            saved = self._last_result.export_mp4(Path(dest))
            self.status_label.setText(f"Exported MP4: {saved.name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "MP4 Export Failed", str(exc))

    def _on_send_to_mocap(self) -> None:
        if self._last_result is None or self._last_result.mp4_path is None:
            return
        win = self.window()
        if not isinstance(win, QMainWindow):
            return
        from PySide6.QtWidgets import QTabWidget

        tab_widget = win.findChild(QTabWidget)
        if tab_widget is None:
            return
        for i in range(tab_widget.count()):
            w = tab_widget.widget(i)
            if getattr(w, "tab_id", "") == "mocap" and hasattr(w, "load_video"):
                w.load_video(self._last_result.mp4_path)
                tab_widget.setCurrentIndex(i)
                return

    def unload_model(self) -> None:
        if self._active_model is not None and self._active_model.is_loaded:
            self._active_model.unload()

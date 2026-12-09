"""UniRig workspace tab — AI automatic 3D character rigging (skeleton + skinning weights)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from airtestry.backends.retopo.retopo_engine import SourceMeshInfo, load_source_mesh_info
from airtestry.backends.rigging import RigRequest, RigResult, UniRigModel
from airtestry.backends.rigging.unirig import postprocess_skin_weights
from airtestry.backends.rigging.humanoid_retarget import (
    HumanoidMapping,
    IdleMotionClip,
    compute_idle_pose_for_frame,
    detect_humanoid_rig,
    load_kimodo_idle_clip,
)
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.workspaces.unirig.rig_viewport import RigViewport3D
from airtestry.workspaces.unirig.worker import UniRigWorker


@WorkspaceRegistry.register
class UniRigWorkspaceTab(BaseWorkspaceTab):
    """Modular workspace tab for automatic 3D character rigging (VAST-AI/UniRig)."""

    tab_id = "unirig"
    tab_title = "UniRig"
    tab_order = 34
    tab_description = "Automatically rig 3D characters with AI skeleton & skinning weight prediction (UniRig)."
    accepts_mesh_input = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model = UniRigModel()
        self._source_info: SourceMeshInfo | None = None
        self._last_result: RigResult | None = None
        self._humanoid_mapping: HumanoidMapping | None = None
        self._idle_clip: IdleMotionClip | None = None
        self._idle_frame: int = 0
        self._idle_timer = QTimer(self)
        self._idle_timer.setInterval(33)  # ~30 FPS
        self._idle_timer.timeout.connect(self._on_idle_tick)
        self._worker_thread: QThread | None = None
        self._worker: UniRigWorker | None = None
        self._current_stage_label: str = ""

        self._build_ui()
        self._connect_signals()
        self._update_model_status_hint()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(2)
        splitter.setChildrenCollapsible(False)

        splitter.addWidget(self._build_control_panel())

        # Right side: Display mode toolbar + RigViewport3D
        right_panel = QWidget(self)
        r_layout = QVBoxLayout(right_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(0)

        top_bar = QFrame(right_panel)
        top_bar.setObjectName("viewportToolbar")
        tb_layout = QHBoxLayout(top_bar)
        tb_layout.setContentsMargins(14, 8, 14, 8)
        tb_layout.setSpacing(8)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self._mode_keys = ("xray", "both", "rig", "mesh")
        for idx, (key, label) in enumerate(
            (("xray", "X-Ray Rig"), ("both", "Mesh + Rig"), ("rig", "Rig Only"), ("mesh", "Mesh Only"))
        ):
            btn = QPushButton(label, top_bar)
            btn.setProperty("variant", "viewportTool")
            btn.setCheckable(True)
            if idx == 0:
                btn.setChecked(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self.mode_group.addButton(btn, idx)
            tb_layout.addWidget(btn)

        tb_layout.addStretch()

        self.rig_stats_badge = QLabel("Import a 3D character or send one from 3D Gen / Retopo", top_bar)
        self.rig_stats_badge.setObjectName("zoomReadout")
        tb_layout.addWidget(self.rig_stats_badge)

        r_layout.addWidget(top_bar)

        self.rig_viewport = RigViewport3D(right_panel)
        r_layout.addWidget(self.rig_viewport, stretch=1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 1000])

        root_layout.addWidget(splitter)

    def _build_control_panel(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("controlPanel")
        panel.setMinimumWidth(300)
        panel.setMaximumWidth(520)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 18)
        layout.setSpacing(12)

        # Header
        header_block = QVBoxLayout()
        header_block.setSpacing(4)
        title = QLabel("UniRig Auto-Rigger", panel)
        title.setObjectName("panelTitle")
        header_block.addWidget(title)

        subtitle = QLabel("AI 3D skeleton & skinning weight prediction (SIGGRAPH 2025)", panel)
        subtitle.setObjectName("panelSubtitle")
        header_block.addWidget(subtitle)
        layout.addLayout(header_block)

        divider = QFrame(panel)
        divider.setObjectName("panelDivider")
        layout.addWidget(divider)

        scroll = QScrollArea(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        sc = QWidget(scroll)
        sc.setObjectName("transparentContainer")
        s_layout = QVBoxLayout(sc)
        s_layout.setContentsMargins(0, 0, 6, 4)
        s_layout.setSpacing(12)

        # Model status
        model_lbl = QLabel("MODEL WEIGHTS", sc)
        model_lbl.setObjectName("sectionLabel")
        s_layout.addWidget(model_lbl)

        self.model_status_label = QLabel("", sc)
        self.model_status_label.setObjectName("panelSubtitle")
        self.model_status_label.setWordWrap(True)
        s_layout.addWidget(self.model_status_label)

        # Input character card
        src_lbl = QLabel("INPUT 3D CHARACTER", sc)
        src_lbl.setObjectName("sectionLabel")
        s_layout.addWidget(src_lbl)

        self.source_card = QFrame(sc)
        self.source_card.setObjectName("resolutionCard")
        c_layout = QVBoxLayout(self.source_card)
        c_layout.setContentsMargins(12, 10, 12, 10)
        c_layout.setSpacing(4)

        self.source_name_lbl = QLabel("No character loaded", self.source_card)
        self.source_name_lbl.setObjectName("modelCardTitle")
        self.source_name_lbl.setWordWrap(True)
        c_layout.addWidget(self.source_name_lbl)

        self.source_meta_lbl = QLabel("Supports .fbx, .glb, .gltf, .obj, .ply, .stl", self.source_card)
        self.source_meta_lbl.setObjectName("panelSubtitle")
        self.source_meta_lbl.setWordWrap(True)
        c_layout.addWidget(self.source_meta_lbl)
        s_layout.addWidget(self.source_card)

        self.import_btn = QPushButton("Import 3D Character...", sc)
        self.import_btn.setProperty("variant", "secondary")
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        s_layout.addWidget(self.import_btn)

        # Options
        opt_lbl = QLabel("RIGGING QUALITY", sc)
        opt_lbl.setObjectName("sectionLabel")
        s_layout.addWidget(opt_lbl)

        self.beam_dropdown = QComboBox(sc)
        self.beam_dropdown.setObjectName("modelDropdown")
        self.beam_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.beam_dropdown.addItem("Fast (4 beams)", userData=4)
        self.beam_dropdown.addItem("Balanced (8 beams)", userData=8)
        self.beam_dropdown.addItem("High Quality (15 beams)", userData=15)
        self.beam_dropdown.setToolTip(
            "Beam search width for skeleton prediction. Higher beams explore more bone placements for cleaner symmetry and joints."
        )
        s_layout.addWidget(self.beam_dropdown)

        seed_row = QHBoxLayout()
        seed_row.setContentsMargins(0, 0, 0, 0)
        seed_lbl = QLabel("SEED", sc)
        seed_lbl.setObjectName("sectionLabel")
        seed_row.addWidget(seed_lbl)
        seed_row.addStretch()
        self.seed_spin = QSpinBox(sc)
        self.seed_spin.setRange(0, 999999)
        self.seed_spin.setValue(42)
        self.seed_spin.setToolTip(
            "Random seed for surface sampling and skeleton generation. Change to try an alternate skeleton layout."
        )
        seed_row.addWidget(self.seed_spin)
        s_layout.addLayout(seed_row)

        self.skinning_cb = QCheckBox("Predict Skinning Weights (Stage 2)", sc)
        self.skinning_cb.setChecked(True)
        self.skinning_cb.setToolTip(
            "Runs UniRig's PTv3 skinning network to compute per-vertex bone weights."
        )
        s_layout.addWidget(self.skinning_cb)

        # Skinning quality & cleanup controls
        skin_lbl = QLabel("SKINNING QUALITY & CLEANUP", sc)
        skin_lbl.setObjectName("sectionLabel")
        s_layout.addWidget(skin_lbl)

        sample_row = QHBoxLayout()
        sample_row.setContentsMargins(0, 0, 0, 0)
        sample_lbl = QLabel("Sample Verts", sc)
        sample_lbl.setObjectName("panelSubtitle")
        sample_row.addWidget(sample_lbl)
        sample_row.addStretch()
        self.skin_samples_dropdown = QComboBox(sc)
        self.skin_samples_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.skin_samples_dropdown.addItem("8K (8 GB VRAM)", userData=8192)
        self.skin_samples_dropdown.addItem("16K (Detailed)", userData=16384)
        self.skin_samples_dropdown.addItem("32K (High Res)", userData=32768)
        self.skin_samples_dropdown.addItem("Full Mesh", userData=0)
        self.skin_samples_dropdown.setToolTip(
            "Max vertices fed to the skinning network (rest are transferred via smooth distance-weighted kNN). "
            "Higher counts improve finger/face separation on high-VRAM GPUs."
        )
        sample_row.addWidget(self.skin_samples_dropdown)
        s_layout.addLayout(sample_row)

        smooth_hdr = QHBoxLayout()
        smooth_hdr.setContentsMargins(0, 0, 0, 0)
        smooth_lbl = QLabel("Weight Smoothing", sc)
        smooth_lbl.setObjectName("panelSubtitle")
        smooth_hdr.addWidget(smooth_lbl)
        smooth_hdr.addStretch()
        self.skin_smooth_val = QLabel("2 passes", sc)
        self.skin_smooth_val.setObjectName("panelSubtitle")
        smooth_hdr.addWidget(self.skin_smooth_val)
        s_layout.addLayout(smooth_hdr)

        self.skin_smooth_slider = QSlider(Qt.Orientation.Horizontal, sc)
        self.skin_smooth_slider.setRange(0, 6)
        self.skin_smooth_slider.setValue(2)
        self.skin_smooth_slider.setToolTip(
            "Laplacian smoothing passes across mesh edges to blend spiky vertex weights at joints (0 = raw neural weights)."
        )
        s_layout.addWidget(self.skin_smooth_slider)

        inf_row = QHBoxLayout()
        inf_row.setContentsMargins(0, 0, 0, 0)
        inf_lbl = QLabel("Max Influences", sc)
        inf_lbl.setObjectName("panelSubtitle")
        inf_row.addWidget(inf_lbl)
        inf_row.addStretch()
        self.skin_max_inf_dropdown = QComboBox(sc)
        self.skin_max_inf_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.skin_max_inf_dropdown.addItem("4 Bones (Game / glTF)", userData=4)
        self.skin_max_inf_dropdown.addItem("6 Bones", userData=6)
        self.skin_max_inf_dropdown.addItem("8 Bones (DCC)", userData=8)
        self.skin_max_inf_dropdown.addItem("Unlimited", userData=0)
        self.skin_max_inf_dropdown.setToolTip(
            "Maximum number of bones allowed to influence a single vertex. 4 matches glTF/Unreal/Unity real-time skinning."
        )
        inf_row.addWidget(self.skin_max_inf_dropdown)
        s_layout.addLayout(inf_row)

        prune_row = QHBoxLayout()
        prune_row.setContentsMargins(0, 0, 0, 0)
        prune_lbl = QLabel("Prune Threshold", sc)
        prune_lbl.setObjectName("panelSubtitle")
        prune_row.addWidget(prune_lbl)
        prune_row.addStretch()
        self.skin_prune_spin = QDoubleSpinBox(sc)
        self.skin_prune_spin.setRange(0.0, 0.10)
        self.skin_prune_spin.setSingleStep(0.01)
        self.skin_prune_spin.setDecimals(2)
        self.skin_prune_spin.setValue(0.02)
        self.skin_prune_spin.setToolTip(
            "Zeroes out tiny stray bone weights below this threshold before re-normalizing, preventing unintended limb pulling."
        )
        prune_row.addWidget(self.skin_prune_spin)
        s_layout.addLayout(prune_row)

        self.reapply_skin_btn = QPushButton("Apply Skinning Cleanup", sc)
        self.reapply_skin_btn.setProperty("variant", "secondary")
        self.reapply_skin_btn.setEnabled(False)
        self.reapply_skin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reapply_skin_btn.setToolTip(
            "Instantly re-applies Weight Smoothing, Max Influences, and Prune Threshold on CPU without re-running UniRig."
        )
        s_layout.addWidget(self.reapply_skin_btn)

        # Live Test Pose verification slider
        pose_header = QHBoxLayout()
        pose_header.setContentsMargins(0, 6, 0, 0)
        pose_lbl = QLabel("TEST POSE (LBS PREVIEW)", sc)
        pose_lbl.setObjectName("sectionLabel")
        pose_header.addWidget(pose_lbl)
        pose_header.addStretch()
        self.pose_val_lbl = QLabel("0°", sc)
        self.pose_val_lbl.setObjectName("panelSubtitle")
        pose_header.addWidget(self.pose_val_lbl)
        s_layout.addLayout(pose_header)

        self.test_pose_slider = QSlider(Qt.Orientation.Horizontal, sc)
        self.test_pose_slider.setRange(-45, 45)
        self.test_pose_slider.setValue(0)
        self.test_pose_slider.setEnabled(False)
        self.test_pose_slider.setToolTip("Gently flexes the rigged skeleton to verify skinning weights")
        s_layout.addWidget(self.test_pose_slider)

        # Humanoid detection & Kimodo Idle Animation toggle
        idle_lbl = QLabel("HUMANOID IDLE ANIMATION", sc)
        idle_lbl.setObjectName("sectionLabel")
        s_layout.addWidget(idle_lbl)

        self.humanoid_status_lbl = QLabel(
            "Rig a character to auto-detect humanoid topology", sc
        )
        self.humanoid_status_lbl.setObjectName("panelSubtitle")
        self.humanoid_status_lbl.setWordWrap(True)
        s_layout.addWidget(self.humanoid_status_lbl)

        self.idle_animate_btn = QPushButton("▶ Idle Animate (Kimodo)", sc)
        self.idle_animate_btn.setProperty("variant", "secondary")
        self.idle_animate_btn.setCheckable(True)
        self.idle_animate_btn.setEnabled(False)
        self.idle_animate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.idle_animate_btn.setToolTip(
            "Available automatically when UniRig produces a humanoid skeleton"
        )
        s_layout.addWidget(self.idle_animate_btn)

        s_layout.addStretch(1)
        scroll.setWidget(sc)
        layout.addWidget(scroll, stretch=1)

        # Progress bar
        self._progress_container = QWidget(panel)
        self._progress_container.setStyleSheet("background: transparent;")
        prog_layout = QVBoxLayout(self._progress_container)
        prog_layout.setContentsMargins(0, 2, 0, 2)
        prog_layout.setSpacing(6)

        prog_header = QHBoxLayout()
        prog_header.setContentsMargins(0, 0, 0, 0)
        self.run_status_label = QLabel("", self._progress_container)
        self.run_status_label.setObjectName("panelSubtitle")
        prog_header.addWidget(self.run_status_label, stretch=1)

        self.progress_percent_label = QLabel("", self._progress_container)
        self.progress_percent_label.setObjectName("progressPercentLabel")
        prog_header.addWidget(self.progress_percent_label)
        prog_layout.addLayout(prog_header)

        self.progress_bar = QProgressBar(self._progress_container)
        self.progress_bar.setObjectName("actionProgressBar")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 100)
        prog_layout.addWidget(self.progress_bar)

        self._progress_container.hide()
        layout.addWidget(self._progress_container)

        # Primary CTA
        self.rig_btn = QPushButton("Auto-Rig Character", panel)
        self.rig_btn.setObjectName("primaryButton")
        self.rig_btn.setEnabled(False)
        self.rig_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.rig_btn)

        # Export row
        exp_row = QHBoxLayout()
        exp_row.setContentsMargins(0, 0, 0, 0)
        exp_row.setSpacing(8)

        self.export_glb_btn = QPushButton("Export Rigged .glb...", panel)
        self.export_glb_btn.setProperty("variant", "secondary")
        self.export_glb_btn.setEnabled(False)
        self.export_glb_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        exp_row.addWidget(self.export_glb_btn, stretch=1)

        self.export_fbx_btn = QPushButton("Export Skeleton .fbx...", panel)
        self.export_fbx_btn.setProperty("variant", "secondary")
        self.export_fbx_btn.setEnabled(False)
        self.export_fbx_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        exp_row.addWidget(self.export_fbx_btn, stretch=1)

        layout.addLayout(exp_row)
        return panel

    def _connect_signals(self) -> None:
        self.import_btn.clicked.connect(self._on_import_clicked)
        self.rig_btn.clicked.connect(self._on_rig_clicked)
        self.export_glb_btn.clicked.connect(self._on_export_glb)
        self.export_fbx_btn.clicked.connect(self._on_export_fbx)
        self.mode_group.idClicked.connect(
            lambda idx: self.rig_viewport.set_display_mode(self._mode_keys[idx])
        )
        self.test_pose_slider.valueChanged.connect(self._on_test_pose_changed)
        self.idle_animate_btn.toggled.connect(self._on_idle_toggled)
        self.skin_smooth_slider.valueChanged.connect(
            lambda v: self.skin_smooth_val.setText(f"{v} pass" if v == 1 else f"{v} passes")
        )
        self.reapply_skin_btn.clicked.connect(self._on_reapply_skin_cleanup)

    def _update_model_status_hint(self) -> None:
        self._model_ready = self._model.is_downloaded()
        if self._model_ready:
            self.model_status_label.setText(
                "✓ UniRig weights ready (models/_rigging/unirig/)"
            )
            self.rig_btn.setToolTip("")
        else:
            self.model_status_label.setText(
                "Not installed — open Models tab → RIGGING → UniRig and click Quick Download."
            )
            self.rig_btn.setToolTip("Install UniRig weights in the Models tab first")
        busy = self._worker_thread is not None and self._worker_thread.isRunning()
        self.rig_btn.setEnabled((not busy) and (self._source_info is not None) and self._model_ready)

    def on_activated(self) -> None:
        if self._worker_thread is None or not self._worker_thread.isRunning():
            self._update_model_status_hint()

    def on_deactivated(self) -> None:
        if self.idle_animate_btn.isChecked():
            self.idle_animate_btn.setChecked(False)

    def unload_model(self) -> None:
        self._model.unload()

    # ── Mesh input ────────────────────────────────────────────────────

    def receive_mesh(self, mesh_path: Path, label: str = "Sent 3D Character") -> None:
        self._load_character(Path(mesh_path), display_label=label)

    def _on_import_clicked(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import 3D Character for UniRig",
            "",
            "3D Meshes (*.fbx *.glb *.gltf *.obj *.ply *.stl);;All Files (*.*)",
        )
        if file_path:
            self._load_character(Path(file_path))

    def _load_character(self, path: Path, display_label: str | None = None) -> None:
        try:
            info = load_source_mesh_info(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Character Load Error", f"Could not load {path.name}:\n{exc}")
            return

        self._source_info = info
        self._last_result = None
        self._humanoid_mapping = None
        self._stop_idle_animation()
        self.idle_animate_btn.setEnabled(False)
        self.humanoid_status_lbl.setText("Rig this character to auto-detect humanoid topology")
        self.rig_btn.setEnabled(getattr(self, "_model_ready", self._model.is_downloaded()))
        self.export_glb_btn.setEnabled(False)
        self.export_fbx_btn.setEnabled(False)
        self.reapply_skin_btn.setEnabled(False)
        self.test_pose_slider.setEnabled(False)
        self.test_pose_slider.setValue(0)

        self.source_name_lbl.setText(display_label or path.name)
        self.source_meta_lbl.setText(f"{len(info.vertices):,} verts • {len(info.faces):,} tris")
        self.rig_stats_badge.setText(f"Loaded: {len(info.vertices):,} verts • Ready to rig")

        self.rig_viewport.set_mesh_only(info.vertices, info.normals, info.faces)
        self._set_status(f"Loaded {path.name}")

    # ── Execution ─────────────────────────────────────────────────────

    def _set_busy(self, busy: bool) -> None:
        self.rig_btn.setEnabled(
            (not busy)
            and (self._source_info is not None)
            and getattr(self, "_model_ready", self._model.is_downloaded())
        )
        self.import_btn.setEnabled(not busy)
        self.beam_dropdown.setEnabled(not busy)
        self.export_glb_btn.setEnabled((not busy) and (self._last_result is not None))
        self.export_fbx_btn.setEnabled((not busy) and (self._last_result is not None))
        self.rig_btn.setText("Rigging..." if busy else "Auto-Rig Character")

    def _set_status(self, message: str) -> None:
        self._current_stage_label = message
        self.run_status_label.setText(message)
        if message:
            self._progress_container.show()
        top_window = self.window()
        if isinstance(top_window, QMainWindow) and top_window.statusBar() is not None:
            top_window.statusBar().showMessage(message or "Ready")

    def _on_progress_changed(self, current: int, total: int, label: str) -> None:
        self._progress_container.show()
        stage = label or self._current_stage_label or "Working..."
        if total <= 0:
            self.progress_bar.setRange(0, 0)
            self.run_status_label.setText(stage)
            self.progress_percent_label.setText("...")
            return
        clamped = max(0, min(current, total))
        pct = int(round((clamped / total) * 100))
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(clamped)
        self.run_status_label.setText(stage)
        self.progress_percent_label.setText(f"{pct}%")

    def _on_rig_clicked(self) -> None:
        if self._source_info is None:
            return
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        if not self._model.is_downloaded():
            QMessageBox.information(
                self,
                "UniRig Weights Missing",
                "UniRig weights are not downloaded yet.\n\n"
                "Open the Models tab → RIGGING → UniRig (Auto Skeleton + Skinning) "
                "and click 'Quick Download'.",
            )
            return

        top_window = self.window()
        if hasattr(top_window, "release_other_workspace_models"):
            top_window.release_other_workspace_models(exclude_tab_id=self.tab_id)

        req = RigRequest(
            mesh_path=self._source_info.path,
            num_beams=int(self.beam_dropdown.currentData() or 4),
            predict_skinning=self.skinning_cb.isChecked(),
            seed=self.seed_spin.value(),
            skin_sample_verts=int(self.skin_samples_dropdown.currentData() or 0),
            skin_smooth_passes=int(self.skin_smooth_slider.value()),
            skin_max_influences=int(self.skin_max_inf_dropdown.currentData() or 0),
            skin_prune_threshold=float(self.skin_prune_spin.value()),
        )

        self._set_busy(True)
        self._set_status("Starting UniRig auto-rigging...")
        self._on_progress_changed(0, 5, "Starting UniRig...")

        thread = QThread(self)
        worker = UniRigWorker(self._model, req)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.status_changed.connect(self._set_status)
        worker.progress_changed.connect(self._on_progress_changed)
        worker.result_ready.connect(self._on_result_ready)
        worker.error_occurred.connect(self._on_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_thread_finished)

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _on_result_ready(self, result: RigResult) -> None:
        self._last_result = result
        self._stop_idle_animation()
        self.export_glb_btn.setEnabled(True)
        self.export_fbx_btn.setEnabled(True)
        self.reapply_skin_btn.setEnabled(result.raw_skin_weights is not None)
        self.test_pose_slider.setValue(0)
        self.test_pose_slider.setEnabled(True)

        self.rig_viewport.set_rigged_mesh(
            vertices=result.vertices,
            normals=result.normals,
            faces=result.faces,
            joints=result.joints,
            parents=result.parents,
            skin_weights=result.skin_weights,
        )

        # Auto-detect whether this UniRig skeleton is humanoid to unlock Kimodo Idle Animation
        mapping = detect_humanoid_rig(result.joints, result.parents)
        self._humanoid_mapping = mapping
        if mapping.is_humanoid:
            self.humanoid_status_lbl.setText(f"✓ {mapping.summary}")
            self.idle_animate_btn.setEnabled(True)
            self.idle_animate_btn.setToolTip(
                "Retarget Kimodo's standing idle animation onto this humanoid rig in real time"
            )
        else:
            self.humanoid_status_lbl.setText(f"✕ {mapping.summary}")
            self.idle_animate_btn.setEnabled(False)
            self.idle_animate_btn.setToolTip(mapping.summary)

        skin_txt = "with skin weights" if result.skin_weights is not None else "skeleton only"
        self.rig_stats_badge.setText(
            f"Rigged: {len(result.joints)} bones ({skin_txt}) • {result.elapsed_sec:.1f}s"
        )
        self._set_status(
            f"UniRig complete ({len(result.joints)} bones in {result.elapsed_sec:.1f}s)"
        )

    def _on_reapply_skin_cleanup(self) -> None:
        if self._last_result is None or self._last_result.raw_skin_weights is None:
            return
        cleaned = postprocess_skin_weights(
            weights=self._last_result.raw_skin_weights,
            faces=self._last_result.faces,
            smooth_passes=int(self.skin_smooth_slider.value()),
            max_influences=int(self.skin_max_inf_dropdown.currentData() or 0),
            prune_threshold=float(self.skin_prune_spin.value()),
        )
        self._last_result.skin_weights = cleaned
        self.rig_viewport.set_rigged_mesh(
            vertices=self._last_result.vertices,
            normals=self._last_result.normals,
            faces=self._last_result.faces,
            joints=self._last_result.joints,
            parents=self._last_result.parents,
            skin_weights=cleaned,
        )
        if self.test_pose_slider.value() != 0:
            self._on_test_pose_changed(self.test_pose_slider.value())
        self._set_status(
            f"Applied skinning cleanup (smooth={self.skin_smooth_slider.value()}, "
            f"max_inf={self.skin_max_inf_dropdown.currentData() or 'all'}, "
            f"prune={self.skin_prune_spin.value():.2f})"
        )

    def _stop_idle_animation(self) -> None:
        self._idle_timer.stop()
        if self.idle_animate_btn.isChecked():
            self.idle_animate_btn.blockSignals(True)
            self.idle_animate_btn.setChecked(False)
            self.idle_animate_btn.blockSignals(False)
        self.idle_animate_btn.setText("▶ Idle Animate (Kimodo)")

    def _on_idle_toggled(self, checked: bool) -> None:
        if not checked:
            self._idle_timer.stop()
            self.idle_animate_btn.setText("▶ Idle Animate (Kimodo)")
            self.rig_viewport.reset_to_bind_pose()
            return

        if self._last_result is None or self._humanoid_mapping is None or not self._humanoid_mapping.is_humanoid:
            self._stop_idle_animation()
            return

        if self._idle_clip is None:
            self._idle_clip = load_kimodo_idle_clip()

        # Reset manual pose slider without triggering loop
        self.test_pose_slider.blockSignals(True)
        self.test_pose_slider.setValue(0)
        self.pose_val_lbl.setText("0°")
        self.test_pose_slider.blockSignals(False)

        self._idle_frame = 0
        interval_ms = max(16, int(round(1000.0 / max(1.0, self._idle_clip.fps))))
        self._idle_timer.setInterval(interval_ms)
        self.idle_animate_btn.setText(f"⏹ Stop Idle ({self._idle_clip.source_label})")
        self._idle_timer.start()

    def _on_idle_tick(self) -> None:
        if self._last_result is None or self._humanoid_mapping is None or self._idle_clip is None:
            self._stop_idle_animation()
            return
        rots, posed_j = compute_idle_pose_for_frame(
            mapping=self._humanoid_mapping,
            clip=self._idle_clip,
            frame_idx=self._idle_frame,
            bind_joints=self._last_result.joints,
            parents=self._last_result.parents,
        )
        self.rig_viewport.apply_pose_transforms(rots, posed_j)
        self._idle_frame = (self._idle_frame + 1) % max(1, self._idle_clip.num_frames)

    def _on_test_pose_changed(self, deg: int) -> None:
        if self.idle_animate_btn.isChecked():
            self._stop_idle_animation()
        self.pose_val_lbl.setText(f"{deg:+d}°" if deg != 0 else "0°")
        self.rig_viewport.set_test_pose_degrees(float(deg))

    def _on_error(self, message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_percent_label.setText("")
        if message == CANCELLED_SENTINEL:
            self._set_status("Cancelled")
            return
        self._set_status("UniRig failed")
        QMessageBox.critical(self, "UniRig Error", message)

    def _on_thread_finished(self) -> None:
        self._worker_thread = None
        self._worker = None
        self._set_busy(False)

    # ── Export ────────────────────────────────────────────────────────

    def _on_export_glb(self) -> None:
        if self._last_result is None:
            return
        from airtestry.backends.rigging.glb_rig_exporter import export_skinned_glb
        from airtestry.backends.rigging.unirig import UNIRIG_OUTPUTS_DIR

        UNIRIG_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        default_glb = UNIRIG_OUTPUTS_DIR / f"{self._last_result.source_stem}_rigged.glb"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Rigged Character (.glb)",
            str(default_glb),
            "glTF Binary (*.glb)",
        )
        if not out_path:
            return
        try:
            res = self._last_result
            dst = export_skinned_glb(
                out_path=Path(out_path),
                vertices=res.vertices,
                normals=res.normals,
                faces=res.faces,
                joints=res.joints,
                parents=res.parents,
                skin_weights=res.skin_weights,
                joint_names=res.joint_names,
                uvs=res.uvs,
                base_color_image=res.pbr_maps.get("base_color"),
            )
            res.output_glb_path = dst
            self._set_status(f"Exported rigged GLB: {dst.name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export Error", str(exc))

    def _on_export_fbx(self) -> None:
        if self._last_result is None:
            return
        from airtestry.backends.rigging.unirig import UNIRIG_OUTPUTS_DIR

        UNIRIG_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        default_fbx = UNIRIG_OUTPUTS_DIR / f"{self._last_result.source_stem}_rigged.fbx"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Rigged Skeleton (.fbx)",
            str(default_fbx),
            "Autodesk FBX (*.fbx)",
        )
        if not out_path:
            return
        try:
            import numpy as np
            from airtestry.core.fbx_exporter import export_skeleton_to_fbx

            res = self._last_result
            # Single-frame bind-pose skeleton export (1, J, 3)
            joints_1f = res.joints[None, :, :].astype(np.float32)
            parents_list = [int(p) for p in res.parents]
            export_skeleton_to_fbx(
                output_path=Path(out_path),
                joints=joints_1f,
                parents=parents_list,
                joint_names=res.joint_names,
                fps=30.0,
            )
            self._set_status(f"Exported skeleton FBX: {Path(out_path).name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export Error", str(exc))

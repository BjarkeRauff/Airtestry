"""Retopo workspace tab — Auto-retopology (Instant Meshes quad remesh, xatlas UV, PBR texture transfer)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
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

from airtestry.backends.retopo import (
    RetopoRequest,
    RetopoResult,
    export_retopo_mesh,
    load_source_mesh_info,
)
from airtestry.backends.retopo.retopo_engine import SourceMeshInfo
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.ui.widgets.viewport_3d import Viewport3D
from airtestry.workspaces.retopo.worker import RetopoWorker


@WorkspaceRegistry.register
class RetopoWorkspaceTab(BaseWorkspaceTab):
    """Modular workspace tab for automatic quad retopology, UV unwrapping, and PBR re-baking."""

    tab_id = "retopo"
    tab_title = "Retopo"
    tab_order = 32
    tab_description = "Auto-retopologize dense 3D meshes into clean quads with UV unwrap & PBR texture transfer."
    accepts_mesh_input = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._source_info: SourceMeshInfo | None = None
        self._last_result: RetopoResult | None = None
        self._worker_thread: QThread | None = None
        self._worker: RetopoWorker | None = None
        self._current_stage_label: str = ""

        self._build_ui()
        self._connect_signals()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(2)
        splitter.setChildrenCollapsible(False)

        splitter.addWidget(self._build_control_panel())

        # Right side: Before/After toggle bar + 3D Viewport
        right_panel = QWidget(self)
        r_layout = QVBoxLayout(right_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(0)

        top_bar = QFrame(right_panel)
        top_bar.setObjectName("viewportToolbar")
        tb_layout = QHBoxLayout(top_bar)
        tb_layout.setContentsMargins(14, 8, 14, 8)
        tb_layout.setSpacing(8)

        self.view_mode_group = QButtonGroup(self)
        self.view_mode_group.setExclusive(True)

        self.btn_view_original = QPushButton("Original Mesh", top_bar)
        self.btn_view_original.setProperty("variant", "viewportTool")
        self.btn_view_original.setCheckable(True)
        self.btn_view_original.setChecked(True)
        self.btn_view_original.setCursor(Qt.CursorShape.PointingHandCursor)
        self.view_mode_group.addButton(self.btn_view_original, 0)
        tb_layout.addWidget(self.btn_view_original)

        self.btn_view_retopo = QPushButton("Retopologized", top_bar)
        self.btn_view_retopo.setProperty("variant", "viewportTool")
        self.btn_view_retopo.setCheckable(True)
        self.btn_view_retopo.setEnabled(False)
        self.btn_view_retopo.setCursor(Qt.CursorShape.PointingHandCursor)
        self.view_mode_group.addButton(self.btn_view_retopo, 1)
        tb_layout.addWidget(self.btn_view_retopo)

        tb_layout.addStretch()

        self.stats_badge = QLabel("Import a 3D mesh or send one from 3D Gen", top_bar)
        self.stats_badge.setObjectName("zoomReadout")
        tb_layout.addWidget(self.stats_badge)

        r_layout.addWidget(top_bar)

        self.viewport_3d = Viewport3D(right_panel)
        r_layout.addWidget(self.viewport_3d, stretch=1)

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

        title = QLabel("Auto-Retopo", panel)
        title.setObjectName("panelTitle")
        header_block.addWidget(title)

        subtitle = QLabel("Quad remeshing, xatlas UV unwrap & PBR texture baking", panel)
        subtitle.setObjectName("panelSubtitle")
        header_block.addWidget(subtitle)
        layout.addLayout(header_block)

        divider = QFrame(panel)
        divider.setObjectName("panelDivider")
        layout.addWidget(divider)

        # Scrollable controls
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

        # Source mesh section
        src_lbl = QLabel("SOURCE MESH", sc)
        src_lbl.setObjectName("sectionLabel")
        s_layout.addWidget(src_lbl)

        self.source_card = QFrame(sc)
        self.source_card.setObjectName("resolutionCard")
        card_layout = QVBoxLayout(self.source_card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(4)

        self.source_name_lbl = QLabel("No mesh loaded", self.source_card)
        self.source_name_lbl.setObjectName("modelCardTitle")
        self.source_name_lbl.setWordWrap(True)
        card_layout.addWidget(self.source_name_lbl)

        self.source_meta_lbl = QLabel("Supports .fbx, .glb, .gltf, .obj, .ply, .stl", self.source_card)
        self.source_meta_lbl.setObjectName("panelSubtitle")
        self.source_meta_lbl.setWordWrap(True)
        card_layout.addWidget(self.source_meta_lbl)
        s_layout.addWidget(self.source_card)

        self.import_mesh_btn = QPushButton("Import 3D Mesh...", sc)
        self.import_mesh_btn.setProperty("variant", "secondary")
        self.import_mesh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        s_layout.addWidget(self.import_mesh_btn)

        # Method section
        method_lbl = QLabel("REMESH ALGORITHM", sc)
        method_lbl.setObjectName("sectionLabel")
        s_layout.addWidget(method_lbl)

        self.method_dropdown = QComboBox(sc)
        self.method_dropdown.setObjectName("modelDropdown")
        self.method_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.method_dropdown.addItem("Instant Meshes (Pure Quads — Watertight)", userData="instant_pure_quad")
        self.method_dropdown.addItem("Instant Meshes (Quad-Dominant)", userData="instant_quad_dominant")
        self.method_dropdown.addItem("Fast QEM Decimation (Triangles)", userData="fast_decimate")
        self.method_dropdown.setToolTip(
            "Instant Meshes remeshes into clean quad flow; Fast QEM Decimation preserves the existing surface while reducing triangle count."
        )
        s_layout.addWidget(self.method_dropdown)

        # Target faces slider + custom polycount input
        tf_header = QHBoxLayout()
        tf_header.setContentsMargins(0, 0, 0, 0)
        tf_lbl = QLabel("TARGET FACES", sc)
        tf_lbl.setObjectName("sectionLabel")
        tf_header.addWidget(tf_lbl)
        tf_header.addStretch()
        self.target_faces_spin = QSpinBox(sc)
        self.target_faces_spin.setRange(200, 2_000_000)
        self.target_faces_spin.setSingleStep(500)
        self.target_faces_spin.setValue(5000)
        self.target_faces_spin.setGroupSeparatorShown(True)
        self.target_faces_spin.setFixedWidth(112)
        self.target_faces_spin.setToolTip("Type any custom target face count (200 – 2,000,000) or drag the slider")
        tf_header.addWidget(self.target_faces_spin)
        s_layout.addLayout(tf_header)

        self.target_faces_slider = QSlider(Qt.Orientation.Horizontal, sc)
        self.target_faces_slider.setRange(5, 500)  # ×100 => 500 .. 50,000 quick range
        self.target_faces_slider.setValue(50)  # 5,000
        self.target_faces_slider.setToolTip("Quickly drag to pick a target face count (500–50,000), or type any value up to 2,000,000 in the box above.")
        s_layout.addWidget(self.target_faces_slider)

        # Crease angle slider
        cr_header = QHBoxLayout()
        cr_header.setContentsMargins(0, 0, 0, 0)
        cr_lbl = QLabel("CREASE ANGLE", sc)
        cr_lbl.setObjectName("sectionLabel")
        cr_header.addWidget(cr_lbl)
        cr_header.addStretch()
        self.crease_val = QLabel("Off", sc)
        self.crease_val.setObjectName("panelSubtitle")
        cr_header.addWidget(self.crease_val)
        s_layout.addLayout(cr_header)

        self.crease_slider = QSlider(Qt.Orientation.Horizontal, sc)
        self.crease_slider.setRange(0, 90)
        self.crease_slider.setValue(0)
        self.crease_slider.setToolTip("Preserve hard edges sharper than this angle (Off recommended for organic/AI meshes)")
        s_layout.addWidget(self.crease_slider)

        # Smooth iterations slider
        sm_header = QHBoxLayout()
        sm_header.setContentsMargins(0, 0, 0, 0)
        sm_lbl = QLabel("SMOOTHING PASSES", sc)
        sm_lbl.setObjectName("sectionLabel")
        sm_header.addWidget(sm_lbl)
        sm_header.addStretch()
        self.smooth_val = QLabel("2", sc)
        self.smooth_val.setObjectName("panelSubtitle")
        sm_header.addWidget(self.smooth_val)
        s_layout.addLayout(sm_header)

        self.smooth_slider = QSlider(Qt.Orientation.Horizontal, sc)
        self.smooth_slider.setRange(0, 6)
        self.smooth_slider.setValue(2)
        self.smooth_slider.setToolTip("Number of Instant Meshes vertex smoothing iterations for cleaner, more uniform quad spacing.")
        s_layout.addWidget(self.smooth_slider)

        # Checkboxes
        self.align_bounds_cb = QCheckBox("Align quad flow to open boundaries", sc)
        self.align_bounds_cb.setChecked(False)
        self.align_bounds_cb.setToolTip("Aligns Instant Meshes edge loops along open mesh borders (useful for clothing hems or open shells).")
        s_layout.addWidget(self.align_bounds_cb)

        self.auto_uv_cb = QCheckBox("Auto UV Unwrap (xatlas)", sc)
        self.auto_uv_cb.setChecked(True)
        self.auto_uv_cb.setToolTip("Automatically generates non-overlapping UV islands on the retopologized mesh using xatlas.")
        s_layout.addWidget(self.auto_uv_cb)

        self.transfer_tex_cb = QCheckBox("Transfer / Re-Bake PBR Textures", sc)
        self.transfer_tex_cb.setChecked(True)
        self.transfer_tex_cb.setToolTip("Projects Base Color, Normal, Roughness, and Metallic maps from the high-res source mesh onto the new UVs.")
        s_layout.addWidget(self.transfer_tex_cb)

        tex_row = QHBoxLayout()
        tex_row.setContentsMargins(0, 0, 0, 0)
        tex_lbl = QLabel("BAKE RESOLUTION", sc)
        tex_lbl.setObjectName("sectionLabel")
        tex_row.addWidget(tex_lbl)
        tex_row.addStretch()

        self.tex_res_dropdown = QComboBox(sc)
        self.tex_res_dropdown.addItem("2048 × 2048 (High Res)", userData=2048)
        self.tex_res_dropdown.addItem("1024 × 1024 (Fast)", userData=1024)
        self.tex_res_dropdown.addItem("512 × 512 (Draft)", userData=512)
        self.tex_res_dropdown.setToolTip("Resolution of the re-baked PBR texture maps transferred onto the retopologized mesh.")
        tex_row.addWidget(self.tex_res_dropdown)
        s_layout.addLayout(tex_row)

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
        self.run_btn = QPushButton("Retopologize Mesh", panel)
        self.run_btn.setObjectName("primaryButton")
        self.run_btn.setEnabled(False)
        self.run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.run_btn)

        # Export & Send To row
        action_row = QHBoxLayout()
        action_row.setContentsMargins(0, 0, 0, 0)
        action_row.setSpacing(8)

        self.export_btn = QPushButton("Export Mesh...", panel)
        self.export_btn.setProperty("variant", "secondary")
        self.export_btn.setEnabled(False)
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        action_row.addWidget(self.export_btn, stretch=1)

        self.send_to_btn = QPushButton("Send To ▾", panel)
        self.send_to_btn.setProperty("variant", "secondary")
        self.send_to_btn.setEnabled(False)
        self.send_to_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        action_row.addWidget(self.send_to_btn, stretch=1)

        layout.addLayout(action_row)
        return panel

    def _connect_signals(self) -> None:
        self.import_mesh_btn.clicked.connect(self._on_import_mesh)
        self.target_faces_slider.valueChanged.connect(self._on_target_slider_changed)
        self.target_faces_spin.valueChanged.connect(self._on_target_spin_changed)
        self.crease_slider.valueChanged.connect(
            lambda v: self.crease_val.setText("Off" if v == 0 else f"{v}°")
        )
        self.smooth_slider.valueChanged.connect(
            lambda v: self.smooth_val.setText(str(v))
        )
        self.auto_uv_cb.toggled.connect(self._sync_uv_controls)
        self.run_btn.clicked.connect(self._on_run_clicked)
        self.export_btn.clicked.connect(self._on_export_clicked)
        self.send_to_btn.clicked.connect(self._on_send_to_clicked)
        self.view_mode_group.idClicked.connect(self._on_view_mode_changed)

    def _on_target_slider_changed(self, slider_val: int) -> None:
        faces = slider_val * 100
        if self.target_faces_spin.value() != faces:
            self.target_faces_spin.blockSignals(True)
            self.target_faces_spin.setValue(faces)
            self.target_faces_spin.blockSignals(False)

    def _on_target_spin_changed(self, faces: int) -> None:
        clamped_slider = max(
            self.target_faces_slider.minimum(),
            min(self.target_faces_slider.maximum(), int(round(faces / 100.0))),
        )
        if self.target_faces_slider.value() != clamped_slider:
            self.target_faces_slider.blockSignals(True)
            self.target_faces_slider.setValue(clamped_slider)
            self.target_faces_slider.blockSignals(False)

    def _sync_uv_controls(self, checked: bool) -> None:
        self.transfer_tex_cb.setEnabled(checked)
        self.tex_res_dropdown.setEnabled(checked and self.transfer_tex_cb.isChecked())

    # ── Cross-workspace mesh reception ────────────────────────────────

    def receive_mesh(self, mesh_path: Path, label: str = "Sent 3D Mesh") -> None:
        self._load_mesh_file(Path(mesh_path), display_label=label)

    def _on_import_mesh(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import 3D Mesh for Retopology",
            "",
            "3D Meshes (*.fbx *.glb *.gltf *.obj *.ply *.stl);;All Files (*.*)",
        )
        if file_path:
            self._load_mesh_file(Path(file_path))

    def _load_mesh_file(self, path: Path, display_label: str | None = None) -> None:
        try:
            info = load_source_mesh_info(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Mesh Load Error", f"Could not load {path.name}:\n{exc}")
            return

        self._source_info = info
        self._last_result = None
        self.run_btn.setEnabled(True)
        self.export_btn.setEnabled(False)
        self.send_to_btn.setEnabled(False)
        self.btn_view_retopo.setEnabled(False)
        self.btn_view_original.setChecked(True)

        title = display_label or path.name
        self.source_name_lbl.setText(title)
        tex_desc = (
            f"PBR maps: {', '.join(info.pbr_maps.keys())}"
            if info.pbr_maps
            else ("Vertex colors" if info.vertex_colors is not None else "No textures")
        )
        self.source_meta_lbl.setText(
            f"{len(info.vertices):,} verts • {len(info.faces):,} tris • {tex_desc}"
        )
        self.stats_badge.setText(f"Original: {len(info.faces):,} tris ({len(info.vertices):,} verts)")

        self._display_source_in_viewport(info)
        self._set_status(f"Loaded {path.name}")

    @staticmethod
    def _pack_metallic_roughness(pbr_maps: dict) -> object:
        from PIL import Image

        if "roughness" not in pbr_maps and "metallic" not in pbr_maps:
            return None
        ref = pbr_maps.get("roughness") or pbr_maps.get("metallic")
        sz = ref.size
        r_ch = Image.new("L", sz, 255)
        g_ch = pbr_maps["roughness"].convert("L").resize(sz) if "roughness" in pbr_maps else Image.new("L", sz, 200)
        b_ch = pbr_maps["metallic"].convert("L").resize(sz) if "metallic" in pbr_maps else Image.new("L", sz, 0)
        return Image.merge("RGB", (r_ch, g_ch, b_ch))

    def _display_source_in_viewport(self, info: SourceMeshInfo) -> None:
        self.viewport_3d.set_geometry(
            info.vertices,
            info.vertex_colors,
            info.normals,
            info.faces,
            uvs=info.uvs,
            texture_image=info.pbr_maps.get("base_color"),
            metallic_roughness_image=self._pack_metallic_roughness(info.pbr_maps),
            normal_image=info.pbr_maps.get("normal"),
        )

    def _display_result_in_viewport(self, res: RetopoResult) -> None:
        self.viewport_3d.set_geometry(
            res.vertices,
            None,
            res.normals,
            res.faces,
            uvs=res.uvs,
            texture_image=res.pbr_maps.get("base_color"),
            metallic_roughness_image=self._pack_metallic_roughness(res.pbr_maps),
            normal_image=res.pbr_maps.get("normal"),
            wireframe_edges=res.quad_edges,
        )

    def _on_view_mode_changed(self, mode_id: int) -> None:
        if mode_id == 0 and self._source_info is not None:
            self._display_source_in_viewport(self._source_info)
        elif mode_id == 1 and self._last_result is not None:
            self._display_result_in_viewport(self._last_result)

    # ── Execution ─────────────────────────────────────────────────────

    def _set_busy(self, busy: bool) -> None:
        self.run_btn.setEnabled((not busy) and (self._source_info is not None))
        self.import_mesh_btn.setEnabled(not busy)
        self.method_dropdown.setEnabled(not busy)
        self.export_btn.setEnabled((not busy) and (self._last_result is not None))
        self.send_to_btn.setEnabled((not busy) and (self._last_result is not None))
        self.run_btn.setText("Retopologizing..." if busy else "Retopologize Mesh")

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

    def _on_run_clicked(self) -> None:
        if self._source_info is None:
            return
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        req = RetopoRequest(
            mesh_path=self._source_info.path,
            method=str(self.method_dropdown.currentData() or "instant_quad_dominant"),
            target_faces=self.target_faces_spin.value(),
            crease_angle=float(self.crease_slider.value()),
            smooth_iterations=self.smooth_slider.value(),
            align_to_boundaries=self.align_bounds_cb.isChecked(),
            auto_uv=self.auto_uv_cb.isChecked(),
            transfer_textures=self.transfer_tex_cb.isChecked() and self.auto_uv_cb.isChecked(),
            texture_size=int(self.tex_res_dropdown.currentData() or 1024),
        )

        self._set_busy(True)
        self._set_status("Starting auto-retopology...")
        self._on_progress_changed(0, 5, "Starting...")

        thread = QThread(self)
        worker = RetopoWorker(req)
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

    def _on_result_ready(self, result: RetopoResult) -> None:
        self._last_result = result
        self.btn_view_retopo.setEnabled(True)
        self.btn_view_retopo.setChecked(True)
        self.export_btn.setEnabled(True)
        self.send_to_btn.setEnabled(True)

        self._display_result_in_viewport(result)

        reduction = (
            100.0 * (1.0 - (len(result.faces) / max(1, result.input_faces)))
            if result.input_faces > 0
            else 0.0
        )
        face_word = "quads" if result.is_quad_mesh else "tris"
        self.stats_badge.setText(
            f"{result.input_faces:,} → {result.output_faces:,} {face_word} "
            f"({reduction:+.1f}%) • {result.elapsed_sec:.1f}s"
        )
        self._set_status(f"Retopo complete ({result.output_faces:,} {face_word} in {result.elapsed_sec:.1f}s)")

    def _on_error(self, message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_percent_label.setText("")
        if message == CANCELLED_SENTINEL:
            self._set_status("Cancelled")
            return
        self._set_status("Retopo failed")
        QMessageBox.critical(self, "Retopo Error", message)

    def _on_thread_finished(self) -> None:
        self._worker_thread = None
        self._worker = None
        self._set_busy(False)

    # ── Export & Send To ──────────────────────────────────────────────

    def _on_export_clicked(self) -> None:
        if self._last_result is None:
            return
        from airtestry.backends.retopo.retopo_engine import RETOPO_OUTPUTS_DIR

        RETOPO_OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        default_name = f"{self._last_result.source_stem}_retopo.fbx"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Retopologized Mesh",
            str(RETOPO_OUTPUTS_DIR / default_name),
            "Autodesk FBX (*.fbx);;glTF Binary (*.glb);;Wavefront OBJ (*.obj)",
        )
        if not out_path:
            return
        try:
            saved = export_retopo_mesh(self._last_result, Path(out_path))
            self._last_result.output_glb_path = saved if saved.suffix.lower() == ".glb" else self._last_result.output_glb_path
            self._set_status(f"Exported {saved.name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export Error", str(exc))

    def _on_send_to_clicked(self) -> None:
        if self._last_result is None:
            return
        top_window = self.window()
        if not hasattr(top_window, "get_mesh_target_workspaces"):
            return
        targets = top_window.get_mesh_target_workspaces(exclude_tab_id=self.tab_id)
        if not targets:
            QMessageBox.information(self, "No Target", "No other 3D mesh workspaces available.")
            return
        menu = QMenu(self)
        actions = {}
        for tab_id, title in targets:
            act = menu.addAction(f"Send to {title}")
            actions[act] = tab_id
        chosen = menu.exec(self.send_to_btn.mapToGlobal(self.send_to_btn.rect().bottomLeft()))
        if chosen in actions:
            import tempfile

            send_path = self._last_result.output_glb_path
            if send_path is None or not send_path.is_file():
                tmp_dir = Path(tempfile.gettempdir()) / "airtestry_retopo"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                send_path = export_retopo_mesh(
                    self._last_result,
                    tmp_dir / f"{self._last_result.source_stem}_retopo.glb",
                )
            top_window.send_mesh_to_workspace(
                actions[chosen],
                send_path,
                label=f"{self._last_result.source_stem}_retopo.glb",
            )

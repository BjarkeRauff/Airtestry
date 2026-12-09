"""Unified 3D Gen workspace tab — supports both TRELLIS.2 (360° assets) and MoGe-2 (depth/normals)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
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
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from airtestry.backends.geometry import (
    BaseGeometryModel,
    GeometryRegistry,
    GeometryRequest,
    GeometryResult,
)
from airtestry.backends.geometry.chord_pbr import (
    build_pbr_preview_bundle,
    list_custom_preview_meshes,
    make_seamless_pbr_maps,
)
from airtestry.core.paths import OUTPUTS_DIR, PREVIEW_MESHES_DIR
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.ui.model_availability import sync_model_dropdown
from airtestry.ui.widgets.image_viewport import ImageViewer
from airtestry.ui.widgets.viewport_3d import Viewport3D
from airtestry.workspaces.image_gen.worker import pil_to_qimage
from airtestry.workspaces.three_d_gen.worker import ThreeDGenWorker

TEXTURE_SIZES: tuple[tuple[str, int], ...] = (
    ("512 px (Fast / Lightweight)", 512),
    ("1024 px (Balanced)", 1024),
    ("2048 px (High Detail)", 2048),
    ("4096 px (Hero 4K)", 4096),
)

DECIMATION_PRESETS: tuple[tuple[str, int], ...] = (
    ("10k tris (Low-Poly / Game)", 10_000),
    ("25k tris (Game Prop)", 25_000),
    ("50k tris (Balanced)", 50_000),
    ("100k tris (High Detail)", 100_000),
    ("200k tris (Hero / Sculpt)", 200_000),
)

PBR_MAP_RESOLUTIONS: tuple[tuple[str, int], ...] = (
    ("Original Image Size", 0),
    ("512 × 512 px", 512),
    ("1024 × 1024 px (Native)", 1024),
    ("2048 × 2048 px", 2048),
)


@WorkspaceRegistry.register
class ThreeDGenWorkspaceTab(BaseWorkspaceTab):
    """Unified 3D Gen workspace supporting 360° asset generation (TRELLIS.2) and 2.5D depth/normals (MoGe-2)."""

    tab_id = "three_d_gen"
    tab_title = "3D Gen"
    tab_order = 30
    tab_description = "Generate 360° 3D assets (TRELLIS.2) or estimate metric depth, normals & relief meshes (MoGe-2)."
    accepts_image_input = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_model: BaseGeometryModel | None = None
        self._worker_thread: QThread | None = None
        self._worker: ThreeDGenWorker | None = None
        self._source_image: Image.Image | None = None
        self._last_result: GeometryResult | None = None
        self._current_stage_label: str = ""
        self._trellis_pipeline_type: str = "512"
        self._pbr_preview_shape: str = "sphere"
        self._pbr_uv_repeat: float = 1.0
        self._raw_pbr_maps: dict[str, Image.Image] | None = None
        self._pbr_pixmap_cache: dict[str, QPixmap] = {}
        self._seam_debounce_timer = QTimer(self)
        self._seam_debounce_timer.setSingleShot(True)
        self._seam_debounce_timer.setInterval(90)
        self._seam_debounce_timer.timeout.connect(lambda: self._refresh_pbr_preview(preserve_camera=True))

        self._build_ui()
        self._populate_models()
        self._populate_custom_preview_meshes()
        self._connect_signals()
        self._sync_model_specific_ui()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(2)
        splitter.setChildrenCollapsible(False)

        control_panel = self._build_control_panel()
        splitter.addWidget(control_panel)

        # Right stacked viewport: 3D View / Depth Map / Normal Map / PBR Map Inspector
        self.view_stack = QStackedWidget(self)
        self.viewport_3d = Viewport3D(self)
        self.depth_viewer = ImageViewer(self)
        self.normal_viewer = ImageViewer(self)
        self.pbr_map_viewer = ImageViewer(self)

        self.view_stack.addWidget(self.viewport_3d)     # index 0
        self.view_stack.addWidget(self.depth_viewer)    # index 1
        self.view_stack.addWidget(self.normal_viewer)   # index 2
        self.view_stack.addWidget(self.pbr_map_viewer)  # index 3

        splitter.addWidget(self.view_stack)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([350, 1010])

        root_layout.addWidget(splitter)

    def _build_control_panel(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("controlPanel")
        panel.setMinimumWidth(280)
        panel.setMaximumWidth(520)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        # Pinned Header
        header_block = QVBoxLayout()
        header_block.setSpacing(4)

        title = QLabel("3D Generation", panel)
        title.setObjectName("panelTitle")
        header_block.addWidget(title)

        subtitle = QLabel("360° textured assets, depth & surface normals", panel)
        subtitle.setObjectName("panelSubtitle")
        header_block.addWidget(subtitle)

        layout.addLayout(header_block)

        divider = QFrame(panel)
        divider.setObjectName("panelDivider")
        layout.addWidget(divider)

        # Scrollable middle settings area (shows scrollbar only when window is compact)
        scroll = QScrollArea(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        scroll_content = QWidget(scroll)
        scroll_content.setStyleSheet("background: transparent;")
        s_layout = QVBoxLayout(scroll_content)
        s_layout.setContentsMargins(0, 2, 4, 2)
        s_layout.setSpacing(12)

        # Model section
        model_label = QLabel("MODEL", scroll_content)
        model_label.setObjectName("sectionLabel")
        s_layout.addWidget(model_label)

        self.model_dropdown = QComboBox(scroll_content)
        self.model_dropdown.setObjectName("modelDropdown")
        self.model_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.model_dropdown.setToolTip("Select the 3D generation backend (TRELLIS.2 360° Asset, MoGe-2 Depth/Mesh, or Ubisoft CHORD PBR).")
        s_layout.addWidget(self.model_dropdown)

        self.model_status_label = QLabel("", scroll_content)
        self.model_status_label.setObjectName("panelSubtitle")
        self.model_status_label.setWordWrap(True)
        s_layout.addWidget(self.model_status_label)

        # Source image section
        source_label = QLabel("SOURCE IMAGE", scroll_content)
        source_label.setObjectName("sectionLabel")
        s_layout.addWidget(source_label)

        self.load_image_button = QPushButton("Load Image...", scroll_content)
        self.load_image_button.setProperty("variant", "secondary")
        self.load_image_button.setCursor(Qt.CursorShape.PointingHandCursor)
        s_layout.addWidget(self.load_image_button)

        self.source_info_label = QLabel("No image loaded (or use 'Send to' / drag & drop)", scroll_content)
        self.source_info_label.setObjectName("panelSubtitle")
        self.source_info_label.setWordWrap(True)
        s_layout.addWidget(self.source_info_label)

        self.source_thumb = QLabel(scroll_content)
        self.source_thumb.setFixedHeight(108)
        self.source_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.source_thumb.setStyleSheet(
            "background-color: #15171B; border: 1px solid #2D313B; border-radius: 6px; color: #6B7280;"
        )
        self.source_thumb.setText("Input Preview")
        s_layout.addWidget(self.source_thumb)

        # --- Model-specific controls: TRELLIS.2 ---
        self.trellis_options_widget = QWidget(scroll_content)
        self.trellis_options_widget.setStyleSheet("background: transparent;")
        t_layout = QVBoxLayout(self.trellis_options_widget)
        t_layout.setContentsMargins(0, 0, 0, 0)
        t_layout.setSpacing(10)

        res_label = QLabel("VOXEL RESOLUTION", self.trellis_options_widget)
        res_label.setObjectName("sectionLabel")
        t_layout.addWidget(res_label)

        res_row = QHBoxLayout()
        res_row.setContentsMargins(0, 0, 0, 0)
        res_row.setSpacing(8)

        self.trellis_res_group = QButtonGroup(self)
        self.trellis_res_group.setExclusive(True)
        self.trellis_res_buttons: dict[str, QPushButton] = {}

        self._trellis_res_order: tuple[str, ...] = ("512", "1024_cascade", "1536_cascade")
        for idx, (ptype, label) in enumerate(
            (("512", "512³"), ("1024_cascade", "1024³"), ("1536_cascade", "1536³"))
        ):
            btn = QPushButton(label, self.trellis_options_widget)
            btn.setProperty("variant", "scaleOption")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if ptype == self._trellis_pipeline_type:
                btn.setChecked(True)
            self.trellis_res_group.addButton(btn, idx)
            self.trellis_res_buttons[ptype] = btn
            res_row.addWidget(btn)

        t_layout.addLayout(res_row)

        self.rembg_checkbox = QCheckBox("Auto-remove background (rembg)", self.trellis_options_widget)
        self.rembg_checkbox.setChecked(True)
        self.rembg_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.rembg_checkbox.setToolTip("Automatically cuts out the subject from its background before 3D generation. Uncheck if your image is already a clean RGBA cutout.")
        t_layout.addWidget(self.rembg_checkbox)

        self.texture_checkbox = QCheckBox("Bake PBR textures (GLB)", self.trellis_options_widget)
        self.texture_checkbox.setChecked(True)
        self.texture_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.texture_checkbox.setToolTip("Bakes Base Color, Roughness, and Metallic PBR textures onto the mesh. Uncheck for fast geometry-only clay output.")
        t_layout.addWidget(self.texture_checkbox)

        self.ultratex_checkbox = QCheckBox("Enhance Texture with UltraTex (2K PBR)", self.trellis_options_widget)
        self.ultratex_checkbox.setChecked(False)
        self.ultratex_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ultratex_checkbox.setToolTip(
            "Runs UltraTex 2K multi-view diffusion after TRELLIS.2 to bake sharper PBR textures "
            "(requires UltraTex weights in Models -> 3D GEN; 8 GB low-VRAM offloaded)."
        )
        t_layout.addWidget(self.ultratex_checkbox)

        mesh_mode_label = QLabel("MESH EXTRACTION", self.trellis_options_widget)
        mesh_mode_label.setObjectName("sectionLabel")
        t_layout.addWidget(mesh_mode_label)

        self.trellis_mesh_mode_dropdown = QComboBox(self.trellis_options_widget)
        self.trellis_mesh_mode_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.trellis_mesh_mode_dropdown.addItem(
            "Watertight + Visibility Cull (No Inner Wall)", userData="watertight_cull"
        )
        self.trellis_mesh_mode_dropdown.addItem(
            "Watertight (Dual Contouring)", userData="watertight"
        )
        self.trellis_mesh_mode_dropdown.addItem(
            "Single-Wall Exterior (remesh=False + Hole Fill)", userData="single_wall"
        )
        self.trellis_mesh_mode_dropdown.addItem(
            "Raw Mesh (remesh=False, Untouched)", userData="raw_no_remesh"
        )
        self.trellis_mesh_mode_dropdown.setToolTip(
            "Watertight + Visibility Cull (Default): DC + GPU Fibonacci-sphere ray-cast to strip welded inner walls & seal pinholes.\n"
            "Watertight: hole-free Dual Contouring (strips disconnected inner shells).\n"
            "Single-Wall Exterior: remesh=False direct FDG surface with pinhole fill (no double walls).\n"
            "Raw Mesh: pure remesh=False with no remeshing or hole-fill hooks (fastest, untouched)."
        )
        t_layout.addWidget(self.trellis_mesh_mode_dropdown)

        self.trellis_cull_res_widget = QWidget(self.trellis_options_widget)
        self.trellis_cull_res_widget.setStyleSheet("background: transparent;")
        cull_res_layout = QVBoxLayout(self.trellis_cull_res_widget)
        cull_res_layout.setContentsMargins(0, 0, 0, 0)
        cull_res_layout.setSpacing(6)

        cull_res_label = QLabel("VISIBILITY RAYS", self.trellis_cull_res_widget)
        cull_res_label.setObjectName("sectionLabel")
        cull_res_layout.addWidget(cull_res_label)

        self.trellis_cull_res_dropdown = QComboBox(self.trellis_cull_res_widget)
        self.trellis_cull_res_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.trellis_cull_res_dropdown.addItem("26 Rays (Fast)", userData=26)
        self.trellis_cull_res_dropdown.addItem("48 Rays (Balanced)", userData=48)
        self.trellis_cull_res_dropdown.addItem("64 Rays (Fine — deep crevices)", userData=64)
        self.trellis_cull_res_dropdown.addItem("96 Rays (Ultra Fine)", userData=96)
        self.trellis_cull_res_dropdown.setCurrentIndex(1)  # 48 rays default
        self.trellis_cull_res_dropdown.setToolTip(
            "GPU ray-cast directions per triangle to detect buried inner-shell faces. "
            "Higher ray counts preserve deep crevices (armpits, folds) while stripping welded inner walls."
        )
        cull_res_layout.addWidget(self.trellis_cull_res_dropdown)

        self.trellis_cull_res_widget.setVisible(
            self.trellis_mesh_mode_dropdown.currentData() == "watertight_cull"
        )
        t_layout.addWidget(self.trellis_cull_res_widget)

        self.trellis_mesh_mode_dropdown.currentIndexChanged.connect(
            lambda _idx: self.trellis_cull_res_widget.setVisible(
                self.trellis_mesh_mode_dropdown.currentData() == "watertight_cull"
            )
        )

        tex_size_label = QLabel("TEXTURE RESOLUTION", self.trellis_options_widget)
        tex_size_label.setObjectName("sectionLabel")
        t_layout.addWidget(tex_size_label)

        self.texture_size_dropdown = QComboBox(self.trellis_options_widget)
        self.texture_size_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        for text, size in TEXTURE_SIZES:
            self.texture_size_dropdown.addItem(text, userData=size)
        self.texture_size_dropdown.setCurrentIndex(1)  # 1024 px default
        self.texture_size_dropdown.setToolTip("Resolution of the baked PBR texture atlas (Base Color & Metallic-Roughness). Higher resolutions give sharper textures.")
        t_layout.addWidget(self.texture_size_dropdown)

        decim_label = QLabel("MESH DECIMATION", self.trellis_options_widget)
        decim_label.setObjectName("sectionLabel")
        t_layout.addWidget(decim_label)

        self.decimation_dropdown = QComboBox(self.trellis_options_widget)
        self.decimation_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        for text, tris in DECIMATION_PRESETS:
            self.decimation_dropdown.addItem(text, userData=tris)
        self.decimation_dropdown.setCurrentIndex(2)  # 50k tris default
        self.decimation_dropdown.setToolTip("Target triangle count after TRELLIS.2 mesh extraction. Lower counts are lighter; higher counts preserve finer sculpted detail.")
        t_layout.addWidget(self.decimation_dropdown)

        s_layout.addWidget(self.trellis_options_widget)

        # --- Model-specific controls: MoGe-2 ---
        self.moge_options_widget = QWidget(scroll_content)
        self.moge_options_widget.setStyleSheet("background: transparent;")
        m_layout = QVBoxLayout(self.moge_options_widget)
        m_layout.setContentsMargins(0, 0, 0, 0)
        m_layout.setSpacing(10)

        view_label = QLabel("VIEW MODE", self.moge_options_widget)
        view_label.setObjectName("sectionLabel")
        m_layout.addWidget(view_label)

        view_row = QHBoxLayout()
        view_row.setContentsMargins(0, 0, 0, 0)
        view_row.setSpacing(8)

        self.view_group = QButtonGroup(self)
        self.view_group.setExclusive(True)
        self.view_buttons: dict[int, QPushButton] = {}

        for idx, text in ((0, "3D View"), (1, "Depth"), (2, "Normals")):
            btn = QPushButton(text, self.moge_options_widget)
            btn.setProperty("variant", "scaleOption")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if idx == 0:
                btn.setChecked(True)
            self.view_group.addButton(btn, idx)
            self.view_buttons[idx] = btn
            view_row.addWidget(btn)

        m_layout.addLayout(view_row)

        cleanup_lbl = QLabel("MESH CLEANUP & HOLE PATCHING", self.moge_options_widget)
        cleanup_lbl.setObjectName("sectionLabel")
        m_layout.addWidget(cleanup_lbl)

        self.moge_edge_snap_cb = QCheckBox("Edge Snap (crisp fg/bg silhouettes)", self.moge_options_widget)
        self.moge_edge_snap_cb.setChecked(True)
        self.moge_edge_snap_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self.moge_edge_snap_cb.setToolTip(
            "Snaps blurred silhouette depth ramps to their nearest plateau depth to prevent floating thin-sheet artifacts."
        )
        m_layout.addWidget(self.moge_edge_snap_cb)

        self.moge_backfill_cb = QCheckBox("Occlusion Backfill (patch holes && extend edges)", self.moge_options_widget)
        self.moge_backfill_cb.setChecked(True)
        self.moge_backfill_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self.moge_backfill_cb.setToolTip(
            "Extends far-side background surfaces slightly behind foreground silhouettes so orbiting reveals fewer gaps."
        )
        m_layout.addWidget(self.moge_backfill_cb)

        self.moge_fill_sky_cb = QCheckBox("Fill Sky / Masked Backdrop", self.moge_options_widget)
        self.moge_fill_sky_cb.setChecked(False)
        self.moge_fill_sky_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self.moge_fill_sky_cb.setToolTip(
            "Fills sky / masked-out background pixels with a distant backdrop plane instead of leaving open cutouts."
        )
        m_layout.addWidget(self.moge_fill_sky_cb)

        export_row = QHBoxLayout()
        export_row.setContentsMargins(0, 0, 0, 0)
        export_row.setSpacing(8)

        self.save_depth_btn = QPushButton("Save Depth...", self.moge_options_widget)
        self.save_depth_btn.setProperty("variant", "secondary")
        self.save_depth_btn.setEnabled(False)
        self.save_depth_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        export_row.addWidget(self.save_depth_btn)

        self.save_normal_btn = QPushButton("Save Normals...", self.moge_options_widget)
        self.save_normal_btn.setProperty("variant", "secondary")
        self.save_normal_btn.setEnabled(False)
        self.save_normal_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        export_row.addWidget(self.save_normal_btn)

        m_layout.addLayout(export_row)
        s_layout.addWidget(self.moge_options_widget)

        # --- Model-specific controls: Ubisoft CHORD (Image -> PBR) ---
        self.chord_options_widget = QWidget(scroll_content)
        self.chord_options_widget.setStyleSheet("background: transparent;")
        c_layout = QVBoxLayout(self.chord_options_widget)
        c_layout.setContentsMargins(0, 0, 0, 0)
        c_layout.setSpacing(10)

        shape_label = QLabel("3D MATERIAL PREVIEW MESH", self.chord_options_widget)
        shape_label.setObjectName("sectionLabel")
        c_layout.addWidget(shape_label)

        shape_row = QHBoxLayout()
        shape_row.setContentsMargins(0, 0, 0, 0)
        shape_row.setSpacing(8)
        self.pbr_shape_group = QButtonGroup(self)
        self.pbr_shape_group.setExclusive(True)
        self._pbr_shape_order: tuple[str, ...] = ("sphere", "plane", "cube", "other")
        for idx, (shape_key, label) in enumerate(
            (("sphere", "Sphere"), ("plane", "Plane"), ("cube", "Cube"), ("other", "Other"))
        ):
            btn = QPushButton(label, self.chord_options_widget)
            btn.setProperty("variant", "scaleOption")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if shape_key == self._pbr_preview_shape:
                btn.setChecked(True)
            self.pbr_shape_group.addButton(btn, idx)
            shape_row.addWidget(btn)
        c_layout.addLayout(shape_row)

        # Custom 3D preview mesh picker (visible when "Other" is selected)
        self.pbr_custom_mesh_container = QWidget(self.chord_options_widget)
        self.pbr_custom_mesh_container.setStyleSheet("background: transparent;")
        cm_layout = QHBoxLayout(self.pbr_custom_mesh_container)
        cm_layout.setContentsMargins(0, 2, 0, 2)
        cm_layout.setSpacing(6)

        self.pbr_custom_mesh_dropdown = QComboBox(self.pbr_custom_mesh_container)
        self.pbr_custom_mesh_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pbr_custom_mesh_dropdown.setToolTip(
            "Select any .glb / .gltf / .obj / .ply / .stl model from assets/preview_meshes/."
        )
        cm_layout.addWidget(self.pbr_custom_mesh_dropdown, stretch=1)

        self.pbr_custom_mesh_add_btn = QPushButton("+", self.pbr_custom_mesh_container)
        self.pbr_custom_mesh_add_btn.setProperty("variant", "secondary")
        self.pbr_custom_mesh_add_btn.setFixedWidth(28)
        self.pbr_custom_mesh_add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pbr_custom_mesh_add_btn.setToolTip("Import a 3D mesh into assets/preview_meshes/")
        cm_layout.addWidget(self.pbr_custom_mesh_add_btn)

        self.pbr_custom_mesh_refresh_btn = QPushButton("↻", self.pbr_custom_mesh_container)
        self.pbr_custom_mesh_refresh_btn.setProperty("variant", "secondary")
        self.pbr_custom_mesh_refresh_btn.setFixedWidth(28)
        self.pbr_custom_mesh_refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pbr_custom_mesh_refresh_btn.setToolTip("Refresh custom meshes from assets/preview_meshes/")
        cm_layout.addWidget(self.pbr_custom_mesh_refresh_btn)

        self.pbr_custom_mesh_container.hide()
        c_layout.addWidget(self.pbr_custom_mesh_container)

        seamless_label = QLabel("SEAMLESS TILING", self.chord_options_widget)
        seamless_label.setObjectName("sectionLabel")
        c_layout.addWidget(seamless_label)

        self.pbr_seamless_dropdown = QComboBox(self.chord_options_widget)
        self.pbr_seamless_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.pbr_seamless_dropdown.addItem("Off (Original)", userData="off")
        self.pbr_seamless_dropdown.addItem("Edge Flow (Blend Seams)", userData="edge_flow")
        self.pbr_seamless_dropdown.addItem("Mirror Tile (Continuous 2×2)", userData="mirror")
        self.pbr_seamless_dropdown.setToolTip(
            "Edge Flow blends opposite borders smoothly into each other while keeping the center crisp; "
            "Mirror Tile mirrors quadrants with physically flipped normals for zero ghosting."
        )
        c_layout.addWidget(self.pbr_seamless_dropdown)

        # Seam Blend Width slider (visible when Edge Flow is selected)
        self.pbr_seam_width_container = QWidget(self.chord_options_widget)
        self.pbr_seam_width_container.setStyleSheet("background: transparent;")
        sw_layout = QVBoxLayout(self.pbr_seam_width_container)
        sw_layout.setContentsMargins(0, 2, 0, 2)
        sw_layout.setSpacing(4)

        sw_header = QHBoxLayout()
        sw_header.setContentsMargins(0, 0, 0, 0)
        sw_lbl = QLabel("SEAM BLEND WIDTH", self.pbr_seam_width_container)
        sw_lbl.setObjectName("sectionLabel")
        sw_header.addWidget(sw_lbl)
        sw_header.addStretch()
        self.pbr_seam_width_val = QLabel("22%", self.pbr_seam_width_container)
        self.pbr_seam_width_val.setObjectName("panelSubtitle")
        sw_header.addWidget(self.pbr_seam_width_val)
        sw_layout.addLayout(sw_header)

        self.pbr_seam_width_slider = QSlider(Qt.Orientation.Horizontal, self.pbr_seam_width_container)
        self.pbr_seam_width_slider.setRange(5, 45)
        self.pbr_seam_width_slider.setValue(22)
        self.pbr_seam_width_slider.setToolTip(
            "Controls how far inward from each border the Edge Flow seam cross-fade extends (5% = tight, 45% = wide)."
        )
        sw_layout.addWidget(self.pbr_seam_width_slider)
        self.pbr_seam_width_container.hide()
        c_layout.addWidget(self.pbr_seam_width_container)

        tile_row = QHBoxLayout()
        tile_row.setContentsMargins(0, 0, 0, 0)
        tile_row.setSpacing(8)
        tile_lbl = QLabel("UV TILING", self.chord_options_widget)
        tile_lbl.setObjectName("sectionLabel")
        tile_row.addWidget(tile_lbl)
        tile_row.addStretch()

        self.pbr_uv_group = QButtonGroup(self)
        self.pbr_uv_group.setExclusive(True)
        self._pbr_uv_order: tuple[float, ...] = (1.0, 2.0, 4.0)
        for idx, (rep, label) in enumerate(((1.0, "1×"), (2.0, "2×"), (4.0, "4×"))):
            btn = QPushButton(label, self.chord_options_widget)
            btn.setProperty("variant", "scaleOption")
            btn.setCheckable(True)
            btn.setFixedWidth(44)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if idx == 0:
                btn.setChecked(True)
            self.pbr_uv_group.addButton(btn, idx)
            tile_row.addWidget(btn)
        c_layout.addLayout(tile_row)

        parallax_header = QHBoxLayout()
        parallax_header.setContentsMargins(0, 0, 0, 0)
        parallax_lbl = QLabel("PARALLAX DEPTH (HEIGHT)", self.chord_options_widget)
        parallax_lbl.setObjectName("sectionLabel")
        parallax_header.addWidget(parallax_lbl)
        parallax_header.addStretch()
        self.pbr_parallax_val = QLabel("35%", self.chord_options_widget)
        self.pbr_parallax_val.setObjectName("panelSubtitle")
        parallax_header.addWidget(self.pbr_parallax_val)
        c_layout.addLayout(parallax_header)

        self.pbr_parallax_slider = QSlider(Qt.Orientation.Horizontal, self.chord_options_widget)
        self.pbr_parallax_slider.setRange(0, 100)
        self.pbr_parallax_slider.setValue(35)
        self.pbr_parallax_slider.setToolTip(
            "Parallax Occlusion Mapping depth using the generated Height map (0% = off, 100% = deep relief)."
        )
        c_layout.addWidget(self.pbr_parallax_slider)

        pbr_res_label = QLabel("OUTPUT MAP RESOLUTION", self.chord_options_widget)
        pbr_res_label.setObjectName("sectionLabel")
        c_layout.addWidget(pbr_res_label)

        self.pbr_res_dropdown = QComboBox(self.chord_options_widget)
        self.pbr_res_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        for text, res in PBR_MAP_RESOLUTIONS:
            self.pbr_res_dropdown.addItem(text, userData=res)
        self.pbr_res_dropdown.setCurrentIndex(2)  # 1024x1024 native default
        self.pbr_res_dropdown.setToolTip("Output pixel resolution for all generated CHORD PBR maps (Base Color, Normal, Roughness, Metalness, Height).")
        c_layout.addWidget(self.pbr_res_dropdown)

        pbr_view_label = QLabel("INSPECT MAP", self.chord_options_widget)
        pbr_view_label.setObjectName("sectionLabel")
        c_layout.addWidget(pbr_view_label)

        self.pbr_view_group = QButtonGroup(self)
        self.pbr_view_group.setExclusive(True)
        self._pbr_view_keys: tuple[str, ...] = ("3d", "basecolor", "normal", "roughness", "metalness", "height")
        self.pbr_view_buttons: dict[str, QPushButton] = {}

        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(6)
        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(6)

        for idx, (key, label) in enumerate(
            (
                ("3d", "3D PBR"),
                ("basecolor", "Albedo"),
                ("normal", "Normal"),
                ("roughness", "Rough"),
                ("metalness", "Metal"),
                ("height", "Height"),
            )
        ):
            btn = QPushButton(label, self.chord_options_widget)
            btn.setProperty("variant", "scaleOption")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if idx == 0:
                btn.setChecked(True)
            self.pbr_view_group.addButton(btn, idx)
            self.pbr_view_buttons[key] = btn
            (row1 if idx < 3 else row2).addWidget(btn)

        c_layout.addLayout(row1)
        c_layout.addLayout(row2)

        self.export_pbr_btn = QPushButton("Export All PBR Maps...", self.chord_options_widget)
        self.export_pbr_btn.setProperty("variant", "secondary")
        self.export_pbr_btn.setEnabled(False)
        self.export_pbr_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        c_layout.addWidget(self.export_pbr_btn)

        s_layout.addWidget(self.chord_options_widget)
        s_layout.addStretch(1)

        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, stretch=1)

        # Progress bar container
        self._progress_container = QWidget(panel)
        self._progress_container.setStyleSheet("background: transparent;")
        prog_layout = QVBoxLayout(self._progress_container)
        prog_layout.setContentsMargins(0, 2, 0, 2)
        prog_layout.setSpacing(6)

        prog_header = QHBoxLayout()
        prog_header.setContentsMargins(0, 0, 0, 0)
        prog_header.setSpacing(8)

        self.run_status_label = QLabel("", self._progress_container)
        self.run_status_label.setObjectName("panelSubtitle")
        prog_header.addWidget(self.run_status_label, stretch=1)

        self.progress_percent_label = QLabel("", self._progress_container)
        self.progress_percent_label.setObjectName("progressPercentLabel")
        self.progress_percent_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        prog_header.addWidget(self.progress_percent_label)

        prog_layout.addLayout(prog_header)

        self.progress_bar = QProgressBar(self._progress_container)
        self.progress_bar.setObjectName("actionProgressBar")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_layout.addWidget(self.progress_bar)

        self._progress_container.hide()
        layout.addWidget(self._progress_container)

        # Primary CTA button
        self.generate_button = QPushButton("Generate 3D Asset", panel)
        self.generate_button.setObjectName("primaryButton")
        self.generate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.generate_button)

        self.send_mesh_btn = QPushButton("Send 3D Mesh To ▾", panel)
        self.send_mesh_btn.setProperty("variant", "secondary")
        self.send_mesh_btn.setEnabled(False)
        self.send_mesh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_mesh_btn.setToolTip("Send the generated 3D mesh to Retopo or UniRig")
        layout.addWidget(self.send_mesh_btn)

        return panel

    def _populate_models(self) -> None:
        sync_model_dropdown(self.model_dropdown, GeometryRegistry.get_models())
        self._update_model_status_hint()
        self._refresh_ultratex_availability()

    def on_activated(self) -> None:
        if self._worker_thread is None or not self._worker_thread.isRunning():
            self._populate_models()
            self._on_model_changed()

    def _connect_signals(self) -> None:
        self.model_dropdown.currentIndexChanged.connect(self._on_model_changed)
        self.load_image_button.clicked.connect(lambda _checked=False: self._on_load_image_clicked())
        self.view_group.idClicked.connect(self.view_stack.setCurrentIndex)
        self.trellis_res_group.idClicked.connect(self._on_trellis_res_selected)
        self.pbr_shape_group.idClicked.connect(self._on_pbr_shape_selected)
        self.pbr_custom_mesh_dropdown.currentIndexChanged.connect(
            lambda _i=0: self._refresh_pbr_preview(preserve_camera=False)
            if self._pbr_preview_shape == "other"
            else None
        )
        self.pbr_custom_mesh_add_btn.clicked.connect(lambda _c=False: self._on_import_custom_mesh_clicked())
        self.pbr_custom_mesh_refresh_btn.clicked.connect(
            lambda _c=False: self._populate_custom_preview_meshes(keep_selection=True)
        )
        self.pbr_uv_group.idClicked.connect(self._on_pbr_uv_selected)
        self.pbr_parallax_slider.valueChanged.connect(self._on_pbr_parallax_changed)
        self.pbr_seamless_dropdown.currentIndexChanged.connect(self._on_pbr_seamless_mode_changed)
        self.pbr_seam_width_slider.valueChanged.connect(self._on_pbr_seam_width_changed)
        self.pbr_view_group.idClicked.connect(self._on_pbr_view_selected)
        self.export_pbr_btn.clicked.connect(lambda _checked=False: self._on_export_pbr_maps())
        self.texture_checkbox.toggled.connect(self.texture_size_dropdown.setEnabled)
        self.texture_checkbox.toggled.connect(lambda _checked=False: self._refresh_ultratex_availability())
        self.generate_button.clicked.connect(lambda _checked=False: self._on_generate_clicked())
        self.send_mesh_btn.clicked.connect(lambda _checked=False: self._on_send_mesh_clicked())
        self.viewport_3d.file_dropped.connect(self.load_image_from_path)
        self.viewport_3d.export_requested.connect(self._on_export_mesh)
        self.save_depth_btn.clicked.connect(lambda _checked=False: self.depth_viewer.save_image())
        self.save_normal_btn.clicked.connect(lambda _checked=False: self.normal_viewer.save_image())
        self.depth_viewer.image_saved.connect(lambda p: self._set_status(f"Saved: {Path(p).name}"))
        self.normal_viewer.image_saved.connect(lambda p: self._set_status(f"Saved: {Path(p).name}"))

    def _selected_model_id(self) -> str | None:
        data = self.model_dropdown.currentData()
        return str(data) if data else None

    def _selected_model_cls(self):
        model_id = self._selected_model_id()
        return GeometryRegistry.get_model(model_id) if model_id else None

    def _on_model_changed(self) -> None:
        self._update_model_status_hint()
        self._sync_model_specific_ui()

    def _on_trellis_res_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._trellis_res_order):
            self._trellis_pipeline_type = self._trellis_res_order[idx]

    def _on_pbr_shape_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._pbr_shape_order):
            self._pbr_preview_shape = self._pbr_shape_order[idx]
            is_other = self._pbr_preview_shape == "other"
            self.pbr_custom_mesh_container.setVisible(is_other)
            if is_other:
                self._populate_custom_preview_meshes(keep_selection=True)
            self._refresh_pbr_preview(preserve_camera=not is_other)

    def _populate_custom_preview_meshes(self, keep_selection: bool = False) -> None:
        prev_data = self.pbr_custom_mesh_dropdown.currentData() if keep_selection else None
        self.pbr_custom_mesh_dropdown.blockSignals(True)
        self.pbr_custom_mesh_dropdown.clear()
        meshes = list_custom_preview_meshes()
        if not meshes:
            self.pbr_custom_mesh_dropdown.addItem("No meshes in assets/preview_meshes/", userData="")
        else:
            for path in meshes:
                display = path.stem.replace("_", " ").replace("-", " ").title()
                self.pbr_custom_mesh_dropdown.addItem(f"{display} ({path.suffix.lower()})", userData=str(path))
            if prev_data:
                idx = self.pbr_custom_mesh_dropdown.findData(prev_data)
                if idx >= 0:
                    self.pbr_custom_mesh_dropdown.setCurrentIndex(idx)
        self.pbr_custom_mesh_dropdown.blockSignals(False)

    def _on_import_custom_mesh_clicked(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Import Custom 3D Preview Mesh",
            "",
            "3D Meshes (*.glb *.gltf *.obj *.ply *.stl)",
        )
        if not selected:
            return
        src = Path(selected)
        PREVIEW_MESHES_DIR.mkdir(parents=True, exist_ok=True)
        dest = PREVIEW_MESHES_DIR / src.name
        try:
            if src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Import Failed", f"Could not copy mesh into assets/preview_meshes/:\n{exc}")
            return
        self._populate_custom_preview_meshes(keep_selection=False)
        idx = self.pbr_custom_mesh_dropdown.findData(str(dest))
        if idx >= 0:
            self.pbr_custom_mesh_dropdown.setCurrentIndex(idx)
        if self._pbr_preview_shape == "other":
            self._refresh_pbr_preview(preserve_camera=False)
        self._set_status(f"Imported preview mesh: {dest.name}")

    def _selected_custom_mesh_path(self) -> Path | None:
        raw = str(self.pbr_custom_mesh_dropdown.currentData() or "")
        return Path(raw) if raw else None

    def _on_pbr_uv_selected(self, idx: int) -> None:
        if 0 <= idx < len(self._pbr_uv_order):
            self._pbr_uv_repeat = self._pbr_uv_order[idx]
            self._refresh_pbr_preview(preserve_camera=True)

    def _on_pbr_parallax_changed(self, value: int) -> None:
        self.pbr_parallax_val.setText(f"{value}%" if value > 0 else "Off")
        # Map 0..100 slider -> 0.00..0.10 UV parallax scale
        self.viewport_3d.set_parallax_scale(value * 0.001)

    def _on_pbr_seamless_mode_changed(self, _idx: int = 0) -> None:
        mode = str(self.pbr_seamless_dropdown.currentData() or "off")
        self.pbr_seam_width_container.setVisible(mode == "edge_flow")
        self._refresh_pbr_preview(preserve_camera=True)

    def _on_pbr_seam_width_changed(self, value: int) -> None:
        self.pbr_seam_width_val.setText(f"{value}%")
        if str(self.pbr_seamless_dropdown.currentData() or "off") == "edge_flow":
            self._seam_debounce_timer.start()

    def _refresh_pbr_preview(self, preserve_camera: bool = True) -> None:
        """Rebuild the 3D PBR preview mesh & optional seamless maps on the fly (zero re-inference)."""
        if self._last_result is None or not self._raw_pbr_maps:
            return

        seamless_mode = str(self.pbr_seamless_dropdown.currentData() or "off")
        border_frac = self.pbr_seam_width_slider.value() / 100.0
        if seamless_mode in ("edge_flow", "mirror"):
            active_maps = make_seamless_pbr_maps(
                self._raw_pbr_maps,
                mode=seamless_mode,
                border_frac=border_frac,
            )
        else:
            active_maps = dict(self._raw_pbr_maps)

        custom_mesh = self._selected_custom_mesh_path() if self._pbr_preview_shape == "other" else None
        try:
            verts, norms, uvs, faces, basecolor, mr_image, normal_rgb, _glb_unused = build_pbr_preview_bundle(
                pbr_maps=active_maps,
                shape=self._pbr_preview_shape,
                uv_repeat=self._pbr_uv_repeat,
                glb_path=None,
                custom_mesh_path=custom_mesh,
                export_glb=False,
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Custom Mesh Load Failed", f"Could not load custom preview mesh:\n{exc}")
            return

        self._last_result.vertices = verts
        self._last_result.colors = np.ones((len(verts), 3), dtype=np.float32)
        self._last_result.normals = norms
        self._last_result.faces = faces
        self._last_result.uvs = uvs
        self._last_result.texture_image = basecolor
        self._last_result.metallic_roughness_image = mr_image
        self._last_result.normal_preview = normal_rgb
        # Invalidate staged GLB so Export 3D builds it lazily with the latest shape/UV/seam maps
        self._last_result.glb_path = None
        self._last_result.pbr_maps = active_maps
        self._pbr_pixmap_cache.clear()

        self.viewport_3d.set_geometry(
            verts,
            self._last_result.colors,
            norms,
            faces,
            uvs=uvs,
            texture_image=basecolor,
            metallic_roughness_image=mr_image,
            normal_image=normal_rgb,
            height_image=active_maps.get("height"),
            preserve_camera=preserve_camera,
        )

        # If currently inspecting a 2D PBR map, refresh it immediately too
        checked_id = self.pbr_view_group.checkedId()
        if checked_id > 0:
            self._on_pbr_view_selected(checked_id)

        shape_name = custom_mesh.stem if custom_mesh is not None else self._pbr_preview_shape.title()
        tile_note = f" • {self.pbr_seamless_dropdown.currentText()}" if seamless_mode != "off" else ""
        self._set_status(
            f"PBR preview: {shape_name} ({self._pbr_uv_repeat:g}× UV){tile_note}"
        )

    def _on_pbr_view_selected(self, idx: int) -> None:
        if not (0 <= idx < len(self._pbr_view_keys)):
            return
        key = self._pbr_view_keys[idx]
        if key == "3d":
            self.view_stack.setCurrentIndex(0)
            return
        # Switch stack page first so ImageViewer has its real viewport geometry before fit_to_view()
        self.view_stack.setCurrentIndex(3)
        if self._last_result is not None and self._last_result.pbr_maps and key in self._last_result.pbr_maps:
            pm = self._pbr_pixmap_cache.get(key)
            if pm is None:
                img = self._last_result.pbr_maps[key].convert("RGB")
                pm = QPixmap.fromImage(pil_to_qimage(img))
                self._pbr_pixmap_cache[key] = pm
            self.pbr_map_viewer.set_image(pm)
        else:
            self.pbr_map_viewer.clear_image()

    def _sync_model_specific_ui(self) -> None:
        model_cls = self._selected_model_cls()
        if model_cls is None:
            self.trellis_options_widget.hide()
            self.moge_options_widget.hide()
            self.chord_options_widget.hide()
            return

        self.trellis_options_widget.setVisible(bool(model_cls.supports_trellis_options))
        self.moge_options_widget.setVisible(bool(model_cls.supports_depth_normal_maps))
        self.chord_options_widget.setVisible(bool(model_cls.supports_pbr_maps))
        if not model_cls.supports_depth_normal_maps and not model_cls.supports_pbr_maps:
            self.view_stack.setCurrentIndex(0)
            self.view_buttons[0].setChecked(True)
        elif model_cls.supports_pbr_maps:
            self.view_stack.setCurrentIndex(0)
            self.pbr_view_buttons["3d"].setChecked(True)
        self.generate_button.setText(model_cls.action_label)

    def _refresh_ultratex_availability(self) -> None:
        """Disable and grey out the UltraTex sub-model option when its weights aren't installed."""
        try:
            from airtestry.backends.geometry.ultratex_baker import ultratex_missing_components

            missing = ultratex_missing_components()
        except Exception:  # noqa: BLE001
            missing = ["UltraTex backend unavailable"]

        installed = len(missing) == 0
        busy = self._worker_thread is not None and self._worker_thread.isRunning()
        if installed:
            self.ultratex_checkbox.setText("Enhance Texture with UltraTex (2K PBR)")
            self.ultratex_checkbox.setToolTip(
                "Runs UltraTex 2K multi-view diffusion after TRELLIS.2 to bake sharper PBR textures "
                "(8 GB low-VRAM offloaded)."
            )
            self.ultratex_checkbox.setEnabled((not busy) and self.texture_checkbox.isChecked())
        else:
            self.ultratex_checkbox.setChecked(False)
            self.ultratex_checkbox.setEnabled(False)
            self.ultratex_checkbox.setText("Enhance Texture with UltraTex (2K PBR — Not Installed)")
            self.ultratex_checkbox.setToolTip(
                "UltraTex weights are not installed (Models -> Optional 3D Models).\n"
                "Missing:\n• " + "\n• ".join(missing)
            )

    def _update_model_status_hint(self) -> None:
        model_cls = self._selected_model_cls()
        if model_cls is None:
            self._model_ready = False
            self.model_status_label.setText("No 3D models registered.")
            self.generate_button.setEnabled(False)
            return
        probe = model_cls()
        rel_path = f"models/_geometry/{probe.local_subdir or probe.model_id}/"
        self._model_ready = probe.is_downloaded()
        if self._model_ready:
            self.model_status_label.setText(f"Local weights ready in {rel_path}")
            self.generate_button.setToolTip("")
        else:
            self.model_status_label.setText(
                f"Not installed — download in Models tab ({rel_path})"
            )
            self.generate_button.setToolTip("Install this model in the Models tab before running")
        busy = self._worker_thread is not None and self._worker_thread.isRunning()
        self.generate_button.setEnabled((not busy) and self._model_ready)
        self._refresh_ultratex_availability()

    def _set_source_image(self, image: Image.Image, label: str) -> None:
        self._source_image = image.convert("RGB")
        self.source_info_label.setText(
            f"{label} ({self._source_image.width} × {self._source_image.height} px)"
        )
        pm = QPixmap.fromImage(pil_to_qimage(self._source_image))
        scaled = pm.scaled(
            300,
            102,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.source_thumb.setPixmap(scaled)
        self._set_status(f"Loaded {label}")

    def receive_image(self, image: Image.Image, label: str = "Sent Image") -> None:
        """Accept a PIL RGB image sent from Image Gen or Image Upscale."""
        self._set_source_image(image, label)

    def unload_model(self) -> None:
        if self._active_model is not None:
            self._active_model.unload()
            self._active_model = None

    def _on_load_image_clicked(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image for 3D Generation",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if selected:
            self.load_image_from_path(selected)

    def load_image_from_path(self, file_path: str | Path) -> None:
        path = Path(file_path)
        try:
            with Image.open(path) as img:
                loaded = img.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Load Failed", f"Could not open image:\n{exc}")
            return
        self._set_source_image(loaded, path.name)

    def _get_or_create_model(self, model_id: str) -> BaseGeometryModel:
        if self._active_model is not None and self._active_model.model_id == model_id:
            return self._active_model
        if self._active_model is not None:
            self._active_model.unload()
            self._active_model = None

        model_cls = GeometryRegistry.get_model(model_id)
        if model_cls is None:
            raise RuntimeError(f"Unknown 3D model id: {model_id}")
        self._active_model = model_cls()
        return self._active_model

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
        if self.progress_bar.maximum() != total or self.progress_bar.minimum() != 0:
            self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(clamped)

        step_text = f"{stage} ({clamped}/{total})" if total > 1 else stage
        self.run_status_label.setText(step_text)
        self.progress_percent_label.setText(f"{pct}%")

        top_window = self.window()
        if isinstance(top_window, QMainWindow) and top_window.statusBar() is not None:
            top_window.statusBar().showMessage(f"{step_text} — {pct}%")

    def _set_busy(self, busy: bool) -> None:
        self.generate_button.setEnabled((not busy) and getattr(self, "_model_ready", True))
        self.load_image_button.setEnabled(not busy)
        self.model_dropdown.setEnabled(not busy)
        self.trellis_options_widget.setEnabled(not busy)
        self.chord_options_widget.setEnabled(not busy)
        if not busy:
            self._refresh_ultratex_availability()
        if busy:
            self.generate_button.setText("Generating 3D...")
        else:
            model_cls = self._selected_model_cls()
            self.generate_button.setText(model_cls.action_label if model_cls else "Generate 3D")

    def _on_generate_clicked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        if self._source_image is None:
            QMessageBox.information(
                self,
                "Image Required",
                "Please load an image (or use 'Send to → 3D Gen' from another tab) first.",
            )
            return

        model_id = self._selected_model_id()
        if not model_id:
            QMessageBox.warning(self, "No Model", "No 3D model is selected.")
            return

        # Release VRAM held by other workspace tabs before starting heavy 3D inference
        top_window = self.window()
        if hasattr(top_window, "release_other_workspace_models"):
            top_window.release_other_workspace_models(exclude_tab_id=self.tab_id)

        model = self._get_or_create_model(model_id)
        texture_size = int(self.texture_size_dropdown.currentData() or 1024)
        decimation_target = int(self.decimation_dropdown.currentData() or 50_000)
        pbr_resolution = int(self.pbr_res_dropdown.currentData() or 0)
        request = GeometryRequest(
            image=self._source_image,
            moge_edge_snap=self.moge_edge_snap_cb.isChecked(),
            moge_backfill=self.moge_backfill_cb.isChecked(),
            moge_fill_sky=self.moge_fill_sky_cb.isChecked(),
            pipeline_type=self._trellis_pipeline_type,
            remove_background=self.rembg_checkbox.isChecked(),
            generate_texture=self.texture_checkbox.isChecked(),
            texture_size=texture_size,
            decimation_target=decimation_target,
            use_ultratex=self.texture_checkbox.isChecked() and self.ultratex_checkbox.isChecked(),
            trellis_mesh_mode=str(self.trellis_mesh_mode_dropdown.currentData() or "watertight"),
            trellis_cull_grid_res=int(self.trellis_cull_res_dropdown.currentData() or 48),
            pbr_preview_shape=self._pbr_preview_shape,
            pbr_resolution=pbr_resolution,
        )

        self._set_busy(True)
        self._set_status(f"Preparing {model.display_name}...")
        self._on_progress_changed(0, 0, f"Preparing {model.display_name}...")

        thread = QThread(self)
        worker = ThreeDGenWorker(model=model, request=request)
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

    def _on_result_ready(self, result: GeometryResult) -> None:
        self._last_result = result
        self._raw_pbr_maps = dict(result.pbr_maps) if result.pbr_maps else None
        self._pbr_pixmap_cache.clear()

        # If CHORD returned PBR maps and user already selected Seamless or 2x UV, apply immediately
        seamless_mode = str(self.pbr_seamless_dropdown.currentData() or "off")
        if self._raw_pbr_maps and (seamless_mode != "off" or self._pbr_uv_repeat != 1.0):
            self._refresh_pbr_preview(preserve_camera=False)
            result = self._last_result
        else:
            self.viewport_3d.set_geometry(
                result.vertices,
                result.colors,
                result.normals,
                result.faces,
                fov_x_deg=result.fov_x_deg,
                uvs=result.uvs,
                texture_image=result.texture_image,
                metallic_roughness_image=result.metallic_roughness_image,
                normal_image=result.normal_preview if result.pbr_maps else None,
                height_image=result.pbr_maps.get("height") if result.pbr_maps else None,
            )

        has_depth = result.depth_preview is not None
        has_normal = result.normal_preview is not None
        if has_depth:
            self.depth_viewer.set_image(QPixmap.fromImage(pil_to_qimage(result.depth_preview)))
        else:
            self.depth_viewer.clear_image()

        if has_normal:
            self.normal_viewer.set_image(QPixmap.fromImage(pil_to_qimage(result.normal_preview)))
        else:
            self.normal_viewer.clear_image()

        self.save_depth_btn.setEnabled(has_depth)
        self.save_normal_btn.setEnabled(has_normal)
        has_pbr = bool(result.pbr_maps)
        self.export_pbr_btn.setEnabled(has_pbr)
        self.send_mesh_btn.setEnabled(len(result.vertices) > 0 and len(result.faces) > 0)
        if has_pbr:
            self.pbr_view_buttons["3d"].setChecked(True)
            self.view_stack.setCurrentIndex(0)
        self._update_model_status_hint()

        fov_note = f" • FOV {result.fov_x_deg:.1f}°" if result.fov_x_deg else ""
        if has_pbr and result.pbr_maps:
            map_list = ", ".join(result.pbr_maps.keys())
            self._set_status(f"PBR material ready ({len(result.pbr_maps)} maps: {map_list})")
        else:
            pbr_note = " • PBR GLB ready" if result.glb_path else ""
            self._set_status(
                f"3D ready: {len(result.vertices):,} verts, {len(result.faces):,} tris{fov_note}{pbr_note}"
            )

    def _on_send_mesh_clicked(self) -> None:
        if self._last_result is None:
            return
        top_window = self.window()
        if not hasattr(top_window, "get_mesh_target_workspaces"):
            return
        targets = top_window.get_mesh_target_workspaces(exclude_tab_id=self.tab_id)
        if not targets:
            QMessageBox.information(self, "No Target", "No 3D mesh workspaces (Retopo / UniRig) available.")
            return

        from PySide6.QtWidgets import QMenu

        menu = QMenu(self)
        actions = {}
        for tab_id, title in targets:
            act = menu.addAction(f"Send to {title}")
            actions[act] = tab_id
        chosen = menu.exec(self.send_mesh_btn.mapToGlobal(self.send_mesh_btn.rect().bottomLeft()))
        if chosen not in actions:
            return

        mesh_path = self._last_result.glb_path
        if mesh_path is None or not Path(mesh_path).is_file():
            # Export a temp GLB on demand for MoGe-2 / CHORD meshes
            import trimesh
            from airtestry.core.paths import PROJECT_ROOT

            tmp_dir = PROJECT_ROOT / "outputs" / "three_d_gen"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            mesh_path = tmp_dir / "sent_mesh_temp.glb"
            tm = trimesh.Trimesh(
                vertices=self._last_result.vertices,
                faces=self._last_result.faces,
                process=False,
            )
            tm.export(str(mesh_path))

        top_window.send_mesh_to_workspace(
            actions[chosen],
            Path(mesh_path),
            label=f"3D Gen ({Path(mesh_path).name})",
        )

    def _on_export_pbr_maps(self) -> None:
        if self._last_result is None or not self._last_result.pbr_maps:
            return
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        out_dir = QFileDialog.getExistingDirectory(
            self,
            "Select Folder to Export PBR Maps",
            str(OUTPUTS_DIR),
        )
        if not out_dir:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = f"chord_pbr_{timestamp}"
        target_dir = Path(out_dir)
        saved: list[str] = []
        try:
            for map_name, pil_img in self._last_result.pbr_maps.items():
                dest = target_dir / f"{prefix}_{map_name}.png"
                pil_img.save(dest)
                saved.append(dest.name)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export Failed", f"Could not export PBR maps:\n{exc}")
            return
        self._set_status(f"Exported {len(saved)} PBR maps to {target_dir.name}/ ({prefix}_*.png)")

    def _on_export_mesh(self) -> None:
        if self._last_result is None:
            return
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = OUTPUTS_DIR / f"airtestry_3d_{timestamp}.fbx"
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Export 3D Mesh",
            str(default_path),
            "Autodesk FBX + Textures (*.fbx);;glTF Binary (*.glb);;Wavefront OBJ (*.obj);;Stanford PLY (*.ply)",
        )
        if not selected:
            return
        try:
            # Lazily build staged PBR GLB on export if CHORD preview was updated on the fly
            if self._last_result.pbr_maps and self._last_result.glb_path is None:
                custom_mesh = self._selected_custom_mesh_path() if self._pbr_preview_shape == "other" else None
                _, _, _, _, _, _, _, staged_glb = build_pbr_preview_bundle(
                    pbr_maps=self._last_result.pbr_maps,
                    shape=self._pbr_preview_shape,
                    uv_repeat=self._pbr_uv_repeat,
                    custom_mesh_path=custom_mesh,
                    export_glb=True,
                )
                self._last_result.glb_path = staged_glb
            saved = self._last_result.export_mesh(selected)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Export Failed", f"Could not export mesh:\n{exc}")
            return
        self._set_status(f"Exported: {saved.name}")

    def _on_error(self, message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_percent_label.setText("")
        if message == CANCELLED_SENTINEL:
            self._set_status("Cancelled")
            return
        self._set_status("3D generation failed")
        QMessageBox.critical(self, "3D Gen Error", message)

    def _on_thread_finished(self) -> None:
        self._worker_thread = None
        self._worker = None
        self._set_busy(False)

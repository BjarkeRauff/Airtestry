"""Image Upscale workspace tab — Kandinsky ImageSR 2.0 with A/B compare & 2x/4x/8x scaling."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from airtestry.backends.imageupscale import (
    BaseImageUpscaleModel,
    ImageUpscaleRegistry,
    UpscaleRequest,
)
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.ui.model_availability import sync_model_dropdown
from airtestry.ui.widgets.ab_image_viewport import CompareImageViewer
from airtestry.workspaces.image_gen.worker import pil_to_qimage, qimage_to_pil
from airtestry.workspaces.image_upscale.worker import ImageUpscaleWorker

SCALE_MULTIPLIERS: tuple[int, ...] = (2, 4, 8)


@WorkspaceRegistry.register
class ImageUpscaleWorkspaceTab(BaseWorkspaceTab):
    """Modular workspace tab for AI image super-resolution with A/B comparison."""

    tab_id = "image_upscale"
    tab_title = "Image Upscale"
    tab_order = 20
    tab_description = "Upscale concept art and textures (2x / 4x / 8x) with A/B before-and-after inspection."
    accepts_image_input = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_model: BaseImageUpscaleModel | None = None
        self._worker_thread: QThread | None = None
        self._worker: ImageUpscaleWorker | None = None
        self._source_image: Image.Image | None = None
        self._source_path: Path | None = None
        self._last_output_qimage: QImage | None = None
        self._scale_factor: int = 2
        self._current_stage_label: str = ""

        self._build_ui()
        self._populate_models()
        self._connect_signals()
        self._update_resolution_preview()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(2)
        splitter.setChildrenCollapsible(False)

        control_panel = self._build_control_panel()
        splitter.addWidget(control_panel)

        self.compare_viewer = CompareImageViewer(self)
        splitter.addWidget(self.compare_viewer)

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
        layout.setSpacing(14)

        # Header
        header_block = QVBoxLayout()
        header_block.setSpacing(4)

        title = QLabel("Image Upscale", panel)
        title.setObjectName("panelTitle")
        header_block.addWidget(title)

        subtitle = QLabel("Super-resolution & fine detail restoration", panel)
        subtitle.setObjectName("panelSubtitle")
        header_block.addWidget(subtitle)

        layout.addLayout(header_block)

        divider = QFrame(panel)
        divider.setObjectName("panelDivider")
        layout.addWidget(divider)

        # Model section
        model_label = QLabel("MODEL", panel)
        model_label.setObjectName("sectionLabel")
        layout.addWidget(model_label)

        self.model_dropdown = QComboBox(panel)
        self.model_dropdown.setObjectName("modelDropdown")
        self.model_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.model_dropdown.setToolTip("Select the local super-resolution model (Kandinsky ImageSR 2.0 diffusion or 4x-UltraSharp RRDB).")
        layout.addWidget(self.model_dropdown)

        self.model_status_label = QLabel("", panel)
        self.model_status_label.setObjectName("panelSubtitle")
        self.model_status_label.setWordWrap(True)
        layout.addWidget(self.model_status_label)

        # Input image section
        source_label = QLabel("SOURCE IMAGE", panel)
        source_label.setObjectName("sectionLabel")
        layout.addWidget(source_label)

        self.load_image_button = QPushButton("Load Image...", panel)
        self.load_image_button.setProperty("variant", "secondary")
        self.load_image_button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.load_image_button)

        self.source_info_label = QLabel("No image loaded (or drag & drop onto viewport)", panel)
        self.source_info_label.setObjectName("panelSubtitle")
        self.source_info_label.setWordWrap(True)
        layout.addWidget(self.source_info_label)

        # Scale multiplier section (2x, 4x, 8x)
        scale_label = QLabel("SCALE MULTIPLIER", panel)
        scale_label.setObjectName("sectionLabel")
        layout.addWidget(scale_label)

        scale_row = QHBoxLayout()
        scale_row.setContentsMargins(0, 0, 0, 0)
        scale_row.setSpacing(8)

        self.scale_group = QButtonGroup(self)
        self.scale_group.setExclusive(True)
        self.scale_buttons: dict[int, QPushButton] = {}

        for factor in SCALE_MULTIPLIERS:
            btn = QPushButton(f"{factor}x", panel)
            btn.setProperty("variant", "scaleOption")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if factor == self._scale_factor:
                btn.setChecked(True)
            self.scale_group.addButton(btn, factor)
            self.scale_buttons[factor] = btn
            scale_row.addWidget(btn)

        layout.addLayout(scale_row)

        # Output resolution preview card
        res_card = QFrame(panel)
        res_card.setObjectName("resolutionCard")
        res_layout = QVBoxLayout(res_card)
        res_layout.setContentsMargins(12, 10, 12, 10)
        res_layout.setSpacing(4)

        res_title = QLabel("OUTPUT RESOLUTION", res_card)
        res_title.setObjectName("sectionLabel")
        res_layout.addWidget(res_title)

        self.output_resolution_label = QLabel("Load an image to preview", res_card)
        self.output_resolution_label.setObjectName("resolutionValue")
        res_layout.addWidget(self.output_resolution_label)

        self.input_resolution_label = QLabel("Input: —", res_card)
        self.input_resolution_label.setObjectName("panelSubtitle")
        res_layout.addWidget(self.input_resolution_label)

        layout.addWidget(res_card)

        layout.addStretch(1)

        # Progress readout & bar above Upscale button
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

        # Primary action button
        self.upscale_button = QPushButton("Upscale Image", panel)
        self.upscale_button.setObjectName("primaryButton")
        self.upscale_button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.upscale_button)

        return panel

    def _populate_models(self) -> None:
        sync_model_dropdown(self.model_dropdown, ImageUpscaleRegistry.get_models())
        self._update_model_status_hint()

    def on_activated(self) -> None:
        if self._worker_thread is None or not self._worker_thread.isRunning():
            self._populate_models()

    def _connect_signals(self) -> None:
        self.model_dropdown.currentIndexChanged.connect(self._update_model_status_hint)
        self.load_image_button.clicked.connect(lambda _checked=False: self._on_load_image_clicked())
        self.scale_group.idClicked.connect(self._on_scale_selected)
        self.upscale_button.clicked.connect(lambda _checked=False: self._on_upscale_clicked())
        self.compare_viewer.file_dropped.connect(self.load_image_from_path)
        self.compare_viewer.image_saved.connect(
            lambda path: self._set_status(f"Saved: {Path(path).name}")
        )
        self.compare_viewer.set_send_targets_provider(self._get_send_targets)
        self.compare_viewer.send_to_requested.connect(self._on_send_to_workspace)

    def _get_send_targets(self) -> list[tuple[str, str]]:
        top_window = self.window()
        if hasattr(top_window, "get_image_target_workspaces"):
            return top_window.get_image_target_workspaces(exclude_tab_id=self.tab_id)
        return []

    def _on_send_to_workspace(self, target_tab_id: str) -> None:
        if self._last_output_qimage is None or self._last_output_qimage.isNull():
            return
        top_window = self.window()
        if hasattr(top_window, "send_image_to_workspace"):
            pil_img = qimage_to_pil(self._last_output_qimage)
            top_window.send_image_to_workspace(
                target_tab_id,
                pil_img,
                label=f"Upscaled ({self._scale_factor}x)",
            )

    def receive_image(self, image: Image.Image, label: str = "Sent Image") -> None:
        """Accept a PIL RGB image sent from another workspace."""
        loaded = image.convert("RGB")
        self._source_image = loaded
        self._source_path = None
        self._last_output_qimage = None
        self.source_info_label.setText(f"{label} ({loaded.width} × {loaded.height} px)")
        self.compare_viewer.set_before_image(QPixmap.fromImage(pil_to_qimage(loaded)))
        self._update_resolution_preview()
        self._set_status(f"Received {label}")

    def _selected_model_id(self) -> str | None:
        data = self.model_dropdown.currentData()
        return str(data) if data else None

    def _update_model_status_hint(self) -> None:
        model_id = self._selected_model_id()
        if not model_id:
            self._model_ready = False
            self.model_status_label.setText("No upscale models registered.")
            self.upscale_button.setEnabled(False)
            return

        model_cls = ImageUpscaleRegistry.get_model(model_id)
        if model_cls is None:
            self._model_ready = False
            self.model_status_label.setText("")
            self.upscale_button.setEnabled(False)
            return

        probe = model_cls()
        rel_path = f"models/_imageupscale/{probe.local_subdir or probe.model_id}/"
        self._model_ready = probe.is_downloaded()
        if self._model_ready:
            self.model_status_label.setText(f"Local weights ready in {rel_path}")
            self.upscale_button.setToolTip("")
        else:
            self.model_status_label.setText(
                f"Not installed — download in Models tab ({rel_path})"
            )
            self.upscale_button.setToolTip("Install an upscale model in the Models tab first")
        busy = self._worker_thread is not None and self._worker_thread.isRunning()
        self.upscale_button.setEnabled((not busy) and self._model_ready)

    def _on_scale_selected(self, factor: int) -> None:
        self._scale_factor = factor
        self._update_resolution_preview()

    def _update_resolution_preview(self) -> None:
        if self._source_image is None:
            self.output_resolution_label.setText("Load an image to preview")
            self.input_resolution_label.setText(f"Selected multiplier: {self._scale_factor}x")
            return

        w, h = self._source_image.size
        out_w = w * self._scale_factor
        out_h = h * self._scale_factor
        self.output_resolution_label.setText(f"{out_w} × {out_h} px ({self._scale_factor}x)")
        self.input_resolution_label.setText(f"Input: {w} × {h} px")

    def _on_load_image_clicked(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select Image to Upscale",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        if selected:
            self.load_image_from_path(selected)

    def load_image_from_path(self, file_path: str | Path) -> None:
        """Load a source image from disk into the Before viewport."""
        path = Path(file_path)
        try:
            with Image.open(path) as img:
                loaded = img.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Load Failed", f"Could not open image:\n{exc}")
            return

        self._source_image = loaded
        self._source_path = path
        self.source_info_label.setText(f"{path.name} ({loaded.width} × {loaded.height} px)")
        self.compare_viewer.set_before_image(QPixmap.fromImage(pil_to_qimage(loaded)))
        self._update_resolution_preview()
        self._set_status(f"Loaded {path.name}")

    def _get_or_create_model(self, model_id: str) -> BaseImageUpscaleModel:
        if self._active_model is not None and self._active_model.model_id == model_id:
            return self._active_model

        if self._active_model is not None:
            self._active_model.unload()
            self._active_model = None

        model_cls = ImageUpscaleRegistry.get_model(model_id)
        if model_cls is None:
            raise RuntimeError(f"Unknown upscaler model id: {model_id}")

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
        self.upscale_button.setEnabled((not busy) and getattr(self, "_model_ready", True))
        self.load_image_button.setEnabled(not busy)
        self.model_dropdown.setEnabled(not busy)
        for btn in self.scale_buttons.values():
            btn.setEnabled(not busy)
        self.upscale_button.setText("Upscaling..." if busy else "Upscale Image")

    def unload_model(self) -> None:
        if self._active_model is not None:
            self._active_model.unload()
            self._active_model = None

    def _on_upscale_clicked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        if self._source_image is None:
            QMessageBox.information(
                self,
                "Image Required",
                "Please load an image (or drag & drop one onto the viewport) before upscaling.",
            )
            return

        model_id = self._selected_model_id()
        if not model_id:
            QMessageBox.warning(self, "No Model", "No upscale model is selected.")
            return

        top_window = self.window()
        if hasattr(top_window, "release_other_workspace_models"):
            top_window.release_other_workspace_models(exclude_tab_id=self.tab_id)

        model = self._get_or_create_model(model_id)
        request = UpscaleRequest(
            image=self._source_image,
            scale_factor=self._scale_factor,
        )

        self._set_busy(True)
        self._set_status(f"Preparing {model.display_name}...")
        self._on_progress_changed(0, 0, f"Preparing {model.display_name}...")

        thread = QThread(self)
        worker = ImageUpscaleWorker(model=model, request=request)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.status_changed.connect(self._set_status)
        worker.progress_changed.connect(self._on_progress_changed)
        worker.image_ready.connect(self._on_image_ready)
        worker.error_occurred.connect(self._on_upscale_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_thread_finished)

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _on_image_ready(self, qimage: QImage) -> None:
        self._last_output_qimage = qimage
        self.compare_viewer.set_after_image(QPixmap.fromImage(qimage))
        self._update_model_status_hint()
        self._set_status(f"Upscaled to {qimage.width()} × {qimage.height()} px")

    def _on_upscale_error(self, message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_percent_label.setText("")
        if message == CANCELLED_SENTINEL:
            self._set_status("Cancelled")
            return
        self._set_status("Upscaling failed")
        QMessageBox.critical(self, "Upscale Error", message)

    def _on_thread_finished(self) -> None:
        self._worker_thread = None
        self._worker = None
        self._set_busy(False)

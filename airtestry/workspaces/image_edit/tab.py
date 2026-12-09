"""Image Edit (Img2Img) workspace tab — single & multi-reference editing with A/B compare."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import QSize, Qt, QThread
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from airtestry.backends.imagediffusion import (
    BaseImageDiffusionModel,
    GenerationRequest,
    ImageDiffusionRegistry,
)
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.ui.model_availability import sync_model_dropdown
from airtestry.ui.widgets.ab_image_viewport import CompareImageViewer
from airtestry.workspaces.image_gen.worker import ImageGenerationWorker, pil_to_qimage

MAX_REFERENCE_IMAGES = 10


@WorkspaceRegistry.register
class ImageEditWorkspaceTab(BaseWorkspaceTab):
    """Modular workspace tab for single and multi-reference image-to-image editing."""

    tab_id = "image_edit"
    tab_title = "Image Edit"
    tab_order = 15
    tab_description = "Edit a single image or combine up to 10 reference images using text prompts."
    accepts_image_input = True

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_model: BaseImageDiffusionModel | None = None
        self._worker_thread: QThread | None = None
        self._worker: ImageGenerationWorker | None = None
        self._ref_images: list[tuple[str, Image.Image]] = []
        self._last_output_image: Image.Image | None = None
        self._current_stage_label: str = ""

        self._build_ui()
        self._populate_models()
        self._connect_signals()
        self._refresh_ref_ui()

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
        self.compare_viewer.set_send_targets_provider(self._get_send_targets)
        splitter.addWidget(self.compare_viewer)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 1000])

        root_layout.addWidget(splitter)

    def _build_control_panel(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("controlPanel")
        panel.setMinimumWidth(290)
        panel.setMaximumWidth(540)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        # Header
        header_block = QVBoxLayout()
        header_block.setSpacing(4)

        title = QLabel("Image Edit (Img2Img)", panel)
        title.setObjectName("panelTitle")
        header_block.addWidget(title)

        subtitle = QLabel("Single-image edits & multi-reference compositing", panel)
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
        self.model_dropdown.setToolTip("Select the local image-editing / multi-reference model to run.")
        layout.addWidget(self.model_dropdown)

        self.model_status_label = QLabel("", panel)
        self.model_status_label.setObjectName("panelSubtitle")
        self.model_status_label.setWordWrap(True)
        layout.addWidget(self.model_status_label)

        # Reference images section
        ref_header = QHBoxLayout()
        ref_header.setContentsMargins(0, 0, 0, 0)
        ref_header.setSpacing(8)

        ref_label = QLabel("REFERENCE IMAGES", panel)
        ref_label.setObjectName("sectionLabel")
        ref_header.addWidget(ref_label)

        ref_header.addStretch()

        self.ref_count_label = QLabel(f"0 / {MAX_REFERENCE_IMAGES}", panel)
        self.ref_count_label.setObjectName("panelSubtitle")
        ref_header.addWidget(self.ref_count_label)
        layout.addLayout(ref_header)

        ref_btn_row = QHBoxLayout()
        ref_btn_row.setContentsMargins(0, 0, 0, 0)
        ref_btn_row.setSpacing(8)

        self.add_images_button = QPushButton("+ Add Images...", panel)
        self.add_images_button.setProperty("variant", "secondary")
        self.add_images_button.setCursor(Qt.CursorShape.PointingHandCursor)
        ref_btn_row.addWidget(self.add_images_button, stretch=2)

        self.remove_image_button = QPushButton("Remove", panel)
        self.remove_image_button.setProperty("variant", "secondary")
        self.remove_image_button.setCursor(Qt.CursorShape.PointingHandCursor)
        ref_btn_row.addWidget(self.remove_image_button, stretch=1)

        self.clear_images_button = QPushButton("Clear", panel)
        self.clear_images_button.setProperty("variant", "secondary")
        self.clear_images_button.setCursor(Qt.CursorShape.PointingHandCursor)
        ref_btn_row.addWidget(self.clear_images_button, stretch=1)

        layout.addLayout(ref_btn_row)

        self.ref_list = QListWidget(panel)
        self.ref_list.setObjectName("refImageList")
        self.ref_list.setIconSize(QSize(56, 56))
        self.ref_list.setSpacing(4)
        self.ref_list.setMinimumHeight(120)
        self.ref_list.setMaximumHeight(180)
        layout.addWidget(self.ref_list)

        # Edit prompt section
        prompt_label = QLabel("EDIT PROMPT", panel)
        prompt_label.setObjectName("sectionLabel")
        layout.addWidget(prompt_label)

        self.prompt_input = QPlainTextEdit(panel)
        self.prompt_input.setObjectName("promptInput")
        self.prompt_input.setPlaceholderText(
            "Describe how to edit or combine your reference images...\n\n"
            "Single image: Change the armor material to weathered copper, keep the pose and studio lighting\n"
            "Multi-image: Place the object from Image 1 into the environment from Image 2"
        )
        self.prompt_input.setMinimumHeight(130)
        self.prompt_input.setToolTip("Describe how to edit, relight, restyle, or combine your reference image(s).")
        layout.addWidget(self.prompt_input, stretch=1)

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

        # Primary action button
        self.generate_button = QPushButton("Generate Edit", panel)
        self.generate_button.setObjectName("primaryButton")
        self.generate_button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(self.generate_button)

        return panel

    def _populate_models(self) -> None:
        sync_model_dropdown(self.model_dropdown, ImageDiffusionRegistry.get_models())
        self._update_model_status_hint()

    def on_activated(self) -> None:
        if self._worker_thread is None or not self._worker_thread.isRunning():
            self._populate_models()

    def _connect_signals(self) -> None:
        self.model_dropdown.currentIndexChanged.connect(self._update_model_status_hint)
        self.add_images_button.clicked.connect(lambda _checked=False: self._on_add_images_clicked())
        self.remove_image_button.clicked.connect(lambda _checked=False: self._on_remove_selected())
        self.clear_images_button.clicked.connect(lambda _checked=False: self._on_clear_images())
        self.ref_list.currentRowChanged.connect(self._on_ref_row_changed)
        self.generate_button.clicked.connect(lambda _checked=False: self._on_generate_clicked())
        self.compare_viewer.file_dropped.connect(self.add_image_from_path)
        self.compare_viewer.send_to_requested.connect(self._on_send_to_requested)
        self.compare_viewer.image_saved.connect(
            lambda path: self._set_status(f"Saved: {Path(path).name}")
        )

    def _get_send_targets(self) -> list[tuple[str, str]]:
        top_window = self.window()
        if hasattr(top_window, "get_image_target_workspaces"):
            # Include Image Edit itself so users can chain iterative edits
            targets = top_window.get_image_target_workspaces(exclude_tab_id=None)
            return [
                (tid, "Image Edit (Add as Ref)" if tid == self.tab_id else title)
                for tid, title in targets
            ]
        return []

    def _on_send_to_requested(self, target_tab_id: str) -> None:
        if self._last_output_image is None:
            return
        top_window = self.window()
        if hasattr(top_window, "send_image_to_workspace"):
            top_window.send_image_to_workspace(
                target_tab_id,
                self._last_output_image,
                label="Edited Image",
            )

    def _selected_model_id(self) -> str | None:
        data = self.model_dropdown.currentData()
        return str(data) if data else None

    def _update_model_status_hint(self) -> None:
        model_id = self._selected_model_id()
        if not model_id:
            self._model_ready = False
            self.model_status_label.setText("No image diffusion models registered.")
            self.generate_button.setEnabled(False)
            return
        model_cls = ImageDiffusionRegistry.get_model(model_id)
        if model_cls is None:
            self._model_ready = False
            self.model_status_label.setText("")
            self.generate_button.setEnabled(False)
            return
        probe = model_cls()
        rel_path = f"models/_imagediffusion/{probe.local_subdir or probe.model_id}/"
        self._model_ready = probe.is_downloaded()
        if self._model_ready:
            self.model_status_label.setText(f"Local weights ready in {rel_path}")
            self.generate_button.setToolTip("")
        else:
            self.model_status_label.setText(
                f"Not installed — download in Models tab ({rel_path})"
            )
            self.generate_button.setToolTip("Install a model in the Models tab before editing")
        busy = self._worker_thread is not None and self._worker_thread.isRunning()
        self.generate_button.setEnabled((not busy) and self._model_ready)

    def _refresh_ref_ui(self) -> None:
        selected_row = self.ref_list.currentRow()
        self.ref_list.blockSignals(True)
        self.ref_list.clear()

        for idx, (label, pil_img) in enumerate(self._ref_images, start=1):
            pm = QPixmap.fromImage(pil_to_qimage(pil_img)).scaled(
                56,
                56,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            item = QListWidgetItem(
                QIcon(pm),
                f"Image {idx} — {label}\n{pil_img.width} × {pil_img.height} px",
            )
            self.ref_list.addItem(item)

        self.ref_list.blockSignals(False)

        count = len(self._ref_images)
        self.ref_count_label.setText(f"{count} / {MAX_REFERENCE_IMAGES}")
        self.remove_image_button.setEnabled(count > 0)
        self.clear_images_button.setEnabled(count > 0)
        self.add_images_button.setEnabled(count < MAX_REFERENCE_IMAGES)

        if count > 0:
            row = max(0, min(selected_row if selected_row >= 0 else 0, count - 1))
            self.ref_list.setCurrentRow(row)
            self._update_before_preview(row)
        else:
            self.compare_viewer.set_before_image(None)

    def _update_before_preview(self, row: int) -> None:
        if 0 <= row < len(self._ref_images):
            _, pil_img = self._ref_images[row]
            before_pm = QPixmap.fromImage(pil_to_qimage(pil_img))
            # Preserve existing edited After image if one exists
            after_pm = (
                QPixmap.fromImage(pil_to_qimage(self._last_output_image))
                if self._last_output_image is not None
                else None
            )
            self.compare_viewer.set_before_image(before_pm)
            if after_pm is not None:
                self.compare_viewer.set_after_image(after_pm)

    def _on_ref_row_changed(self, row: int) -> None:
        if row >= 0:
            self._update_before_preview(row)

    def add_reference_image(self, image: Image.Image, label: str = "Image") -> bool:
        """Append a PIL RGB image to the reference list (up to MAX_REFERENCE_IMAGES)."""
        if len(self._ref_images) >= MAX_REFERENCE_IMAGES:
            QMessageBox.information(
                self,
                "Reference Limit Reached",
                f"You can attach up to {MAX_REFERENCE_IMAGES} reference images.",
            )
            return False

        self._ref_images.append((label, image.convert("RGB")))
        self._last_output_image = None
        self._refresh_ref_ui()
        self.ref_list.setCurrentRow(len(self._ref_images) - 1)
        self._set_status(f"Added reference Image {len(self._ref_images)}: {label}")
        return True

    def add_image_from_path(self, file_path: str | Path) -> None:
        path = Path(file_path)
        try:
            with Image.open(path) as img:
                loaded = img.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Load Failed", f"Could not open image:\n{exc}")
            return
        self.add_reference_image(loaded, label=path.name)

    def receive_image(self, image: Image.Image, label: str = "Sent Image") -> None:
        """Accept a PIL RGB image sent from Image Gen or Image Upscale."""
        self.add_reference_image(image, label=label)

    def unload_model(self) -> None:
        if self._active_model is not None:
            self._active_model.unload()
            self._active_model = None

    def _on_add_images_clicked(self) -> None:
        selected, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Reference Images",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff)",
        )
        for path in selected:
            if len(self._ref_images) >= MAX_REFERENCE_IMAGES:
                break
            self.add_image_from_path(path)

    def _on_remove_selected(self) -> None:
        row = self.ref_list.currentRow()
        if 0 <= row < len(self._ref_images):
            self._ref_images.pop(row)
            self._refresh_ref_ui()

    def _on_clear_images(self) -> None:
        self._ref_images.clear()
        self._last_output_image = None
        self._refresh_ref_ui()
        self._set_status("Cleared reference images")

    def _get_or_create_model(self, model_id: str) -> BaseImageDiffusionModel:
        if self._active_model is not None and self._active_model.model_id == model_id:
            return self._active_model
        if self._active_model is not None:
            self._active_model.unload()
            self._active_model = None

        model_cls = ImageDiffusionRegistry.get_model(model_id)
        if model_cls is None:
            raise RuntimeError(f"Unknown model id: {model_id}")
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
        self.model_dropdown.setEnabled(not busy)
        self.add_images_button.setEnabled(not busy and len(self._ref_images) < MAX_REFERENCE_IMAGES)
        self.remove_image_button.setEnabled(not busy and len(self._ref_images) > 0)
        self.clear_images_button.setEnabled(not busy and len(self._ref_images) > 0)
        self.generate_button.setText("Editing..." if busy else "Generate Edit")

    def _on_generate_clicked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        if not self._ref_images:
            QMessageBox.information(
                self,
                "Reference Image Required",
                "Please add at least one reference image (or use 'Send to → Image Edit' / drag & drop).",
            )
            return

        prompt = self.prompt_input.toPlainText().strip()
        if not prompt:
            QMessageBox.information(
                self,
                "Edit Prompt Required",
                "Please enter a prompt describing the edit you want.",
            )
            self.prompt_input.setFocus()
            return

        model_id = self._selected_model_id()
        if not model_id:
            QMessageBox.warning(self, "No Model", "No image diffusion model is selected.")
            return

        top_window = self.window()
        if hasattr(top_window, "release_other_workspace_models"):
            top_window.release_other_workspace_models(exclude_tab_id=self.tab_id)

        model = self._get_or_create_model(model_id)
        request = GenerationRequest(
            prompt=prompt,
            images=[img for _, img in self._ref_images],
        )

        self._set_busy(True)
        self._set_status(f"Preparing {model.display_name}...")
        self._on_progress_changed(0, 0, f"Preparing {model.display_name}...")

        thread = QThread(self)
        worker = ImageGenerationWorker(model=model, request=request)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.status_changed.connect(self._set_status)
        worker.progress_changed.connect(self._on_progress_changed)
        worker.image_ready.connect(self._on_image_ready)
        worker.error_occurred.connect(self._on_generation_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_thread_finished)

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _on_image_ready(self, qimage: QImage) -> None:
        # Convert QImage back to PIL RGB for cross-tab Send To support
        rgb_qimg = qimage.convertToFormat(QImage.Format.Format_RGB888)
        ptr = rgb_qimg.constBits()
        self._last_output_image = Image.frombytes(
            "RGB",
            (rgb_qimg.width(), rgb_qimg.height()),
            bytes(ptr),
            "raw",
            "RGB",
            rgb_qimg.bytesPerLine(),
        )
        self.compare_viewer.set_after_image(QPixmap.fromImage(qimage))
        self._update_model_status_hint()
        self._set_status(f"Edit complete ({qimage.width()} × {qimage.height()} px)")

    def _on_generation_error(self, message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_percent_label.setText("")
        if message == CANCELLED_SENTINEL:
            self._set_status("Cancelled")
            return
        self._set_status("Edit failed")
        QMessageBox.critical(self, "Image Edit Error", message)

    def _on_thread_finished(self) -> None:
        self._worker_thread = None
        self._worker = None
        self._set_busy(False)

"""Image Gen workspace tab — UI and background inference wiring."""

from __future__ import annotations

from pathlib import Path
import random

from PySide6.QtCore import Qt, QThread
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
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
from airtestry.ui.widgets.image_viewport import ImageViewer
from airtestry.workspaces.image_gen.worker import ImageGenerationWorker, qimage_to_pil


@WorkspaceRegistry.register
class ImageGenWorkspaceTab(BaseWorkspaceTab):
    """First modular workspace tab: Image Generation."""

    tab_id = "image_gen"
    tab_title = "Image Gen"
    tab_order = 10
    tab_description = "Generate concept art, lookdev references, and textures from text prompts."

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_model: BaseImageDiffusionModel | None = None
        self._worker_thread: QThread | None = None
        self._worker: ImageGenerationWorker | None = None
        self._last_qimage: QImage | None = None
        self._active_seed: int | None = None
        self._last_seed: int | None = None

        self._build_ui()
        self._populate_models()
        self._connect_signals()

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(2)
        splitter.setChildrenCollapsible(False)

        # Left control panel
        control_panel = self._build_control_panel()
        splitter.addWidget(control_panel)

        # Right image viewer viewport
        self.image_viewer = ImageViewer(self)
        splitter.addWidget(self.image_viewer)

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

        title = QLabel("Image Generation", panel)
        title.setObjectName("panelTitle")
        header_block.addWidget(title)

        subtitle = QLabel("Concept art, lookdev & material ideation", panel)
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
        self.model_dropdown.setToolTip("Select the local text-to-image diffusion model to run.")
        layout.addWidget(self.model_dropdown)

        self.model_status_label = QLabel("", panel)
        self.model_status_label.setObjectName("panelSubtitle")
        self.model_status_label.setWordWrap(True)
        layout.addWidget(self.model_status_label)

        # Resolution section
        res_label = QLabel("RESOLUTION", panel)
        res_label.setObjectName("sectionLabel")
        layout.addWidget(res_label)

        self.resolution_dropdown = QComboBox(panel)
        self.resolution_dropdown.setObjectName("modelDropdown")
        self.resolution_dropdown.setCursor(Qt.CursorShape.PointingHandCursor)
        self.resolution_dropdown.addItem("1024 × 1024 (High Quality)", userData=(1024, 1024))
        self.resolution_dropdown.addItem("768 × 768 (Balanced / Fast)", userData=(768, 768))
        self.resolution_dropdown.addItem("512 × 512 (Quick Draft)", userData=(512, 512))
        self.resolution_dropdown.addItem("1024 × 576 (16:9 Wide)", userData=(1024, 576))
        self.resolution_dropdown.addItem("576 × 1024 (9:16 Portrait)", userData=(576, 1024))
        self.resolution_dropdown.setToolTip("Output image width and height in pixels. Higher resolutions give finer detail but take slightly longer.")
        layout.addWidget(self.resolution_dropdown)

        # Seed section
        seed_label = QLabel("SEED", panel)
        seed_label.setObjectName("sectionLabel")
        layout.addWidget(seed_label)

        seed_row = QHBoxLayout()
        seed_row.setContentsMargins(0, 0, 0, 0)
        seed_row.setSpacing(6)

        self.seed_spinbox = QSpinBox(panel)
        self.seed_spinbox.setRange(-1, 2_147_483_647)
        self.seed_spinbox.setValue(-1)
        self.seed_spinbox.setSpecialValueText("Random")
        self.seed_spinbox.setToolTip(
            "Leave on Random (-1) for a fresh seed each run, or enter a fixed seed for reproducible results."
        )
        seed_row.addWidget(self.seed_spinbox, stretch=1)

        self.seed_random_button = QPushButton("Random", panel)
        self.seed_random_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.seed_random_button.setToolTip("Reset seed to Random (-1)")
        seed_row.addWidget(self.seed_random_button)

        self.seed_reuse_button = QPushButton("Reuse Last", panel)
        self.seed_reuse_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.seed_reuse_button.setToolTip("Lock the seed used by the most recent generation")
        self.seed_reuse_button.setEnabled(False)
        seed_row.addWidget(self.seed_reuse_button)

        layout.addLayout(seed_row)

        # Prompt section
        prompt_label = QLabel("PROMPT", panel)
        prompt_label.setObjectName("sectionLabel")
        layout.addWidget(prompt_label)

        self.prompt_input = QPlainTextEdit(panel)
        self.prompt_input.setObjectName("promptInput")
        self.prompt_input.setPlaceholderText(
            "Describe your 3D asset, environment, material, lighting, and mood...\n\n"
            "e.g. Hard-surface sci-fi helmet, brushed titanium with worn edge "
            "scratches, studio rim lighting, neutral backdrop, 3D concept render"
        )
        self.prompt_input.setMinimumHeight(180)
        self.prompt_input.setToolTip("Describe the subject, materials, lighting, camera angle, and style to generate.")
        layout.addWidget(self.prompt_input, stretch=1)

        # Progress readout & bar above Generate button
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
        self.progress_percent_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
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
        self.generate_button = QPushButton("Generate Image", panel)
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
        self.seed_random_button.clicked.connect(lambda: self.seed_spinbox.setValue(-1))
        self.seed_reuse_button.clicked.connect(self._on_reuse_last_seed)
        self.generate_button.clicked.connect(self._on_generate_clicked)
        self.image_viewer.image_saved.connect(
            lambda path: self._set_status(f"Saved: {Path(path).name}")
        )
        self.image_viewer.set_send_targets_provider(self._get_send_targets)
        self.image_viewer.send_to_requested.connect(self._on_send_to_workspace)

    def _get_send_targets(self) -> list[tuple[str, str]]:
        top_window = self.window()
        if hasattr(top_window, "get_image_target_workspaces"):
            return top_window.get_image_target_workspaces(exclude_tab_id=self.tab_id)
        return []

    def _on_send_to_workspace(self, target_tab_id: str) -> None:
        if self._last_qimage is None or self._last_qimage.isNull():
            return
        top_window = self.window()
        if hasattr(top_window, "send_image_to_workspace"):
            pil_img = qimage_to_pil(self._last_qimage)
            top_window.send_image_to_workspace(
                target_tab_id,
                pil_img,
                label="Generated Image",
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
            self.generate_button.setToolTip("Install a model in the Models tab before generating")
        busy = self._worker_thread is not None and self._worker_thread.isRunning()
        self.generate_button.setEnabled((not busy) and self._model_ready)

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
        stage = label or getattr(self, "_current_stage_label", "") or "Working..."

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

    def _on_reuse_last_seed(self) -> None:
        if self._last_seed is not None:
            self.seed_spinbox.setValue(self._last_seed)

    def _set_busy(self, busy: bool) -> None:
        self.generate_button.setEnabled((not busy) and getattr(self, "_model_ready", True))
        self.model_dropdown.setEnabled(not busy)
        self.resolution_dropdown.setEnabled(not busy)
        self.seed_spinbox.setEnabled(not busy)
        self.seed_random_button.setEnabled(not busy)
        self.seed_reuse_button.setEnabled((not busy) and (self._last_seed is not None))
        self.generate_button.setText("Generating..." if busy else "Generate Image")

    def unload_model(self) -> None:
        if self._active_model is not None:
            self._active_model.unload()
            self._active_model = None

    def _on_generate_clicked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        prompt = self.prompt_input.toPlainText().strip()
        if not prompt:
            QMessageBox.information(
                self,
                "Prompt Required",
                "Please enter a prompt before generating an image.",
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
        res_data = self.resolution_dropdown.currentData()
        width, height = res_data if isinstance(res_data, tuple) else (None, None)
        raw_seed = self.seed_spinbox.value()
        seed = random.randint(0, 2_147_483_647) if raw_seed < 0 else raw_seed
        self._active_seed = seed
        request = GenerationRequest(prompt=prompt, width=width, height=height, seed=seed)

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
        self._last_qimage = qimage
        self._last_seed = self._active_seed
        self.seed_reuse_button.setEnabled(self._last_seed is not None)
        self.image_viewer.set_image(QPixmap.fromImage(qimage))
        self._update_model_status_hint()
        if self._last_seed is not None:
            self._set_status(f"Image generated (seed: {self._last_seed})")
        else:
            self._set_status("Image generated")

    def _on_generation_error(self, message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_percent_label.setText("")
        if message == CANCELLED_SENTINEL:
            self._set_status("Cancelled")
            return
        self._set_status("Generation failed")
        QMessageBox.critical(self, "Generation Error", message)

    def _on_thread_finished(self) -> None:
        self._worker_thread = None
        self._worker = None
        self._set_busy(False)

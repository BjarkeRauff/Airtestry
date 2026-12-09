"""Animation workspace tab — text-to-3D human skeletal motion via NVIDIA Kimodo."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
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

from airtestry.backends.animation import (
    AnimationRegistry,
    AnimationRequest,
    AnimationResult,
    BaseAnimationModel,
)
from airtestry.backends.animation.kimodo import KimodoSomaModel
from airtestry.core.paths import OUTPUTS_DIR
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.ui.model_availability import sync_model_dropdown
from airtestry.ui.widgets.skeleton_viewport_3d import SkeletonViewport3D
from airtestry.workspaces.animation.worker import AnimationGenWorker


@WorkspaceRegistry.register
class AnimationWorkspaceTab(BaseWorkspaceTab):
    """Text-to-3D skeletal animation workspace powered by NVIDIA Kimodo."""

    tab_id = "animation"
    tab_title = "Animation"
    tab_order = 40
    tab_description = "Generate 3D human skeletal animations from text prompts with NVIDIA Kimodo and export BVH/NPZ."
    accepts_image_input = False

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active_model: BaseAnimationModel | None = None
        self._worker_thread: QThread | None = None
        self._worker: AnimationGenWorker | None = None
        self._last_result: AnimationResult | None = None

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

        control_panel = self._build_control_panel()
        splitter.addWidget(control_panel)

        self.viewport = SkeletonViewport3D(self)
        splitter.addWidget(self.viewport)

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
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Scrollable settings body
        scroll = QScrollArea(panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setObjectName("transparentContainer")

        scroll_content = QWidget(scroll)
        scroll_content.setObjectName("transparentContainer")
        form = QVBoxLayout(scroll_content)
        form.setContentsMargins(18, 18, 18, 16)
        form.setSpacing(12)

        # Header
        title = QLabel("Animation", scroll_content)
        title.setObjectName("panelTitle")
        form.addWidget(title)

        subtitle = QLabel("Text-to-3D human skeletal motion (BVH & NPZ export)", scroll_content)
        subtitle.setObjectName("panelSubtitle")
        subtitle.setWordWrap(True)
        form.addWidget(subtitle)

        # Model selector
        model_lbl = QLabel("MODEL", scroll_content)
        model_lbl.setObjectName("sectionLabel")
        form.addWidget(model_lbl)

        self.model_combo = QComboBox(scroll_content)
        self.model_combo.setToolTip("Select the local text-to-3D motion diffusion model (e.g. Kimodo-SOMA).")
        form.addWidget(self.model_combo)

        self.model_status_label = QLabel("", scroll_content)
        self.model_status_label.setObjectName("panelSubtitle")
        self.model_status_label.setWordWrap(True)
        form.addWidget(self.model_status_label)

        # Motion prompt
        prompt_lbl = QLabel("MOTION PROMPT", scroll_content)
        prompt_lbl.setObjectName("sectionLabel")
        form.addWidget(prompt_lbl)

        self.prompt_edit = QPlainTextEdit(scroll_content)
        self.prompt_edit.setPlaceholderText(
            "Describe the character motion...\n"
            "e.g. A person walks forward confidently, stops, and waves with their right hand."
        )
        self.prompt_edit.setMinimumHeight(105)
        self.prompt_edit.setMaximumHeight(180)
        self.prompt_edit.setToolTip("Describe the desired human body action, speed, direction, and gestures.")
        form.addWidget(self.prompt_edit)

        # Duration slider (2.0s - 10.0s in 0.5s increments -> 4..20)
        dur_header = QHBoxLayout()
        dur_header.setContentsMargins(0, 0, 0, 0)
        dur_lbl = QLabel("DURATION", scroll_content)
        dur_lbl.setObjectName("sectionLabel")
        self.duration_readout = QLabel("5.0 s (150 frames @ 30 FPS)", scroll_content)
        self.duration_readout.setObjectName("panelSubtitle")
        dur_header.addWidget(dur_lbl)
        dur_header.addStretch()
        dur_header.addWidget(self.duration_readout)
        form.addLayout(dur_header)

        self.duration_slider = QSlider(Qt.Orientation.Horizontal, scroll_content)
        self.duration_slider.setRange(4, 20)  # value * 0.5 seconds
        self.duration_slider.setValue(10)  # 5.0 seconds
        self.duration_slider.setTickPosition(QSlider.TickPosition.NoTicks)
        self.duration_slider.setToolTip("Length of the generated animation clip in seconds (at 30 FPS).")
        form.addWidget(self.duration_slider)

        # Denoising steps + Seed row
        params_row = QHBoxLayout()
        params_row.setContentsMargins(0, 4, 0, 0)
        params_row.setSpacing(10)

        steps_col = QVBoxLayout()
        steps_col.setSpacing(4)
        steps_lbl = QLabel("DIFFUSION STEPS", scroll_content)
        steps_lbl.setObjectName("sectionLabel")
        self.steps_spin = QSpinBox(scroll_content)
        self.steps_spin.setRange(20, 100)
        self.steps_spin.setSingleStep(10)
        self.steps_spin.setValue(50)
        self.steps_spin.setToolTip("50 steps is fast; 100 steps gives highest motion fidelity.")
        steps_col.addWidget(steps_lbl)
        steps_col.addWidget(self.steps_spin)

        seed_col = QVBoxLayout()
        seed_col.setSpacing(4)
        seed_lbl = QLabel("SEED (-1 RANDOM)", scroll_content)
        seed_lbl.setObjectName("sectionLabel")
        self.seed_spin = QSpinBox(scroll_content)
        self.seed_spin.setRange(-1, 2_147_483_647)
        self.seed_spin.setValue(-1)
        self.seed_spin.setToolTip("Random seed for motion generation (-1 picks a fresh random seed every run).")
        seed_col.addWidget(seed_lbl)
        seed_col.addWidget(self.seed_spin)

        params_row.addLayout(steps_col, stretch=1)
        params_row.addLayout(seed_col, stretch=1)
        form.addLayout(params_row)

        # Export rig option
        self.tpose_checkbox = QCheckBox("Export BVH in standard T-Pose", scroll_content)
        self.tpose_checkbox.setChecked(True)
        self.tpose_checkbox.setToolTip(
            "Use standard T-pose rest pose for BVH export (recommended for Blender, Maya, and Unreal Engine)."
        )
        form.addWidget(self.tpose_checkbox)

        # VRAM safety note
        vram_note = QLabel(
            "Low-VRAM Mode: Llama-3-8B text encoder runs on CPU so GPU VRAM stays under ~3 GB.",
            scroll_content,
        )
        vram_note.setObjectName("panelSubtitle")
        vram_note.setWordWrap(True)
        form.addWidget(vram_note)

        form.addStretch()
        scroll.setWidget(scroll_content)
        layout.addWidget(scroll, stretch=1)

        # Fixed footer: progress + Generate button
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

        self.generate_btn = QPushButton("Generate Animation", footer)
        self.generate_btn.setObjectName("primaryButton")
        self.generate_btn.setMinimumHeight(40)
        self.generate_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        footer_layout.addWidget(self.generate_btn)

        layout.addWidget(footer)
        return panel

    def _populate_models(self) -> None:
        sync_model_dropdown(self.model_combo, AnimationRegistry.list_models())
        self._refresh_model_status()

    def on_activated(self) -> None:
        if self._worker_thread is None:
            self._populate_models()

    def _connect_signals(self) -> None:
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        self.duration_slider.valueChanged.connect(self._on_duration_changed)
        self.generate_btn.clicked.connect(lambda _c=False: self._on_generate_clicked())
        self.viewport.export_fbx_requested.connect(self._on_export_fbx)
        self.viewport.export_bvh_requested.connect(self._on_export_bvh)
        self.viewport.export_npz_requested.connect(self._on_export_npz)

    def _selected_model_id(self) -> str:
        data = self.model_combo.currentData()
        return str(data) if data else ""

    def _get_or_create_model(self) -> BaseAnimationModel:
        model_id = self._selected_model_id()
        if self._active_model is not None and self._active_model.model_id == model_id:
            return self._active_model
        if self._active_model is not None:
            self._active_model.unload()
        self._active_model = AnimationRegistry.create(model_id)
        return self._active_model

    def _refresh_model_status(self) -> None:
        model_id = self._selected_model_id()
        if not model_id:
            self._model_ready = False
            self.model_status_label.setText("No animation models registered.")
            self.generate_btn.setEnabled(False)
            return

        model = AnimationRegistry.create(model_id)
        self._model_ready = model.is_downloaded()
        if isinstance(model, KimodoSomaModel):
            has_ckpt = model.is_checkpoint_downloaded()
            has_llama = model.is_llama_downloaded()
            if has_ckpt and has_llama:
                self.model_status_label.setText("✓ Kimodo-SOMA-RP & Llama-3-8B installed locally.")
                self.generate_btn.setToolTip("")
            else:
                missing: list[str] = []
                if not has_ckpt:
                    missing.append("Kimodo-SOMA-RP v1.2")
                if not has_llama:
                    missing.append("Meta-Llama-3-8B-Instruct")
                self.model_status_label.setText(
                    f"Missing: {', '.join(missing)}. Open the Models tab to download/import."
                )
                self.generate_btn.setToolTip("Install missing Kimodo weights in the Models tab first")
        else:
            status = "✓ Installed locally." if self._model_ready else "Not installed (see Models tab)."
            self.model_status_label.setText(status)
            self.generate_btn.setToolTip("" if self._model_ready else "Install model in the Models tab first")
        self.generate_btn.setEnabled((self._worker_thread is None) and self._model_ready)

    def _on_model_changed(self) -> None:
        self._refresh_model_status()

    def _on_duration_changed(self, value: int) -> None:
        sec = value * 0.5
        frames = int(round(sec * 30.0))
        self.duration_readout.setText(f"{sec:.1f} s ({frames} frames @ 30 FPS)")

    def _set_busy(self, busy: bool, status_text: str = "") -> None:
        self.generate_btn.setEnabled((not busy) and getattr(self, "_model_ready", True))
        self.model_combo.setEnabled(not busy)
        self.prompt_edit.setEnabled(not busy)
        self.duration_slider.setEnabled(not busy)
        self.steps_spin.setEnabled(not busy)
        self.seed_spin.setEnabled(not busy)
        self.tpose_checkbox.setEnabled(not busy)
        if busy:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.show()
        else:
            self.progress_bar.hide()
        if status_text:
            self.status_label.setText(status_text)

    def _on_generate_clicked(self) -> None:
        if self._worker_thread is not None:
            return

        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "Missing Prompt", "Please enter a motion description prompt first.")
            return

        model = self._get_or_create_model()
        if not model.is_downloaded():
            self._refresh_model_status()
            QMessageBox.information(
                self,
                "Model Weights Required",
                "Required Kimodo animation weights are not installed locally yet.\n\n"
                "Open the Models tab -> Animation to Quick Download Kimodo-SOMA-RP v1.2 "
                "and Import Meta-Llama-3-8B-Instruct.",
            )
            return

        # Release GPU models in other tabs before loading Kimodo
        win = self.window()
        if isinstance(win, QMainWindow) and hasattr(win, "release_other_workspace_models"):
            win.release_other_workspace_models(self)

        seed_val = self.seed_spin.value()
        request = AnimationRequest(
            prompt=prompt,
            duration_sec=self.duration_slider.value() * 0.5,
            fps=30.0,
            diffusion_steps=self.steps_spin.value(),
            seed=None if seed_val < 0 else seed_val,
            standard_tpose=self.tpose_checkbox.isChecked(),
        )

        self._set_busy(True, "Preparing Kimodo animation pipeline...")

        thread = QThread(self)
        worker = AnimationGenWorker(model, request)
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

    def _on_worker_finished(self, result: AnimationResult) -> None:
        self._last_result = result
        self.viewport.set_motion(
            joints=result.joints,
            parents=result.parents,
            fps=result.fps,
            has_bvh=result.bvh_path is not None and result.bvh_path.is_file(),
            has_npz=result.npz_path is not None and result.npz_path.is_file(),
        )
        self._set_busy(
            False,
            f"Generated {result.frame_count} frames ({result.duration_sec:.1f}s @ {result.fps:.0f} FPS) • Seed {result.seed}",
        )

    def _on_worker_failed(self, error_message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        if error_message == CANCELLED_SENTINEL:
            self._set_busy(False, "Cancelled.")
            return
        self._set_busy(False, f"Generation failed: {error_message}")
        QMessageBox.critical(self, "Animation Generation Failed", error_message)

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None
        if self._worker_thread is not None:
            self._worker_thread.deleteLater()
            self._worker_thread = None

    def _default_export_stem(self) -> str:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"kimodo_motion_{stamp}"

    def _on_export_fbx(self) -> None:
        if self._last_result is None:
            return
        from airtestry.core.fbx_exporter import export_skeleton_to_fbx

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        default_path = str(OUTPUTS_DIR / f"{self._default_export_stem()}.fbx")
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export FBX Animation",
            default_path,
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
            )
            self.status_label.setText(f"Exported FBX: {saved.name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "FBX Export Failed", str(exc))

    def _on_export_bvh(self) -> None:
        if self._last_result is None:
            return
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        default_path = str(OUTPUTS_DIR / f"{self._default_export_stem()}.bvh")
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export BVH Animation",
            default_path,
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
        default_path = str(OUTPUTS_DIR / f"{self._default_export_stem()}.npz")
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Export NPZ Motion Data",
            default_path,
            "NumPy Motion Archive (*.npz);;All Files (*.*)",
        )
        if not dest:
            return
        try:
            saved = self._last_result.export_npz(Path(dest))
            self.status_label.setText(f"Exported NPZ: {saved.name}")
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "NPZ Export Failed", str(exc))

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._refresh_model_status()

    def unload_model(self) -> None:
        if self._active_model is not None and self._active_model.is_loaded:
            self._active_model.unload()

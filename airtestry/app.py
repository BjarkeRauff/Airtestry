"""Application bootstrap for Airtestry."""

from __future__ import annotations

import sys

from PySide6.QtGui import QSurfaceFormat
from PySide6.QtWidgets import QApplication

from airtestry.backends.animation import register_builtin_animation_models
from airtestry.backends.geometry import register_builtin_geometry_models
from airtestry.backends.imagediffusion import register_builtin_imagediffusion_models
from airtestry.backends.imageupscale import register_builtin_imageupscale_models
from airtestry.backends.mocap import register_builtin_mocap_models
from airtestry.backends.videogen import register_builtin_videogen_models
from airtestry.core.paths import ensure_model_directories
from airtestry.theme import apply_theme
from airtestry.ui.main_window import MainWindow
from airtestry.workspaces import register_builtin_workspaces


def _configure_gpu_runtime() -> None:
    """Enable Blackwell/CUDA performance flags when PyTorch CUDA is available."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")
    except ImportError:
        pass


def create_application(argv: list[str] | None = None) -> tuple[QApplication, MainWindow]:
    """Create and configure the QApplication and MainWindow."""
    _configure_gpu_runtime()
    gl_format = QSurfaceFormat()
    gl_format.setDepthBufferSize(24)
    gl_format.setSamples(4)
    QSurfaceFormat.setDefaultFormat(gl_format)

    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Airtestry")
    app.setOrganizationName("Airtestry")

    ensure_model_directories()
    apply_theme(app)
    register_builtin_imagediffusion_models()
    register_builtin_imageupscale_models()
    register_builtin_geometry_models()
    register_builtin_animation_models()
    register_builtin_mocap_models()
    register_builtin_videogen_models()
    register_builtin_workspaces()

    window = MainWindow()
    return app, window


def run() -> int:
    """Launch the Airtestry desktop application."""
    app, window = create_application()
    window.show()
    return app.exec()

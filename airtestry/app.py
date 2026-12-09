"""Application bootstrap for Airtestry."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import sys

from PySide6.QtGui import QIcon, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from airtestry import __version__
from airtestry.backends.animation import register_builtin_animation_models
from airtestry.backends.geometry import register_builtin_geometry_models
from airtestry.backends.imagediffusion import register_builtin_imagediffusion_models
from airtestry.backends.imageupscale import register_builtin_imageupscale_models
from airtestry.backends.mocap import register_builtin_mocap_models
from airtestry.backends.videogen import register_builtin_videogen_models
from airtestry.core.paths import PROJECT_ROOT, ensure_model_directories
from airtestry.theme import apply_theme
from airtestry.ui.main_window import MainWindow
from airtestry.workspaces import register_builtin_workspaces


def _configure_gpu_runtime() -> None:
    """Enable Blackwell/CUDA performance flags when PyTorch CUDA is available."""
    if sys.platform != "win32":
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            from airtestry.core.settings import apply_vram_limit

            apply_vram_limit()
    except ImportError:
        pass


def create_application(argv: list[str] | None = None) -> tuple[QApplication, MainWindow]:
    """Create and configure the QApplication and MainWindow."""
    third_party_dir = str(PROJECT_ROOT / "third_party")
    if third_party_dir not in sys.path:
        sys.path.append(third_party_dir)

    _configure_gpu_runtime()
    from airtestry.core.file_dialogs import install_remember_file_dialogs

    install_remember_file_dialogs()

    # Set Windows AppUserModelID BEFORE QApplication initializes COM/Shell so the
    # taskbar and Task Manager associate the process with Airtestry's icon immediately.
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Airtestry.Studio.1")
        except Exception:  # noqa: BLE001
            pass

    gl_format = QSurfaceFormat()
    gl_format.setDepthBufferSize(24)
    gl_format.setSamples(4)
    QSurfaceFormat.setDefaultFormat(gl_format)

    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("Airtestry")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("Airtestry")

    icon_path = Path(__file__).resolve().parent / "theme" / "airtestry.ico"
    if not icon_path.is_file():
        icon_path = Path(__file__).resolve().parent / "theme" / "logo.png"
    app_icon: QIcon | None = None
    if icon_path.is_file():
        app_icon = QIcon(str(icon_path))
        app.setWindowIcon(app_icon)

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
    if app_icon is not None:
        window.setWindowIcon(app_icon)
    # Apply native Win32 class & window icons BEFORE show() so Windows Shell / Taskbar /
    # Task Manager see the Airtestry logo on the very first HSHELL_WINDOWCREATED event.
    window._apply_windows_native_icon()
    return app, window


def run() -> int:
    """Launch the Airtestry desktop application."""
    app, window = create_application()
    window.show()
    return app.exec()

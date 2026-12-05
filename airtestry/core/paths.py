"""Centralized filesystem paths for Airtestry models and outputs."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
HDRIS_DIR: Path = PROJECT_ROOT / "assets" / "hdris"
PREVIEW_MESHES_DIR: Path = PROJECT_ROOT / "assets" / "preview_meshes"
TRELLIS2_VENV_PYTHON: Path = (
    PROJECT_ROOT / ".venv_trellis2" / "Scripts" / "python.exe"
    if sys.platform == "win32"
    else PROJECT_ROOT / ".venv_trellis2" / "bin" / "python"
)

# Category subfolders under models/ for clean management across AI workflows
IMAGE_DIFFUSION_MODELS_DIR: Path = MODELS_DIR / "_imagediffusion"
IMAGE_UPSCALE_MODELS_DIR: Path = MODELS_DIR / "_imageupscale"
GEOMETRY_MODELS_DIR: Path = MODELS_DIR / "_geometry"
ANIMATION_MODELS_DIR: Path = MODELS_DIR / "_animation"
MOCAP_MODELS_DIR: Path = MODELS_DIR / "_mocap"
VIDEO_GEN_MODELS_DIR: Path = MODELS_DIR / "_videogen"
RIGGING_MODELS_DIR: Path = MODELS_DIR / "_rigging"


def ensure_model_directories() -> None:
    """Create the root models/ directory and workflow-specific subfolders if missing."""
    IMAGE_DIFFUSION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_UPSCALE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    GEOMETRY_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ANIMATION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MOCAP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_GEN_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RIGGING_MODELS_DIR.mkdir(parents=True, exist_ok=True)

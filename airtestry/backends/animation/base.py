"""Abstract base classes and data structures for 3D skeletal animation backends."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

AnimationProgressCallback = Callable[[int, int, str], None]


@dataclass(slots=True)
class AnimationRequest:
    """Parameters for a text-to-3D-animation generation request."""

    prompt: str
    duration_sec: float = 5.0
    fps: float = 30.0
    diffusion_steps: int = 100
    seed: int | None = None
    standard_tpose: bool = False
    post_process: bool = False


@dataclass(slots=True)
class AnimationResult:
    """Output of an animation generation call."""

    joints: np.ndarray  # (T, J, 3) float32 global joint positions in meters (Y-up)
    parents: list[int]  # length J, -1 for root
    joint_names: list[str]
    fps: float
    prompt: str
    seed: int
    model_id: str
    bvh_path: Path | None = None
    npz_path: Path | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def frame_count(self) -> int:
        return int(self.joints.shape[0]) if self.joints is not None and self.joints.ndim == 3 else 0

    @property
    def joint_count(self) -> int:
        return int(self.joints.shape[1]) if self.joints is not None and self.joints.ndim == 3 else 0

    @property
    def duration_sec(self) -> float:
        return self.frame_count / max(1.0, float(self.fps))

    def export_bvh(self, destination: Path) -> Path:
        """Copy the staged BVH animation to destination."""
        if self.bvh_path is None or not self.bvh_path.is_file():
            raise RuntimeError("No BVH file was generated for this animation.")
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.bvh_path, dest)
        return dest

    def export_npz(self, destination: Path) -> Path:
        """Copy the staged NPZ motion data to destination."""
        if self.npz_path is None or not self.npz_path.is_file():
            raise RuntimeError("No NPZ file was generated for this animation.")
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.npz_path, dest)
        return dest


class BaseAnimationModel(ABC):
    """Abstract interface implemented by all Airtestry 3D animation backends."""

    model_id: str = ""
    display_name: str = ""
    repo_id: str = ""
    local_dir: Path = Path()

    @abstractmethod
    def is_downloaded(self) -> bool:
        """Return True when all required model files are present locally."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True when the model is loaded in memory."""

    @abstractmethod
    def load(self, progress_callback: AnimationProgressCallback | None = None) -> None:
        """Load the model into memory."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights from GPU and CPU memory."""

    @abstractmethod
    def generate(
        self,
        request: AnimationRequest,
        progress_callback: AnimationProgressCallback | None = None,
    ) -> AnimationResult:
        """Run text-to-animation inference and return an AnimationResult."""

"""Abstract base classes and data structures for single-video 3D motion capture backends."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

MocapProgressCallback = Callable[[int, int, str], None]


@dataclass(slots=True)
class DetectedPerson:
    """Single detected person bounding box on the reference frame."""

    person_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    area: float


@dataclass(slots=True)
class FootLockSettings:
    """Motion correction / foot-locking parameters."""

    enabled: bool = True
    preset: str = "normal"  # "weak" | "normal" | "strong"
    auto_floor: bool = True
    floor_y: float = 0.0


@dataclass(slots=True)
class MocapRequest:
    """Parameters for a single-video 3D motion capture reconstruction request."""

    video_path: Path
    start_sec: float | None = None
    end_sec: float | None = None
    track_mode: str = "single"  # "single" | "selected" | "all"
    person_index: int = 0
    person_indices: list[int] = field(default_factory=lambda: [0])
    static_camera: bool = True
    smooth_motion: bool = True
    foot_lock: FootLockSettings = field(default_factory=FootLockSettings)


@dataclass(slots=True)
class CameraTrack:
    """Reconstructed per-frame 3D camera pose & lens intrinsics (+Y up world, meters)."""

    positions: np.ndarray  # (T, 3) float32 world-space camera eye position (meters)
    rotations: np.ndarray  # (T, 3, 3) float32 camera-to-world R_c2w (OpenCV cols: +X right, +Y down, +Z fwd)
    fov_y_deg: float = 45.0
    focal_length_mm: float = 35.0
    image_width: int = 1920
    image_height: int = 1080


@dataclass(slots=True)
class PersonMocapTrack:
    """Reconstructed 3D skeletal track for one actor in a multi-person capture."""

    label: str
    joints: np.ndarray  # (T, J, 3) float32 active global joint positions
    raw_joints: np.ndarray  # (T, J, 3) float32 uncorrected global joint positions
    foot_contacts: np.ndarray | None = None  # (T, 2) bool
    contact_probs: np.ndarray | None = None  # (T, 6) float32
    floor_y: float = 0.0
    smplx_global: dict[str, Any] | None = None
    bvh_path: Path | None = None
    npz_path: Path | None = None


@dataclass(slots=True)
class MocapResult:
    """Output of a single-video 3D motion capture run (1 or more tracked actors)."""

    joints: np.ndarray  # (T, J, 3) float32 active global joint positions (primary actor)
    raw_joints: np.ndarray  # (T, J, 3) float32 uncorrected global joint positions (primary actor)
    parents: list[int]  # length J, -1 for root
    joint_names: list[str]
    fps: float
    video_path: Path
    model_id: str
    start_frame: int = 0
    foot_contacts: np.ndarray | None = None  # (T, 2) bool: [left_locked, right_locked]
    contact_probs: np.ndarray | None = None  # (T, 6) float32: sigmoid(static_conf_logits)
    floor_y: float = 0.0
    left_ankle_idx: int = 7
    right_ankle_idx: int = 8
    left_toe_idx: int = 10
    right_toe_idx: int = 11
    left_hip_idx: int = 1
    right_hip_idx: int = 2
    left_knee_idx: int = 4
    right_knee_idx: int = 5
    smplx_global: dict[str, Any] | None = None
    bvh_path: Path | None = None
    npz_path: Path | None = None
    tracks: list[PersonMocapTrack] = field(default_factory=list)
    camera: CameraTrack | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def person_count(self) -> int:
        return len(self.tracks) if self.tracks else 1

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
        """Copy the primary actor's staged BVH animation to destination."""
        if self.bvh_path is None or not self.bvh_path.is_file():
            raise RuntimeError("No BVH file was generated for this capture.")
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.bvh_path, dest)
        return dest

    def export_all_bvh(self, destination_dir: Path, prefix: str) -> list[Path]:
        """Export every tracked actor's BVH into destination_dir."""
        dest_dir = Path(destination_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        source_tracks = self.tracks if self.tracks else []
        for idx, tr in enumerate(source_tracks, start=1):
            if tr.bvh_path is not None and tr.bvh_path.is_file():
                out_p = dest_dir / f"{prefix}_person{idx:02d}.bvh"
                shutil.copy2(tr.bvh_path, out_p)
                saved.append(out_p)
        if not saved and self.bvh_path is not None and self.bvh_path.is_file():
            out_p = dest_dir / f"{prefix}.bvh"
            shutil.copy2(self.bvh_path, out_p)
            saved.append(out_p)
        return saved

    def export_npz(self, destination: Path) -> Path:
        """Copy the primary actor's staged NPZ motion archive to destination."""
        if self.npz_path is None or not self.npz_path.is_file():
            raise RuntimeError("No NPZ file was generated for this capture.")
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.npz_path, dest)
        return dest

    def export_all_npz(self, destination_dir: Path, prefix: str) -> list[Path]:
        """Export every tracked actor's AMASS NPZ into destination_dir."""
        dest_dir = Path(destination_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []
        source_tracks = self.tracks if self.tracks else []
        for idx, tr in enumerate(source_tracks, start=1):
            if tr.npz_path is not None and tr.npz_path.is_file():
                out_p = dest_dir / f"{prefix}_person{idx:02d}_amass.npz"
                shutil.copy2(tr.npz_path, out_p)
                saved.append(out_p)
        if not saved and self.npz_path is not None and self.npz_path.is_file():
            out_p = dest_dir / f"{prefix}_amass.npz"
            shutil.copy2(self.npz_path, out_p)
            saved.append(out_p)
        return saved


class BaseMocapModel(ABC):
    """Abstract interface implemented by all Airtestry motion capture backends."""

    model_id: str = ""
    display_name: str = ""

    @abstractmethod
    def is_downloaded(self) -> bool:
        """Return True when all required weights are installed locally."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True when any sub-model is currently loaded in memory."""

    @abstractmethod
    def detect_people(self, frame_rgb: np.ndarray) -> list[DetectedPerson]:
        """Detect candidate people on a single RGB frame for subject selection."""

    @abstractmethod
    def unload(self) -> None:
        """Release any loaded models from GPU/CPU memory."""

    @abstractmethod
    def reconstruct(
        self,
        request: MocapRequest,
        progress_callback: MocapProgressCallback | None = None,
    ) -> MocapResult:
        """Run full single-video 3D motion capture and return a MocapResult."""

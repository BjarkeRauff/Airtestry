"""Abstract base classes and data structures for local Image-to-Video / Text-to-Video backends."""

from __future__ import annotations

import shutil
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PIL import Image

VideoProgressCallback = Callable[[int, int, str], None]

DEFAULT_NEGATIVE_PROMPT: str = (
    "blurry, out of focus, overexposed, static, flickering, jittery, distorted, "
    "deformed, extra limbs, fused fingers, low quality, worst quality, "
    "jpeg artifacts, watermark, subtitles, text, logo, ugly, messy background"
)


@dataclass(slots=True)
class VideoGenRequest:
    """Parameters for an Image-to-Video or Text-to-Video generation run."""

    prompt: str
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    start_image: Image.Image | None = None
    end_image: Image.Image | None = None
    width: int = 832
    height: int = 480
    num_frames: int = 49  # Wan requires 4k + 1 frames (e.g. 33, 49, 81, 121)
    fps: int = 24
    num_inference_steps: int = 20
    guidance_scale: float = 2.5
    seed: int | None = None


@dataclass(slots=True)
class VideoGenResult:
    """Output of a video generation run."""

    frames: list[Image.Image]
    fps: int
    prompt: str
    seed: int
    model_id: str
    mp4_path: Path | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    @property
    def duration_sec(self) -> float:
        return self.frame_count / max(1.0, float(self.fps))

    def export_mp4(self, destination: Path) -> Path:
        """Copy the staged MP4 video to destination."""
        if self.mp4_path is None or not self.mp4_path.is_file():
            raise RuntimeError("No MP4 file was staged for this video.")
        dest = Path(destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.mp4_path, dest)
        return dest


class BaseVideoGenModel(ABC):
    """Abstract interface implemented by all Airtestry video generation backends."""

    model_id: str = ""
    display_name: str = ""
    repo_id: str = ""
    local_dir: Path = Path()
    supports_end_frame: bool = False

    @abstractmethod
    def is_downloaded(self) -> bool:
        """Return True when all required model files exist locally."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Return True when the model is loaded in memory."""

    @abstractmethod
    def load(self, progress_callback: VideoProgressCallback | None = None) -> None:
        """Load the model into memory."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights from GPU and CPU memory."""

    @abstractmethod
    def generate(
        self,
        request: VideoGenRequest,
        progress_callback: VideoProgressCallback | None = None,
    ) -> VideoGenResult:
        """Run video generation and return a VideoGenResult."""

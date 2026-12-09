"""Standalone ExMR single-video 3D motion capture backend (8 GB VRAM safe)."""

from __future__ import annotations

import atexit
import gc
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from airtestry.backends.imagediffusion.base import capture_tqdm_progress
from airtestry.backends.mocap.base import (
    BaseMocapModel,
    CameraTrack,
    DetectedPerson,
    FootLockSettings,
    MocapProgressCallback,
    MocapRequest,
    MocapResult,
    PersonMocapTrack,
)
from airtestry.backends.mocap.foot_lock import apply_foot_locking
from airtestry.backends.mocap.registry import MocapRegistry
from airtestry.core.paths import MOCAP_MODELS_DIR, PROJECT_ROOT

_STAGING_DIRS: list[Path] = []


def _cleanup_staging_dirs() -> None:
    for path in _STAGING_DIRS:
        shutil.rmtree(path, ignore_errors=True)


atexit.register(_cleanup_staging_dirs)

# SMPL-X 55-joint parent hierarchy (body 22 + jaw/eyes 3 + left hand 15 + right hand 15)
SMPLX_55_PARENTS: list[int] = [
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
    15, 15, 15,
    20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38,
    21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53,
]


def _link_or_copy(src: Path, dst: Path) -> None:
    """Create a hardlink/symlink (or fallback copy) without duplicating GBs of weights."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if dst.samefile(src):
                return
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        try:
            dst.symlink_to(src)
        except OSError:
            shutil.copy2(src, dst)


def _install_lap_shim_if_missing() -> None:
    """Provide a pure-Python scipy-backed ``lap.lapjv`` shim when ``lap`` is not installed."""
    import importlib.machinery
    import importlib.util
    import types

    if "lap" in sys.modules or importlib.util.find_spec("lap") is not None:
        return

    from scipy.optimize import linear_sum_assignment

    def _lapjv(
        cost: np.ndarray,
        extend_cost: bool = False,
        cost_limit: float = float("inf"),
        return_cost: bool = True,
    ):
        c = np.asarray(cost, dtype=np.float64)
        if c.size == 0:
            n, m = c.shape if c.ndim == 2 else (0, 0)
            x = np.full(n, -1, dtype=np.int32)
            y = np.full(m, -1, dtype=np.int32)
            return (0.0, x, y) if return_cost else (x, y)

        n, m = c.shape
        x = np.full(n, -1, dtype=np.int32)
        y = np.full(m, -1, dtype=np.int32)
        c_safe = np.nan_to_num(c, nan=1e9, posinf=1e9, neginf=-1e9)

        if extend_cost or n != m or np.isfinite(cost_limit):
            limit = (
                float(cost_limit)
                if np.isfinite(cost_limit)
                else max(float(np.max(np.abs(c_safe))) * 2.0 + 1.0, 1e6)
            )
            padded = np.zeros((n + m, n + m), dtype=np.float64)
            padded[:n, :m] = np.minimum(c_safe, limit)
            padded[:n, m:] = limit * 0.5
            padded[n:, :m] = limit * 0.5
            row_ind, col_ind = linear_sum_assignment(padded)
            total_cost = 0.0
            for r, col in zip(row_ind, col_ind):
                if r < n and col < m and c_safe[r, col] <= limit:
                    x[r] = int(col)
                    y[col] = int(r)
                    total_cost += float(c_safe[r, col])
        else:
            row_ind, col_ind = linear_sum_assignment(c_safe)
            total_cost = 0.0
            for r, col in zip(row_ind, col_ind):
                x[r] = int(col)
                y[col] = int(r)
                total_cost += float(c_safe[r, col])

        return (total_cost, x, y) if return_cost else (x, y)

    mod = types.ModuleType("lap")
    mod.__spec__ = importlib.machinery.ModuleSpec("lap", loader=None)
    mod.__version__ = "0.5.12"
    mod.lapjv = _lapjv  # type: ignore[attr-defined]
    sys.modules["lap"] = mod


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


@MocapRegistry.register
class ExMRMocapModel(BaseMocapModel):
    """ExMR: Extremity Motion Refinement for Monocular Human Motion Capture."""

    model_id = "exmr_mocap"
    display_name = "ExMR (Full Body + Feet + Hands)"

    exmr_vendor_dir = PROJECT_ROOT / "third_party" / "ExMR"
    exmr_dir = MOCAP_MODELS_DIR / "exmr"
    sapiens2_dir = MOCAP_MODELS_DIR / "sapiens2"
    sam_dir = MOCAP_MODELS_DIR / "sam-3d-body"
    hamer_dir = MOCAP_MODELS_DIR / "hamer"
    smplx_dir = MOCAP_MODELS_DIR / "smplx"
    yolo_dir = MOCAP_MODELS_DIR / "yolo"

    def __init__(self) -> None:
        self._yolo: Any = None
        self._runtime_ready: bool = False

    # ── Weight discovery helpers ──────────────────────────────────────

    def _find_first(self, folder: Path, candidates: tuple[str, ...]) -> Path | None:
        if not folder.is_dir():
            return None
        for rel in candidates:
            p = folder / rel
            if p.is_file() and p.stat().st_size > 0:
                return p
        return None

    def exmr_ckpt(self) -> Path | None:
        return self._find_first(self.exmr_dir, ("exmr.safetensors",))

    def sapiens2_ckpt(self) -> Path | None:
        return self._find_first(self.sapiens2_dir, ("sapiens2_1b_pose.safetensors",))

    def sam_ckpt(self) -> Path | None:
        return self._find_first(self.sam_dir, ("model.ckpt", "sam/model.ckpt"))

    def sam_config(self) -> Path | None:
        return self._find_first(self.sam_dir, ("model_config.yaml", "sam/model_config.yaml"))

    def sam_mhr(self) -> Path | None:
        return self._find_first(self.sam_dir, ("assets/mhr_model.pt", "mhr_model.pt", "sam/assets/mhr_model.pt"))

    def hamer_ckpt(self) -> Path | None:
        return self._find_first(self.hamer_dir, ("hamer.ckpt", "hamer_ckpts/checkpoints/hamer.ckpt"))

    def hamer_config(self) -> Path | None:
        return self._find_first(self.hamer_dir, ("model_config.yaml", "hamer_ckpts/model_config.yaml"))

    def hamer_mean(self) -> Path | None:
        return self._find_first(self.hamer_dir, ("mano_mean_params.npz", "data/mano_mean_params.npz"))

    def mano_right(self) -> Path | None:
        return self._find_first(self.hamer_dir, ("MANO_RIGHT.pkl", "data/mano/MANO_RIGHT.pkl"))

    def smplx_ckpt(self) -> Path | None:
        return self._find_first(self.smplx_dir, ("SMPLX_NEUTRAL.npz",))

    def yolo_ckpt(self) -> Path | None:
        return self._find_first(self.yolo_dir, ("yolov8x.pt", "yolo11x.pt", "yolo11m.pt"))

    def is_exmr_downloaded(self) -> bool:
        return self.exmr_ckpt() is not None

    def is_sapiens2_downloaded(self) -> bool:
        return self.sapiens2_ckpt() is not None

    def is_sam_downloaded(self) -> bool:
        return self.sam_ckpt() is not None and self.sam_config() is not None and self.sam_mhr() is not None

    def is_hamer_downloaded(self) -> bool:
        return (
            self.hamer_ckpt() is not None
            and self.hamer_config() is not None
            and self.hamer_mean() is not None
            and self.mano_right() is not None
        )

    def is_smplx_downloaded(self) -> bool:
        return self.smplx_ckpt() is not None

    def is_yolo_downloaded(self) -> bool:
        return self.yolo_ckpt() is not None

    def missing_components(self) -> list[str]:
        missing: list[str] = []
        if not self.is_exmr_downloaded():
            missing.append("ExMR Core")
        if not self.is_sapiens2_downloaded():
            missing.append("Sapiens2-1B Pose")
        if not self.is_sam_downloaded():
            missing.append("SAM-3D-Body (DINOv3)")
        if not self.is_hamer_downloaded():
            missing.append("HaMeR + MANO")
        if not self.is_smplx_downloaded():
            missing.append("SMPL-X Neutral")
        if not self.is_yolo_downloaded():
            missing.append("YOLOv8x Detector")
        return missing

    def is_downloaded(self) -> bool:
        return len(self.missing_components()) == 0

    @property
    def is_loaded(self) -> bool:
        return self._yolo is not None

    def unload(self) -> None:
        if self._yolo is not None:
            del self._yolo
            self._yolo = None
        _free_gpu()

    # ── Runtime activation & asset staging ────────────────────────────

    def _activate_exmr_paths(self) -> None:
        if self._runtime_ready:
            return
        if not (self.exmr_vendor_dir / "exmr").is_dir():
            raise RuntimeError(
                f"Standalone ExMR source not found at {self.exmr_vendor_dir}. "
                "Please ensure third_party/ExMR is present."
            )
        for p in (
            self.exmr_vendor_dir,
            self.exmr_vendor_dir / "third_party" / "sam-3d-body",
            PROJECT_ROOT / "third_party",
        ):
            s = str(p)
            if s not in sys.path:
                sys.path.insert(0, s)

        # Prefer Airtestry's self-contained third_party/torch_hub/ cache if present
        local_hub = PROJECT_ROOT / "third_party" / "torch_hub"
        if (local_hub / "facebookresearch_dinov3_main").is_dir():
            torch.hub.set_dir(str(local_hub))
        os.environ.setdefault("WANDB_MODE", "disabled")

        # Provide a pure OpenCV fallback for PyTurboJPEG on Windows (no native turbojpeg.dll required)
        if "turbojpeg" not in sys.modules:
            import types

            import cv2

            shim = types.ModuleType("turbojpeg")
            shim.TJPF_RGB = 0  # type: ignore[attr-defined]
            shim.TJPF_BGR = 1  # type: ignore[attr-defined]

            class _Cv2TurboJPEG:
                def decode(self, buf: bytes, pixel_format: int = 0) -> np.ndarray:
                    arr = np.frombuffer(buf, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise RuntimeError("Failed to decode JPEG frame buffer")
                    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if pixel_format == 0 else bgr

            shim.TurboJPEG = _Cv2TurboJPEG  # type: ignore[attr-defined]
            sys.modules["turbojpeg"] = shim

        # HaMeR imports pyrender at module load even though ExMR never renders with it
        if "pyrender" not in sys.modules:
            try:
                import pyrender  # noqa: F401
            except ImportError:
                import types

                class _PyRenderStub(types.ModuleType):
                    def __getattr__(self, name: str) -> Any:
                        if name.startswith("__"):
                            raise AttributeError(name)
                        return object

                sys.modules["pyrender"] = _PyRenderStub("pyrender")

        self._runtime_ready = True

    def _prepare_stage_dirs(self) -> tuple[Path, Path]:
        """Create hardlinked SAM-3D-Body and HaMeR folders in the exact layout ExMR expects."""
        cache_root = MOCAP_MODELS_DIR / ".runtime_links"
        sam_root = cache_root / "sam-3d-body-dinov3"
        hamer_root = cache_root / "hamer"

        _link_or_copy(self.sam_ckpt(), sam_root / "model.ckpt")  # type: ignore[arg-type]
        _link_or_copy(self.sam_config(), sam_root / "model_config.yaml")  # type: ignore[arg-type]
        _link_or_copy(self.sam_mhr(), sam_root / "assets" / "mhr_model.pt")  # type: ignore[arg-type]

        _link_or_copy(self.hamer_ckpt(), hamer_root / "hamer_ckpts" / "checkpoints" / "hamer.ckpt")  # type: ignore[arg-type]
        _link_or_copy(self.hamer_mean(), hamer_root / "data" / "mano_mean_params.npz")  # type: ignore[arg-type]
        self._prepare_clean_mano(self.mano_right(), hamer_root / "data" / "mano" / "MANO_RIGHT.pkl")  # type: ignore[arg-type]

        hamer_cfg = self.hamer_config() or (self.exmr_vendor_dir / "configs" / "hamer_model_config.yaml")
        if hamer_cfg is not None and hamer_cfg.is_file():
            dst_cfg = hamer_root / "hamer_ckpts" / "model_config.yaml"
            dst_cfg.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(hamer_cfg, dst_cfg)

        return sam_root, hamer_root

    def _prepare_clean_mano(self, src: Path, dst: Path) -> None:
        """Convert chumpy-based MANO_RIGHT.pkl to pure NumPy arrays (leaves source untouched)."""
        import pickle
        import runpy

        dst.parent.mkdir(parents=True, exist_ok=True)
        # Re-use cached clean pickle if already converted and non-empty
        if dst.is_file() and dst.stat().st_size > 0:
            try:
                with open(dst, "rb") as f:
                    pickle.load(f, encoding="latin1")
                return
            except Exception:  # noqa: BLE001
                dst.unlink(missing_ok=True)

        helper = runpy.run_path(str(self.exmr_vendor_dir / "tools" / "download_models.py"))
        clean_arrays = helper["_load_mano"](src)
        tmp = dst.with_suffix(".partial")
        with open(tmp, "wb") as f:
            pickle.dump(clean_arrays, f)
        os.replace(tmp, dst)

    # ── Person Detection on Frame 0 ───────────────────────────────────

    def detect_people(self, frame_rgb: np.ndarray) -> list[DetectedPerson]:
        yolo_path = self.yolo_ckpt()
        if yolo_path is None:
            return []

        from ultralytics import YOLO

        if self._yolo is None:
            self._yolo = YOLO(str(yolo_path))

        device = "cuda" if torch.cuda.is_available() else "cpu"
        results = self._yolo.predict(
            frame_rgb[:, :, ::-1],  # RGB -> BGR for OpenCV/Ultralytics
            device=device,
            conf=0.35,
            classes=[0],
            verbose=False,
        )
        people: list[DetectedPerson] = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            xyxy = results[0].boxes.xyxy.detach().cpu().numpy()
            confs = results[0].boxes.conf.detach().cpu().numpy()
            order = sorted(
                range(len(xyxy)),
                key=lambda i: float((xyxy[i][2] - xyxy[i][0]) * (xyxy[i][3] - xyxy[i][1])),
                reverse=True,
            )
            for idx, i in enumerate(order):
                b = xyxy[i]
                area = float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))
                people.append(
                    DetectedPerson(
                        person_id=idx,
                        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        confidence=float(confs[i]),
                        area=area,
                    )
                )
        return people

    # ── Frame Extraction (OpenCV, zero ffmpeg dependency) ─────────────

    @staticmethod
    def _extract_frames_cv2(
        video_path: Path,
        frame_dir: Path,
        start_sec: float | None,
        end_sec: float | None,
        progress_callback: MocapProgressCallback | None,
    ) -> tuple[int, int, int, float, int]:
        """Extract requested clip frames to %06d.jpg. Returns (num_frames, w, h, fps, start_frame)."""
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        start_frame = max(0, int(round((start_sec or 0.0) * fps)))
        end_frame = total_frames if end_sec is None else min(total_frames, int(round(end_sec * fps)))
        if end_frame <= start_frame:
            end_frame = total_frames

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_dir.mkdir(parents=True, exist_ok=True)
        expected = max(1, end_frame - start_frame)
        count = 0
        while True:
            if end_frame > 0 and (start_frame + count) >= end_frame:
                break
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if count == 0:
                height, width = bgr.shape[:2]
            cv2.imwrite(str(frame_dir / f"{count:06d}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            count += 1
            if progress_callback and (count % 15 == 0 or count == expected):
                progress_callback(count, expected, f"Extracting video frames ({count}/{expected})...")

        cap.release()
        if count < 2:
            raise RuntimeError("Video clip must contain at least 2 readable frames.")
        return count, width, height, fps, start_frame

    # ── Track 1, Selected, or All people across frames ────────────────

    def _track_people(
        self,
        frame_dir: Path,
        num_frames: int,
        width: int,
        height: int,
        track_mode: str,
        person_index: int,
        person_indices: list[int],
        progress_callback: MocapProgressCallback | None,
    ) -> list[tuple[str, torch.Tensor]]:
        import cv2
        from exmr.geometry.smoothing import moving_average_smooth
        from exmr.preprocessing.tracker import Tracker, _interpolate_missing

        # Detect reference boxes on frame 0 to map user-selected person indices
        detected_f0: list[DetectedPerson] = []
        first_bgr = cv2.imread(str(frame_dir / "000000.jpg"))
        if first_bgr is not None:
            detected_f0 = self.detect_people(cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB))

        # Release cached predict YOLO before running Tracker to keep VRAM clean
        self.unload()

        # Install pure-Python scipy-backed `lap` shim if compiled `lap` isn't installed
        # (prevents ultralytics ByteTrack from failing or trying to pip-install `lap`).
        _install_lap_shim_if_missing()

        tracker = Tracker(str(self.yolo_ckpt()))
        with capture_tqdm_progress(progress_callback):
            history = tracker.track(frame_dir)
        del tracker
        _free_gpu()

        id_to_frames: dict[int, list[int]] = defaultdict(list)
        id_to_boxes: dict[int, list[np.ndarray]] = defaultdict(list)
        for frame_id, dets in enumerate(history):
            for det in dets:
                id_to_frames[det["id"]].append(frame_id)
                id_to_boxes[det["id"]].append(det["bbx_xyxy"])

        if not id_to_frames:
            raise RuntimeError("No person was detected in this video clip.")

        def _area_sum(tid: int) -> float:
            b = np.asarray(id_to_boxes[tid], dtype=np.float32)
            wh = b[:, 2:] - b[:, :2]
            return float((wh[:, 0] * wh[:, 1] / max(1, width * height)).sum())

        def _match_f0_box(target_box: np.ndarray) -> int | None:
            if not history or not history[0]:
                return None
            best_iou = 0.05
            best_tid: int | None = None
            for det in history[0]:
                iou = _box_iou(det["bbx_xyxy"], target_box)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = det["id"]
            return best_tid

        chosen_entries: list[tuple[str, int]] = []  # (display_label, bytetrack_id)
        seen_tids: set[int] = set()

        if track_mode == "all":
            min_frames = max(3, int(round(num_frames * 0.12)))
            ranked = sorted(id_to_frames.keys(), key=_area_sum, reverse=True)
            filtered = [tid for tid in ranked if len(id_to_frames[tid]) >= min_frames]
            if not filtered:
                filtered = ranked[:1]
            for idx, tid in enumerate(filtered[:8], start=1):
                chosen_entries.append((f"Person #{idx}", tid))
                seen_tids.add(tid)
        elif track_mode == "selected":
            wanted = person_indices if person_indices else [person_index]
            for p_idx in wanted:
                tid: int | None = None
                if 0 <= p_idx < len(detected_f0):
                    tid = _match_f0_box(np.asarray(detected_f0[p_idx].bbox_xyxy, dtype=np.float32))
                if tid is not None and tid not in seen_tids:
                    chosen_entries.append((f"Person #{p_idx + 1}", tid))
                    seen_tids.add(tid)
            if not chosen_entries:
                best_tid = max(id_to_frames, key=_area_sum)
                chosen_entries.append(("Person #1", best_tid))
        else:
            # Single person mode
            tid = None
            if 0 <= person_index < len(detected_f0):
                tid = _match_f0_box(np.asarray(detected_f0[person_index].bbox_xyxy, dtype=np.float32))
            if tid is None:
                tid = max(id_to_frames, key=_area_sum)
            chosen_entries.append((f"Person #{person_index + 1}", tid))

        tracks_out: list[tuple[str, torch.Tensor]] = []
        for label, tid in chosen_entries:
            frame_ids = torch.tensor(id_to_frames[tid])
            bbx_xyxy = torch.tensor(np.asarray(id_to_boxes[tid], dtype=np.float32))
            present = torch.zeros(num_frames, dtype=torch.bool)
            present[frame_ids] = True
            if len(frame_ids) < num_frames:
                full = torch.zeros((num_frames, 4), dtype=bbx_xyxy.dtype)
                full[present] = bbx_xyxy
                bbx_xyxy = _interpolate_missing(full, present)
            bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=5, dim=0)
            bbx_xyxy = moving_average_smooth(bbx_xyxy, window_size=5, dim=0).float()
            tracks_out.append((label, bbx_xyxy))

        return tracks_out

    # ── Full Single-Video Reconstruction (1 or more actors) ───────────

    def reconstruct(
        self,
        request: MocapRequest,
        progress_callback: MocapProgressCallback | None = None,
    ) -> MocapResult:
        missing = self.missing_components()
        if missing:
            raise FileNotFoundError(
                "Missing ExMR model weights:\n• "
                + "\n• ".join(missing)
                + "\n\nOpen the Models tab -> MOCAP to import or download them."
            )

        if not torch.cuda.is_available():
            raise RuntimeError("ExMR requires a CUDA-capable NVIDIA GPU.")

        self._activate_exmr_paths()
        sam_root, hamer_root = self._prepare_stage_dirs()

        staging_dir = Path(tempfile.mkdtemp(prefix="airtestry_mocap_"))
        _STAGING_DIRS.append(staging_dir)
        frame_dir = staging_dir / "frames"

        if progress_callback:
            progress_callback(0, 100, "Stage 1/6: Extracting video frames...")
        num_frames, width, height, fps, start_frame = self._extract_frames_cv2(
            request.video_path,
            frame_dir,
            request.start_sec,
            request.end_sec,
            progress_callback,
        )

        # Stage 2: Person tracking (1, Selected, or All)
        if progress_callback:
            progress_callback(0, num_frames, "Stage 2/6: Tracking people (YOLO ByteTrack)...")
        tracked_actors = self._track_people(
            frame_dir=frame_dir,
            num_frames=num_frames,
            width=width,
            height=height,
            track_mode=request.track_mode,
            person_index=request.person_index,
            person_indices=request.person_indices,
            progress_callback=progress_callback,
        )
        n_actors = len(tracked_actors)

        from exmr.body_models.smplx_model import SmplxModel
        from exmr.export import save_amass, save_bvh
        from exmr.geometry.camera import estimate_K
        from exmr.model.exmr import ExMR
        from exmr.pipeline import hand_boxes, model_inputs
        from exmr.preprocessing.body_features import SamBodyFeatures
        from exmr.preprocessing.hand_features import HamerHandFeatures
        from exmr.preprocessing.keypoints.sapiens2 import Sapiens2Keypoints

        K = estimate_K(width, height, None)[None].repeat(num_frames, 1, 1)

        # Shared Camera rotations (Static vs Moving SimpleVO — computed once for the whole scene)
        if request.static_camera:
            R_w2c = torch.eye(3, dtype=torch.float32).repeat(num_frames, 1, 1)
        else:
            if progress_callback:
                progress_callback(0, 0, "Estimating moving camera rotations (SimpleVO)...")
            import ctypes

            import cv2
            import pycolmap
            from exmr.preprocessing import visual_odometry as _vo_mod

            def _platform_reset_random_state() -> None:
                pycolmap.set_random_seed(0)
                try:
                    if sys.platform == "win32":
                        ctypes.cdll.msvcrt.srand(1)
                    else:
                        ctypes.CDLL("libc.so.6").srand(1)
                except Exception:  # noqa: BLE001
                    pass
                cv2.setRNGSeed(0)

            _vo_mod._reset_random_state = _platform_reset_random_state

            def _safe_match(features0, features1):
                (kp0, des0), (kp1, des1) = features0, features1
                if des0 is None or des1 is None or len(des0) < 2 or len(des1) < 2:
                    empty = np.zeros((0, 2), dtype=np.float32)
                    return empty, empty
                d0 = np.ascontiguousarray(des0, dtype=np.float32)
                d1 = np.ascontiguousarray(des1, dtype=np.float32)
                flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
                pairs = flann.knnMatch(d0, d1, k=2)
                good = [m for pair in pairs if len(pair) == 2 for m, n in (pair,) if m.distance < 0.7 * n.distance]
                pts0 = np.float32([kp0[m.queryIdx].pt for m in good]).reshape(-1, 2)
                pts1 = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 2)
                return pts0, pts1

            _vo_mod._match = _safe_match

            _orig_est = pycolmap.estimate_calibrated_two_view_geometry

            class _IdentityRigid:
                @staticmethod
                def matrix() -> np.ndarray:
                    return np.eye(3, 4, dtype=np.float64)

            def _safe_est(*args, **kwargs):
                ans = _orig_est(*args, **kwargs)
                if getattr(ans, "cam2_from_cam1", None) is None:
                    class _AnsWrap:
                        cam2_from_cam1 = _IdentityRigid()
                    return _AnsWrap()
                return ans

            _vo_mod.pycolmap.estimate_calibrated_two_view_geometry = _safe_est
            try:
                vo = _vo_mod.SimpleVO(progress=False)
                R_w2c = vo(frame_dir).float()
            finally:
                _vo_mod.pycolmap.estimate_calibrated_two_view_geometry = _orig_est

        smplx_model = SmplxModel(self.smplx_ckpt())
        joint_names = list(smplx_model.joint_names[:55])
        reconstructed_tracks: list[PersonMocapTrack] = []
        camera_track: CameraTrack | None = None

        for actor_idx, (actor_label, bbx_xyxy) in enumerate(tracked_actors, start=1):
            tag = f"[{actor_label} ({actor_idx}/{n_actors})] " if n_actors > 1 else ""

            # Stage 3: Sapiens2 2D whole-body keypoints
            if progress_callback:
                progress_callback(0, num_frames, f"{tag}Stage 3/6: Whole-body & hand keypoints (Sapiens2)...")
            with capture_tqdm_progress(progress_callback):
                kp2d = Sapiens2Keypoints(
                    self.sapiens2_ckpt(),
                    resolution="448x336",
                    num_workers=0,
                )(frame_dir, bbx_xyxy)
            _free_gpu()

            # Stage 4: SAM-3D-Body features
            if progress_callback:
                progress_callback(0, num_frames, f"{tag}Stage 4/6: 3D body features (SAM-3D-Body)...")
            with capture_tqdm_progress(progress_callback):
                body_feat = SamBodyFeatures(
                    sam_root,
                    fp16=True,
                    batch_size=8,
                    num_workers=0,
                )(frame_dir, bbx_xyxy, K)
            _free_gpu()

            # Stage 5: HaMeR hand features
            if progress_callback:
                progress_callback(0, num_frames, f"{tag}Stage 5/6: Finger & hand features (HaMeR)...")
            h_boxes = hand_boxes(kp2d, "sapiens2")
            with capture_tqdm_progress(progress_callback):
                hand_feat = HamerHandFeatures(
                    hamer_root,
                    fp16=True,
                    batch_size=8,
                    num_workers=0,
                )(frame_dir, h_boxes)
            _free_gpu()

            # Stage 6: ExMR reconstruction
            if progress_callback:
                progress_callback(0, 0, f"{tag}Stage 6/6: Reconstructing 3D body, feet & hands (ExMR)...")
            inputs = model_inputs(kp2d, bbx_xyxy, K, R_w2c, body_feat, hand_feat, "sapiens2")
            model = ExMR.from_pretrained(self.exmr_ckpt(), self.smplx_ckpt())
            try:
                with torch.inference_mode():
                    out = model(
                        **{
                            k: inputs[k][None].cuda()
                            for k in ("kp2d", "bbx_xys", "K_fullimg", "cam_angvel", "body_feat", "hand_feat")
                        },
                        static_cam=request.static_camera,
                        snap_to_ground=False,
                        smooth_incam=False,
                        smooth_global=request.smooth_motion,
                        fps=fps,
                    )
                    smplx_global = {k: v[0].detach().cpu() for k, v in out["smplx_global"].items()}
                    smplx_incam = {k: v[0].detach().cpu() for k, v in out["smplx_incam"].items()}
                    static_conf_logits = out["static_conf_logits"][0].detach().cpu()
            finally:
                del model
                _free_gpu()

            with torch.no_grad():
                joints_all = smplx_model.joints(**smplx_global).detach().cpu().numpy().astype(np.float32)
                incam_joints = (
                    smplx_model.joints(**smplx_incam).detach().cpu().numpy().astype(np.float32)[:, :22, :]
                    if camera_track is None
                    else None
                )

            raw_joints = joints_all[:, :55, :]
            if camera_track is None and incam_joints is not None:
                camera_track = self._solve_camera_track(
                    incam_joints=incam_joints,
                    world_joints=raw_joints[:, :22, :],
                    K_mat=K[0].detach().cpu().numpy().astype(np.float64),
                    image_width=width,
                    image_height=height,
                    static_camera=request.static_camera,
                )
            contact_probs = torch.sigmoid(static_conf_logits).numpy().astype(np.float32)
            corrected_joints, foot_contacts, floor_y = apply_foot_locking(
                raw_joints=raw_joints,
                contact_probs=contact_probs,
                fps=fps,
                settings=request.foot_lock,
            )

            suffix = f"_person{actor_idx:02d}" if n_actors > 1 else ""
            bvh_path = staging_dir / f"{request.video_path.stem}{suffix}.bvh"
            npz_path = staging_dir / f"{request.video_path.stem}{suffix}_amass.npz"
            export_motion = self._adjusted_smplx_for_floor(smplx_global, raw_joints, corrected_joints)
            save_bvh(export_motion, fps, bvh_path, smplx_model)
            save_amass(export_motion, fps, npz_path, smplx_model)

            reconstructed_tracks.append(
                PersonMocapTrack(
                    label=actor_label,
                    joints=corrected_joints,
                    raw_joints=raw_joints,
                    foot_contacts=foot_contacts,
                    contact_probs=contact_probs,
                    floor_y=floor_y,
                    smplx_global=smplx_global,
                    bvh_path=bvh_path,
                    npz_path=npz_path,
                )
            )

        # Clean up extracted JPEG frames immediately to save disk space
        shutil.rmtree(frame_dir, ignore_errors=True)

        if progress_callback:
            progress_callback(1, 1, f"Mocap reconstruction complete ({n_actors} actor{'s' if n_actors != 1 else ''}).")

        primary = reconstructed_tracks[0]
        return MocapResult(
            joints=primary.joints,
            raw_joints=primary.raw_joints,
            parents=list(SMPLX_55_PARENTS),
            joint_names=joint_names,
            fps=fps,
            video_path=request.video_path,
            model_id=self.model_id,
            start_frame=start_frame,
            foot_contacts=primary.foot_contacts,
            contact_probs=primary.contact_probs,
            floor_y=primary.floor_y,
            smplx_global=primary.smplx_global,
            bvh_path=primary.bvh_path,
            npz_path=primary.npz_path,
            tracks=reconstructed_tracks,
            camera=camera_track,
            metadata={
                "track_mode": request.track_mode,
                "person_count": n_actors,
                "static_camera": request.static_camera,
                "smooth_motion": request.smooth_motion,
                "foot_lock_enabled": request.foot_lock.enabled,
                "foot_lock_preset": request.foot_lock.preset,
            },
        )

    @staticmethod
    def _solve_camera_track(
        incam_joints: np.ndarray,
        world_joints: np.ndarray,
        K_mat: np.ndarray,
        image_width: int,
        image_height: int,
        static_camera: bool = False,
    ) -> CameraTrack:
        """Recover per-frame camera-to-world pose (R_c2w, t_c2w) via rigid Kabsch alignment."""
        n_frames = min(len(incam_joints), len(world_joints))
        positions = np.zeros((n_frames, 3), dtype=np.float32)
        rotations = np.zeros((n_frames, 3, 3), dtype=np.float32)

        for t in range(n_frames):
            pc = incam_joints[t].astype(np.float64)
            pw = world_joints[t].astype(np.float64)
            mu_c = pc.mean(axis=0)
            mu_w = pw.mean(axis=0)
            H = (pc - mu_c).T @ (pw - mu_w)
            U, _, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            if np.linalg.det(R) < 0.0:
                Vt[-1, :] *= -1.0
                R = Vt.T @ U.T
            t_vec = mu_w - R @ mu_c
            rotations[t] = R.astype(np.float32)
            positions[t] = t_vec.astype(np.float32)

        if static_camera and n_frames > 1:
            mean_pos = np.median(positions, axis=0).astype(np.float32)
            mean_R_raw = rotations.astype(np.float64).mean(axis=0)
            U, _, Vt = np.linalg.svd(mean_R_raw)
            mean_R = U @ Vt
            if np.linalg.det(mean_R) < 0.0:
                U[:, -1] *= -1.0
                mean_R = U @ Vt
            positions[:] = mean_pos
            rotations[:] = mean_R.astype(np.float32)

        fx = float(K_mat[0, 0]) if K_mat.shape == (3, 3) else float(max(image_width, image_height))
        fy = float(K_mat[1, 1]) if K_mat.shape == (3, 3) else fx
        fov_y_deg = float(np.degrees(2.0 * np.arctan((max(image_height, 1) * 0.5) / max(fy, 1.0))))
        focal_length_mm = float(36.0 * fx / max(float(image_width), 1.0))

        return CameraTrack(
            positions=positions,
            rotations=rotations,
            fov_y_deg=float(np.clip(fov_y_deg, 10.0, 120.0)),
            focal_length_mm=float(np.clip(focal_length_mm, 8.0, 300.0)),
            image_width=int(image_width),
            image_height=int(image_height),
        )

    @staticmethod
    def _adjusted_smplx_for_floor(
        smplx_global: dict[str, Any],
        raw_joints: np.ndarray,
        corrected_joints: np.ndarray,
    ) -> dict[str, Any]:
        """Apply the per-frame root vertical correction to smplx_global['transl'] for export."""
        adjusted = {k: v.clone() for k, v in smplx_global.items()}
        dy = corrected_joints[:, 0, 1] - raw_joints[:, 0, 1]
        if "transl" in adjusted:
            adjusted["transl"] = adjusted["transl"].clone()
            adjusted["transl"][:, 1] += torch.from_numpy(dy).to(adjusted["transl"].dtype)
        return adjusted

    def reapply_foot_lock(self, result: MocapResult, settings: FootLockSettings) -> MocapResult:
        """Fast CPU-only re-application of foot locking & floor height across all tracked actors."""
        tracks = result.tracks if result.tracks else []
        smplx_model = None
        if self.smplx_ckpt() is not None:
            try:
                self._activate_exmr_paths()
                from exmr.body_models.smplx_model import SmplxModel

                smplx_model = SmplxModel(self.smplx_ckpt())
            except Exception:  # noqa: BLE001
                smplx_model = None

        if tracks:
            from exmr.export import save_amass, save_bvh

            for tr in tracks:
                corr, contacts, fl_y = apply_foot_locking(
                    raw_joints=tr.raw_joints,
                    contact_probs=tr.contact_probs,
                    fps=result.fps,
                    settings=settings,
                )
                tr.joints = corr
                tr.foot_contacts = contacts
                tr.floor_y = fl_y
                if smplx_model is not None and tr.smplx_global is not None and tr.bvh_path is not None:
                    try:
                        exp = self._adjusted_smplx_for_floor(tr.smplx_global, tr.raw_joints, corr)
                        save_bvh(exp, result.fps, tr.bvh_path, smplx_model)
                        if tr.npz_path is not None:
                            save_amass(exp, result.fps, tr.npz_path, smplx_model)
                    except Exception:  # noqa: BLE001
                        pass

            result.joints = tracks[0].joints
            result.foot_contacts = tracks[0].foot_contacts
            result.floor_y = tracks[0].floor_y
            return result

        corrected_joints, foot_contacts, floor_y = apply_foot_locking(
            raw_joints=result.raw_joints,
            contact_probs=result.contact_probs,
            fps=result.fps,
            settings=settings,
        )
        result.joints = corrected_joints
        result.foot_contacts = foot_contacts
        result.floor_y = floor_y
        return result

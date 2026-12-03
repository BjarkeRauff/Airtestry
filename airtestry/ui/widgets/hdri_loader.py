"""HDRI environment map loader & procedural HDR studio presets for Viewport3D IBL."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

from airtestry.core.paths import HDRIS_DIR

SUPPORTED_HDRI_EXTS = {".hdr", ".exr", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}

BUILTIN_HDRI_PRESETS: tuple[tuple[str, str], ...] = (
    ("Studio 3-Point (Default)", "builtin:default"),
    ("Studio Softbox (HDR)", "builtin:studio_softbox"),
    ("Outdoor Sunny Sky (HDR)", "builtin:outdoor_sky"),
    ("Warm Sunset (HDR)", "builtin:warm_sunset"),
)


def list_user_hdris() -> list[Path]:
    """Return sorted list of equirectangular HDRI files inside assets/hdris/."""
    HDRIS_DIR.mkdir(parents=True, exist_ok=True)
    files = [
        p
        for p in HDRIS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_HDRI_EXTS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def load_hdri_rgb32(path: Path, max_width: int = 1024) -> np.ndarray:
    """Load an equirectangular HDRI (.hdr, .exr, or LDR image) into linear float32 RGB (H, W, 3)."""
    ext = path.suffix.lower()
    arr: np.ndarray | None = None

    if ext in (".hdr", ".exr"):
        if ext == ".exr":
            os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        try:
            import cv2

            bgr = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
            if bgr is not None:
                arr = bgr[..., ::-1].astype(np.float32)
        except Exception:  # noqa: BLE001
            arr = None

        if arr is None:
            try:
                import imageio.v3 as iio

                raw = iio.imread(str(path))
                if raw is not None:
                    arr = np.asarray(raw, dtype=np.float32)
                    if arr.ndim == 2:
                        arr = np.stack([arr, arr, arr], axis=-1)
                    elif arr.shape[-1] > 3:
                        arr = arr[..., :3]
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"Could not read HDRI '{path.name}': {exc}") from exc

    if arr is None:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            srgb = np.asarray(rgb, dtype=np.float32) / 255.0
            # Convert LDR sRGB to linear light
            arr = np.power(np.clip(srgb, 0.0, 1.0), 2.2)

    # Sanitize NaNs/Infs and clamp extreme hot pixels so mipmaps stay clean
    arr = np.nan_to_num(arr, nan=0.0, posinf=32.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 64.0)

    # Downscale oversized 4K/8K HDRIs for snappy GPU upload & clean mipmap generation
    h, w = arr.shape[:2]
    if w > max_width:
        new_w = max_width
        new_h = max(1, int(round(h * (new_w / w))))
        try:
            import cv2

            arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        except Exception:  # noqa: BLE001
            y_idx = np.linspace(0, h - 1, new_h).astype(np.int32)
            x_idx = np.linspace(0, w - 1, new_w).astype(np.int32)
            arr = arr[np.ix_(y_idx, x_idx)]

    return np.ascontiguousarray(arr, dtype=np.float32)


def make_procedural_hdri(preset: str, width: int = 512, height: int = 256) -> np.ndarray:
    """Synthesize a clean linear HDR equirectangular environment map (H, W, 3) float32."""
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    v = (np.arange(height, dtype=np.float32) + 0.5) / height  # 0 = top (+Y), 1 = bottom (-Y)
    phi = (u - 0.5) * (2.0 * np.pi)
    theta = (0.5 - v) * np.pi  # +pi/2 at top, -pi/2 at bottom

    cos_t = np.cos(theta)[:, None]
    dy = np.sin(theta)[:, None] * np.ones((1, width), dtype=np.float32)
    dx = cos_t * np.cos(phi)[None, :]
    dz = cos_t * np.sin(phi)[None, :]

    def _dir_dot(lx: float, ly: float, lz: float) -> np.ndarray:
        norm = float(np.sqrt(lx * lx + ly * ly + lz * lz))
        return np.clip((dx * lx + dy * ly + dz * lz) / norm, 0.0, 1.0)

    t_up = np.clip(dy * 0.5 + 0.5, 0.0, 1.0)[..., None]

    if preset == "outdoor_sky":
        ground = np.array([0.14, 0.12, 0.10], dtype=np.float32)
        horizon = np.array([0.65, 0.78, 0.94], dtype=np.float32)
        zenith = np.array([0.18, 0.42, 0.88], dtype=np.float32)
        sky_t = np.clip(dy, 0.0, 1.0)[..., None]
        gnd_t = np.clip(-dy, 0.0, 1.0)[..., None]
        env = np.where(
            dy[..., None] >= 0.0,
            horizon * (1.0 - sky_t**0.65) + zenith * (sky_t**0.65),
            horizon * (1.0 - gnd_t**0.45) + ground * (gnd_t**0.45),
        )
        sun = _dir_dot(0.65, 0.55, 0.52)
        env += np.array([14.0, 12.6, 10.2], dtype=np.float32) * (sun**96.0)[..., None]
        env += np.array([1.2, 1.05, 0.85], dtype=np.float32) * (sun**8.0)[..., None]
        return np.ascontiguousarray(env, dtype=np.float32)

    if preset == "warm_sunset":
        ground = np.array([0.07, 0.05, 0.06], dtype=np.float32)
        horizon = np.array([1.15, 0.48, 0.24], dtype=np.float32)
        zenith = np.array([0.10, 0.12, 0.28], dtype=np.float32)
        sky_t = np.clip(dy, 0.0, 1.0)[..., None]
        gnd_t = np.clip(-dy, 0.0, 1.0)[..., None]
        env = np.where(
            dy[..., None] >= 0.0,
            horizon * (1.0 - sky_t**0.5) + zenith * (sky_t**0.5),
            horizon * 0.5 * (1.0 - gnd_t**0.4) + ground * (gnd_t**0.4),
        )
        sun = _dir_dot(0.82, 0.18, 0.54)
        env += np.array([16.0, 7.2, 2.6], dtype=np.float32) * (sun**72.0)[..., None]
        env += np.array([1.6, 0.65, 0.30], dtype=np.float32) * (sun**6.0)[..., None]
        return np.ascontiguousarray(env, dtype=np.float32)

    # Default procedural HDR: "studio_softbox"
    ground = np.array([0.05, 0.055, 0.065], dtype=np.float32)
    mid = np.array([0.16, 0.18, 0.22], dtype=np.float32)
    top = np.array([0.28, 0.32, 0.40], dtype=np.float32)
    env = ground * (1.0 - t_up) + mid * t_up
    env = env * (1.0 - np.clip(dy, 0.0, 1.0)[..., None] * 0.5) + top * (np.clip(dy, 0.0, 1.0)[..., None] * 0.5)

    # Primary warm overhead softbox + cool side strip + crisp rim softbox
    sb_key = _dir_dot(0.55, 0.72, 0.42)
    sb_fill = _dir_dot(-0.78, 0.30, 0.54)
    sb_rim = _dir_dot(-0.25, 0.55, -0.79)
    env += np.array([6.2, 5.9, 5.4], dtype=np.float32) * (sb_key**18.0)[..., None]
    env += np.array([2.2, 2.7, 3.6], dtype=np.float32) * (sb_fill**14.0)[..., None]
    env += np.array([3.4, 3.7, 4.3], dtype=np.float32) * (sb_rim**24.0)[..., None]
    return np.ascontiguousarray(env, dtype=np.float32)

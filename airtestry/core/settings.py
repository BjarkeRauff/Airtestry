"""Persistent user settings for Airtestry (stored outside the repo in ~/.airtestry/settings.json)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

USER_CONFIG_DIR = Path.home() / ".airtestry"
USER_SETTINGS_PATH = USER_CONFIG_DIR / "settings.json"


def load_settings(path: Path = USER_SETTINGS_PATH) -> dict[str, Any]:
    """Load the user settings JSON dict (returns empty dict if missing or unreadable)."""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def save_settings(data: dict[str, Any], path: Path = USER_SETTINGS_PATH) -> None:
    """Persist the user settings JSON dict cleanly to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_workspace_layout(
    default_order: list[str],
    path: Path = USER_SETTINGS_PATH,
) -> tuple[list[str], set[str]]:
    """Return ``(ordered_tab_ids, hidden_tab_ids)`` merged safely with ``default_order``.

    Any newly added built-in workspaces not present in saved preferences are appended
    in their default order, and at least one workspace is always guaranteed visible.
    """
    data = load_settings(path)
    saved_order = data.get("workspace_order")
    saved_hidden = data.get("hidden_workspaces")

    known = set(default_order)
    order: list[str] = []
    if isinstance(saved_order, list):
        for tab_id in saved_order:
            if isinstance(tab_id, str) and tab_id in known and tab_id not in order:
                order.append(tab_id)
    for tab_id in default_order:
        if tab_id not in order:
            order.append(tab_id)

    hidden: set[str] = set()
    if isinstance(saved_hidden, list):
        for tab_id in saved_hidden:
            if isinstance(tab_id, str) and tab_id in known:
                hidden.add(tab_id)

    # Never allow all workspaces to be hidden
    if len(hidden) >= len(order) and order:
        hidden.discard(order[0])

    return order, hidden


def save_workspace_layout(
    order: list[str],
    hidden: set[str],
    path: Path = USER_SETTINGS_PATH,
) -> None:
    """Save workspace tab order and hidden tab IDs."""
    data = load_settings(path)
    data["workspace_order"] = list(order)
    data["hidden_workspaces"] = sorted(hidden)
    save_settings(data, path=path)


def get_auto_clean_temp(path: Path = USER_SETTINGS_PATH) -> bool:
    """Return whether temporary files should be auto-cleaned on app exit."""
    return bool(load_settings(path).get("auto_clean_temp_on_exit", False))


def set_auto_clean_temp(enabled: bool, path: Path = USER_SETTINGS_PATH) -> None:
    """Persist the auto-clean temporary files on exit preference."""
    data = load_settings(path)
    data["auto_clean_temp_on_exit"] = bool(enabled)
    save_settings(data, path=path)


def get_vram_limit_percent(path: Path = USER_SETTINGS_PATH) -> int:
    """Return the user's max VRAM budget percentage (50..100; 100 = unlimited)."""
    raw = load_settings(path).get("vram_limit_percent", 85)
    try:
        val = int(raw)
    except (TypeError, ValueError):
        val = 85
    return max(50, min(100, val))


def set_vram_limit_percent(percent: int, path: Path = USER_SETTINGS_PATH) -> None:
    """Persist the max VRAM budget percentage (50..100)."""
    clamped = max(50, min(100, int(percent)))
    data = load_settings(path)
    data["vram_limit_percent"] = clamped
    save_settings(data, path=path)


def apply_vram_limit(percent: int | None = None) -> float | None:
    """Apply PyTorch's per-process CUDA memory fraction cap so cache reclaims before OOM."""
    pct = get_vram_limit_percent() if percent is None else max(50, min(100, int(percent)))
    frac = min(1.0, max(0.50, pct / 100.0))
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(frac, 0)
            return frac
    except Exception:  # noqa: BLE001
        pass
    return None


def flush_vram() -> None:
    """Aggressively reclaim Python objects and PyTorch's reserved CUDA cache back to the driver."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:  # noqa: BLE001
        pass


def _iter_airtestry_temp_targets() -> list[Path]:
    """Collect Airtestry-owned temporary/staging files and folders (never user exports or weights)."""
    import tempfile
    from airtestry.core.paths import MODELS_DIR, OUTPUTS_DIR

    targets: list[Path] = []
    tmp_root = Path(tempfile.gettempdir())
    if tmp_root.is_dir():
        for pattern in ("airtestry_*", "pyim_*"):
            for p in tmp_root.glob(pattern):
                targets.append(p)

    # Staging temp mesh created by "Send 3D Mesh To"
    sent_tmp = OUTPUTS_DIR / "three_d_gen" / "sent_mesh_temp.glb"
    if sent_tmp.is_file():
        targets.append(sent_tmp)

    # Leftover Hugging Face download .cache folders inside models/
    if MODELS_DIR.is_dir():
        for cache_dir in MODELS_DIR.rglob(".cache"):
            if cache_dir.is_dir():
                targets.append(cache_dir)

    return targets


def scan_temp_files() -> tuple[int, int]:
    """Return ``(file_count, total_bytes)`` across all Airtestry temp/staging locations."""
    file_count = 0
    total_bytes = 0
    for target in _iter_airtestry_temp_targets():
        if target.is_file():
            file_count += 1
            try:
                total_bytes += target.stat().st_size
            except OSError:
                pass
        elif target.is_dir():
            for child in target.rglob("*"):
                if child.is_file():
                    file_count += 1
                    try:
                        total_bytes += child.stat().st_size
                    except OSError:
                        pass
    return file_count, total_bytes


def cleanup_temp_files() -> tuple[int, int]:
    """Delete Airtestry temp/staging files and return ``(removed_files, freed_bytes)``."""
    import shutil

    file_count, total_bytes = scan_temp_files()
    for target in _iter_airtestry_temp_targets():
        try:
            if target.is_file() or target.is_symlink():
                target.unlink(missing_ok=True)
            elif target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
        except OSError:
            pass
    rem_files, rem_bytes = scan_temp_files()
    return max(0, file_count - rem_files), max(0, total_bytes - rem_bytes)

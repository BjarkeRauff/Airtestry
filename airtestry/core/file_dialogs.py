"""Session-wide QFileDialog directory memory for Airtestry.

Remembers the last opened directory and last saved directory in memory while the
application is running, so subsequent Load / Import / Save / Export dialogs
automatically open in the user's most recent location while preserving suggested
default filenames.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import QFileDialog

_INSTALLED = False
_LAST_OPEN_DIR: Path | None = None
_LAST_SAVE_DIR: Path | None = None


def get_last_open_dir() -> Path | None:
    return _LAST_OPEN_DIR if (_LAST_OPEN_DIR is not None and _LAST_OPEN_DIR.is_dir()) else None


def get_last_save_dir() -> Path | None:
    return _LAST_SAVE_DIR if (_LAST_SAVE_DIR is not None and _LAST_SAVE_DIR.is_dir()) else None


def _resolve_open_start(orig_dir: str) -> str:
    last = get_last_open_dir()
    return str(last) if last is not None else orig_dir


def _resolve_save_start(orig_dir: str) -> str:
    last = get_last_save_dir()
    if last is None:
        return orig_dir
    if orig_dir:
        p = Path(orig_dir)
        # Keep the suggested filename (e.g. "airtestry_3d_2026.fbx") inside the last save folder
        if p.name and p.suffix:
            return str(last / p.name)
    return str(last)


def install_remember_file_dialogs() -> None:
    """Wrap QFileDialog static helpers once at startup to remember open/save directories."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    orig_open_one = QFileDialog.getOpenFileName
    orig_open_many = QFileDialog.getOpenFileNames
    orig_save = QFileDialog.getSaveFileName
    orig_dir = QFileDialog.getExistingDirectory

    def _wrapped_open_one(parent=None, caption="", dir="", filter="", selectedFilter="", options=None):
        global _LAST_OPEN_DIR
        start = _resolve_open_start(str(dir or ""))
        if options is None:
            path, flt = orig_open_one(parent, caption, start, filter, selectedFilter)
        else:
            path, flt = orig_open_one(parent, caption, start, filter, selectedFilter, options)
        if path:
            p = Path(path)
            _LAST_OPEN_DIR = p if p.is_dir() else p.parent
        return path, flt

    def _wrapped_open_many(parent=None, caption="", dir="", filter="", selectedFilter="", options=None):
        global _LAST_OPEN_DIR
        start = _resolve_open_start(str(dir or ""))
        if options is None:
            paths, flt = orig_open_many(parent, caption, start, filter, selectedFilter)
        else:
            paths, flt = orig_open_many(parent, caption, start, filter, selectedFilter, options)
        if paths:
            p = Path(paths[0])
            _LAST_OPEN_DIR = p if p.is_dir() else p.parent
        return paths, flt

    def _wrapped_save(parent=None, caption="", dir="", filter="", selectedFilter="", options=None):
        global _LAST_SAVE_DIR
        start = _resolve_save_start(str(dir or ""))
        if options is None:
            path, flt = orig_save(parent, caption, start, filter, selectedFilter)
        else:
            path, flt = orig_save(parent, caption, start, filter, selectedFilter, options)
        if path:
            p = Path(path)
            _LAST_SAVE_DIR = p if p.is_dir() else p.parent
        return path, flt

    def _wrapped_dir(parent=None, caption="", dir="", options=None):
        global _LAST_OPEN_DIR, _LAST_SAVE_DIR
        cap_low = str(caption or "").lower()
        is_save = any(tok in cap_low for tok in ("export", "save", "output"))
        start = str(get_last_save_dir() or dir or "") if is_save else _resolve_open_start(str(dir or ""))
        if options is None:
            chosen = orig_dir(parent, caption, start)
        else:
            chosen = orig_dir(parent, caption, start, options)
        if chosen:
            p = Path(chosen)
            if is_save:
                _LAST_SAVE_DIR = p
            else:
                _LAST_OPEN_DIR = p
        return chosen

    QFileDialog.getOpenFileName = staticmethod(_wrapped_open_one)  # type: ignore[assignment]
    QFileDialog.getOpenFileNames = staticmethod(_wrapped_open_many)  # type: ignore[assignment]
    QFileDialog.getSaveFileName = staticmethod(_wrapped_save)  # type: ignore[assignment]
    QFileDialog.getExistingDirectory = staticmethod(_wrapped_dir)  # type: ignore[assignment]

"""Process-wide cooperative cancellation coordinator for all Airtestry background tasks."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from typing import Callable, Iterator

from PySide6.QtCore import QObject, Signal

CANCELLED_SENTINEL = "__AIRTESTRY_CANCELLED__"


class GenerationCancelledError(Exception):
    """Raised inside a background worker when the user clicks Cancel or presses Esc."""


class CancelController(QObject):
    """Coordinates cooperative cancellation across all workspace QThread workers."""

    active_changed = Signal(bool, str)  # (is_active, task_label)

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._active_count: int = 0
        self._active_label: str = ""
        self._hooks: list[Callable[[], None]] = []

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active_count > 0

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._cancel_event.is_set():
            raise GenerationCancelledError("Cancelled by user.")

    def register_hook(self, fn: Callable[[], None]) -> None:
        """Register an immediate cancellation hook (e.g. subprocess.Popen.terminate)."""
        with self._lock:
            self._hooks.append(fn)
            already = self._cancel_event.is_set()
        if already:
            try:
                fn()
            except Exception:  # noqa: BLE001
                pass

    def unregister_hook(self, fn: Callable[[], None]) -> None:
        with self._lock:
            self._hooks = [h for h in self._hooks if h is not fn]

    def request_cancel(self) -> bool:
        """Signal the currently running task to cancel and invoke immediate hooks."""
        with self._lock:
            if self._active_count <= 0:
                return False
            self._cancel_event.set()
            hooks = list(self._hooks)

        for hook in hooks:
            try:
                hook()
            except Exception:  # noqa: BLE001
                pass
        return True

    @contextmanager
    def begin_task(self, label: str = "Task") -> Iterator[None]:
        """Mark a background task as active for the duration of a worker's run()."""
        with self._lock:
            if self._active_count == 0:
                self._cancel_event.clear()
                self._hooks.clear()
            self._active_count += 1
            self._active_label = label
        self.active_changed.emit(True, label)
        try:
            yield
        finally:
            with self._lock:
                self._active_count = max(0, self._active_count - 1)
                still_active = self._active_count > 0
                if not still_active:
                    self._cancel_event.clear()
                    self._hooks.clear()
                    self._active_label = ""
                remaining_label = self._active_label
            self.active_changed.emit(still_active, remaining_label)


cancel_controller = CancelController()

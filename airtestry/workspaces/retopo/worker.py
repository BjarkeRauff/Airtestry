"""Background Qt worker for auto-retopology."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Slot

from airtestry.backends.retopo import RetopoRequest, RetopoResult, retopologize_mesh


class RetopoWorker(QObject):
    """Runs Instant Meshes / QEM decimation + xatlas UV + PBR transfer off the GUI thread."""

    status_changed = Signal(str)
    progress_changed = Signal(int, int, str)
    result_ready = Signal(object)  # RetopoResult
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self, request: RetopoRequest) -> None:
        super().__init__()
        self._request = request

    @Slot()
    def run(self) -> None:
        from airtestry.core.cancellation import (
            CANCELLED_SENTINEL,
            GenerationCancelledError,
            cancel_controller,
        )

        with cancel_controller.begin_task("Auto-Retopo"):
            try:
                result: RetopoResult = retopologize_mesh(
                    self._request,
                    status_cb=self.status_changed.emit,
                    progress_cb=self.progress_changed.emit,
                )
                cancel_controller.raise_if_cancelled()
                self.result_ready.emit(result)
            except GenerationCancelledError:
                self.error_occurred.emit(CANCELLED_SENTINEL)
            except Exception as exc:  # noqa: BLE001
                self.error_occurred.emit(str(exc))
            finally:
                self.finished.emit()

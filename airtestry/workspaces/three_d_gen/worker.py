"""Background Qt worker for non-blocking 3D geometry & 360° asset generation."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Slot

from airtestry.backends.geometry.base import BaseGeometryModel, GeometryRequest


class ThreeDGenWorker(QObject):
    """Runs 3D geometry estimation or 360° mesh generation on a background QThread."""

    status_changed = Signal(str)
    progress_changed = Signal(int, int, str)
    result_ready = Signal(object)  # GeometryResult
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(
        self,
        model: BaseGeometryModel,
        request: GeometryRequest,
    ) -> None:
        super().__init__()
        self._model = model
        self._request = request

    @Slot()
    def run(self) -> None:
        from airtestry.core.cancellation import (
            CANCELLED_SENTINEL,
            GenerationCancelledError,
            cancel_controller,
        )

        def _status(msg: str) -> None:
            cancel_controller.raise_if_cancelled()
            self.status_changed.emit(msg)

        def _progress(cur: int, tot: int, label: str) -> None:
            cancel_controller.raise_if_cancelled()
            self.progress_changed.emit(cur, tot, label)

        with cancel_controller.begin_task(self._model.display_name):
            try:
                result = self._model.infer(
                    self._request,
                    status_cb=_status,
                    progress_cb=_progress,
                )
                cancel_controller.raise_if_cancelled()
                self.result_ready.emit(result)
            except GenerationCancelledError:
                self.error_occurred.emit(CANCELLED_SENTINEL)
            except Exception as exc:  # noqa: BLE001
                self.error_occurred.emit(str(exc))
            finally:
                self.finished.emit()

"""Background Qt worker for UniRig auto-rigging."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Slot

from airtestry.backends.rigging import RigRequest, RigResult, UniRigModel


class UniRigWorker(QObject):
    """Runs two-stage UniRig (Skeleton AR + Skinning PTv3) off the GUI thread."""

    status_changed = Signal(str)
    progress_changed = Signal(int, int, str)
    result_ready = Signal(object)  # RigResult
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self, model: UniRigModel, request: RigRequest) -> None:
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

        with cancel_controller.begin_task("UniRig Auto-Rig"):
            try:
                result: RigResult = self._model.rig(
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

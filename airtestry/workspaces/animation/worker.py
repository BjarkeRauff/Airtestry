"""Background QThread worker for 3D skeletal animation generation."""

from __future__ import annotations

import traceback

from PySide6.QtCore import QObject, Signal, Slot

from airtestry.backends.animation import AnimationRequest, AnimationResult, BaseAnimationModel


class AnimationGenWorker(QObject):
    """Runs animation generation off the Qt UI thread."""

    progress = Signal(int, int, str)  # current, total, message
    finished = Signal(object)  # AnimationResult
    failed = Signal(str)

    def __init__(self, model: BaseAnimationModel, request: AnimationRequest) -> None:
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

        with cancel_controller.begin_task(self._model.display_name):
            try:
                def _on_progress(step: int, total: int, message: str) -> None:
                    cancel_controller.raise_if_cancelled()
                    self.progress.emit(step, total, message)

                result: AnimationResult = self._model.generate(
                    self._request,
                    progress_callback=_on_progress,
                )
                cancel_controller.raise_if_cancelled()
                self.finished.emit(result)
            except GenerationCancelledError:
                self.failed.emit(CANCELLED_SENTINEL)
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                self.failed.emit(str(exc))

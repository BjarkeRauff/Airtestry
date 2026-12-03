"""Background Qt worker for non-blocking AI image upscaling."""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from airtestry.backends.imageupscale.base import BaseImageUpscaleModel, UpscaleRequest
from airtestry.workspaces.image_gen.worker import pil_to_qimage


class ImageUpscaleWorker(QObject):
    """Runs image upscaling inference on a background QThread."""

    status_changed = Signal(str)
    progress_changed = Signal(int, int, str)
    image_ready = Signal(QImage)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(
        self,
        model: BaseImageUpscaleModel,
        request: UpscaleRequest,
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
                pil_image = self._model.upscale(
                    self._request,
                    status_cb=_status,
                    progress_cb=_progress,
                )
                cancel_controller.raise_if_cancelled()
                qimage = pil_to_qimage(pil_image)
                self.image_ready.emit(qimage)
            except GenerationCancelledError:
                self.error_occurred.emit(CANCELLED_SENTINEL)
            except Exception as exc:  # noqa: BLE001
                self.error_occurred.emit(str(exc))
            finally:
                self.finished.emit()

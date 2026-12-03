"""Background Qt worker for non-blocking image diffusion inference."""

from __future__ import annotations

from PIL import Image
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from airtestry.backends.imagediffusion.base import (
    BaseImageDiffusionModel,
    GenerationRequest,
)


def pil_to_qimage(image: Image.Image) -> QImage:
    """Convert a PIL RGB Image into a deep-copied QImage safe to pass across threads."""
    rgb = image.convert("RGB")
    data = rgb.tobytes("raw", "RGB")
    qimage = QImage(
        data,
        rgb.width,
        rgb.height,
        rgb.width * 3,
        QImage.Format.Format_RGB888,
    )
    return qimage.copy()


def qimage_to_pil(qimage: QImage) -> Image.Image:
    """Convert a QImage into an RGB PIL.Image."""
    rgb = qimage.convertToFormat(QImage.Format.Format_RGB888)
    w, h = rgb.width(), rgb.height()
    bpl = rgb.bytesPerLine()
    raw = bytes(rgb.constBits())
    return Image.frombytes("RGB", (w, h), raw, "raw", "RGB", bpl)


class ImageGenerationWorker(QObject):
    """Runs image diffusion generation on a background QThread."""

    status_changed = Signal(str)
    progress_changed = Signal(int, int, str)
    image_ready = Signal(QImage)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(
        self,
        model: BaseImageDiffusionModel,
        request: GenerationRequest,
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
                pil_image = self._model.generate(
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

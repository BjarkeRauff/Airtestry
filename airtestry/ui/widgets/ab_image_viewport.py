"""Reusable A/B before-and-after comparison image viewport with toggle, wipe slider, zoom & pan."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGraphicsItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from airtestry.core.paths import OUTPUTS_DIR

_SUPPORTED_DROP_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


class _ComparePixmapItem(QGraphicsItem):
    """Renders Before (A) on the left of split_ratio and After (B) on the right."""

    def __init__(self) -> None:
        super().__init__()
        self._before: QPixmap | None = None
        self._after: QPixmap | None = None
        self._ab_enabled: bool = True
        self._split_ratio: float = 0.5
        self._rect = QRectF()

    def set_pixmaps(self, before: QPixmap | None, after: QPixmap | None) -> None:
        self.prepareGeometryChange()
        self._before = before if (before is not None and not before.isNull()) else None
        self._after = after if (after is not None and not after.isNull()) else None

        if self._after is not None:
            self._rect = QRectF(0, 0, self._after.width(), self._after.height())
        elif self._before is not None:
            self._rect = QRectF(0, 0, self._before.width(), self._before.height())
        else:
            self._rect = QRectF()
        self.update()

    def set_ab_enabled(self, enabled: bool) -> None:
        self._ab_enabled = enabled
        self.update()

    def set_split_ratio(self, ratio: float) -> None:
        self._split_ratio = max(0.0, min(1.0, ratio))
        self.update()

    def boundingRect(self) -> QRectF:
        return self._rect

    def paint(self, painter: QPainter, option, widget=None) -> None:
        if self._rect.isEmpty():
            return

        w = self._rect.width()
        h = self._rect.height()

        # Only Before image loaded (before upscaling runs)
        if self._after is None:
            if self._before is not None:
                painter.drawPixmap(self._rect, self._before, QRectF(self._before.rect()))
            return

        # A/B compare OFF or no Before image -> show full After image
        if not self._ab_enabled or self._before is None:
            painter.drawPixmap(self._rect, self._after, QRectF(self._after.rect()))
            return

        # A/B compare ON -> Left = Before (A), Right = After (B)
        split_x = w * self._split_ratio

        # Draw Before (A) clipped to left side
        if split_x > 0:
            painter.save()
            painter.setClipRect(QRectF(0, 0, split_x, h))
            painter.drawPixmap(self._rect, self._before, QRectF(self._before.rect()))
            painter.restore()

        # Draw After (B) clipped to right side
        if split_x < w:
            painter.save()
            painter.setClipRect(QRectF(split_x, 0, w - split_x, h))
            painter.drawPixmap(self._rect, self._after, QRectF(self._after.rect()))
            painter.restore()

        # Crisp vertical divider line in scene space (cosmetic 2px width regardless of zoom)
        line_pen = QPen(QColor("#4C8BF5"), 2.0)
        line_pen.setCosmetic(True)
        painter.setPen(line_pen)
        painter.drawLine(QPointF(split_x, 0), QPointF(split_x, h))


class _CompareCanvas(QGraphicsView):
    """Dark dot-grid graphics view supporting zoom, pan, A/B overlay badges, and drag-drop."""

    file_dropped = Signal(str)

    MIN_ZOOM = 0.05
    MAX_ZOOM = 16.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("imageCanvas")
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._item = _ComparePixmapItem()
        self._scene.addItem(self._item)

        self._zoom: float = 1.0
        self._zoom_changed_callback = None
        self._has_before = False
        self._has_after = False
        self._ab_enabled = True

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAcceptDrops(True)

    def set_zoom_callback(self, callback) -> None:
        self._zoom_changed_callback = callback

    @property
    def has_any_image(self) -> bool:
        return self._has_before or self._has_after

    def set_images(self, before: QPixmap | None, after: QPixmap | None, refit: bool = True) -> None:
        self._has_before = before is not None and not before.isNull()
        self._has_after = after is not None and not after.isNull()
        self._item.set_pixmaps(before, after)

        if self.has_any_image:
            self._scene.setSceneRect(self._item.boundingRect())
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            if refit:
                self.fit_to_view()
        else:
            self._scene.setSceneRect(QRectF())
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self.reset_zoom()
        self.viewport().update()

    def set_ab_enabled(self, enabled: bool) -> None:
        self._ab_enabled = enabled
        self._item.set_ab_enabled(enabled)
        self.viewport().update()

    def set_split_ratio(self, ratio: float) -> None:
        self._item.set_split_ratio(ratio)
        self.viewport().update()

    def fit_to_view(self) -> None:
        if not self.has_any_image:
            self.reset_zoom()
            return
        self.resetTransform()
        self.fitInView(self._item.boundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom = self.transform().m11()
        self._notify_zoom()

    def reset_zoom(self) -> None:
        self.resetTransform()
        self._zoom = 1.0
        self._notify_zoom()

    def zoom_by(self, factor: float) -> None:
        if not self.has_any_image:
            return
        target = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self._zoom * factor))
        applied = target / self._zoom
        self.scale(applied, applied)
        self._zoom = target
        self._notify_zoom()

    def _notify_zoom(self) -> None:
        if self._zoom_changed_callback is not None:
            self._zoom_changed_callback(self._zoom)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.has_any_image:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        self.zoom_by(factor)
        event.accept()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if Path(url.toLocalFile()).suffix.lower() in _SUPPORTED_DROP_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if Path(local).suffix.lower() in _SUPPORTED_DROP_EXTS:
                self.file_dropped.emit(local)
                event.acceptProposedAction()
                return
        event.ignore()

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        painter.fillRect(rect, QColor("#121316"))

        grid_step = 24
        left = int(math.floor(rect.left() / grid_step) * grid_step)
        top = int(math.floor(rect.top() / grid_step) * grid_step)

        dot_pen = QPen(QColor("#22262E"))
        dot_pen.setWidth(2)
        painter.setPen(dot_pen)

        points: list[QPointF] = []
        x = left
        while x < rect.right():
            y = top
            while y < rect.bottom():
                points.append(QPointF(x, y))
                y += grid_step
            x += grid_step
        if points:
            painter.drawPoints(points)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if not self.has_any_image:
            self._paint_empty_state(painter)
        elif self._has_before and self._has_after and self._ab_enabled:
            self._paint_ab_badges(painter)

        painter.end()

    def _paint_ab_badges(self, painter: QPainter) -> None:
        vw = self.viewport().width()
        badge_font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        painter.setFont(badge_font)

        # Top-left "A • BEFORE" pill
        left_rect = QRectF(14, 14, 96, 24)
        painter.setBrush(QColor(22, 24, 29, 210))
        painter.setPen(QPen(QColor("#383E4C"), 1.0))
        painter.drawRoundedRect(left_rect, 5, 5)
        painter.setPen(QColor("#D0D4DC"))
        painter.drawText(left_rect, Qt.AlignmentFlag.AlignCenter, "A  •  BEFORE")

        # Top-right "B • AFTER" pill
        right_rect = QRectF(vw - 110, 14, 96, 24)
        painter.setBrush(QColor(22, 24, 29, 210))
        painter.setPen(QPen(QColor("#4C8BF5"), 1.0))
        painter.drawRoundedRect(right_rect, 5, 5)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(right_rect, Qt.AlignmentFlag.AlignCenter, "B  •  AFTER")

    def _paint_empty_state(self, painter: QPainter) -> None:
        vw = self.viewport().width()
        vh = self.viewport().height()
        card_w = min(380, max(240, vw - 80))
        card_h = 180
        card_rect = QRectF((vw - card_w) / 2, (vh - card_h) / 2, card_w, card_h)

        painter.setBrush(QColor(26, 28, 34, 190))
        painter.setPen(QPen(QColor("#323744"), 1.2, Qt.PenStyle.DashLine))
        painter.drawRoundedRect(card_rect, 12, 12)

        # Minimalist split-compare icon
        cx = card_rect.center().x()
        icon_top = card_rect.top() + 34
        icon_rect = QRectF(cx - 22, icon_top, 44, 34)
        painter.setPen(QPen(QColor("#5C6577"), 1.6))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(icon_rect, 5, 5)
        painter.setPen(QPen(QColor("#4C8BF5"), 1.8))
        painter.drawLine(QPointF(cx, icon_rect.top() + 3), QPointF(cx, icon_rect.bottom() - 3))

        painter.setFont(QFont("Segoe UI", 11, QFont.Weight.DemiBold))
        painter.setPen(QColor("#D0D4DC"))
        painter.drawText(
            QRectF(card_rect.left() + 16, icon_top + 48, card_rect.width() - 32, 24),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "A/B Upscale Viewport",
        )

        painter.setFont(QFont("Segoe UI", 9))
        painter.setPen(QColor("#788090"))
        painter.drawText(
            QRectF(card_rect.left() + 24, icon_top + 74, card_rect.width() - 48, 44),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            "Load or drag-and-drop an image here.\nAfter upscaling, use the A/B toggle & slider to compare.",
        )


class CompareImageViewer(QFrame):
    """Studio A/B image comparison viewer with toggle, wipe slider, zoom/pan, and Save."""

    image_saved = Signal(str)
    file_dropped = Signal(str)
    send_to_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewportContainer")
        self._before_pixmap: QPixmap | None = None
        self._after_pixmap: QPixmap | None = None
        self._send_targets_provider = None
        self._build_ui()

    def set_send_targets_provider(self, provider) -> None:
        """Provide a callable returning ``list[tuple[tab_id, tab_title]]`` for Send To menu."""
        self._send_targets_provider = provider
        self.send_to_btn.setVisible(provider is not None)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Top viewport toolbar
        toolbar = QFrame(self)
        toolbar.setObjectName("viewportToolbar")
        toolbar.setFixedHeight(42)

        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(14, 0, 14, 0)
        tb_layout.setSpacing(8)

        title = QLabel("Viewport", toolbar)
        title.setObjectName("viewportTitle")
        tb_layout.addWidget(title)

        self._resolution_label = QLabel("No image", toolbar)
        self._resolution_label.setObjectName("panelSubtitle")
        tb_layout.addWidget(self._resolution_label)

        tb_layout.addStretch()

        self.ab_toggle_btn = self._make_tool_button("A/B Compare", "Toggle Before / After split view")
        self.ab_toggle_btn.setCheckable(True)
        self.ab_toggle_btn.setChecked(True)
        self.ab_toggle_btn.setEnabled(False)

        self.send_to_btn = self._make_tool_button("Send to ▾", "Send upscaled image to another workspace")
        self.send_to_btn.setEnabled(False)
        self.send_to_btn.setVisible(False)

        self.save_btn = self._make_tool_button("Save...", "Save upscaled image to disk")
        self.save_btn.setEnabled(False)

        self._fit_btn = self._make_tool_button("Fit", "Fit image to viewport")
        self._one_to_one_btn = self._make_tool_button("1:1", "Actual size (100%)")
        self._zoom_out_btn = self._make_tool_button("−", "Zoom out")
        self._zoom_in_btn = self._make_tool_button("+", "Zoom in")

        self._zoom_label = QLabel("100%", toolbar)
        self._zoom_label.setObjectName("zoomReadout")
        self._zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        tb_layout.addWidget(self.ab_toggle_btn)
        tb_layout.addWidget(self.send_to_btn)
        tb_layout.addWidget(self.save_btn)
        tb_layout.addWidget(self._fit_btn)
        tb_layout.addWidget(self._one_to_one_btn)
        tb_layout.addWidget(self._zoom_out_btn)
        tb_layout.addWidget(self._zoom_label)
        tb_layout.addWidget(self._zoom_in_btn)

        layout.addWidget(toolbar)

        # A/B wipe slider bar
        self._ab_bar = QFrame(self)
        self._ab_bar.setObjectName("abSliderBar")
        self._ab_bar.setFixedHeight(36)

        ab_layout = QHBoxLayout(self._ab_bar)
        ab_layout.setContentsMargins(16, 0, 16, 0)
        ab_layout.setSpacing(10)

        before_lbl = QLabel("Before (A)", self._ab_bar)
        before_lbl.setObjectName("sectionLabel")
        ab_layout.addWidget(before_lbl)

        self.ab_slider = QSlider(Qt.Orientation.Horizontal, self._ab_bar)
        self.ab_slider.setObjectName("abSlider")
        self.ab_slider.setRange(0, 1000)
        self.ab_slider.setValue(500)
        self.ab_slider.setEnabled(False)
        ab_layout.addWidget(self.ab_slider, stretch=1)

        after_lbl = QLabel("After (B)", self._ab_bar)
        after_lbl.setObjectName("sectionLabel")
        ab_layout.addWidget(after_lbl)

        self._split_percent_label = QLabel("50%", self._ab_bar)
        self._split_percent_label.setObjectName("zoomReadout")
        self._split_percent_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ab_layout.addWidget(self._split_percent_label)

        layout.addWidget(self._ab_bar)

        # Interactive comparison canvas
        self._canvas = _CompareCanvas(self)
        self._canvas.set_zoom_callback(self._on_zoom_changed)
        self._canvas.file_dropped.connect(self.file_dropped.emit)
        layout.addWidget(self._canvas, stretch=1)

        # Connect signals
        self.ab_toggle_btn.toggled.connect(self._on_ab_toggled)
        self.ab_slider.valueChanged.connect(self._on_slider_changed)
        self.send_to_btn.clicked.connect(lambda _checked=False: self._open_send_to_menu())
        self.save_btn.clicked.connect(lambda _checked=False: self.save_image())
        self._fit_btn.clicked.connect(self._canvas.fit_to_view)
        self._one_to_one_btn.clicked.connect(self._canvas.reset_zoom)
        self._zoom_out_btn.clicked.connect(lambda: self._canvas.zoom_by(1.0 / 1.25))
        self._zoom_in_btn.clicked.connect(lambda: self._canvas.zoom_by(1.25))

    def _make_tool_button(self, text: str, tooltip: str) -> QPushButton:
        btn = QPushButton(text, self)
        btn.setProperty("variant", "viewportTool")
        btn.setToolTip(tooltip)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        return btn

    def _on_zoom_changed(self, zoom: float) -> None:
        self._zoom_label.setText(f"{round(zoom * 100)}%")

    def _on_ab_toggled(self, checked: bool) -> None:
        has_both = self._before_pixmap is not None and self._after_pixmap is not None
        self.ab_slider.setEnabled(checked and has_both)
        self._canvas.set_ab_enabled(checked)

    def _on_slider_changed(self, value: int) -> None:
        ratio = value / 1000.0
        self._split_percent_label.setText(f"{round(ratio * 100)}%")
        self._canvas.set_split_ratio(ratio)

    def _update_resolution_badge(self) -> None:
        if self._before_pixmap is not None and self._after_pixmap is not None:
            bw, bh = self._before_pixmap.width(), self._before_pixmap.height()
            aw, ah = self._after_pixmap.width(), self._after_pixmap.height()
            self._resolution_label.setText(f"{bw} × {bh}  →  {aw} × {ah} px")
        elif self._before_pixmap is not None:
            bw, bh = self._before_pixmap.width(), self._before_pixmap.height()
            self._resolution_label.setText(f"{bw} × {bh} px (Source)")
        else:
            self._resolution_label.setText("No image")

    def _open_send_to_menu(self) -> None:
        if self._send_targets_provider is None or self._after_pixmap is None:
            return
        targets = self._send_targets_provider()
        if not targets:
            return
        menu = QMenu(self)
        for tab_id, tab_title in targets:
            action = menu.addAction(tab_title)
            action.triggered.connect(lambda _checked=False, tid=tab_id: self.send_to_requested.emit(tid))
        menu.exec(self.send_to_btn.mapToGlobal(self.send_to_btn.rect().bottomLeft()))

    def set_before_image(self, pixmap: QPixmap | None) -> None:
        """Load a new source image (clears any previous upscaled After image)."""
        valid = pixmap is not None and not pixmap.isNull()
        self._before_pixmap = pixmap if valid else None
        self._after_pixmap = None

        self.ab_toggle_btn.setEnabled(False)
        self.ab_slider.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.send_to_btn.setEnabled(False)
        self._canvas.set_images(self._before_pixmap, None, refit=True)
        self._update_resolution_badge()

    def set_after_image(self, pixmap: QPixmap | None) -> None:
        """Set the upscaled After image and enable A/B comparison and Save."""
        valid = pixmap is not None and not pixmap.isNull()
        self._after_pixmap = pixmap if valid else None

        has_both = self._before_pixmap is not None and self._after_pixmap is not None
        self.ab_toggle_btn.setEnabled(has_both)
        self.ab_slider.setEnabled(has_both and self.ab_toggle_btn.isChecked())
        self.save_btn.setEnabled(valid)
        self.send_to_btn.setEnabled(valid)

        self._canvas.set_ab_enabled(self.ab_toggle_btn.isChecked())
        self._canvas.set_images(self._before_pixmap, self._after_pixmap, refit=True)
        self._update_resolution_badge()

    def save_image(self, file_path: str | Path | None = None) -> Path | None:
        """Save the upscaled (After) image to disk."""
        if self._after_pixmap is None or self._after_pixmap.isNull():
            return None

        if not isinstance(file_path, (str, Path)):
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_path = OUTPUTS_DIR / f"airtestry_upscale_{timestamp}.png"
            selected, _ = QFileDialog.getSaveFileName(
                self,
                "Save Upscaled Image",
                str(default_path),
                "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;WebP Image (*.webp)",
            )
            if not selected:
                return None
            target = Path(selected)
        else:
            target = Path(file_path)
            target.parent.mkdir(parents=True, exist_ok=True)

        if not self._after_pixmap.save(str(target)):
            QMessageBox.critical(self, "Save Failed", f"Could not save image to:\n{target}")
            return None

        self.image_saved.emit(str(target))
        return target

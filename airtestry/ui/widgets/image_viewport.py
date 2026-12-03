"""Reusable studio image viewport with zoom, pan, dot-grid canvas, and empty state."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from airtestry.core.paths import OUTPUTS_DIR


class _ViewportCanvas(QGraphicsView):
    """Dark dot-grid graphics view with smooth zoom, drag-pan, and empty state."""

    MIN_ZOOM = 0.1
    MAX_ZOOM = 12.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("imageCanvas")
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._zoom: float = 1.0
        self._zoom_changed_callback = None
        self._grid_brush = self._make_dot_grid_brush()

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

    def set_zoom_callback(self, callback) -> None:
        self._zoom_changed_callback = callback

    @property
    def has_image(self) -> bool:
        return self._pixmap_item is not None and not self._pixmap_item.pixmap().isNull()

    @property
    def zoom_level(self) -> float:
        return self._zoom

    def set_pixmap(self, pixmap: QPixmap | None) -> None:
        self._scene.clear()
        self._pixmap_item = None

        if pixmap is None or pixmap.isNull():
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            self._zoom = 1.0
            self.resetTransform()
            self._notify_zoom()
            self.viewport().update()
            return

        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.fit_to_view()

    def fit_to_view(self) -> None:
        if not self.has_image or self._pixmap_item is None:
            self.reset_zoom()
            return
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom = self.transform().m11()
        self._notify_zoom()

    def reset_zoom(self) -> None:
        self.resetTransform()
        self._zoom = 1.0
        self._notify_zoom()

    def zoom_by(self, factor: float) -> None:
        if not self.has_image:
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
        if not self.has_image:
            event.ignore()
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        self.zoom_by(factor)
        event.accept()

    @staticmethod
    def _make_dot_grid_brush() -> QBrush:
        tile = QPixmap(24, 24)
        tile.fill(QColor("#121316"))
        p = QPainter(tile)
        p.fillRect(0, 0, 2, 2, QColor("#22262E"))
        p.end()
        return QBrush(tile)

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        # Paint tiled 24px studio dot grid in viewport space (O(1) native brush, never stalls at extreme zoom)
        painter.save()
        painter.resetTransform()
        painter.fillRect(self.viewport().rect(), self._grid_brush)
        painter.restore()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.has_image:
            return

        # Clean studio empty-state overlay centered in viewport coordinates
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        vw = self.viewport().width()
        vh = self.viewport().height()
        card_w = min(360, max(240, vw - 80))
        card_h = 180
        card_rect = QRectF((vw - card_w) / 2, (vh - card_h) / 2, card_w, card_h)

        # Subtle dashed frame
        painter.setBrush(QColor(26, 28, 34, 190))
        border_pen = QPen(QColor("#323744"), 1.2, Qt.PenStyle.DashLine)
        painter.setPen(border_pen)
        painter.drawRoundedRect(card_rect, 12, 12)

        # Minimalist wireframe image icon
        cx = card_rect.center().x()
        icon_top = card_rect.top() + 34
        icon_rect = QRectF(cx - 22, icon_top, 44, 34)
        icon_pen = QPen(QColor("#5C6577"), 1.6)
        painter.setPen(icon_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(icon_rect, 5, 5)
        painter.drawEllipse(QPointF(icon_rect.left() + 13, icon_rect.top() + 11), 3.2, 3.2)
        painter.drawLine(
            QPointF(icon_rect.left() + 6, icon_rect.bottom() - 6),
            QPointF(icon_rect.left() + 18, icon_rect.top() + 19),
        )
        painter.drawLine(
            QPointF(icon_rect.left() + 18, icon_rect.top() + 19),
            QPointF(icon_rect.left() + 25, icon_rect.top() + 24),
        )
        painter.drawLine(
            QPointF(icon_rect.left() + 25, icon_rect.top() + 24),
            QPointF(icon_rect.left() + 33, icon_rect.top() + 15),
        )
        painter.drawLine(
            QPointF(icon_rect.left() + 33, icon_rect.top() + 15),
            QPointF(icon_rect.right() - 5, icon_rect.bottom() - 6),
        )

        # Title & hint text
        title_font = QFont("Segoe UI", 11, QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor("#D0D4DC"))
        painter.drawText(
            QRectF(card_rect.left() + 16, icon_top + 48, card_rect.width() - 32, 24),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter,
            "Final Image Viewport",
        )

        hint_font = QFont("Segoe UI", 9)
        painter.setFont(hint_font)
        painter.setPen(QColor("#788090"))
        painter.drawText(
            QRectF(card_rect.left() + 24, icon_top + 74, card_rect.width() - 48, 40),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
            "Generated renders will appear here.\nUse scroll to zoom and drag to pan once loaded.",
        )

        painter.end()


class ImageViewer(QFrame):
    """Studio image viewer combining a top viewport toolbar and interactive canvas."""

    image_saved = Signal(str)
    send_to_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("viewportContainer")
        self._current_pixmap: QPixmap | None = None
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

        self.send_to_btn = self._make_tool_button("Send to ▾", "Send this image to another workspace")
        self.send_to_btn.setEnabled(False)
        self.send_to_btn.setVisible(False)
        self.save_btn = self._make_tool_button("Save...", "Save image to disk")
        self.save_btn.setEnabled(False)
        self._fit_btn = self._make_tool_button("Fit", "Fit image to viewport")
        self._one_to_one_btn = self._make_tool_button("1:1", "Actual size (100%)")
        self._zoom_out_btn = self._make_tool_button("−", "Zoom out")
        self._zoom_in_btn = self._make_tool_button("+", "Zoom in")

        self._zoom_label = QLabel("100%", toolbar)
        self._zoom_label.setObjectName("zoomReadout")
        self._zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        tb_layout.addWidget(self.send_to_btn)
        tb_layout.addWidget(self.save_btn)
        tb_layout.addWidget(self._fit_btn)
        tb_layout.addWidget(self._one_to_one_btn)
        tb_layout.addWidget(self._zoom_out_btn)
        tb_layout.addWidget(self._zoom_label)
        tb_layout.addWidget(self._zoom_in_btn)

        layout.addWidget(toolbar)

        # Interactive graphics canvas
        self._canvas = _ViewportCanvas(self)
        self._canvas.set_zoom_callback(self._on_zoom_changed)
        layout.addWidget(self._canvas, stretch=1)

        # Connect viewport controls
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

    def _open_send_to_menu(self) -> None:
        if self._send_targets_provider is None or self._current_pixmap is None:
            return
        targets = self._send_targets_provider()
        if not targets:
            return
        menu = QMenu(self)
        for tab_id, tab_title in targets:
            action = menu.addAction(tab_title)
            action.triggered.connect(lambda _checked=False, tid=tab_id: self.send_to_requested.emit(tid))
        menu.exec(self.send_to_btn.mapToGlobal(self.send_to_btn.rect().bottomLeft()))

    def set_image(self, pixmap: QPixmap | None) -> None:
        """Display a QPixmap in the viewport, or clear it if None/null."""
        has_valid = pixmap is not None and not pixmap.isNull()
        self._current_pixmap = pixmap if has_valid else None
        self.save_btn.setEnabled(has_valid)
        self.send_to_btn.setEnabled(has_valid)
        self._canvas.set_pixmap(self._current_pixmap)
        if not has_valid:
            self._resolution_label.setText("No image")
        else:
            assert self._current_pixmap is not None
            self._resolution_label.setText(
                f"{self._current_pixmap.width()} × {self._current_pixmap.height()} px"
            )

    def clear_image(self) -> None:
        """Clear the currently displayed image."""
        self.set_image(None)

    def save_image(self, file_path: str | Path | None = None) -> Path | None:
        """Save the currently displayed image to disk (opens a dialog if no path given)."""
        if self._current_pixmap is None or self._current_pixmap.isNull():
            return None

        if not isinstance(file_path, (str, Path)):
            OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_path = OUTPUTS_DIR / f"airtestry_{timestamp}.png"
            selected, _ = QFileDialog.getSaveFileName(
                self,
                "Save Image",
                str(default_path),
                "PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;WebP Image (*.webp)",
            )
            if not selected:
                return None
            target = Path(selected)
        else:
            target = Path(file_path)
            target.parent.mkdir(parents=True, exist_ok=True)

        if not self._current_pixmap.save(str(target)):
            QMessageBox.critical(
                self,
                "Save Failed",
                f"Could not save image to:\n{target}",
            )
            return None

        self.image_saved.emit(str(target))
        return target

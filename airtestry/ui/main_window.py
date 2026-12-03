"""Main application window hosting modular workspace tabs."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStatusBar,
    QTabWidget,
    QWidget,
)

from airtestry.core.cancellation import cancel_controller
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry


class MainWindow(QMainWindow):
    """Top-level studio shell that mounts registered workspace tabs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Airtestry — 3D Art AI Studio")
        self.resize(1360, 840)
        self.setMinimumSize(960, 600)

        self._active_tab: BaseWorkspaceTab | None = None
        self._workspace_tabs = QTabWidget(self)
        self._workspace_tabs.setObjectName("workspaceTabs")
        self._workspace_tabs.setDocumentMode(True)
        self._workspace_tabs.setMovable(False)

        self._setup_brand_corner()
        self._setup_status_bar()
        self.setCentralWidget(self._workspace_tabs)

        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._esc_shortcut.activated.connect(self._on_cancel_clicked)
        cancel_controller.active_changed.connect(self._on_task_active_changed)

        self._workspace_tabs.currentChanged.connect(self._on_tab_changed)
        self._load_registered_workspaces()

    def _setup_brand_corner(self) -> None:
        corner = QWidget(self._workspace_tabs)
        corner.setObjectName("brandCorner")

        layout = QHBoxLayout(corner)
        layout.setContentsMargins(16, 0, 18, 0)
        layout.setSpacing(8)

        logo_path = Path(__file__).resolve().parents[1] / "theme" / "logo.png"
        if logo_path.is_file():
            logo_lbl = QLabel(corner)
            logo_pm = QPixmap(str(logo_path)).scaled(
                20, 20, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            logo_lbl.setPixmap(logo_pm)
            logo_lbl.setFixedSize(20, 20)
            layout.addWidget(logo_lbl)
        else:
            dot = QLabel(corner)
            dot.setObjectName("brandDot")
            dot.setFixedSize(8, 8)
            layout.addWidget(dot)

        brand = QLabel("AIRTESTRY", corner)
        brand.setObjectName("brandTitle")
        layout.addWidget(brand)

        self._workspace_tabs.setCornerWidget(corner, Qt.Corner.TopLeftCorner)

    def _setup_status_bar(self) -> None:
        status_bar = QStatusBar(self)
        status_bar.setSizeGripEnabled(True)
        self.setStatusBar(status_bar)

        self._cancel_btn = QPushButton("Cancel (Esc)", status_bar)
        self._cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._cancel_btn.setToolTip("Cancel the currently running generation or download (Esc)")
        self._cancel_btn.setStyleSheet(
            "QPushButton { background-color: #7F1D1D; color: #FEE2E2; border: 1px solid #B91C1C; "
            "border-radius: 5px; padding: 2px 10px; font-weight: 600; font-size: 11px; }"
            "QPushButton:hover { background-color: #991B1B; border-color: #DC2626; }"
            "QPushButton:disabled { background-color: #3F1D1D; color: #9CA3AF; border-color: #4B2323; }"
        )
        self._cancel_btn.clicked.connect(lambda _c=False: self._on_cancel_clicked())
        self._cancel_btn.hide()
        status_bar.addPermanentWidget(self._cancel_btn)

        self._status_workspace_label = QLabel("", status_bar)
        self._status_workspace_label.setObjectName("statusWorkspaceBadge")
        status_bar.addPermanentWidget(self._status_workspace_label)
        status_bar.showMessage("Ready")

    def _on_task_active_changed(self, is_active: bool, label: str) -> None:
        if is_active:
            self._cancel_btn.setText("Cancel (Esc)")
            self._cancel_btn.setEnabled(True)
            self._cancel_btn.show()
        else:
            self._cancel_btn.hide()
            self._cancel_btn.setEnabled(True)
            self._cancel_btn.setText("Cancel (Esc)")

    def _on_cancel_clicked(self) -> None:
        if cancel_controller.request_cancel():
            self._cancel_btn.setEnabled(False)
            self._cancel_btn.setText("Cancelling...")
            if self.statusBar() is not None:
                self.statusBar().showMessage("Cancelling current task...")

    def _load_registered_workspaces(self) -> None:
        default_index = 0
        for tab_cls in WorkspaceRegistry.get_tabs():
            idx = self.add_workspace(tab_cls())
            if tab_cls.tab_id == "image_gen":
                default_index = idx
        if self._workspace_tabs.count() > 0:
            self._workspace_tabs.setCurrentIndex(default_index)

    def add_workspace(self, workspace: BaseWorkspaceTab) -> int:
        """Mount a workspace tab instance into the main tab bar."""
        index = self._workspace_tabs.addTab(workspace, workspace.tab_title)
        if workspace.tab_description:
            self._workspace_tabs.setTabToolTip(index, workspace.tab_description)
        return index

    @property
    def workspace_tabs(self) -> QTabWidget:
        return self._workspace_tabs

    def get_image_target_workspaces(
        self, exclude_tab_id: str | None = None
    ) -> list[tuple[str, str]]:
        """Return ``(tab_id, tab_title)`` pairs for tabs that accept incoming images."""
        targets: list[tuple[str, str]] = []
        for idx in range(self._workspace_tabs.count()):
            widget = self._workspace_tabs.widget(idx)
            if (
                isinstance(widget, BaseWorkspaceTab)
                and widget.accepts_image_input
                and widget.tab_id != exclude_tab_id
            ):
                targets.append((widget.tab_id, widget.tab_title))
        return targets

    def send_image_to_workspace(
        self, target_tab_id: str, image, label: str = "Sent Image"
    ) -> bool:
        """Switch to ``target_tab_id`` and deliver ``image`` to it."""
        for idx in range(self._workspace_tabs.count()):
            widget = self._workspace_tabs.widget(idx)
            if isinstance(widget, BaseWorkspaceTab) and widget.tab_id == target_tab_id:
                self._workspace_tabs.setCurrentIndex(idx)
                widget.receive_image(image, label=label)
                if self.statusBar() is not None:
                    self.statusBar().showMessage(f"Sent image to {widget.tab_title}")
                return True
        return False

    def release_other_workspace_models(self, exclude_tab_id: str | None = None) -> None:
        """Unload GPU models held by other workspace tabs so the active run gets full VRAM."""
        for idx in range(self._workspace_tabs.count()):
            widget = self._workspace_tabs.widget(idx)
            if isinstance(widget, BaseWorkspaceTab) and widget.tab_id != exclude_tab_id:
                widget.unload_model()

    def _on_tab_changed(self, index: int) -> None:
        if self._active_tab is not None:
            self._active_tab.on_deactivated()

        widget = self._workspace_tabs.widget(index)
        if isinstance(widget, BaseWorkspaceTab):
            self._active_tab = widget
            widget.on_activated()
            self._status_workspace_label.setText(f"Workspace: {widget.tab_title}")
        else:
            self._active_tab = None
            self._status_workspace_label.setText("")

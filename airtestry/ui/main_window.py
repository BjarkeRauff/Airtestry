"""Main application window hosting modular workspace tabs."""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys

from PySide6.QtCore import Qt, QTimer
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
from airtestry.core.settings import (
    cleanup_temp_files,
    get_auto_clean_temp,
    load_workspace_layout,
    save_workspace_layout,
)
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.ui.settings_dialog import WorkspaceSettingsDialog


class MainWindow(QMainWindow):
    """Top-level studio shell that mounts registered workspace tabs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Airtestry — 3D Art AI Studio")
        self.resize(1360, 840)
        self.setMinimumSize(960, 600)

        self._active_tab: BaseWorkspaceTab | None = None
        self._all_workspaces: dict[str, BaseWorkspaceTab] = {}
        self._default_workspace_order: list[str] = []
        self._workspace_order: list[str] = []
        self._hidden_workspaces: set[str] = set()

        self._workspace_tabs = QTabWidget(self)
        self._workspace_tabs.setObjectName("workspaceTabs")
        self._workspace_tabs.setDocumentMode(True)
        self._workspace_tabs.setMovable(False)

        self._setup_brand_corner()
        self._setup_settings_corner()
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

    def _setup_settings_corner(self) -> None:
        corner = QWidget(self._workspace_tabs)
        corner.setObjectName("settingsCorner")
        layout = QHBoxLayout(corner)
        layout.setContentsMargins(8, 0, 14, 0)
        layout.setSpacing(6)

        self._settings_btn = QPushButton("⚙ Settings", corner)
        self._settings_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._settings_btn.setToolTip("Reorder or hide workspace tabs")
        self._settings_btn.setStyleSheet(
            "QPushButton { background-color: #1A1F2B; color: #CBD5E1; border: 1px solid #2D3548; "
            "border-radius: 6px; padding: 4px 11px; font-size: 12px; font-weight: 500; }"
            "QPushButton:hover { background-color: #252D3F; color: #F8FAFC; border-color: #475569; }"
        )
        self._settings_btn.clicked.connect(lambda _c=False: self._on_settings_clicked())
        layout.addWidget(self._settings_btn)

        self._workspace_tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)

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

        self._mem_readout_label = QLabel("RAM -- • VRAM --", status_bar)
        self._mem_readout_label.setObjectName("statusWorkspaceBadge")
        self._mem_readout_label.setToolTip("Live Airtestry process RAM and GPU VRAM allocation")
        status_bar.addPermanentWidget(self._mem_readout_label)

        self._free_mem_btn = QPushButton("Free Memory", status_bar)
        self._free_mem_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._free_mem_btn.setToolTip("Unload all loaded AI models from RAM and GPU VRAM")
        self._free_mem_btn.setStyleSheet(
            "QPushButton { background-color: #1F2430; color: #CBD5E1; border: 1px solid #333B4D; "
            "border-radius: 5px; padding: 2px 9px; font-size: 11px; }"
            "QPushButton:hover { background-color: #2A3142; color: #F8FAFC; border-color: #475569; }"
        )
        self._free_mem_btn.clicked.connect(lambda _c=False: self._on_free_memory_clicked())
        status_bar.addPermanentWidget(self._free_mem_btn)

        self._status_workspace_label = QLabel("", status_bar)
        self._status_workspace_label.setObjectName("statusWorkspaceBadge")
        status_bar.addPermanentWidget(self._status_workspace_label)
        status_bar.showMessage("Ready")

        self._mem_timer = QTimer(self)
        self._mem_timer.setInterval(2000)
        self._mem_timer.timeout.connect(self._refresh_memory_readout)
        self._mem_timer.start()
        self._refresh_memory_readout()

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

    @staticmethod
    def _process_ram_gb() -> float | None:
        if sys.platform == "win32":
            try:
                class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                    _fields_ = [
                        ("cb", ctypes.c_ulong),
                        ("PageFaultCount", ctypes.c_ulong),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                    ]

                pmc = _PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(pmc)
                k32 = ctypes.windll.kernel32
                k32.GetCurrentProcess.restype = ctypes.c_void_p
                hproc = k32.GetCurrentProcess()
                get_mem = k32.K32GetProcessMemoryInfo
                get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
                get_mem.restype = ctypes.c_int
                if get_mem(hproc, ctypes.byref(pmc), pmc.cb):
                    return pmc.WorkingSetSize / (1024.0 ** 3)
            except Exception:  # noqa: BLE001
                return None
        try:
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return rss / (1024.0 ** 2)
        except Exception:  # noqa: BLE001
            return None

    def _refresh_memory_readout(self) -> None:
        parts: list[str] = []
        ram_gb = self._process_ram_gb()
        if ram_gb is not None:
            parts.append(f"RAM {ram_gb:.1f} GB")

        try:
            import torch

            if torch.cuda.is_available():
                free_b, total_b = torch.cuda.mem_get_info()
                used_gb = (total_b - free_b) / (1024.0 ** 3)
                total_gb = total_b / (1024.0 ** 3)
                alloc_gb = torch.cuda.memory_allocated() / (1024.0 ** 3)
                parts.append(f"VRAM {used_gb:.1f}/{total_gb:.1f} GB (App {alloc_gb:.1f})")
        except Exception:  # noqa: BLE001
            pass

        self._mem_readout_label.setText(" • ".join(parts) if parts else "Memory: N/A")

    def _on_free_memory_clicked(self) -> None:
        import gc

        self.release_other_workspace_models(exclude_tab_id=None)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        self._refresh_memory_readout()
        if self.statusBar() is not None:
            self.statusBar().showMessage("Freed loaded models from RAM & GPU VRAM")

    def _load_registered_workspaces(self) -> None:
        self._all_workspaces.clear()
        self._default_workspace_order.clear()
        for tab_cls in WorkspaceRegistry.get_tabs():
            ws = tab_cls()
            self._all_workspaces[ws.tab_id] = ws
            self._default_workspace_order.append(ws.tab_id)

        order, hidden = load_workspace_layout(self._default_workspace_order)
        self.apply_workspace_layout(order, hidden, preferred_tab_id="image_gen")

    def apply_workspace_layout(
        self,
        order: list[str],
        hidden: set[str],
        preferred_tab_id: str | None = None,
    ) -> None:
        """Apply workspace tab ordering and visibility without destroying hidden tab instances."""
        prev_tab_id = preferred_tab_id or (self._active_tab.tab_id if self._active_tab is not None else None)
        self._workspace_order = list(order)
        self._hidden_workspaces = set(hidden)

        self._workspace_tabs.blockSignals(True)
        while self._workspace_tabs.count() > 0:
            self._workspace_tabs.removeTab(0)

        target_index = 0
        for tab_id in self._workspace_order:
            if tab_id in self._hidden_workspaces:
                continue
            ws = self._all_workspaces.get(tab_id)
            if ws is None:
                continue
            idx = self.add_workspace(ws)
            if prev_tab_id and tab_id == prev_tab_id:
                target_index = idx

        self._workspace_tabs.blockSignals(False)
        if self._workspace_tabs.count() > 0:
            self._workspace_tabs.setCurrentIndex(target_index)
            self._on_tab_changed(target_index)

    def _on_settings_clicked(self) -> None:
        items: list[tuple[str, str, str]] = []
        for tab_id in self._workspace_order:
            ws = self._all_workspaces.get(tab_id)
            if ws is not None:
                items.append((ws.tab_id, ws.tab_title, ws.tab_description))

        dlg = WorkspaceSettingsDialog(
            workspaces=items,
            default_order=self._default_workspace_order,
            hidden_ids=self._hidden_workspaces,
            parent=self,
        )
        if dlg.exec() == WorkspaceSettingsDialog.DialogCode.Accepted:
            save_workspace_layout(dlg.result_order, dlg.result_hidden)
            self.apply_workspace_layout(dlg.result_order, dlg.result_hidden)
            hidden_count = len(dlg.result_hidden)
            msg = (
                f"Workspace layout saved ({hidden_count} hidden)"
                if hidden_count > 0
                else "Workspace layout saved (all visible)"
            )
            if self.statusBar() is not None:
                self.statusBar().showMessage(msg)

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

    def get_mesh_target_workspaces(
        self, exclude_tab_id: str | None = None
    ) -> list[tuple[str, str]]:
        """Return ``(tab_id, tab_title)`` pairs for tabs that accept incoming 3D meshes."""
        targets: list[tuple[str, str]] = []
        for idx in range(self._workspace_tabs.count()):
            widget = self._workspace_tabs.widget(idx)
            if (
                isinstance(widget, BaseWorkspaceTab)
                and widget.accepts_mesh_input
                and widget.tab_id != exclude_tab_id
            ):
                targets.append((widget.tab_id, widget.tab_title))
        return targets

    def send_mesh_to_workspace(
        self, target_tab_id: str, mesh_path, label: str = "Sent 3D Mesh"
    ) -> bool:
        """Switch to ``target_tab_id`` and deliver ``mesh_path`` to it."""
        from pathlib import Path

        path = Path(mesh_path)
        for idx in range(self._workspace_tabs.count()):
            widget = self._workspace_tabs.widget(idx)
            if isinstance(widget, BaseWorkspaceTab) and widget.tab_id == target_tab_id:
                self._workspace_tabs.setCurrentIndex(idx)
                widget.receive_mesh(path, label=label)
                if self.statusBar() is not None:
                    self.statusBar().showMessage(f"Sent 3D mesh to {widget.tab_title}")
                return True
        return False

    def release_other_workspace_models(self, exclude_tab_id: str | None = None) -> None:
        """Unload GPU models held by other workspace tabs so the active run gets full VRAM."""
        for tab_id, widget in self._all_workspaces.items():
            if tab_id != exclude_tab_id:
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

    def closeEvent(self, event) -> None:
        if get_auto_clean_temp():
            cleanup_temp_files()
        super().closeEvent(event)

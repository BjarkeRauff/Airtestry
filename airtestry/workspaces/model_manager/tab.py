"""Model Manager workspace tab — manage, download, and import local AI weights."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from airtestry.core.model_catalog import (
    ModelCatalogEntry,
    format_bytes,
    get_model_catalog,
)
from airtestry.core.paths import PROJECT_ROOT
from airtestry.core.workspace_base import BaseWorkspaceTab
from airtestry.core.workspace_registry import WorkspaceRegistry
from airtestry.workspaces.model_manager.worker import (
    ModelDownloadWorker,
    ModelImportWorker,
)


class _HuggingFaceLoginDialog(QDialog):
    """Dialog to sign in / sign out of Hugging Face using a Read Access Token."""

    _TOKENS_URL = "https://huggingface.co/settings/tokens"

    def __init__(
        self,
        current_username: str | None = None,
        has_token: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Hugging Face Account")
        self.setMinimumWidth(480)
        self.signed_in_username: str | None = current_username
        self.auth_changed: bool = False
        self._has_token = has_token
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        title = QLabel("Hugging Face Sign In", self)
        title.setObjectName("panelTitle")
        root.addWidget(title)

        if self._has_token:
            who = f"@{self.signed_in_username}" if self.signed_in_username else "Signed in (token saved)"
            status_text = (
                f"Currently signed in as {who}. Gated Hugging Face models can now use "
                "fast Quick Download (after accepting each model's license on huggingface.co)."
            )
        else:
            status_text = (
                "Paste a Hugging Face Read Access Token to unlock fast parallel Quick Download "
                "for gated models (FLUX.3, CHORD, TRELLIS.2, Llama-3, FLUX.2, etc.).\n"
                "Your token is saved locally in your user profile (~/.cache/huggingface/token) "
                "and is never stored inside the project folder."
            )
        self._status_lbl = QLabel(status_text, self)
        self._status_lbl.setObjectName("panelSubtitle")
        self._status_lbl.setWordWrap(True)
        root.addWidget(self._status_lbl)

        token_label = QLabel("ACCESS TOKEN (hf_...)", self)
        token_label.setObjectName("sectionLabel")
        root.addWidget(token_label)

        token_row = QHBoxLayout()
        token_row.setContentsMargins(0, 0, 0, 0)
        token_row.setSpacing(8)

        self._token_input = QLineEdit(self)
        self._token_input.setPlaceholderText("hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx")
        self._token_input.setEchoMode(QLineEdit.EchoMode.Password)
        token_row.addWidget(self._token_input, stretch=1)

        show_cb = QCheckBox("Show", self)
        show_cb.toggled.connect(
            lambda checked: self._token_input.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        token_row.addWidget(show_cb)
        root.addLayout(token_row)

        self._error_lbl = QLabel("", self)
        self._error_lbl.setStyleSheet("color: #f87171; font-size: 12px;")
        self._error_lbl.setWordWrap(True)
        self._error_lbl.hide()
        root.addWidget(self._error_lbl)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 6, 0, 0)
        footer.setSpacing(8)

        get_token_btn = QPushButton("Get Access Token ↗", self)
        get_token_btn.setProperty("variant", "secondary")
        get_token_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        get_token_btn.clicked.connect(
            lambda _c=False: QDesktopServices.openUrl(QUrl(self._TOKENS_URL))
        )
        footer.addWidget(get_token_btn)

        if self._has_token:
            signout_btn = QPushButton("Sign Out", self)
            signout_btn.setProperty("variant", "secondary")
            signout_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            signout_btn.clicked.connect(self._on_sign_out)
            footer.addWidget(signout_btn)

        footer.addStretch()

        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.setProperty("variant", "secondary")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        self._signin_btn = QPushButton("Sign In", self)
        self._signin_btn.setObjectName("primaryButton")
        self._signin_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._signin_btn.clicked.connect(self._on_sign_in)
        footer.addWidget(self._signin_btn)

        root.addLayout(footer)

    def _on_sign_in(self) -> None:
        token = self._token_input.text().strip()
        if not token:
            self._error_lbl.setText("Please paste a Hugging Face access token (starts with hf_).")
            self._error_lbl.show()
            return

        self._error_lbl.hide()
        self._signin_btn.setEnabled(False)
        self._signin_btn.setText("Verifying...")
        self.repaint()

        try:
            from huggingface_hub import login, whoami

            info = whoami(token=token)
            username = info.get("name") or info.get("fullname") or ""
            login(token=token, add_to_git_credential=False)
            self.signed_in_username = username or None
            self.auth_changed = True
            self.accept()
        except Exception as exc:  # noqa: BLE001
            self._error_lbl.setText(f"Sign-in failed: {exc}")
            self._error_lbl.show()
        finally:
            self._signin_btn.setEnabled(True)
            self._signin_btn.setText("Sign In")

    def _on_sign_out(self) -> None:
        try:
            from huggingface_hub import logout

            logout()
        except Exception:  # noqa: BLE001
            pass
        self.signed_in_username = None
        self.auth_changed = True
        self.accept()


class _ModelChecklistDialog(QDialog):
    """Popup dialog showing installed vs missing required files for a model."""

    def __init__(
        self,
        entry: ModelCatalogEntry,
        on_open_folder,
        on_manual_download,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.entry = entry
        self._on_open_folder = on_open_folder
        self._on_manual_download = on_manual_download
        self.setWindowTitle(f"File Checklist — {entry.display_name}")
        self.setMinimumSize(620, 440)
        self.resize(660, 500)

        self._build_ui()
        self._populate()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        # Header
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        title = QLabel(self.entry.display_name, self)
        title.setObjectName("panelTitle")
        title_col.addWidget(title)

        try:
            rel_dir = self.entry.local_dir.relative_to(PROJECT_ROOT).as_posix() + "/"
        except ValueError:
            rel_dir = str(self.entry.local_dir)
        path_lbl = QLabel(f"Target folder: {rel_dir}", self)
        path_lbl.setObjectName("modelCardPath")
        title_col.addWidget(path_lbl)
        header_row.addLayout(title_col, stretch=1)

        self.summary_label = QLabel("", self)
        self.summary_label.setObjectName("zoomReadout")
        header_row.addWidget(self.summary_label, alignment=Qt.AlignmentFlag.AlignTop)
        root.addLayout(header_row)

        # Filter row
        filter_row = QHBoxLayout()
        filter_row.setContentsMargins(0, 0, 0, 0)
        self.missing_only_cb = QCheckBox("Show missing files only", self)
        self.missing_only_cb.toggled.connect(lambda _c=False: self._populate())
        filter_row.addWidget(self.missing_only_cb)
        filter_row.addStretch()
        root.addLayout(filter_row)

        # Scrollable checklist
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        self._list_container = QWidget(scroll)
        self._list_container.setObjectName("transparentContainer")
        self._list_layout = QVBoxLayout(self._list_container)
        self._list_layout.setContentsMargins(0, 2, 6, 2)
        self._list_layout.setSpacing(6)
        scroll.setWidget(self._list_container)
        root.addWidget(scroll, stretch=1)

        # Optional helpful note
        if self.entry.checklist_note:
            note_frame = QFrame(self)
            note_frame.setObjectName("resolutionCard")
            note_layout = QHBoxLayout(note_frame)
            note_layout.setContentsMargins(12, 8, 12, 8)
            note_lbl = QLabel(f"Tip: {self.entry.checklist_note}", note_frame)
            note_lbl.setObjectName("panelSubtitle")
            note_lbl.setWordWrap(True)
            note_layout.addWidget(note_lbl)
            root.addWidget(note_frame)

        # Footer buttons
        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        footer.setSpacing(8)

        open_btn = QPushButton("Open Folder", self)
        open_btn.setProperty("variant", "secondary")
        open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        open_btn.clicked.connect(lambda _c=False: self._on_open_folder(self.entry))
        footer.addWidget(open_btn)

        if self.entry.download_url:
            hf_btn = QPushButton("Open Hugging Face ↗", self)
            hf_btn.setProperty("variant", "secondary")
            hf_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            hf_btn.clicked.connect(lambda _c=False: self._on_manual_download(self.entry))
            footer.addWidget(hf_btn)

        footer.addStretch()

        refresh_btn = QPushButton("Refresh", self)
        refresh_btn.setProperty("variant", "secondary")
        refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        refresh_btn.clicked.connect(lambda _c=False: self._populate())
        footer.addWidget(refresh_btn)

        close_btn = QPushButton("Close", self)
        close_btn.setObjectName("primaryButton")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)

        root.addLayout(footer)

    def _clear_rows(self) -> None:
        while self._list_layout.count():
            item = self._list_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _populate(self) -> None:
        self._clear_rows()
        evaluated = self.entry.evaluate_checklist()
        total = len(evaluated)
        present = sum(1 for _, ok, _ in evaluated if ok)
        missing = total - present

        if total == 0:
            self.summary_label.setText("No file checklist defined")
        elif missing == 0:
            self.summary_label.setText(f"✓ All {total} / {total} present")
        else:
            self.summary_label.setText(f"{present} / {total} present • {missing} missing")

        missing_only = self.missing_only_cb.isChecked()
        shown = 0

        for item, exists, size_bytes in evaluated:
            if missing_only and exists:
                continue
            shown += 1

            row = QFrame(self._list_container)
            row.setObjectName("modelCard")
            r_layout = QHBoxLayout(row)
            r_layout.setContentsMargins(12, 8, 12, 8)
            r_layout.setSpacing(10)

            badge = QLabel("✓" if exists else "✕", row)
            badge.setFixedSize(24, 24)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setObjectName("statusBadgeOk" if exists else "statusBadgeMissing")
            r_layout.addWidget(badge)

            text_col = QVBoxLayout()
            text_col.setContentsMargins(0, 0, 0, 0)
            text_col.setSpacing(2)

            label_text = f"{item.rel_path}/" if item.is_dir else item.rel_path
            name_lbl = QLabel(label_text, row)
            name_lbl.setObjectName("modelCardTitle")
            name_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            text_col.addWidget(name_lbl)

            if item.description:
                desc_lbl = QLabel(item.description, row)
                desc_lbl.setObjectName("panelSubtitle")
                text_col.addWidget(desc_lbl)

            r_layout.addLayout(text_col, stretch=1)

            size_text = format_bytes(size_bytes) if exists else "Missing"
            size_lbl = QLabel(size_text, row)
            size_lbl.setObjectName("panelSubtitle")
            r_layout.addWidget(size_lbl)

            self._list_layout.addWidget(row)

        if shown == 0:
            done_lbl = QLabel("✓ No missing files — this model is complete!", self._list_container)
            done_lbl.setObjectName("panelSubtitle")
            done_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            done_lbl.setContentsMargins(0, 24, 0, 24)
            self._list_layout.addWidget(done_lbl)

        self._list_layout.addStretch(1)


class _ModelCardWidget(QFrame):
    """Card displaying a single model's install status, path, and Download/Import actions."""

    def __init__(
        self,
        entry: ModelCatalogEntry,
        on_quick_download,
        on_manual_download,
        on_import_files,
        on_import_folder,
        on_open_folder,
        on_show_checklist,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("modelCard")
        self.entry = entry
        self._on_quick_download = on_quick_download
        self._on_manual_download = on_manual_download
        self._on_import_files = on_import_files
        self._on_import_folder = on_import_folder
        self._on_open_folder = on_open_folder
        self._on_show_checklist = on_show_checklist

        self._build_ui()
        self.refresh_state()

    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(14)

        # Left status badge (green checkmark or red cross)
        self.status_badge = QLabel("✓", self)
        self.status_badge.setFixedSize(32, 32)
        self.status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_badge, alignment=Qt.AlignmentFlag.AlignTop)

        # Center metadata column
        info_col = QVBoxLayout()
        info_col.setContentsMargins(0, 0, 0, 0)
        info_col.setSpacing(4)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(8)

        name_lbl = QLabel(self.entry.display_name, self)
        name_lbl.setObjectName("modelCardTitle")
        title_row.addWidget(name_lbl)

        access_badge = QLabel("Gated" if self.entry.gated else "Open", self)
        access_badge.setObjectName("gatedBadge" if self.entry.gated else "openBadge")
        title_row.addWidget(access_badge)

        self.size_label = QLabel("", self)
        self.size_label.setObjectName("panelSubtitle")
        title_row.addWidget(self.size_label)

        title_row.addStretch()
        info_col.addLayout(title_row)

        desc_lbl = QLabel(self.entry.description, self)
        desc_lbl.setObjectName("panelSubtitle")
        desc_lbl.setWordWrap(True)
        info_col.addWidget(desc_lbl)

        try:
            rel_dir = self.entry.local_dir.relative_to(PROJECT_ROOT).as_posix() + "/"
        except ValueError:
            rel_dir = str(self.entry.local_dir)
        path_lbl = QLabel(f"Location: {rel_dir}", self)
        path_lbl.setObjectName("modelCardPath")
        info_col.addWidget(path_lbl)

        layout.addLayout(info_col, stretch=1)

        # Right action buttons
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(8)

        self.quick_dl_btn = QPushButton("Quick Download", self)
        self.quick_dl_btn.setObjectName("primaryButton")
        self.quick_dl_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.quick_dl_btn.clicked.connect(lambda _c=False: self._on_quick_download(self.entry))
        btn_row.addWidget(self.quick_dl_btn)

        self.manual_dl_btn = QPushButton("Manual Download ↗", self)
        self.manual_dl_btn.setProperty("variant", "secondary")
        self.manual_dl_btn.setToolTip(f"Open {self.entry.download_url} in your browser")
        self.manual_dl_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.manual_dl_btn.clicked.connect(lambda _c=False: self._on_manual_download(self.entry))
        btn_row.addWidget(self.manual_dl_btn)

        self.import_btn = QPushButton("Import...", self)
        self.import_btn.setProperty("variant", "secondary")
        self.import_btn.setToolTip("Copy manually downloaded file(s) or folder into this model's directory")
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_btn.clicked.connect(lambda _c=False: self._handle_import_click())
        btn_row.addWidget(self.import_btn)

        self.checklist_btn = QPushButton("Checklist", self)
        self.checklist_btn.setProperty("variant", "viewportTool")
        self.checklist_btn.setToolTip("Inspect required and missing files for this model")
        self.checklist_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.checklist_btn.clicked.connect(lambda _c=False: self._on_show_checklist(self.entry))
        btn_row.addWidget(self.checklist_btn)

        self.folder_btn = QPushButton("Folder", self)
        self.folder_btn.setProperty("variant", "viewportTool")
        self.folder_btn.setToolTip("Open local model folder in File Explorer")
        self.folder_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.folder_btn.clicked.connect(lambda _c=False: self._on_open_folder(self.entry))
        btn_row.addWidget(self.folder_btn)

        layout.addLayout(btn_row)

    def _handle_import_click(self) -> None:
        if self.entry.import_kind == "file":
            self._on_import_files(self.entry)
            return

        # Multi-file model: offer both Import Folder and Import Files
        menu = QMenu(self)
        act_folder = menu.addAction("Import Folder...")
        act_files = menu.addAction("Import File(s)...")
        chosen = menu.exec(self.import_btn.mapToGlobal(self.import_btn.rect().bottomLeft()))
        if chosen == act_folder:
            self._on_import_folder(self.entry)
        elif chosen == act_files:
            self._on_import_files(self.entry)

    def refresh_state(self, hf_signed_in: bool = False) -> bool:
        installed = self.entry.is_installed()
        if installed:
            self.status_badge.setText("✓")
            self.status_badge.setObjectName("statusBadgeOk")
            self.status_badge.setToolTip("Installed")
            size_bytes = self.entry.disk_size_bytes()
            self.size_label.setText(f"Installed ({format_bytes(size_bytes)})")
            self.quick_dl_btn.hide()
            self.manual_dl_btn.hide()
        else:
            self.status_badge.setText("✕")
            self.status_badge.setObjectName("statusBadgeMissing")
            self.status_badge.setToolTip("Not installed")
            approx = f" ({self.entry.approx_size})" if self.entry.approx_size else ""
            self.size_label.setText(f"Not installed{approx}")
            can_quick = (
                (not self.entry.gated)
                or (hf_signed_in and self.entry.supports_hf_quick_download)
            )
            self.quick_dl_btn.setVisible(can_quick)
            self.manual_dl_btn.setVisible(self.entry.gated)
            if self.entry.gated and hf_signed_in and self.entry.supports_hf_quick_download:
                self.manual_dl_btn.setToolTip(
                    f"Open {self.entry.download_url} to accept the model license first"
                )
            else:
                self.manual_dl_btn.setToolTip(
                    f"Open {self.entry.download_url} in your browser"
                )

        # Re-polish QSS after dynamic objectName change
        self.status_badge.style().unpolish(self.status_badge)
        self.status_badge.style().polish(self.status_badge)
        return installed

    def set_actions_enabled(self, enabled: bool) -> None:
        self.quick_dl_btn.setEnabled(enabled)
        self.manual_dl_btn.setEnabled(enabled)
        self.import_btn.setEnabled(enabled)


@WorkspaceRegistry.register
class ModelManagerWorkspaceTab(BaseWorkspaceTab):
    """First workspace tab (index 0): central model install, download, and import manager."""

    tab_id = "model_manager"
    tab_title = "Models"
    tab_order = 0
    tab_description = "Inspect installed models per workspace, quick-download open models, or import local weights."

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cards: list[_ModelCardWidget] = []
        self._worker_thread: QThread | None = None
        self._worker: ModelDownloadWorker | ModelImportWorker | None = None
        self._current_stage_label: str = ""
        self._has_initial_refresh: bool = False
        self._hf_signed_in: bool = False
        self._hf_username: str | None = None

        self._build_ui()
        self._refresh_hf_auth_state(fetch_username=False)

    def on_activated(self) -> None:
        if not self._has_initial_refresh:
            self._has_initial_refresh = True
            self.refresh_all()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(14)

        # Top header bar
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(4)
        title = QLabel("Model Manager", self)
        title.setObjectName("panelTitle")
        title_col.addWidget(title)

        subtitle = QLabel(
            "Check installed weights for each workspace, quick-download open models, or import manually downloaded files.",
            self,
        )
        subtitle.setObjectName("panelSubtitle")
        title_col.addWidget(subtitle)
        header_row.addLayout(title_col, stretch=1)

        self.summary_label = QLabel("", self)
        self.summary_label.setObjectName("zoomReadout")
        header_row.addWidget(self.summary_label)

        self.hf_auth_btn = QPushButton("HF Sign In", self)
        self.hf_auth_btn.setProperty("variant", "secondary")
        self.hf_auth_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hf_auth_btn.setToolTip(
            "Sign in with a Hugging Face Access Token to enable fast Quick Download for gated models"
        )
        self.hf_auth_btn.clicked.connect(self._on_hf_auth_clicked)
        header_row.addWidget(self.hf_auth_btn)

        self.refresh_btn = QPushButton("Refresh", self)
        self.refresh_btn.setProperty("variant", "secondary")
        self.refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_btn.clicked.connect(lambda _c=False: self.refresh_all())
        header_row.addWidget(self.refresh_btn)

        root.addLayout(header_row)

        divider = QFrame(self)
        divider.setObjectName("panelDivider")
        root.addWidget(divider)

        # Scrollable workspace groups
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")

        content = QWidget(scroll)
        content.setObjectName("transparentContainer")
        c_layout = QVBoxLayout(content)
        c_layout.setContentsMargins(0, 4, 8, 8)
        c_layout.setSpacing(18)

        grouped: OrderedDict[str, list[ModelCatalogEntry]] = OrderedDict()
        for entry in get_model_catalog():
            grouped.setdefault(entry.workspace_group, []).append(entry)

        for group_name, entries in grouped.items():
            group_col = QVBoxLayout()
            group_col.setSpacing(10)

            group_lbl = QLabel(group_name.upper(), content)
            group_lbl.setObjectName("workspaceGroupHeader")
            group_col.addWidget(group_lbl)

            for entry in entries:
                card = _ModelCardWidget(
                    entry=entry,
                    on_quick_download=self._start_quick_download,
                    on_manual_download=self._open_manual_download,
                    on_import_files=self._import_files_for_entry,
                    on_import_folder=self._import_folder_for_entry,
                    on_open_folder=self._open_model_folder,
                    on_show_checklist=self._show_model_checklist,
                    parent=content,
                )
                self._cards.append(card)
                group_col.addWidget(card)

            c_layout.addLayout(group_col)

        c_layout.addStretch(1)
        scroll.setWidget(content)
        root.addWidget(scroll, stretch=1)

        # Bottom live progress bar (hidden when idle)
        self._progress_container = QFrame(self)
        self._progress_container.setObjectName("resolutionCard")
        prog_layout = QVBoxLayout(self._progress_container)
        prog_layout.setContentsMargins(14, 10, 14, 10)
        prog_layout.setSpacing(6)

        prog_header = QHBoxLayout()
        prog_header.setContentsMargins(0, 0, 0, 0)
        prog_header.setSpacing(8)

        self.run_status_label = QLabel("", self._progress_container)
        self.run_status_label.setObjectName("panelSubtitle")
        prog_header.addWidget(self.run_status_label, stretch=1)

        self.progress_percent_label = QLabel("", self._progress_container)
        self.progress_percent_label.setObjectName("progressPercentLabel")
        self.progress_percent_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        prog_header.addWidget(self.progress_percent_label)
        prog_layout.addLayout(prog_header)

        self.progress_bar = QProgressBar(self._progress_container)
        self.progress_bar.setObjectName("actionProgressBar")
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_layout.addWidget(self.progress_bar)

        self._progress_container.hide()
        root.addWidget(self._progress_container)

    def _refresh_hf_auth_state(self, fetch_username: bool = False) -> None:
        token: str | None = None
        try:
            from huggingface_hub import get_token

            token = get_token()
        except Exception:  # noqa: BLE001
            token = None

        self._hf_signed_in = bool(token)
        if not self._hf_signed_in:
            self._hf_username = None
        elif fetch_username and not self._hf_username:
            try:
                from huggingface_hub import whoami

                info = whoami(token=token)
                self._hf_username = info.get("name") or info.get("fullname") or None
            except Exception:  # noqa: BLE001
                pass

        if self._hf_signed_in:
            label = f"HF: @{self._hf_username}" if self._hf_username else "HF: Signed In"
            self.hf_auth_btn.setText(label)
            self.hf_auth_btn.setToolTip("Manage Hugging Face account or sign out")
        else:
            self.hf_auth_btn.setText("HF Sign In")
            self.hf_auth_btn.setToolTip(
                "Sign in with a Hugging Face Access Token to enable fast Quick Download for gated models"
            )

    def _on_hf_auth_clicked(self) -> None:
        self._refresh_hf_auth_state(fetch_username=True)
        dialog = _HuggingFaceLoginDialog(
            current_username=self._hf_username,
            has_token=self._hf_signed_in,
            parent=self,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.auth_changed:
            self._hf_username = dialog.signed_in_username
            self._refresh_hf_auth_state(fetch_username=False)
            self.refresh_all()
            if self._hf_signed_in:
                who = f" as @{self._hf_username}" if self._hf_username else ""
                self._set_status(f"Signed in to Hugging Face{who} — gated Quick Download unlocked")
            else:
                self._set_status("Signed out of Hugging Face")

    def refresh_all(self) -> None:
        self._refresh_hf_auth_state(fetch_username=False)
        installed_count = 0
        total_bytes = 0
        for card in self._cards:
            if card.refresh_state(hf_signed_in=self._hf_signed_in):
                installed_count += 1
            total_bytes += card.entry.disk_size_bytes()

        self.summary_label.setText(
            f"{installed_count} / {len(self._cards)} Installed  •  {format_bytes(total_bytes)}"
        )

        # Notify other tabs so their model status hints stay in sync
        top_window = self.window()
        if hasattr(top_window, "workspace_tabs"):
            tabs = top_window.workspace_tabs
            for idx in range(tabs.count()):
                widget = tabs.widget(idx)
                if widget is not self and hasattr(widget, "_update_model_status_hint"):
                    widget._update_model_status_hint()

    def _set_busy(self, busy: bool) -> None:
        self.refresh_btn.setEnabled(not busy)
        self.hf_auth_btn.setEnabled(not busy)
        for card in self._cards:
            card.set_actions_enabled(not busy)

    def _set_status(self, message: str) -> None:
        self._current_stage_label = message
        self.run_status_label.setText(message)
        if message:
            self._progress_container.show()
        top_window = self.window()
        if isinstance(top_window, QMainWindow) and top_window.statusBar() is not None:
            top_window.statusBar().showMessage(message or "Ready")

    def _on_progress_changed(self, current: int, total: int, label: str) -> None:
        self._progress_container.show()
        stage = label or self._current_stage_label or "Working..."
        if total <= 0:
            self.progress_bar.setRange(0, 0)
            self.run_status_label.setText(stage)
            self.progress_percent_label.setText("...")
            return

        clamped = max(0, min(current, total))
        pct = int(round((clamped / total) * 100))
        if self.progress_bar.maximum() != total or self.progress_bar.minimum() != 0:
            self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(clamped)
        show_ratio = total > 1 and total != 1000 and "(" not in stage
        self.run_status_label.setText(f"{stage} ({clamped}/{total})" if show_ratio else stage)
        self.progress_percent_label.setText(f"{pct}%")

    def _run_worker(self, worker: ModelDownloadWorker | ModelImportWorker, start_msg: str) -> None:
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        self._set_busy(True)
        self._set_status(start_msg)
        self._on_progress_changed(0, 0, start_msg)

        thread = QThread(self)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.status_changed.connect(self._set_status)
        worker.progress_changed.connect(self._on_progress_changed)
        worker.succeeded.connect(self._on_worker_succeeded)
        worker.error_occurred.connect(self._on_worker_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._on_thread_finished)

        self._worker_thread = thread
        self._worker = worker
        thread.start()

    def _start_quick_download(self, entry: ModelCatalogEntry) -> None:
        worker = ModelDownloadWorker(entry)
        self._run_worker(worker, f"Downloading {entry.display_name}...")

    def _open_manual_download(self, entry: ModelCatalogEntry) -> None:
        QDesktopServices.openUrl(QUrl(entry.download_url))
        self._set_status(f"Opened download page for {entry.display_name}")

    def _import_files_for_entry(self, entry: ModelCatalogEntry) -> None:
        selected, _ = QFileDialog.getOpenFileNames(
            self,
            f"Import Files for {entry.display_name}",
            "",
            entry.import_file_filter,
        )
        if not selected:
            return
        worker = ModelImportWorker(entry, [Path(p) for p in selected])
        self._run_worker(worker, f"Importing files into {entry.display_name}...")

    def _import_folder_for_entry(self, entry: ModelCatalogEntry) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            f"Select Downloaded Folder for {entry.display_name}",
            "",
        )
        if not folder:
            return
        worker = ModelImportWorker(entry, [Path(folder)])
        self._run_worker(worker, f"Importing folder into {entry.display_name}...")

    def _open_model_folder(self, entry: ModelCatalogEntry) -> None:
        entry.local_dir.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(entry.local_dir)))

    def _show_model_checklist(self, entry: ModelCatalogEntry) -> None:
        dialog = _ModelChecklistDialog(
            entry=entry,
            on_open_folder=self._open_model_folder,
            on_manual_download=self._open_manual_download,
            parent=self,
        )
        dialog.exec()
        self.refresh_all()

    def _on_worker_succeeded(self, _entry_id: str) -> None:
        self.refresh_all()
        self._set_status("Model installation complete")

    def _on_worker_error(self, message: str) -> None:
        from airtestry.core.cancellation import CANCELLED_SENTINEL

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_percent_label.setText("")
        if message == CANCELLED_SENTINEL:
            self._set_status("Cancelled")
            self.refresh_all()
            return
        self._set_status("Operation failed")
        QMessageBox.critical(self, "Model Manager Error", message)

    def _on_thread_finished(self) -> None:
        self._worker_thread = None
        self._worker = None
        self._set_busy(False)

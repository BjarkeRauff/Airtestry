"""Settings dialog for customizing workspace tab order and visibility."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from airtestry.core.model_catalog import format_bytes
from airtestry.core.settings import (
    cleanup_temp_files,
    get_auto_clean_temp,
    scan_temp_files,
    set_auto_clean_temp,
)


class WorkspaceSettingsDialog(QDialog):
    """Modal dialog allowing the user to reorder (drag-and-drop or buttons) and hide/show workspaces."""

    def __init__(
        self,
        workspaces: list[tuple[str, str, str]],  # (tab_id, tab_title, tab_description)
        default_order: list[str],
        hidden_ids: set[str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Airtestry Settings — Workspaces")
        self.setMinimumSize(500, 460)
        self.resize(540, 520)

        self._meta: dict[str, tuple[str, str]] = {
            tid: (title, desc) for tid, title, desc in workspaces
        }
        self._default_order = list(default_order)
        self._initial_order = [tid for tid, _, _ in workspaces]
        self._initial_hidden = set(hidden_ids)

        self.result_order: list[str] = list(self._initial_order)
        self.result_hidden: set[str] = set(self._initial_hidden)

        self._build_ui()
        self._populate_list(self._initial_order, self._initial_hidden)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 16)
        root.setSpacing(12)

        title = QLabel("Workspace Tabs", self)
        title.setObjectName("panelTitle")
        root.addWidget(title)

        subtitle = QLabel(
            "Drag and drop (or use Move Up / Down) to reorder tabs. "
            "Uncheck a workspace to hide it from the top bar.",
            self,
        )
        subtitle.setObjectName("panelSubtitle")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(10)

        self._list = QListWidget(self)
        self._list.setDragEnabled(True)
        self._list.setAcceptDrops(True)
        self._list.setDropIndicatorShown(True)
        self._list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setSpacing(3)
        self._list.setStyleSheet(
            "QListWidget { background-color: #141820; border: 1px solid #2A3142; border-radius: 8px; padding: 6px; }"
            "QListWidget::item { padding: 7px 10px; border-radius: 6px; color: #E2E8F0; }"
            "QListWidget::item:selected { background-color: #253047; color: #FFFFFF; }"
            "QListWidget::item:hover { background-color: #1C2333; }"
        )
        self._list.itemChanged.connect(self._on_item_changed)
        body.addWidget(self._list, stretch=1)

        # Right side controls
        side_col = QVBoxLayout()
        side_col.setContentsMargins(0, 0, 0, 0)
        side_col.setSpacing(8)

        self._up_btn = QPushButton("▲ Move Up", self)
        self._up_btn.setProperty("variant", "secondary")
        self._up_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._up_btn.clicked.connect(lambda _c=False: self._move_selected(-1))
        side_col.addWidget(self._up_btn)

        self._down_btn = QPushButton("▼ Move Down", self)
        self._down_btn.setProperty("variant", "secondary")
        self._down_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._down_btn.clicked.connect(lambda _c=False: self._move_selected(1))
        side_col.addWidget(self._down_btn)

        side_col.addSpacing(8)

        show_all_btn = QPushButton("Show All", self)
        show_all_btn.setProperty("variant", "secondary")
        show_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        show_all_btn.clicked.connect(self._on_show_all)
        side_col.addWidget(show_all_btn)

        reset_btn = QPushButton("Reset Default", self)
        reset_btn.setProperty("variant", "secondary")
        reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reset_btn.clicked.connect(self._on_reset_default)
        side_col.addWidget(reset_btn)

        side_col.addStretch(1)
        body.addLayout(side_col)
        root.addLayout(body, stretch=1)

        self._warn_lbl = QLabel("", self)
        self._warn_lbl.setStyleSheet("color: #f87171; font-size: 12px;")
        self._warn_lbl.hide()
        root.addWidget(self._warn_lbl)

        # Temporary files cleanup section
        divider = QFrame(self)
        divider.setObjectName("panelDivider")
        root.addWidget(divider)

        temp_title = QLabel("TEMPORARY & STAGING FILES", self)
        temp_title.setObjectName("sectionLabel")
        root.addWidget(temp_title)

        temp_row = QHBoxLayout()
        temp_row.setContentsMargins(0, 0, 0, 0)
        temp_row.setSpacing(10)

        self._temp_info_lbl = QLabel("", self)
        self._temp_info_lbl.setObjectName("panelSubtitle")
        self._temp_info_lbl.setWordWrap(True)
        temp_row.addWidget(self._temp_info_lbl, stretch=1)

        self._clean_temp_btn = QPushButton("Clean Up Temp Files", self)
        self._clean_temp_btn.setProperty("variant", "secondary")
        self._clean_temp_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._clean_temp_btn.setToolTip(
            "Delete Airtestry temp/staging files & HF .cache folders (never touches exports or model weights)"
        )
        self._clean_temp_btn.clicked.connect(self._on_clean_temp_clicked)
        temp_row.addWidget(self._clean_temp_btn)
        root.addLayout(temp_row)

        self._auto_clean_cb = QCheckBox("Automatically clean temporary files when closing Airtestry", self)
        self._auto_clean_cb.setChecked(get_auto_clean_temp())
        root.addWidget(self._auto_clean_cb)

        self._refresh_temp_readout()

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        footer.setSpacing(8)
        footer.addStretch()

        cancel_btn = QPushButton("Cancel", self)
        cancel_btn.setProperty("variant", "secondary")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        self._apply_btn = QPushButton("Apply & Save", self)
        self._apply_btn.setObjectName("primaryButton")
        self._apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._apply_btn.clicked.connect(self._on_apply)
        footer.addWidget(self._apply_btn)

        root.addLayout(footer)

    def _populate_list(self, order: list[str], hidden: set[str]) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        for tab_id in order:
            if tab_id not in self._meta:
                continue
            title, desc = self._meta[tab_id]
            item = QListWidgetItem(title)
            item.setData(Qt.ItemDataRole.UserRole, tab_id)
            item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
                | Qt.ItemFlag.ItemIsDragEnabled
            )
            item.setCheckState(
                Qt.CheckState.Unchecked if tab_id in hidden else Qt.CheckState.Checked
            )
            if desc:
                item.setToolTip(desc)
            self._list.addItem(item)
        if self._list.count() > 0:
            self._list.setCurrentRow(0)
        self._list.blockSignals(False)
        self._validate_selection()

    def _move_selected(self, delta: int) -> None:
        row = self._list.currentRow()
        if row < 0:
            return
        target = row + delta
        if target < 0 or target >= self._list.count():
            return
        self._list.blockSignals(True)
        item = self._list.takeItem(row)
        self._list.insertItem(target, item)
        self._list.setCurrentRow(target)
        self._list.blockSignals(False)

    def _on_show_all(self) -> None:
        self._list.blockSignals(True)
        for i in range(self._list.count()):
            self._list.item(i).setCheckState(Qt.CheckState.Checked)
        self._list.blockSignals(False)
        self._validate_selection()

    def _on_reset_default(self) -> None:
        self._populate_list(self._default_order, set())

    def _on_item_changed(self, _item: QListWidgetItem) -> None:
        self._validate_selection()

    def _validate_selection(self) -> bool:
        visible_count = sum(
            1
            for i in range(self._list.count())
            if self._list.item(i).checkState() == Qt.CheckState.Checked
        )
        if visible_count == 0:
            self._warn_lbl.setText("At least one workspace must remain visible.")
            self._warn_lbl.show()
            self._apply_btn.setEnabled(False)
            return False
        self._warn_lbl.hide()
        self._apply_btn.setEnabled(True)
        return True

    def _refresh_temp_readout(self) -> None:
        count, size_b = scan_temp_files()
        if count == 0:
            self._temp_info_lbl.setText("No temporary files found (0 B)")
            self._clean_temp_btn.setEnabled(False)
        else:
            self._temp_info_lbl.setText(
                f"{count:,} temporary file(s) using {format_bytes(size_b)}"
            )
            self._clean_temp_btn.setEnabled(True)

    def _on_clean_temp_clicked(self) -> None:
        removed, freed = cleanup_temp_files()
        self._refresh_temp_readout()
        if removed > 0:
            self._temp_info_lbl.setText(
                f"✓ Cleaned {removed:,} file(s), freed {format_bytes(freed)}"
            )

    def _on_apply(self) -> None:
        if not self._validate_selection():
            return
        set_auto_clean_temp(self._auto_clean_cb.isChecked())
        order: list[str] = []
        hidden: set[str] = set()
        for i in range(self._list.count()):
            item = self._list.item(i)
            tab_id = str(item.data(Qt.ItemDataRole.UserRole))
            order.append(tab_id)
            if item.checkState() != Qt.CheckState.Checked:
                hidden.add(tab_id)
        self.result_order = order
        self.result_hidden = hidden
        self.accept()

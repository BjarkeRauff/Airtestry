"""Shared helpers for greying out uninstalled AI models in workspace dropdowns."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QComboBox


def sync_model_dropdown(
    combo: QComboBox,
    model_classes: Sequence[type],
    *,
    preserve_selection: bool = True,
) -> bool:
    """Populate or refresh ``combo`` from ``model_classes``, disabling uninstalled entries.

    Uninstalled models are shown with ``(Not Installed)`` and disabled in the dropdown's
    ``QStandardItemModel`` so they appear greyed out and cannot be selected.

    Returns ``True`` if the active selection is installed locally, else ``False``.
    """
    prev_id = str(combo.currentData()) if (preserve_selection and combo.currentData()) else None

    combo.blockSignals(True)
    combo.clear()

    item_model = combo.model()
    installed_flags: list[bool] = []
    model_ids: list[str] = []

    for idx, model_cls in enumerate(model_classes):
        try:
            installed = bool(model_cls().is_downloaded())
        except Exception:  # noqa: BLE001
            installed = False
        label = model_cls.display_name if installed else f"{model_cls.display_name} (Not Installed)"
        combo.addItem(label, userData=model_cls.model_id)
        if isinstance(item_model, QStandardItemModel):
            item = item_model.item(idx)
            if item is not None:
                item.setEnabled(installed)
        installed_flags.append(installed)
        model_ids.append(model_cls.model_id)

    chosen_idx = -1
    if prev_id and prev_id in model_ids:
        prev_idx = model_ids.index(prev_id)
        if installed_flags[prev_idx]:
            chosen_idx = prev_idx

    if chosen_idx < 0:
        for idx, is_inst in enumerate(installed_flags):
            if is_inst:
                chosen_idx = idx
                break

    if chosen_idx >= 0:
        combo.setCurrentIndex(chosen_idx)
        selected_installed = True
    else:
        if combo.count() > 0:
            combo.setCurrentIndex(0)
        selected_installed = False

    combo.blockSignals(False)
    return selected_installed

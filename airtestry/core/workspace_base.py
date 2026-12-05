"""Base class for all modular workspace tabs in Airtestry."""

from __future__ import annotations

from typing import TYPE_CHECKING
from pathlib import Path

from PySide6.QtWidgets import QWidget

if TYPE_CHECKING:
    from PIL import Image


class BaseWorkspaceTab(QWidget):
    """Abstract-style base widget for modular workflow tabs.

    To create a new workspace tab:
    1. Subclass ``BaseWorkspaceTab``.
    2. Set ``tab_id``, ``tab_title``, and optionally ``tab_order`` / ``tab_description``.
    3. Decorate the class with ``@WorkspaceRegistry.register``.
    4. Import the module inside ``airtestry/workspaces/__init__.py``.

    To opt into the cross-tab "Send to..." image menu:
    - Set ``accepts_image_input = True`` and override ``receive_image(image, label)``.

    To opt into the cross-tab "Send 3D Mesh to..." menu:
    - Set ``accepts_mesh_input = True`` and override ``receive_mesh(mesh_path, label)``.
    """

    tab_id: str = ""
    tab_title: str = "Untitled"
    tab_order: int = 100
    tab_description: str = ""
    accepts_image_input: bool = False
    accepts_mesh_input: bool = False

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(f"workspace_{self.tab_id or 'unnamed'}")

    def on_activated(self) -> None:
        """Lifecycle hook invoked when the user switches to this workspace tab."""

    def on_deactivated(self) -> None:
        """Lifecycle hook invoked when the user switches away from this workspace tab."""

    def receive_image(self, image: Image.Image, label: str = "Sent Image") -> None:
        """Receive a PIL RGB image sent from another workspace tab."""

    def receive_mesh(self, mesh_path: Path, label: str = "Sent 3D Mesh") -> None:
        """Receive a 3D mesh file path (.glb/.obj/.fbx) sent from another workspace tab."""

    def unload_model(self) -> None:
        """Optional hook to release any loaded GPU/RAM model weights."""

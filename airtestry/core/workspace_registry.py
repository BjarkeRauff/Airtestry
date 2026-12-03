"""Central registry for discovering and ordering modular workspace tabs."""

from __future__ import annotations

from typing import Type

from airtestry.core.workspace_base import BaseWorkspaceTab


class WorkspaceRegistry:
    """Registry holding all available workspace tab classes."""

    _tabs: dict[str, Type[BaseWorkspaceTab]] = {}

    @classmethod
    def register(cls, tab_cls: Type[BaseWorkspaceTab]) -> Type[BaseWorkspaceTab]:
        """Register a ``BaseWorkspaceTab`` subclass. Can be used as a decorator."""
        if not issubclass(tab_cls, BaseWorkspaceTab):
            raise TypeError(f"{tab_cls!r} must inherit from BaseWorkspaceTab")

        tab_id = tab_cls.tab_id.strip()
        if not tab_id:
            raise ValueError(f"{tab_cls.__name__} must define a non-empty 'tab_id'")

        cls._tabs[tab_id] = tab_cls
        return tab_cls

    @classmethod
    def get_tabs(cls) -> list[Type[BaseWorkspaceTab]]:
        """Return registered workspace tab classes sorted by ``tab_order`` then title."""
        return sorted(
            cls._tabs.values(),
            key=lambda tab_cls: (tab_cls.tab_order, tab_cls.tab_title.lower()),
        )

    @classmethod
    def get_tab(cls, tab_id: str) -> Type[BaseWorkspaceTab] | None:
        """Look up a registered workspace tab class by its ``tab_id``."""
        return cls._tabs.get(tab_id)

    @classmethod
    def clear(cls) -> None:
        """Clear all registered tabs (primarily useful for tests)."""
        cls._tabs.clear()

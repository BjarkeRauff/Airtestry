"""Built-in workspace tab registration."""

from __future__ import annotations


def register_builtin_workspaces() -> None:
    """Import all built-in workspace modules so they register with WorkspaceRegistry."""
    import airtestry.workspaces.model_manager.tab  # noqa: F401
    import airtestry.workspaces.image_gen.tab  # noqa: F401
    import airtestry.workspaces.image_edit.tab  # noqa: F401
    import airtestry.workspaces.image_upscale.tab  # noqa: F401
    import airtestry.workspaces.three_d_gen.tab  # noqa: F401
    import airtestry.workspaces.retopo.tab  # noqa: F401
    import airtestry.workspaces.unirig.tab  # noqa: F401
    import airtestry.workspaces.animation.tab  # noqa: F401
    import airtestry.workspaces.mocap.tab  # noqa: F401
    import airtestry.workspaces.video_gen.tab  # noqa: F401

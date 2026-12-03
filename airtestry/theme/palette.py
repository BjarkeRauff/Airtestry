"""Color tokens and QApplication theme loader for Airtestry."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

COLORS: dict[str, str] = {
    "viewport_bg": "#121316",
    "window_bg": "#1A1C20",
    "panel_bg": "#22252B",
    "panel_elevated": "#282C34",
    "input_bg": "#17191D",
    "border": "#30343E",
    "border_subtle": "#262A32",
    "border_focus": "#4C8BF5",
    "accent": "#4C8BF5",
    "accent_hover": "#5E98F7",
    "accent_pressed": "#3B77DC",
    "text_primary": "#E6E8EC",
    "text_secondary": "#A5ACB8",
    "text_muted": "#727986",
    "status_ok": "#3ECF8E",
}


def build_dark_palette() -> QPalette:
    """Create a neutral dark QPalette so native widgets match the QSS theme."""
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLORS["window_bg"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLORS["input_bg"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS["panel_bg"]))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(COLORS["panel_elevated"]))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLORS["panel_elevated"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text_primary"]))
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS["accent"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(COLORS["text_muted"]))
    return palette


def load_stylesheet() -> str:
    """Read the QSS stylesheet from disk and resolve theme asset paths."""
    theme_dir = Path(__file__).parent
    qss_path = theme_dir / "stylesheet.qss"
    chevron_path = (theme_dir / "chevron_down.svg").resolve().as_posix()
    return qss_path.read_text(encoding="utf-8").replace("{{CHEVRON_DOWN}}", chevron_path)


def apply_theme(app: QApplication) -> None:
    """Apply the Fusion style, neutral dark palette, font, and QSS stylesheet."""
    app.setStyle("Fusion")
    app.setPalette(build_dark_palette())

    font = QFont("Segoe UI", 10)
    font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    app.setFont(font)

    app.setStyleSheet(load_stylesheet())

"""The app's look (design note 14.6b, step R1): palettes, type scale, style sheet and icons.

One visual system for every screen: a light and a dark palette that follow the system
setting, a type scale, spacing, primary and secondary buttons, cards and badges. Widgets
opt in by a ``role`` property (``title``, ``subtitle``, ``caption``, ``section``, ``card``,
``primary``, ``error``) or a ``badge`` property (``in_sample``, ``out_of_sample``, ``descriptive``,
``warning``), so the style sheet stays the one place where colours live.

Icons are Tabler's outline icons (MIT licence, ``resources/icons/LICENSE-tabler.txt``),
recoloured to the palette's text colour when drawn.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, fields
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QImage,
    QPainter,
    QPalette,
    QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QApplication

__all__ = [
    "DARK",
    "ICONS",
    "LIGHT",
    "Palette",
    "apply_theme",
    "icon",
    "is_dark",
    "qt_palette",
    "stylesheet",
]

ICONS = Path(__file__).parent / "resources" / "icons"
"""The Tabler outline icons shipped with the app."""


@dataclass(frozen=True)
class Palette:
    """The colours of one theme, as ``#rrggbb``."""

    window: str  # the page behind everything
    surface: str  # panels, lists, inputs
    surface_alt: str  # hover, selected rows, cards
    text: str
    text_secondary: str
    text_muted: str
    border: str
    accent: str  # the primary button, focus, selection
    on_accent: str  # text on the accent
    info_bg: str  # badges: in-sample and descriptive
    info_text: str
    success_bg: str  # badges: out-of-sample
    success_text: str
    warning_bg: str  # badges: warnings, synthetic data
    warning_text: str
    danger: str  # errors


LIGHT = Palette(
    window="#f5f5f2", surface="#ffffff", surface_alt="#ecebe6", text="#1f1e1d",
    text_secondary="#5f5e5a", text_muted="#888780", border="#d3d1c7", accent="#185fa5",
    on_accent="#ffffff", info_bg="#e6f1fb", info_text="#0c447c", success_bg="#eaf3de",
    success_text="#27500a", warning_bg="#faeeda", warning_text="#633806", danger="#a32d2d",
)  # fmt: skip
DARK = Palette(
    window="#1c1c1b", surface="#262624", surface_alt="#30302e", text="#ecebe6",
    text_secondary="#b4b2a9", text_muted="#888780", border="#444441", accent="#378add",
    on_accent="#ffffff", info_bg="#0c447c", info_text="#b5d4f4", success_bg="#27500a",
    success_text="#c0dd97", warning_bg="#633806", warning_text="#fac775", danger="#f09595",
)  # fmt: skip

FONT_POINTS = 10
"""The body text size; the scale below is relative to it."""
_SCALE = {"title": 1.6, "subtitle": 1.0, "section": 0.85, "caption": 0.85, "value": 2.2,
          "card_label": 1.0,
          "answer": 1.25}  # fmt: skip


def is_dark(app: QApplication) -> bool:
    """Return whether the system asks for a dark theme."""
    return app.styleHints().colorScheme() == Qt.ColorScheme.Dark


FONT_FAMILIES = ("Helvetica Neue", "Helvetica", "Arial")
"""The app's typeface: Helvetica where it is installed (macOS), else Arial, drawn to the same
widths (Windows). Neither is shipped: Helvetica's licence does not allow it."""


def ui_font_family(available: Iterable[str]) -> str | None:
    """Return the first of :data:`FONT_FAMILIES` installed, or ``None`` (the system's font)."""
    installed = set(available)
    return next((family for family in FONT_FAMILIES if family in installed), None)


def stylesheet(p: Palette, points: int = FONT_POINTS, family: str | None = None) -> str:
    """Return the style sheet of a palette; every colour of the app is set here."""
    size = {k: round(points * v, 1) for k, v in _SCALE.items()}
    typeface = f' font-family: "{family}";' if family else ""
    return f"""
* {{ color: {p.text}; font-size: {points}pt;{typeface} }}
QMainWindow, QDialog, QStackedWidget > QWidget {{ background: {p.window}; }}
QWidget#page {{ background: {p.window}; }}
QLabel {{ background: transparent; }}
QLabel[role="title"] {{ font-size: {size["title"]}pt; font-weight: 600; }}
QLabel[role="subtitle"] {{ font-size: {size["subtitle"]}pt; color: {p.text_secondary}; }}
QLabel[role="section"] {{ font-size: {size["section"]}pt; color: {p.text_muted};
    font-weight: 600; padding-top: 10px; }}
QLabel[role="caption"] {{ font-size: {size["caption"]}pt; color: {p.text_muted}; }}
QLabel[role="card_label"] {{ font-size: {size["card_label"]}pt; color: {p.text_secondary}; }}
QLabel[role="error"] {{ color: {p.danger}; }}
QLabel[role="value"] {{ font-size: {size["value"]}pt; font-weight: 600; }}
QLabel[role="banner"] {{ background: {p.warning_bg}; color: {p.warning_text};
    border-radius: 6px; padding: 6px 10px; }}
QLabel[role="answer"] {{ font-size: {size["answer"]}pt; background: {p.surface};
    border: 1px solid {p.border}; border-left: 4px solid {p.accent}; border-radius: 6px;
    padding: 10px 14px; }}
QFrame[role="card"] {{ background: {p.surface}; border: 1px solid {p.border};
    border-radius: 10px; }}
QLabel[badge] {{ border-radius: 6px; padding: 2px 8px; font-size: {size["caption"]}pt; }}
QLabel[badge="in_sample"], QLabel[badge="descriptive"] {{ background: {p.info_bg};
    color: {p.info_text}; }}
QLabel[badge="out_of_sample"] {{ background: {p.success_bg}; color: {p.success_text}; }}
QLabel[badge="warning"] {{ background: {p.warning_bg}; color: {p.warning_text}; }}
QPushButton {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 6px;
    padding: 6px 14px; }}
QPushButton:hover {{ background: {p.surface_alt}; }}
QPushButton:disabled {{ color: {p.text_muted}; }}
QPushButton[role="primary"] {{ background: {p.accent}; color: {p.on_accent};
    border: 1px solid {p.accent}; font-weight: 600; }}
QPushButton[role="primary"]:disabled {{ background: {p.surface_alt}; color: {p.text_muted};
    border: 1px solid {p.border}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateEdit, QPlainTextEdit, QTextEdit {{
    background: {p.surface}; border: 1px solid {p.border}; border-radius: 6px;
    padding: 4px 6px; selection-background-color: {p.accent};
    selection-color: {p.on_accent}; }}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {{ border: 1px solid {p.accent}; }}
QPushButton:focus {{ border: 2px solid {p.accent}; }}
QListWidget:focus, QTableView:focus, QTableWidget:focus {{ border: 1px solid {p.accent}; }}
QTabBar::tab:focus {{ color: {p.text}; border-bottom: 2px solid {p.accent}; }}
QListWidget, QTableView, QTableWidget, QTreeView {{ background: {p.surface};
    border: 1px solid {p.border}; border-radius: 8px; alternate-background-color:
    {p.surface_alt}; gridline-color: {p.border}; }}
QListWidget::item {{ padding: 6px 8px; border-radius: 6px; }}
QListWidget::item:hover {{ background: {p.surface_alt}; }}
QListWidget::item:selected {{ background: {p.surface_alt}; color: {p.text};
    border-left: 3px solid {p.accent}; }}
QListWidget#navigation {{ background: {p.window}; border: none; }}
QListWidget#navigation::item:disabled {{ color: {p.text_muted}; font-size:
    {size["section"]}pt; font-weight: 600; padding-top: 14px; background: transparent; }}
QHeaderView::section {{ background: {p.surface_alt}; color: {p.text_secondary};
    border: none; border-bottom: 1px solid {p.border}; padding: 6px; font-weight: 600; }}
QTabWidget::pane {{ border: 1px solid {p.border}; border-radius: 8px; top: -1px;
    background: {p.surface}; }}
QTabBar::tab {{ background: transparent; color: {p.text_secondary}; padding: 8px 14px;
    border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {p.text}; border-bottom: 2px solid {p.accent}; }}
QTabBar::tab:hover {{ color: {p.text}; }}
QGroupBox {{ border: 1px solid {p.border}; border-radius: 8px; margin-top: 14px;
    padding-top: 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px;
    color: {p.text_secondary}; }}
QStatusBar {{ background: {p.surface}; color: {p.text_secondary};
    border-top: 1px solid {p.border}; }}
QScrollArea {{ border: none; background: {p.window}; }}
QScrollArea > QWidget > QWidget {{ background: {p.window}; }}
QToolTip {{ background: {p.surface}; color: {p.text}; border: 1px solid {p.border};
    padding: 6px; }}
QSplitter::handle {{ background: {p.window}; }}
""".strip()


def qt_palette(p: Palette) -> QPalette:
    """Return Qt's palette for ``p``, so that no surface keeps the system's colours."""
    roles = QPalette.ColorRole
    palette = QPalette()
    for role, colour in (
        (roles.Window, p.window), (roles.WindowText, p.text), (roles.Base, p.surface),
        (roles.AlternateBase, p.surface_alt), (roles.Text, p.text), (roles.Button, p.surface),
        (roles.ButtonText, p.text), (roles.Highlight, p.accent),
        (roles.HighlightedText, p.on_accent), (roles.ToolTipBase, p.surface),
        (roles.ToolTipText, p.text), (roles.PlaceholderText, p.text_muted),
        (roles.Link, p.accent),
    ):  # fmt: skip
        palette.setColor(role, QColor(colour))
    return palette


def apply_theme(app: QApplication, *, dark: bool | None = None) -> Palette:
    """Give ``app`` the Fusion style, the body font and a palette.

    The palette is the one the system asks for, unless ``dark`` says which.
    """
    app.setStyle("Fusion")
    family = ui_font_family(QFontDatabase.families())
    font = QFont(app.font())
    font.setPointSize(FONT_POINTS)
    if family is not None:
        font.setFamily(family)
    app.setFont(font)
    palette = DARK if (is_dark(app) if dark is None else dark) else LIGHT
    app.setPalette(qt_palette(palette))
    app.setStyleSheet(stylesheet(palette, family=family))
    app.setProperty("qrlab_palette", "dark" if palette is DARK else "light")
    app.setProperty("qrlab_font", family or "")
    return palette


def current_font_family(app: QApplication | None) -> str | None:
    """Return the typeface the theme gave the app, or ``None`` (none given, or none found)."""
    family = None if app is None else app.property("qrlab_font")
    return family if isinstance(family, str) and family else None


def current_palette(app: QApplication | None) -> Palette:
    """Return the palette the app was given (light when there is no app or no theme yet)."""
    if app is None:
        return LIGHT
    return DARK if app.property("qrlab_palette") == "dark" else LIGHT


def icon(name: str, color: str, size: int = 20) -> QIcon:
    """Return a Tabler icon drawn in ``color``; refuse an icon that is not shipped."""
    path = ICONS / f"{name}.svg"
    if not path.is_file():
        raise FileNotFoundError(f"no icon {name!r} in {ICONS}")
    svg = path.read_text(encoding="utf-8").replace("currentColor", color)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    image = QImage(size * 2, size * 2, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    renderer.render(painter, QRectF(0, 0, size * 2, size * 2))
    painter.end()
    pixmap = QPixmap.fromImage(image)
    pixmap.setDevicePixelRatio(2.0)
    return QIcon(pixmap)


def palette_colours(p: Palette) -> dict[str, str]:
    """Return the palette as a name -> colour mapping (for tests and charts)."""
    return {f.name: getattr(p, f.name) for f in fields(p)}

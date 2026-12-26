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

from qrlab_app.preferences import Preferences

__all__ = [
    "CONTROL_ICONS",
    "DARK",
    "DENSITIES",
    "ICON",
    "ICONS",
    "LIGHT",
    "STYLE_ICONS",
    "Palette",
    "apply_preferences",
    "apply_theme",
    "icon",
    "is_dark",
    "qt_palette",
    "stylesheet",
]

ICONS = Path(__file__).parent / "resources" / "icons"
"""The Tabler outline icons shipped with the app."""

ICON = Path(__file__).parent / "resources" / "qrlab.png"
"""The app's icon (design note 12.4), drawn by ``packaging/make_icon.py``."""

STYLE_ICONS = ("check", "chevron-down", "switch-off", "switch-on")
"""The icons the style sheet draws: a box's tick, a drop-down list's arrow, a switch."""

CONTROL_ICONS = ("arrow-back-up", "arrows-maximize", "arrows-move", "bookmark", "calendar",
                 "chevron-down-text", "chevron-right", "copy", "device-floppy", "folder", "minus",
                 "plus", "search", "x", "zoom-in")  # fmt: skip
"""The icons of the small buttons of the settings page and the charts, and of the folder's."""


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
    text_secondary="#5f5e5a", text_muted="#686762", border="#dddbd2", accent="#185fa5",
    on_accent="#ffffff", info_bg="#e6f1fb", info_text="#0c447c", success_bg="#eaf3de",
    success_text="#27500a", warning_bg="#faeeda", warning_text="#633806", danger="#a32d2d",
)  # fmt: skip
DARK = Palette(
    window="#1c1c1b", surface="#262624", surface_alt="#30302e", text="#ecebe6",
    text_secondary="#b4b2a9", text_muted="#a3a29a", border="#3d3d3a", accent="#559de6",
    on_accent="#0d1b2a", info_bg="#0c447c", info_text="#b5d4f4", success_bg="#27500a",
    success_text="#c0dd97", warning_bg="#633806", warning_text="#fac775", danger="#f09595",
)  # fmt: skip

FONT_POINTS = 10
"""The body text size; the scale below is relative to it."""
_SCALE = {"title": 1.6, "subtitle": 1.0, "section": 0.95, "caption": 0.95, "value": 2.2,
          "card_label": 1.0, "lead": 1.4, "bar_value": 1.1, "cell": 1.2,
          "answer": 1.25, "card_title": 1.35, "brand": 1.25,
          "tile_title": 1.15, "step": 1.6}  # fmt: skip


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


DENSITIES = {"compact": 0.5, "normal": 1.0, "roomy": 1.5}
"""How much room buttons, boxes and list rows get, against the normal one."""


def stylesheet(
    p: Palette, points: int = FONT_POINTS, family: str | None = None, density: str = "normal"
) -> str:
    """Return the style sheet of a palette; every colour of the app is set here.

    ``points`` is the body text size and ``density`` one of :data:`DENSITIES`.
    """
    size = {k: round(points * v, 1) for k, v in _SCALE.items()}
    room = DENSITIES[density]

    def px(*values: int) -> str:
        return " ".join(f"{max(1, round(v * room))}px" for v in values)

    images = ICONS.as_posix()  # drawn by the style sheet itself: their colours are fixed
    accent_hover = QColor(p.accent).darker(112).name()  # the primary button under the mouse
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
QLabel[role="lead"] {{ font-size: {size["lead"]}pt; font-weight: 600; }}
QLabel[role="bar_value"] {{ font-size: {size["bar_value"]}pt; font-weight: 600; }}
QLabel[role="cell"] {{ font-size: {size["cell"]}pt; }}
QLabel[role="column"] {{ font-size: {size["bar_value"]}pt; font-weight: 600; }}
QLabel[role="total"] {{ font-weight: 600; color: {p.text_secondary}; }}
QLabel[role="total"][state="off"] {{ color: {p.danger}; }}
QLabel[role="banner"] {{ background: {p.warning_bg}; color: {p.warning_text};
    border-radius: 6px; padding: 6px 10px; }}
QLabel[role="answer"] {{ font-size: {size["answer"]}pt; background: {p.surface};
    border: 1px solid {p.border}; border-left: 4px solid {p.accent}; border-radius: 6px;
    border-top-left-radius: 0; border-bottom-left-radius: 0; padding: 10px 14px; }}
QFrame[role="card"] {{ background: {p.surface}; border: 1px solid {p.border};
    border-radius: 10px; }}
QLabel[role="card_title"] {{ font-size: {size["card_title"]}pt; font-weight: 600; }}
QLabel[role="brand"] {{ font-size: {size["brand"]}pt; font-weight: 700;
    padding: 14px 12px 8px 12px; }}
QLabel[role="tile_title"] {{ font-size: {size["tile_title"]}pt; font-weight: 600; }}
QLabel[role="step"] {{ font-size: {size["step"]}pt; font-weight: 600; color: {p.accent}; }}
QLabel[role="home_cell"] {{ font-size: {size["bar_value"]}pt; font-weight: 600; }}
QPushButton[role="tile"] {{ background: {p.surface}; border: 1px solid {p.border};
    border-radius: 10px; text-align: left; }}
QPushButton[role="tile"]:hover {{ border: 1px solid {p.accent}; background: {p.surface}; }}
QPushButton[role="tile"]:focus {{ border: 2px solid {p.accent}; }}
QToolButton#folder_button {{ text-align: left; padding: {px(7, 10)}; margin: 0 8px;
    background: {p.surface}; border: 1px solid {p.border}; border-radius: 6px; }}
QToolButton#folder_button:hover {{ background: {p.surface_alt}; }}
QToolButton#folder_button:focus {{ border: 1px solid {p.accent}; }}
QLabel[badge] {{ border-radius: 6px; padding: 2px 8px; font-size: {size["caption"]}pt; }}
QLabel[badge="in_sample"], QLabel[badge="descriptive"] {{ background: {p.info_bg};
    color: {p.info_text}; }}
QLabel[badge="out_of_sample"] {{ background: {p.success_bg}; color: {p.success_text}; }}
QLabel[badge="warning"] {{ background: {p.warning_bg}; color: {p.warning_text}; }}
QPushButton {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 6px;
    padding: {px(6, 14)}; }}
QPushButton:hover {{ background: {p.surface_alt}; }}
QPushButton:disabled {{ color: {p.text_muted}; }}
QPushButton[role="flat"], QToolButton[role="flat"] {{ background: transparent;
    border: 1px solid transparent; border-radius: 6px; padding: 3px 6px;
    color: {p.text_secondary}; }}
QPushButton[role="flat"]:hover, QToolButton[role="flat"]:hover {{ background: {p.surface_alt}; }}
QPushButton[role="flat"]:focus, QToolButton[role="flat"]:focus {{
    border: 1px solid {p.accent}; }}
QToolButton::menu-indicator {{ image: none; }}
QPushButton[role="flat"]:checked {{ color: {p.accent}; }}
QPushButton[role="segment"] {{ padding: 4px 12px; }}
QPushButton[role="segment"]:focus {{ border: 1px solid {p.accent}; }}
QPushButton[role="segment"]:checked {{ background: {p.info_bg}; color: {p.info_text};
    border: 1px solid {p.accent}; }}
QFrame[role="fold"] {{ background: {p.surface}; border: 1px solid {p.border};
    border-radius: 10px; }}
QFrame[role="fold"] QWidget {{ background-color: transparent; }}
QFrame[role="fold"] QLineEdit, QFrame[role="fold"] QComboBox, QFrame[role="fold"] QSpinBox,
QFrame[role="fold"] QTreeView, QFrame[role="fold"] QPushButton {{
    background-color: {p.surface}; }}
QFrame[role="fold"] QPushButton:hover {{ background-color: {p.surface_alt}; }}
QFrame[role="fold"] QPushButton[role="flat"] {{ background-color: transparent; }}
QFrame[role="fold"] QPushButton[role="segment"]:checked {{ background-color: {p.info_bg}; }}
QLabel[role="fold_title"] {{ font-weight: 600; font-size: {size["bar_value"]}pt; }}
QLabel[role="card_head"] {{ font-weight: 600; color: {p.text_secondary}; }}
QLabel[role="group_title"] {{ font-weight: 600; }}
QLabel[role="setting"][changed="true"] {{ color: {p.accent}; font-weight: 600; }}
QLabel[role="unit"] {{ color: {p.text_secondary}; }}
QLabel[role="column_head"] {{ font-size: {size["caption"]}pt; color: {p.text_secondary};
    font-weight: 600; }}
QLabel[role="fact"] {{ color: {p.text_secondary}; }}
QLabel[role="fact_value"] {{ font-weight: 600; }}
QLabel[role="good"] {{ color: {p.success_text}; }}
QLabel[role="warning_text"] {{ color: {p.warning_text}; font-weight: 600; }}
QLabel[badge="changed"] {{ background: {p.info_bg}; color: {p.info_text}; }}
QFrame[role="group"] {{ border: none; border-left: 2px solid {p.border}; }}
QFrame[role="flat_group"] {{ border: none; }}
QFrame[role="record"] {{ border: 1px solid {p.border}; border-radius: 8px; }}
QFrame[role="chip"] {{ border: 1px solid {p.border}; border-radius: 12px; }}
QLineEdit[role="chip"], QLineEdit[role="chip"]:focus {{ border: none; padding: 2px; }}
QPushButton[role="question"] {{ padding: 12px 14px; font-size: {size["bar_value"]}pt;
    border-radius: 8px; }}
QPushButton[role="question"]:focus {{ padding: 11px 13px; }}
QPushButton[role="question"]:checked {{ padding: 11px 13px; border: 2px solid {p.accent};
    font-weight: 600; background: {p.info_bg}; color: {p.info_text}; }}
QPushButton[role="primary"] {{ background: {p.accent}; color: {p.on_accent};
    border: 1px solid {p.accent}; font-weight: 600; }}
QPushButton[role="primary"]:hover {{ background: {accent_hover};
    border: 1px solid {accent_hover}; }}
QPushButton[role="primary"]:disabled {{ background: {p.surface_alt}; color: {p.text_muted};
    border: 1px solid {p.border}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QDateEdit, QPlainTextEdit, QTextEdit {{
    background: {p.surface}; border: 1px solid {p.border}; border-radius: 6px;
    padding: {px(4, 6)}; selection-background-color: {p.accent};
    selection-color: {p.on_accent}; }}
QComboBox::drop-down, QDateEdit::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow, QDateEdit::down-arrow {{ width: 14px; height: 14px;
    image: url("{images}/chevron-down.svg"); }}
QSpinBox[role="plain"]::up-button, QSpinBox[role="plain"]::down-button,
QDoubleSpinBox[role="plain"]::up-button, QDoubleSpinBox[role="plain"]::down-button {{
    border: none; width: 0; }}
QCheckBox::indicator, QListWidget::indicator, QTreeView::indicator {{ width: 14px;
    height: 14px; border: 1px solid {p.text_muted}; border-radius: 4px;
    background: {p.surface}; }}
QCheckBox::indicator:checked, QListWidget::indicator:checked, QTreeView::indicator:checked {{
    border: 1px solid {p.accent}; background: {p.accent}; image: url("{images}/check.svg"); }}
QCheckBox::indicator:focus {{ border: 2px solid {p.accent}; }}
QCheckBox::indicator:disabled, QTreeView::indicator:disabled {{ background: {p.border};
    border: 1px solid {p.border}; }}
QCheckBox[role="switch"] {{ font-weight: 600; spacing: 8px; }}
QCheckBox[role="switch"]::indicator {{ width: 32px; height: 18px; border: none;
    background: transparent; image: url("{images}/switch-off.svg"); }}
QCheckBox[role="switch"]::indicator:checked {{ image: url("{images}/switch-on.svg"); }}
QLineEdit[formError="true"], *[formError="true"] QLineEdit, QComboBox[formError="true"] {{
    border: 1px solid {p.danger}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {p.border}; border-radius: 4px; margin: 1px; }}
QScrollBar::handle:hover {{ background: {p.text_muted}; }}
QScrollBar::handle:vertical {{ min-height: 30px; }}
QScrollBar::handle:horizontal {{ min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QPlainTextEdit:focus {{ border: 1px solid {p.accent}; }}
QPushButton:focus {{ border: 2px solid {p.accent}; }}
QListWidget:focus, QTableView:focus, QTableWidget:focus {{ border: 1px solid {p.accent}; }}
QTabBar::tab:focus {{ color: {p.text}; border-bottom: 2px solid {p.accent}; }}
QListWidget, QTableView, QTableWidget, QTreeView {{ background: {p.surface};
    border: 1px solid {p.border}; border-radius: 8px; alternate-background-color:
    {p.surface_alt}; gridline-color: {p.border}; }}
QTreeView::item {{ padding: {px(4, 2)}; }}
QListWidget::item {{ padding: {px(6, 8)}; border-radius: 6px; }}
QListWidget::item:hover {{ background: {p.surface_alt}; }}
QListWidget::item:selected {{ background: {p.surface_alt}; color: {p.text};
    border-left: 3px solid {p.accent}; border-top-left-radius: 0;
    border-bottom-left-radius: 0; }}
QListWidget#navigation {{ background: {p.window}; border: none; outline: 0; }}
QListWidget#navigation::item:selected {{ background: {p.info_bg}; color: {p.info_text};
    border: none; border-radius: 6px; font-weight: 600; }}
QListWidget#navigation::item {{ padding: {px(9, 12)}; margin: 2px 8px; border-radius: 6px; }}
QListWidget#navigation[dense="true"]::item {{ padding: {px(4, 12)}; margin: 0 8px; }}
QListWidget#navigation[dense="true"]::item:disabled {{ color: {p.text_muted};
    padding: {px(4, 8)}; margin-top: 8px; font-size: {size["caption"]}pt; font-weight: 600; }}
QListView#runs {{ background: {p.window}; border: none; outline: 0; }}
QToolButton#footer_button {{ text-align: left; padding: {px(6, 12)}; margin: 0 8px;
    border: none; border-radius: 6px; color: {p.text_secondary}; }}
QToolButton#footer_button:hover {{ color: {p.text}; background: {p.surface_alt}; }}
QToolButton#footer_button:checked {{ background: {p.info_bg}; color: {p.info_text};
    font-weight: 600; }}
QTabBar#section_tabs::tab {{ padding: 8px 16px; }}
QHeaderView::section {{ background: {p.surface_alt}; color: {p.text_secondary};
    border: none; border-bottom: 1px solid {p.border}; padding: 6px; font-weight: 600; }}
QHeaderView::section:vertical {{ background: {p.surface}; font-weight: normal;
    color: {p.text_muted}; border-bottom: none; border-right: 1px solid {p.border}; }}
QTableCornerButton::section {{ background: {p.surface_alt}; border: none;
    border-bottom: 1px solid {p.border}; }}
QTableView::item {{ padding: {px(2, 6)}; }}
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
QSlider::groove:horizontal {{ height: 6px; border-radius: 3px; background: {p.surface_alt}; }}
QSlider::sub-page:horizontal {{ height: 6px; border-radius: 3px; background: {p.accent}; }}
QSlider::handle:horizontal {{ width: 16px; height: 16px; margin: -5px 0; border-radius: 8px;
    background: {p.surface}; border: 2px solid {p.accent}; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{
    background: {p.border}; border-color: {p.border}; }}
QStatusBar {{ background: {p.surface}; color: {p.text_secondary};
    border-top: 1px solid {p.border}; padding: 3px 12px; }}
QStatusBar QLabel {{ padding: 0 10px; }}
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


def apply_theme(
    app: QApplication, *, dark: bool | None = None, points: int = FONT_POINTS,
    density: str = "normal",
) -> Palette:  # fmt: skip
    """Give ``app`` the Fusion style, the body font and a palette.

    The palette is the one the system asks for, unless ``dark`` says which; ``points`` and
    ``density`` are the app's settings (design note 22.10d).
    """
    app.setStyle("Fusion")
    family = ui_font_family(QFontDatabase.families())
    font = QFont(app.font())
    font.setPointSize(points)
    if family is not None:
        font.setFamily(family)
    app.setFont(font)
    palette = DARK if (is_dark(app) if dark is None else dark) else LIGHT
    app.setPalette(qt_palette(palette))
    app.setStyleSheet(stylesheet(palette, points, family, density))
    app.setProperty("qrlab_palette", "dark" if palette is DARK else "light")
    app.setProperty("qrlab_font", family or "")
    return palette


def apply_preferences(app: QApplication, chosen: Preferences) -> Palette:
    """Apply the theme, text size and density of the app's settings."""
    dark = None if chosen.theme == "system" else chosen.theme == "dark"
    return apply_theme(app, dark=dark, points=chosen.text_points, density=chosen.density)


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

"""The app's look (design note 14.6b, step R1): palettes, style sheet, icons."""

from __future__ import annotations

import re

import pytest
from PySide6.QtGui import QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from qrlab_app import theme
from qrlab_app.main_window import NAV_ICONS, NAVIGATION, SECTION_ICONS
from qrlab_app.theme import DARK, LIGHT, apply_theme, current_palette, icon, stylesheet


def test_every_colour_of_each_palette_is_used() -> None:
    for palette in (LIGHT, DARK):
        sheet = stylesheet(palette)
        for name, colour in theme.palette_colours(palette).items():
            assert re.fullmatch(r"#[0-9a-f]{6}", colour), (name, colour)
            assert colour in sheet, name
    assert stylesheet(LIGHT) != stylesheet(DARK)
    assert stylesheet(LIGHT) == stylesheet(LIGHT)  # deterministic


def test_the_type_scale_follows_the_body_size() -> None:
    sheet = stylesheet(LIGHT, points=10)
    assert "font-size: 10pt" in sheet  # body
    assert "font-size: 16.0pt" in sheet  # title, 1.6 times
    assert "font-size: 9.5pt" in sheet  # captions and sections: 8.5 until 22.15
    assert "font-size: 12pt" in stylesheet(LIGHT, points=12)


def test_roles_and_badges_have_rules() -> None:
    sheet = stylesheet(LIGHT)
    for selector in (
        'QLabel[role="title"]', 'QLabel[role="subtitle"]', 'QLabel[role="section"]',
        'QLabel[role="caption"]', 'QLabel[role="error"]', 'QFrame[role="card"]',
        'QPushButton[role="primary"]',
        'QLabel[badge="in_sample"]', 'QLabel[badge="out_of_sample"]',
        'QLabel[badge="descriptive"]', 'QLabel[badge="warning"]', "QListWidget#navigation",
    ):  # fmt: skip
        assert selector in sheet, selector


def test_apply_theme_follows_the_system(
    qapp: QApplication, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = qapp.styleSheet(), qapp.style().name()
    system = theme.is_dark(qapp)
    assert system in (True, False)
    try:
        monkeypatch.setattr(theme, "is_dark", lambda app: True)
        assert apply_theme(qapp) is DARK
        family = theme.ui_font_family(QFontDatabase.families())
        assert qapp.styleSheet() == stylesheet(DARK, family=family)
        assert current_palette(qapp) is DARK
        assert qapp.palette().color(QPalette.ColorRole.Window).name() == DARK.window
        monkeypatch.setattr(theme, "is_dark", lambda app: False)
        assert apply_theme(qapp) is LIGHT
        assert current_palette(qapp) is LIGHT
        # Every surface takes the theme's colours, not the system's (a light window on a
        # dark Windows showed dark scroll areas before this).
        assert qapp.palette().color(QPalette.ColorRole.Window).name() == LIGHT.window
        assert qapp.palette().color(QPalette.ColorRole.Base).name() == LIGHT.surface
        assert apply_theme(qapp, dark=True) is DARK  # forced, whatever the system says
    finally:
        qapp.setStyleSheet(before[0])
        qapp.setPalette(QPalette())
        qapp.setStyle(before[1])
        qapp.setProperty("qrlab_palette", None)
    assert current_palette(qapp) is LIGHT  # no theme applied: light
    assert current_palette(None) is LIGHT


def test_every_page_has_a_shipped_icon(qapp: QApplication) -> None:
    pages = {key for _, keys in NAVIGATION for key in keys}
    assert pages == set(NAV_ICONS)
    for name in NAV_ICONS.values():
        drawn = icon(name, LIGHT.text)
        assert not drawn.isNull(), name
        assert not drawn.pixmap(20, 20).isNull()
    with pytest.raises(FileNotFoundError, match="no icon 'nope'"):
        icon("nope", LIGHT.text)
    licence = (theme.ICONS / "LICENSE-tabler.txt").read_text(encoding="utf-8")
    assert licence.startswith("MIT License")
    shipped = {p.stem for p in theme.ICONS.glob("*.svg")}
    of_pages = {*NAV_ICONS.values(), *SECTION_ICONS.values()}
    # No icon is shipped unused.
    assert shipped == of_pages | set(theme.STYLE_ICONS) | set(theme.CONTROL_ICONS)


def test_the_typeface() -> None:
    # Helvetica where it is installed, else Arial (its widths), else the system's font.
    assert theme.ui_font_family(["Arial", "Helvetica", "Segoe UI"]) == "Helvetica"
    assert theme.ui_font_family(["Helvetica Neue", "Helvetica"]) == "Helvetica Neue"
    assert theme.ui_font_family(["Arial", "Segoe UI"]) == "Arial"
    assert theme.ui_font_family(["Segoe UI"]) is None
    assert '* { color: #1f1e1d; font-size: 10pt; font-family: "Arial"; }' in stylesheet(
        LIGHT, 10, family="Arial"
    )
    assert "font-family" not in stylesheet(LIGHT, 10)


def test_charts_use_the_typeface(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd

    from qrlab_app.chart_widgets import ChartView
    from qrlab_app.charts import ChartModel

    # Without a display Qt sees no fonts: say Arial is installed, as on Windows.
    monkeypatch.setattr(QFontDatabase, "families", staticmethod(lambda: ["Arial"]))
    apply_theme(qapp, dark=False)
    family = theme.current_font_family(qapp)
    assert family == "Arial"
    assert qapp.font().family() == "Arial"
    chart = ChartModel.from_frame(
        pd.DataFrame({"a": [1.0, 2.0]}, index=["2026-01-31", "2026-02-28"])
    )
    assert chart is not None
    view = ChartView(chart, "en")
    view.draw()
    legend = view.legend
    assert legend is not None
    assert legend.get_texts()[0].get_fontfamily() == [family]
    assert view.axes.get_yticklabels()[0].get_fontfamily() == [family]
    qapp.setProperty("qrlab_font", "")
    assert theme.current_font_family(qapp) is None
    plain = ChartView(chart, "en")
    plain.draw()
    assert plain.family is None
    monkeypatch.undo()
    apply_theme(qapp, dark=False)  # the theme as the other tests expect it

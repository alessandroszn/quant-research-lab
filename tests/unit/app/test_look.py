"""The polished look (design note 22.11): contrast, tables, empty pages and the sidebar."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QTableView, QTableWidget

from qrlab_app.theme import DARK, LIGHT, Palette, stylesheet
from qrlab_app.widgets import NUMBER_ALIGNMENT, FirstStep, FrameModel, fill_table, striped


def _luminance(colour: str) -> float:
    """WCAG 2.1 relative luminance of ``#rrggbb``."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    """WCAG 2.1 contrast ratio of two colours, from 1 to 21."""
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_contrast_by_hand() -> None:
    # Black on white is 21 : 1; a colour on itself is 1 : 1.
    assert contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast("#185fa5", "#185fa5") == pytest.approx(1.0)
    # #777777: channel 119/255 = 0.46667, linear ((0.46667 + 0.055) / 1.055) ** 2.4 = 0.18447,
    # so (1.05) / (0.18447 + 0.05) = 4.478, just below AA's 4.5.
    assert contrast("#777777", "#ffffff") == pytest.approx(4.478, abs=1e-3)


TEXTS = ("text", "text_secondary", "text_muted", "accent", "danger")
GROUNDS = ("window", "surface", "surface_alt")
PAIRS = [(t, g) for t in TEXTS for g in GROUNDS] + [
    ("on_accent", "accent"),
    ("info_text", "info_bg"),
    ("success_text", "success_bg"),
    ("warning_text", "warning_bg"),
]


@pytest.mark.parametrize("palette", [LIGHT, DARK], ids=["light", "dark"])
@pytest.mark.parametrize(("text", "ground"), PAIRS)
def test_every_text_colour_meets_aa(palette: Palette, text: str, ground: str) -> None:
    # WCAG AA for body text: 4.5 : 1. Before 22.11 the muted grey failed it in light (3.0 to
    # 3.6) and the dark accent failed it under white button text (3.6).
    ratio = contrast(getattr(palette, text), getattr(palette, ground))
    assert ratio >= 4.5, (text, ground, round(ratio, 2))


def test_the_new_rules_are_in_the_style_sheet() -> None:
    for palette in (LIGHT, DARK):
        sheet = stylesheet(palette)
        for selector in (
            'QLabel[role="card_title"]',
            'QLabel[role="brand"]',
            "QToolButton#folder_button",
            'QPushButton[role="tile"]',
            'QPushButton[role="primary"]:hover',
            "QListWidget#navigation::item:selected",
            "QHeaderView::section:vertical",
            "QTableCornerButton::section",
        ):
            assert selector in sheet, selector
    # Card titles at 1.35 times the body, no longer the 2.2 of a headline number.
    assert 'QLabel[role="card_title"] { font-size: 13.5pt;' in stylesheet(LIGHT, points=10)


def test_numbers_sit_on_the_right(qapp: QApplication) -> None:
    frame = pd.DataFrame(
        {"name": ["a", "b"], "value": [1.5, np.float64(2.0)], "n": [1, 2], "ok": [True, False]}
    )
    model = FrameModel(frame, "en")
    role = Qt.ItemDataRole.TextAlignmentRole
    assert model.data(model.index(0, 0), role) is None  # text: the default, on the left
    assert model.data(model.index(0, 1), role) == NUMBER_ALIGNMENT
    assert model.data(model.index(1, 2), role) == NUMBER_ALIGNMENT
    assert model.data(model.index(0, 3), role) is None  # a bool is not a number
    table = QTableWidget()
    fill_table(table, ["name", "value"], [["a", 0.25], ["b", "n/a"]], "en")
    first, second = table.item(0, 1), table.item(1, 1)
    assert first is not None
    assert second is not None
    assert first.textAlignment() == NUMBER_ALIGNMENT
    assert second.textAlignment() != NUMBER_ALIGNMENT


def test_result_tables_are_striped(qapp: QApplication) -> None:
    view = QTableView()
    assert not view.alternatingRowColors()
    assert striped(view) is view
    assert view.alternatingRowColors()


def test_an_empty_page_is_centred(qapp: QApplication) -> None:
    calls: list[int] = []
    page = FirstStep("Nothing here yet.", "Start from an example.", "New…", lambda: calls.append(1))
    assert page.title.alignment() & Qt.AlignmentFlag.AlignHCenter
    assert page.text.alignment() & Qt.AlignmentFlag.AlignHCenter
    page.button.click()
    assert calls == [1]


def test_every_lab_status_has_its_words() -> None:
    """Regression (22.12, B1): a status without words would show its key on a card."""
    from qrlab.experiments.lab_cards import _STATUS_ORDER
    from qrlab_app.strings import tr

    for status in _STATUS_ORDER:
        if status in ("current", "not applicable"):
            continue
        key = f"lab.status.{status.replace(' ', '_')}"
        for lang in ("en", "it"):
            assert tr(key, lang) != key, (status, lang)
    assert "più recenti" in tr("lab.status.newer_data", "it")
    assert "cambiato" not in tr("lab.status.newer_data", "it")


def test_a_growth_index_axis_reads_as_a_multiple() -> None:
    """Regression (22.12, B4): an index of 2.5 was written 2,500 and read as two thousand."""
    from qrlab.experiments.labels import Unit
    from qrlab_app.charts import ChartModel

    chart = ChartModel(dates=(), columns=(), series={}, unit=Unit.INDEX)
    times = "\N{MULTIPLICATION SIGN}"
    assert [chart.axis_text(v, "it") for v in (2.5, 0.75, 1.0, 1.25)] == [
        times + x for x in ("2,5", "0,75", "1", "1,25")
    ]
    assert chart.axis_text(2.5, "en") == times + "2.5"
    # The readout keeps its digits: only the axis is shortened.
    assert chart.value_text(2.5, "it") == "2,500"
    # Money and percentages are unchanged on the axis.
    money = ChartModel(dates=(), columns=(), series={}, unit=Unit.MONEY)
    assert money.axis_text(17000.0, "it") == money.value_text(17000.0, "it") == "17.000"

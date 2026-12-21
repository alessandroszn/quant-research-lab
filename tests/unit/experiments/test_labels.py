"""Labels and units of the outputs (design note 14.6b, step R2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qrlab.experiments.kinds import KINDS
from qrlab.experiments.labels import (
    ADVICE_NOTE,
    COMMON,
    SCALARS,
    TABLES,
    Unit,
    column_label,
    format_value,
    kind_notes,
    scalar_label,
    table_title,
)


@pytest.mark.parametrize(
    ("value", "unit", "it", "en"),
    [
        (0.0287213, Unit.PERCENT, "2,9 %", "2.9%"),
        (-0.15624, Unit.PERCENT, "-15,6 %", "-15.6%"),
        (199888.518, Unit.MONEY, "199.889", "199,889"),
        (0.645, Unit.MONEY, "0,65", "0.65"),  # small amounts keep their cents
        (1.0823819, Unit.INDEX, "1,082", "1.082"),
        (2.559347, Unit.RATIO, "2,56", "2.56"),
        (-0.1400758, Unit.CORRELATION, "-0,14", "-0.14"),
        (84.0, Unit.COUNT, "84", "84"),
        (1500, Unit.COUNT, "1.500", "1,500"),
        (3, Unit.YEARS, "3", "3"),
        (25.0, Unit.PERIODS, "25", "25"),
        (0.48799999, Unit.PVALUE, "0,488", "0.488"),
        (0.0430104, Unit.NUMBER, "0,04301", "0.04301"),
        ("2015-06", Unit.TEXT, "2015-06", "2015-06"),
        (1904, Unit.TEXT, "1904", "1904"),
        (1995.0, Unit.TEXT, "1995", "1995"),  # a year written as a float
        ("euro_cash", Unit.BLOCK, "Liquidità in euro", "Euro cash"),
        ("inflation", Unit.BLOCK, "inflation", "inflation"),  # not a block: as it is
        (True, Unit.BOOL, "Sì", "Yes"),
        (np.bool_(False), Unit.BOOL, "No", "No"),
        ("True", Unit.BOOL, "Sì", "Yes"),
        ("maybe", Unit.BOOL, "maybe", "maybe"),
        (math.nan, Unit.PERCENT, "—", "—"),
        (math.inf, Unit.NUMBER, "∞", "∞"),
        (-math.inf, Unit.NUMBER, "-∞", "-∞"),
        (None, Unit.MONEY, "", ""),
        (
            "text in a number column",
            Unit.MONEY,
            "text in a number column",
            "text in a number column",
        ),
    ],
)
def test_format_value(value: object, unit: Unit, it: str, en: str) -> None:
    assert format_value(value, unit, "it") == it
    assert format_value(value, unit, "en") == en


def test_a_name_means_what_its_table_says() -> None:
    # The same block column: a growth index, a return, a weight, a correlation.
    assert column_label("asset_history", "growth", "developed_equity").unit is Unit.INDEX  # type: ignore[union-attr]
    assert column_label("asset_history", "returns", "developed_equity").unit is Unit.PERCENT  # type: ignore[union-attr]
    assert column_label("construction_lab", "frontier", "developed_equity").unit is Unit.PERCENT  # type: ignore[union-attr]
    assert column_label("future_lab", "correlation", "developed_equity").unit is Unit.CORRELATION  # type: ignore[union-attr]
    # Its words come from the catalogue.
    label = column_label("asset_history", "growth", "developed_equity")
    assert label is not None
    assert label.it == "Azioni dei mercati sviluppati"
    assert label.text("it") == label.it
    assert label.text("en") == label.en
    # An own series is not in the catalogue: its name stays as it is.
    gold = column_label("asset_history", "returns", "gold")
    assert gold is not None
    assert (gold.en, gold.unit) == ("Gold", Unit.PERCENT)
    # A table overrides the common glossary: percentiles of money or of weights.
    assert column_label("history_lab", "cohort_summary", "p25").unit is Unit.MONEY  # type: ignore[union-attr]
    assert column_label("construction_lab", "stability", "p5").unit is Unit.PERCENT  # type: ignore[union-attr]
    assert column_label("projection", "terminal", "nominal").unit is Unit.MONEY  # type: ignore[union-attr]
    assert column_label("model_check", "coverage", "nominal").unit is Unit.PERCENT  # type: ignore[union-attr]
    assert column_label("portfolio_report", "twr", "drawdown").unit is Unit.PERCENT  # type: ignore[union-attr]
    assert column_label("history_lab", "drawdowns", "drawdown").unit is Unit.COUNT  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("column", "it", "unit"),
    [
        ("balanced_p50", "Balanced, 50° percentile", Unit.MONEY),
        ("real_p5", "reale, 5° percentile", Unit.MONEY),
        ("difference_p95", "differenza, 95° percentile", Unit.MONEY),
        ("P25", "25° percentile", Unit.MONEY),
        ("inside_80", "Dentro la banda del 80 %", Unit.BOOL),
        ("bin_3", "Decimo 3", Unit.COUNT),
        ("weight_euro_cash", "Peso: Liquidità in euro", Unit.PERCENT),
        ("weight_my_fund", "Peso: my_fund", Unit.PERCENT),
        ("value_EUR", "Valore (EUR)", Unit.MONEY),
    ],
)
def test_rules_for_named_columns(column: str, it: str, unit: Unit) -> None:
    label = column_label("any_kind", "any_table", column)
    assert label is not None
    assert (label.it, label.unit) == (it, unit)


@pytest.mark.parametrize(
    ("column", "en", "it"),
    [
        ("after_0_days", "Today", "Oggi"),
        ("after_30_days", "After 30 days", "Dopo 30 giorni"),
        ("volatility_plus_5", "Volatility +5 points", "Volatilità +5 punti"),
        ("volatility_minus_2.5", "Volatility \N{MINUS SIGN}2.5 points",
         "Volatilità \N{MINUS SIGN}2,5 punti"),
        ("volatility_unchanged", "Volatility as it is", "Volatilità com'è"),
    ],
)  # fmt: skip
def test_the_columns_of_the_what_if_tables(column: str, en: str, it: str) -> None:
    label = column_label("options_lab", "what_if_time", column)
    assert label is not None
    assert (label.en, label.it, label.unit) == (en, it, Unit.MONEY)


def test_a_strategy_s_name_is_only_a_name() -> None:
    label = column_label("backtest_lab", "net_values", "volatility")
    assert label is not None
    assert (label.it, label.unit) == ("volatility", Unit.MONEY)
    dates = column_label("backtest_lab", "net_values", "date")
    assert dates is not None
    assert dates.it == "Data"
    assert format_value("lookback", Unit.SETTING, "it") == "Mesi guardati indietro"
    assert format_value("execution_lag", Unit.SETTING, "en") == "Months of delay"
    assert format_value("other", Unit.SETTING, "en") == "other"


def test_undeclared_things_are_none() -> None:
    assert column_label("future_lab", "candidates", "mystery") is None
    assert column_label("nope", "nope", "mystery") is None
    assert table_title("nope", "nope", "it") is None
    assert table_title("future_lab", "candidates", "it") == "Esiti dei candidati"
    assert table_title("future_lab", "candidates", "en") == "Candidates' outcomes"
    assert scalar_label("mystery") is None


def test_scalars() -> None:
    assert scalar_label("net_annualised_return").unit is Unit.PERCENT  # type: ignore[union-attr]
    goal = scalar_label("balanced_p_goal")
    assert goal is not None
    assert goal.it == "Balanced: probabilità dell'obiettivo"
    assert goal.unit is Unit.PERCENT
    assert scalar_label("growth_p_depleted").en == "Growth: chance of running out"  # type: ignore[union-attr]
    hypothesis = scalar_label("H2_low_supported")
    assert hypothesis is not None
    assert (hypothesis.it, hypothesis.unit) == ("H2 confermata (low)", Unit.BOOL)


def test_every_label_has_both_languages() -> None:
    for name, label in {**COMMON, **SCALARS}.items():
        assert bool(label.en) == bool(label.it) == bool(name.strip() and name != "Unnamed: 0"), name
        assert bool(label.help_en) == bool(label.help_it), name
    for key, spec in TABLES.items():
        assert spec.en, key
        assert spec.it, key
        for column, label in spec.columns.items():
            assert label.en, (key, column)
            assert label.it, (key, column)


def test_every_kind_has_short_notes_in_both_languages() -> None:
    for kind in KINDS:
        it, en = kind_notes(kind, "it"), kind_notes(kind, "en")
        assert len(it) == len(en) >= 2, kind  # at least one point and the not-advice line
        assert it[-1] == ADVICE_NOTE.it
        assert en[-1] == ADVICE_NOTE.en
        assert all(it)
        assert all(en)
    assert kind_notes("unknown", "it") == (ADVICE_NOTE.it,)
    assert kind_notes("future_lab", "it")[0] == (
        "Una distribuzione sotto le ipotesi dichiarate, non una previsione."
    )

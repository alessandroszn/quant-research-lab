"""The Lab's comparison as cards (design note 14.6b, step R7).

Every expected card below is read by hand from the comparison rows built here.
"""

from __future__ import annotations

import math

import pandas as pd

from qrlab.experiments.guided import block_facts
from qrlab.experiments.lab_cards import CardValue, LabCard, lab_questions
from qrlab.experiments.lab_projects import candidate_totals
from qrlab.experiments.labels import Unit

IS, OOS, DESC, NOW = "in_sample", "out_of_sample", "descriptive", "current"
COLUMNS = ("candidate", "analysis", "measure", "row", "value", "tag", "status", "run", "file")


def _frame(*rows: tuple[str, str, str, str, float, str, str]) -> pd.DataFrame:
    return pd.DataFrame([(*r, "run", "file") for r in rows], columns=list(COLUMNS))


def test_cards_by_question() -> None:
    comparison = _frame(
        ("balanced", "history", "annualised_return", "ledger=net_nominal", 0.05, IS, NOW),
        ("balanced", "history", "annualised_return", "ledger=net_real", 0.03, IS, NOW),
        ("balanced", "history", "max_drawdown", "ledger=net_real", -0.2, IS, NOW),
        ("balanced", "history", "worst", "horizon_years=1", -0.1, IS, NOW),
        ("balanced", "future", "real_p50", "", 180000.0, "descriptive", "stale"),
        ("balanced", "future", "p_goal", "", 0.5, "descriptive", "stale"),
        ("growth", "future", "real_p50", "", 210000.0, "descriptive", "stale"),
        ("growth", "future", "p_goal", "", 0.54, "descriptive", "stale"),
        ("balanced", "check", "observed", "method=estimated, horizon_years=1, band=80", 0.8,
         OOS, NOW),
        ("balanced", "check", "observed", "method=estimated, horizon_years=1, band=90", 0.944,
         OOS, NOW),
        ("balanced", "check", "nominal", "method=estimated, horizon_years=1, band=90", 0.9,
         OOS, NOW),
        ("balanced", "shocks", "nominal_return", "shock=equities_down", -0.18, DESC, NOW),
        ("balanced", "shocks", "nominal_return", "shock=all_together", -0.295, DESC, NOW),
        ("balanced", "shocks", "real_return", "shock=all_together", -0.35, DESC, NOW),
        ("growth", "construction", "annual_volatility", "", 0.12, IS, NOW),
        ("growth", "construction", "effective_bets", "", 1.4, IS, NOW),
        ("growth", "construction", "es_per_period", "", 0.05, IS, NOW),
    )  # fmt: skip
    questions = lab_questions(comparison, real=True)
    assert [q.analysis for q in questions] == [
        "history",
        "future",
        "check",
        "shocks",
        "construction",
    ]
    history, future, check, shocks, construction = questions
    assert history.text("it") == "Come sarebbero andati nel passato?"
    assert history.cards == (
        LabCard("balanced", "current", (
            CardValue("Net annualised return, after inflation",
                      "Rendimento annualizzato netto, al netto dell'inflazione", 0.03, Unit.PERCENT,
                      "in_sample"),
            CardValue("Deepest fall", "Caduta massima", -0.2, Unit.PERCENT, "in_sample"),
        )),
    )  # fmt: skip
    assert [(c.candidate, c.status, [v.value for v in c.numbers]) for c in future.cards] == [
        ("balanced", "stale", [0.5, 180000.0]),  # the project changed since: said on the card
        ("growth", "stale", [0.54, 210000.0]),
    ]
    assert future.cards[0].numbers[1].unit is Unit.MONEY
    assert [(v.text("en"), v.value) for v in check.cards[0].numbers] == [
        ("90% band held, estimated, 1-year horizon", 0.944),  # the 90 % band, observed only
    ]
    assert [(v.text("it"), v.value) for v in shocks.cards[0].numbers] == [
        ("Shock peggiore: all_together", -0.295),  # the lowest nominal return, its own cell
    ]
    assert [v.value for v in construction.cards[0].numbers] == [0.12, 1.4]


def test_nominal_projects_failures_and_missing_rows() -> None:
    comparison = _frame(
        ("balanced", "history", "annualised_return", "ledger=net_nominal", 0.05, IS, NOW),
        ("balanced", "history", "annualised_return", "ledger=net_real", 0.03, IS, NOW),
        ("cautious", "history", "", "", math.nan, "", "failed"),
        ("balanced", "shocks", "", "", math.nan, "", "not run"),
        ("balanced", "check", "observed", "method=x, horizon_years=1, band=wide", 0.9, "t", NOW),
        ("balanced", "construction", "annual_volatility", "", math.nan, IS, NOW),
    )  # fmt: skip
    history, check, shocks, construction = lab_questions(comparison, real=False)
    assert history.cards[0].numbers[0].en == "Net annualised return"
    assert history.cards[0].numbers[0].value == 0.05  # nominal terms for a nominal project
    assert history.cards[1] == LabCard("cautious", "failed", ())
    assert shocks.cards == (LabCard("balanced", "not run", ()),)
    assert check.cards[0].numbers == ()  # a band that is not a number is left out
    assert construction.cards[0].numbers == ()  # a missing value is not shown
    assert lab_questions(_frame(), real=True) == []


def test_a_card_shows_its_least_favourable_status() -> None:
    comparison = _frame(
        ("a", "future", "p_goal", "", 0.5, DESC, NOW),
        ("a", "future", "real_p50", "", 1.0, "descriptive", "stale"),
    )
    (future,) = lab_questions(comparison, real=True)
    assert future.cards[0].status == "stale"


# ------------------------------------------------------------------------------ the helpers
def test_block_facts() -> None:
    facts = {f.id: f for f in block_facts()}
    world = facts["developed_equity"]
    assert (world.asset_class, world.currency) == ("equity", "USD")
    assert world.first_month == "1990-07"
    assert world.name("it") != world.name("en")


def test_candidate_totals() -> None:
    blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]
    totals = candidate_totals(
        {
            "balanced": {"developed_equity": 0.6, "euro_gov_10y": 0.4},
            "short": {"developed_equity": 0.6, "euro_gov_10y": 0.3},
            "stray": {"developed_equity": 0.6, "gold": 0.4},
            "typed": {"developed_equity": "lots"},
            "negative": {"developed_equity": 1.2, "euro_cash": -0.2},
        },
        blocks,
    )
    assert totals["balanced"] == (1.0, "")
    assert totals["short"][0] is not None
    assert math.isclose(totals["short"][0], 0.9)
    assert totals["short"][1].startswith("weights must add up to 1")
    assert totals["stray"][1] == "weights for blocks not chosen: ['gold']"
    assert totals["typed"][0] is None
    assert totals["negative"][1].startswith("weights must be finite and not negative")

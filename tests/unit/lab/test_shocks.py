"""What-if shocks on building blocks, checked against numbers worked out by hand (note 14.5a)."""

from __future__ import annotations

import dataclasses
import math

import pandas as pd
import pytest

from qrlab.blocks import block
from qrlab.core.errors import ValidationError
from qrlab.lab import (
    BlockFacts,
    FundFacts,
    Shock,
    block_facts,
    shock_candidate,
    shocked_returns,
)

EQUITY = BlockFacts("eq", "equity", "USD", None)
TEN = BlockFacts("ten", "government_bond", "EUR", 10.0)
TWO = BlockFacts("two", "government_bond", "EUR", 2.0)
JST = BlockFacts("jst", "government_bond", "EUR", None)
CASH = BlockFacts("cash", "cash", "EUR", None)
BLOCKS = (EQUITY, TEN, TWO, JST, CASH)


def test_block_facts_from_the_catalogue() -> None:
    assert block_facts(block("euro_gov_10y")) == BlockFacts(
        "euro_gov_10y", "government_bond", "EUR", 10.0
    )
    assert block_facts(block("german_gov_2y")).maturity == 2.0
    assert block_facts(block("developed_equity")) == BlockFacts(
        "developed_equity", "equity", "USD", None
    )
    assert block_facts(block("jst_bonds_deu")).maturity is None  # a published index
    # A block named like a model but not built as one has no known maturity.
    published = dataclasses.replace(block("euro_gov_10y"), construction="published")
    assert block_facts(published).maturity is None


def test_a_ten_year_zero_under_200_bp() -> None:
    # By hand: exp(-0.02 * 10) - 1 = exp(-0.2) - 1 = -0.181269...; two years: exp(-0.04) - 1.
    table = shocked_returns(Shock("up", rates_bp=200), BLOCKS, "EUR")
    assert table.loc["ten", "return"] == pytest.approx(-0.1812692469, abs=1e-10)
    assert table.loc["two", "return"] == pytest.approx(-0.0392105608, abs=1e-10)
    assert list(table.loc[["ten", "two"], "rules"]) == ["rates", "rates"]
    # The JST bond has no maturity: untouched, listed as unshocked, and the note says why.
    assert table.loc["jst", "return"] == 0.0
    assert not table.loc["jst", "shocked"]
    assert table.loc["jst", "note"] == "rates not applied: the block's maturity is not known"
    # Equity and cash are untouched by a rate shock, without a note.
    assert table.loc[["eq", "cash"], "shocked"].tolist() == [False, False]
    assert table.loc[["eq", "cash"], "note"].tolist() == ["", ""]
    # Rates down by 100 bp: exp(0.01 * 10) - 1 = 0.105171...
    down = shocked_returns(Shock("down", rates_bp=-100), (TEN,), "EUR")
    assert down.loc["ten", "return"] == pytest.approx(0.1051709181, abs=1e-10)


def test_a_dollar_block_under_equities_and_the_dollar_together() -> None:
    # By hand: (1 - 0.30)(1 - 0.10) - 1 = 0.63 - 1 = -0.37.
    shock = Shock("both", equity=-0.30, currencies={"USD": -0.10})
    table = shocked_returns(shock, BLOCKS, "EUR")
    assert table.loc["eq", "return"] == pytest.approx(-0.37, abs=1e-12)
    assert table.loc["eq", "rules"] == "equity, currency"
    # The euro blocks are not in dollars: the dollar's move leaves them alone.
    assert table.loc[["ten", "two", "jst", "cash"], "return"].tolist() == [0.0] * 4
    # In dollars, the same equity block is not foreign: only the equity rule applies.
    alone = shocked_returns(Shock("eq", equity=-0.30), (EQUITY,), "USD")
    assert alone.loc["eq", "return"] == pytest.approx(-0.30)
    assert alone.loc["eq", "rules"] == "equity"


def test_a_currency_move_alone_and_on_a_bond() -> None:
    usd_bond = BlockFacts("ust", "government_bond", "USD", 10.0)
    shock = Shock("mix", rates_bp=100, currencies={"USD": 0.05})
    table = shocked_returns(shock, (usd_bond, EQUITY), "EUR")
    # By hand: (1 + exp(-0.1) - 1)(1.05) - 1 = 1.05 * 0.904837... - 1 = -0.0499207...
    assert table.loc["ust", "return"] == pytest.approx(1.05 * math.exp(-0.1) - 1.0, abs=1e-12)
    assert table.loc["ust", "rules"] == "rates, currency"
    assert table.loc["eq", "return"] == pytest.approx(0.05)
    assert table.loc["eq", "rules"] == "currency"


def test_a_block_override_wins_over_every_rule() -> None:
    shock = Shock("named", equity=-0.30, currencies={"USD": -0.10}, blocks={"eq": -0.05})
    table = shocked_returns(shock, BLOCKS, "EUR")
    # The named return is in the portfolio's currency: no equity rule, no currency move.
    assert table.loc["eq", "return"] == -0.05
    assert table.loc["eq", "rules"] == "block"
    assert shocked_returns(Shock("j", blocks={"jst": -0.12}), BLOCKS, "EUR").loc[
        "jst", "return"
    ] == pytest.approx(-0.12)


def test_contributions_add_up_and_the_real_result() -> None:
    shock = Shock("all", equity=-0.30, rates_bp=200, currencies={"USD": -0.10}, inflation=0.08)
    table = shocked_returns(shock, BLOCKS, "EUR")
    weights = pd.Series({"eq": 0.6, "ten": 0.4})
    nominal, real, contributions = shock_candidate(weights, table, shock.inflation)
    # By hand: 0.6 * -0.37 + 0.4 * (exp(-0.2) - 1) = -0.222 - 0.0725077 = -0.2945077.
    assert nominal == pytest.approx(-0.2945076988, abs=1e-10)
    assert contributions.sum() == pytest.approx(nominal, abs=1e-15)
    # Every chosen block has a contribution; those the candidate does not hold give zero.
    assert list(contributions.index) == ["eq", "ten", "two", "jst", "cash"]
    assert contributions[["two", "jst", "cash"]].tolist() == [0.0, 0.0, 0.0]
    # Real under 8 %: (1 - 0.2945077) / 1.08 - 1 = -0.3467664.
    assert real == pytest.approx(-0.3467663877, abs=1e-10)


def test_inflation_alone_moves_only_the_real_result() -> None:
    shock = Shock("prices", inflation=0.08)
    table = shocked_returns(shock, BLOCKS, "EUR")
    assert not table["shocked"].any()  # every block listed as unshocked
    nominal, real, _ = shock_candidate(pd.Series({"cash": 1.0}), table, shock.inflation)
    assert nominal == 0.0
    assert real == pytest.approx(1 / 1.08 - 1)  # -0.0740741


def test_no_inflation_leaves_the_real_result_empty() -> None:
    table = shocked_returns(Shock("eq", equity=-0.1), BLOCKS, "EUR")
    nominal, real, _ = shock_candidate(pd.Series({"eq": 1.0}), table, None)
    assert nominal == pytest.approx(-0.1)
    assert math.isnan(real)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({}, "set at least one rule"),
        ({"equity": -1.0}, "equity must be above -100 %"),
        ({"equity": math.nan}, "equity must be above -100 %"),
        ({"inflation": -1.5}, "inflation must be above -100 %"),
        ({"currencies": {"USD": -1.0}}, "currency USD must be above -100 %"),
        ({"blocks": {"eq": -2.0}}, "block eq must be above -100 %"),
        ({"rates_bp": math.inf}, "rates_bp must be a finite number"),
    ],
)
def test_shocks_that_are_refused(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Shock("bad", **kwargs)  # type: ignore[arg-type]


def test_shocks_that_do_not_fit_the_blocks() -> None:
    with pytest.raises(ValidationError, match=r"blocks not chosen \['nope'\]"):
        shocked_returns(Shock("s", blocks={"nope": 0.1}), BLOCKS, "EUR")
    with pytest.raises(ValidationError, match=r"no block is published in \['GBP'\]"):
        shocked_returns(Shock("s", currencies={"GBP": 0.1}), BLOCKS, "EUR")
    # The portfolio's own currency cannot move against itself.
    with pytest.raises(ValidationError, match=r"no block is published in \['EUR'\]"):
        shocked_returns(Shock("s", currencies={"EUR": 0.1}), BLOCKS, "EUR")
    # A rate shock so large that the bond would lose everything, in floating point.
    with pytest.raises(ValidationError, match="ten would lose 100 % or more"):
        shocked_returns(Shock("s", rates_bp=1e6), (TEN,), "EUR")


def test_rates_on_a_run_without_a_bond_model() -> None:
    table = shocked_returns(Shock("up", rates_bp=200), (EQUITY, JST, CASH), "EUR")
    assert not table["shocked"].any()
    assert table.index.name == "block"


@pytest.mark.parametrize(
    ("block_id", "currency", "years"),
    [
        ("us_gov_10y", "USD", 10.0),
        ("uk_gov_5y", "GBP", 5.0),
        ("swiss_gov_2y", "CHF", 2.0),
        ("belgium_gov_20y", "EUR", 20.0),
        ("japan_gov_10y", "JPY", 10.0),
    ],  # 22.4
)
def test_the_22_2_bond_models_have_their_maturity(
    block_id: str, currency: str, years: float
) -> None:
    # Regression (note 22.5): the pattern knew only the euro and German models, so the US, UK
    # and Swiss zero-coupon models of 22.2 were listed as unshocked by a rate move.
    assert block_facts(block(block_id)) == BlockFacts(block_id, "government_bond", currency, years)


def test_a_us_ten_year_model_under_100_bp() -> None:
    # By hand (note 22.5): exp(-0.01 * 10) - 1 = -0.0951625820, in dollars.
    facts = (block_facts(block("us_gov_10y")),)
    table = shocked_returns(Shock("up", rates_bp=100), facts, "USD")
    assert table.loc["us_gov_10y", "return"] == pytest.approx(-0.0951625820, abs=1e-10)
    assert table.loc["us_gov_10y", "rules"] == "rates"


def test_a_real_rate_bond_is_listed_with_its_reason() -> None:
    # A nominal move is not a real-rate move: TIPS stay at zero, unshocked, with a note.
    facts = (block_facts(block("us_tips_10y")),)
    table = shocked_returns(Shock("up", rates_bp=100), facts, "USD")
    assert table.loc["us_tips_10y", "return"] == 0.0
    assert not table.loc["us_tips_10y", "shocked"]
    assert table.loc["us_tips_10y", "note"] == (
        "rates not applied: a nominal rate move is not a real-rate move"
    )


# A fund shocked through its blocks (design note 22.5) --------------------------------------

DEV = BlockFacts("developed_equity", "equity", "USD", None)
EURO10 = BlockFacts("euro_gov_10y", "government_bond", "EUR", 10.0)
BALANCED = FundFacts("balanced", {"developed_equity": 0.6, "euro_gov_10y": 0.4}, (DEV, EURO10))
BARE = FundFacts("bare", None, ())


def test_a_fund_through_its_blocks_by_hand() -> None:
    # Note 22.5: developed_equity (1 - 0.20)(1 - 0.10) - 1 = -0.28; euro_gov_10y
    # exp(-0.01 * 10) - 1 = -0.0951625820; balanced 0.6 * -0.28 + 0.4 * -0.0951625820.
    shock = Shock("all", equity=-0.20, rates_bp=100, currencies={"USD": -0.10})
    table = shocked_returns(shock, (), "EUR", funds=(BALANCED,))
    assert table.loc["balanced", "return"] == pytest.approx(-0.2060650328, abs=1e-10)
    assert table.loc["balanced", "rules"] == "through its blocks: equity, rates, currency"
    assert table.loc["balanced", "shocked"]
    calm = shocked_returns(Shock("calm", equity=-0.20, rates_bp=100), (), "EUR", funds=(BALANCED,))
    assert calm.loc["balanced", "return"] == pytest.approx(-0.1580650328, abs=1e-10)
    assert calm.loc["balanced", "rules"] == "through its blocks: equity, rates"


def test_a_fund_is_its_blocks_mix_beside_the_blocks_themselves() -> None:
    shock = Shock("all", equity=-0.30, rates_bp=200, currencies={"USD": 0.05})
    table = shocked_returns(shock, (DEV, EURO10), "EUR", funds=(BALANCED,))
    dev = float(table.loc["developed_equity", "return"])  # type: ignore[arg-type]
    euro = float(table.loc["euro_gov_10y", "return"])  # type: ignore[arg-type]
    mix = 0.6 * dev + 0.4 * euro
    assert table.loc["balanced", "return"] == pytest.approx(mix, abs=1e-15)
    assert list(table.index) == ["developed_equity", "euro_gov_10y", "balanced"]


def test_a_typed_return_overrides_the_blocks_and_reaches_the_fund_through_them() -> None:
    own = shocked_returns(Shock("typed", blocks={"balanced": -0.5}), (), "EUR", funds=(BALANCED,))
    assert own.loc["balanced", "return"] == -0.5
    assert own.loc["balanced", "rules"] == "block"
    # A typed return for one of its blocks reaches it through that block: 0.6 * -0.4.
    held = Shock("typed", blocks={"developed_equity": -0.4})
    table = shocked_returns(held, (), "EUR", funds=(BALANCED,))
    assert table.loc["balanced", "return"] == pytest.approx(-0.24, abs=1e-15)
    assert table.loc["balanced", "rules"] == "through its blocks: block"


def test_a_currency_held_only_through_a_fund_is_allowed() -> None:
    table = shocked_returns(Shock("usd", currencies={"USD": -0.10}), (EURO10,), "EUR",
                            funds=(BALANCED,))  # fmt: skip
    assert table.loc["balanced", "return"] == pytest.approx(0.6 * -0.10, abs=1e-15)
    with pytest.raises(ValidationError, match="no block is published in"):
        shocked_returns(Shock("jpy", currencies={"JPY": -0.1}), (EURO10,), "EUR",
                        funds=(BALANCED,))  # fmt: skip


def test_a_fund_without_its_blocks_is_listed_as_unshocked() -> None:
    table = shocked_returns(Shock("down", equity=-0.3), (), "EUR", funds=(BARE,))
    assert table.loc["bare", "return"] == 0.0
    assert not table.loc["bare", "shocked"]
    assert table.loc["bare", "note"] == (
        "not shocked: without against, only a typed or a propagated move reaches an own series"
    )


def test_a_fund_through_unshocked_blocks_keeps_their_notes() -> None:
    jst = FundFacts("old", {"jst": 1.0}, (JST,))
    table = shocked_returns(Shock("up", rates_bp=100), (), "EUR", funds=(jst,))
    assert not table.loc["old", "shocked"]
    assert table.loc["old", "note"] == ("jst: rates not applied: the block's maturity is not known")


def test_a_fund_and_a_block_cannot_share_a_name() -> None:
    clash = FundFacts("developed_equity", {"euro_gov_10y": 1.0}, (EURO10,))
    with pytest.raises(ValidationError, match="named like a block"):
        shocked_returns(Shock("down", equity=-0.3), (DEV,), "EUR", funds=(clash,))


def test_a_funds_facts_must_be_those_of_its_blocks() -> None:
    with pytest.raises(ValidationError, match="the blocks it holds"):
        FundFacts("bad", {"developed_equity": 1.0}, (EURO10,))


def test_a_company_bond_falls_with_the_rates_and_keeps_its_spread() -> None:
    """Design note 22.16: ten years under +200 bp, exp(-0.02 * 10) - 1 = -0.1812692469."""
    item = block_facts(block("us_corp_10y"))
    assert item == BlockFacts("us_corp_10y", "credit", "USD", 10.0)
    table = shocked_returns(Shock("up", rates_bp=200), (item,), "USD")
    assert table.loc["us_corp_10y", "return"] == pytest.approx(-0.1812692469, abs=1e-10)
    assert table.loc["us_corp_10y", "rules"] == "rates"
    assert "yield above government bonds is held" in str(table.loc["us_corp_10y", "note"])

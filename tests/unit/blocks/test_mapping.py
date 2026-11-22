"""Funds mapped to building blocks (design note 15.2): hand-calculated examples first."""

from __future__ import annotations

import math

import pytest

from qrlab.blocks import (
    UNMAPPED,
    BlockMapping,
    block_weights,
    cash_left_out,
    fund_left_out,
    fund_ter,
    parse_block_mapping,
    suggest_blocks,
)
from qrlab.core.errors import ValidationError

A = "IE0000000012"  # an All-World fund in EUR
B = "US0000001000"  # a US equity fund in USD

MAPPING = {
    A: {"developed_equity": 0.9, "emerging_equity": 0.1},
    B: {"us_equity": 1.0},
    "cash": {"EUR": {"euro_cash": 1.0}},
}


# ------------------------------------------------------------------ the mapping file
def test_parse_reads_funds_and_cash() -> None:
    mapping = parse_block_mapping(MAPPING)
    assert mapping == BlockMapping(
        funds={A: {"developed_equity": 0.9, "emerging_equity": 0.1}, B: {"us_equity": 1.0}},
        cash={"EUR": {"euro_cash": 1.0}},
    )
    assert parse_block_mapping({}) == BlockMapping(funds={}, cash={})  # nothing mapped yet


def test_parse_takes_whole_numbers_as_shares() -> None:
    assert parse_block_mapping({B: {"us_equity": 1}}).funds == {B: {"us_equity": 1.0}}


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({A: {"developed_equity": 0.9, "emerging_equity": 0.2}}, "add up to 1.1"),
        ({A: {"world_equity": 1.0}}, "world_equity"),
        ({A: {"developed_equity": 0.0, "emerging_equity": 1.0}}, "in (0, 1]"),
        ({A: {"developed_equity": -0.1, "emerging_equity": 1.1}}, "in (0, 1]"),
        ({A: {"developed_equity": math.nan}}, "in (0, 1]"),
        ({A: {"developed_equity": True}}, "a number"),
        ({A: {"developed_equity": "1"}}, "a number"),
        ({A: {}}, "at least one block"),
        ({A: 1.0}, "a table"),
        ({"cash": {"EUR": {"euro_cash": 0.5}}}, "add up to 0.5"),
        ({"cash": {"eur": {"euro_cash": 1.0}}}, "currency code"),
        ({"cash": {"EUR": 1.0}}, "a table"),
        ({"cash": 1.0}, "a table"),
        ({"cash": {}}, "at least one currency"),
    ],
)
def test_parse_refuses(raw: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message.replace("(", r"\(").replace("]", r"\]")):
        parse_block_mapping(raw)


def test_parse_accepts_shares_within_the_tolerance() -> None:
    third = 1.0 / 3.0
    raw = {A: {"developed_equity": third, "emerging_equity": third, "us_equity": third}}
    assert set(parse_block_mapping(raw).funds[A]) == {
        "developed_equity", "emerging_equity", "us_equity",
    }  # fmt: skip


# ------------------------------------------------------------------ the block weights
def test_hand_example_weights() -> None:
    """Note 15.2, example 1: 6 000 EUR of A, 1 000 EUR of B (1 100 USD at 1.10), 3 000 EUR cash."""
    result = block_weights({A: 6000.0, B: 1000.0}, {"EUR": 3000.0}, parse_block_mapping(MAPPING))
    assert result.total == 10000.0
    assert result.weights.to_dict() == pytest.approx(
        {
            "us_equity": 0.10,
            "developed_equity": 0.54,
            "emerging_equity": 0.06,
            "euro_cash": 0.30,
            UNMAPPED: 0.0,
        },
        abs=1e-15,
    )
    assert list(result.weights.index) == [  # catalogue order, then what is not mapped
        "us_equity", "developed_equity", "emerging_equity", "euro_cash", UNMAPPED,
    ]  # fmt: skip
    assert math.fsum(result.weights) == pytest.approx(1.0, abs=1e-15)
    assert result.mapped_share == pytest.approx(1.0, abs=1e-15)
    rows = result.rows
    assert list(rows.columns) == ["holding", "kind", "value", "weight", "block", "share",
                                  "block_weight"]  # fmt: skip
    assert rows[["holding", "kind", "block"]].to_numpy().tolist() == [
        [A, "fund", "developed_equity"],
        [A, "fund", "emerging_equity"],
        [B, "fund", "us_equity"],
        ["EUR", "cash", "euro_cash"],
    ]
    assert rows["block_weight"].tolist() == pytest.approx([0.54, 0.06, 0.10, 0.30], abs=1e-15)
    assert rows["value"].tolist() == [6000.0, 6000.0, 1000.0, 3000.0]
    assert result.unmapped.empty
    assert list(result.unmapped.columns) == ["holding", "kind", "status", "value", "weight"]


def test_hand_example_unmapped() -> None:
    """Note 15.2, example 2: without B's mapping, 0.10 is unmapped and still in the rows."""
    raw = {k: v for k, v in MAPPING.items() if k != B}
    result = block_weights({A: 6000.0, B: 1000.0}, {"EUR": 3000.0}, parse_block_mapping(raw))
    assert result.weights[UNMAPPED] == pytest.approx(0.10, abs=1e-15)
    assert "us_equity" not in result.weights.index
    assert math.fsum(result.weights) == pytest.approx(1.0, abs=1e-15)
    assert result.mapped_share == pytest.approx(0.90, abs=1e-15)
    assert result.unmapped.to_numpy().tolist() == [[B, "fund", "not_mapped", 1000.0, 0.1]]


def test_mapped_but_not_held_is_listed() -> None:
    """A fund in the mapping file but not held on the date is listed, with no value."""
    result = block_weights({A: 6000.0}, {"EUR": 4000.0}, parse_block_mapping(MAPPING))
    assert result.unmapped.to_numpy().tolist() == [[B, "fund", "not_held", 0.0, 0.0]]
    assert result.mapped_share == 1.0


def test_unmapped_cash_and_zero_values() -> None:
    """USD cash with no mapping is unmapped; a holding worth exactly zero is not held."""
    result = block_weights(
        {A: 5000.0, B: 0.0}, {"EUR": 3000.0, "USD": 2000.0}, parse_block_mapping({
            A: {"developed_equity": 1.0}, "cash": {"EUR": {"euro_cash": 1.0}},
        }),
    )  # fmt: skip
    assert result.unmapped.to_numpy().tolist() == [["USD", "cash", "not_mapped", 2000.0, 0.2]]
    assert result.weights.to_dict() == pytest.approx(
        {"developed_equity": 0.5, "euro_cash": 0.3, UNMAPPED: 0.2}
    )


def test_negative_cash_gives_a_negative_weight() -> None:
    """An overdraft is a negative weight, shown as it is (the candidate refuses it, 15.2b)."""
    result = block_weights({A: 11000.0}, {"EUR": -1000.0}, parse_block_mapping(MAPPING))
    assert result.weights["euro_cash"] == pytest.approx(-0.1)
    assert result.weights["developed_equity"] == pytest.approx(0.99)


@pytest.mark.parametrize(
    ("funds", "cash"), [({}, {}), ({A: 1000.0}, {"EUR": -1000.0}), ({A: -5.0}, {})]
)
def test_weights_refuse_a_total_that_is_not_positive(
    funds: dict[str, float], cash: dict[str, float]
) -> None:
    with pytest.raises(ValidationError, match="total value"):
        block_weights(funds, cash, parse_block_mapping(MAPPING))


def test_weights_do_not_mutate_their_inputs() -> None:
    funds, cash = {A: 6000.0, B: 1000.0}, {"EUR": 3000.0}
    block_weights(funds, cash, parse_block_mapping(MAPPING))
    assert funds == {A: 6000.0, B: 1000.0}
    assert cash == {"EUR": 3000.0}


# ------------------------------------------------------------------ the TER
def test_hand_example_ter() -> None:
    """Note 15.2, example 3: (6 000 x 0.0020 + 1 000 x 0.0010) / 10 000 = 0.0013."""
    assert fund_ter({A: 6000.0, B: 1000.0}, {A: 0.0020, B: 0.0010}, 10000.0) == pytest.approx(
        0.0013, abs=1e-18
    )
    # A holding with no TER entry (a stock, cash) counts at zero; an unknown TER gives none.
    assert fund_ter({A: 6000.0, "XS": 1000.0}, {A: 0.0020}, 10000.0) == pytest.approx(0.0012)
    assert fund_ter({A: 6000.0, B: 1000.0}, {A: 0.0020, B: None}, 10000.0) is None


# ------------------------------------------------------------------ the suggestions
@pytest.mark.parametrize(
    ("asset_class", "benchmark", "currency", "blocks", "pick_one"),
    [
        ("equity", "FTSE All-World", "USD", ("developed_equity", "emerging_equity"), False),
        ("equity", "MSCI ACWI IMI", "USD", ("developed_equity", "emerging_equity"), False),
        ("equity", "MSCI All Country World", "EUR", ("developed_equity", "emerging_equity"),
         False),
        ("equity", "MSCI World", "USD", ("developed_equity",), False),
        ("equity", "FTSE Developed", "USD", ("developed_equity",), False),
        ("equity", "MSCI Emerging Markets", "USD", ("emerging_equity",), False),
        ("equity", "MSCI Europe", "EUR", ("europe_equity",), False),
        ("equity", "STOXX Europe 600", "EUR", ("europe_equity",), False),
        ("equity", "S&P 500", "USD", ("us_equity",), False),
        ("equity", "MSCI USA", "USD", ("us_equity",), False),
        ("equity", "Example US Index", "USD", ("us_equity",), False),
        ("money_market", None, "EUR", ("euro_cash",), False),
        ("cash", "anything", "EUR", ("euro_cash",), False),
        ("fixed_income", "Bloomberg Euro Treasury", "EUR",
         ("euro_gov_2y", "euro_gov_5y", "euro_gov_10y", "euro_gov_20y"), True),
        ("fixed_income", "ICE Eurozone Government Bond", "EUR",
         ("euro_gov_2y", "euro_gov_5y", "euro_gov_10y", "euro_gov_20y"), True),
    ],
)  # fmt: skip
def test_suggestions(
    asset_class: str, benchmark: str | None, currency: str, blocks: tuple[str, ...], pick_one: bool
) -> None:
    suggestion = suggest_blocks(asset_class, benchmark, currency)
    assert suggestion.blocks == blocks
    assert suggestion.pick_one is pick_one
    assert suggestion.reason


@pytest.mark.parametrize(
    ("asset_class", "benchmark", "currency", "reason"),
    [
        ("commodity", "Gold", "USD", "no rule"),
        ("equity", "MSCI World ex USA", "USD", "ex"),
        ("equity", "MSCI World Small Cap", "USD", "tilt"),
        ("equity", "MSCI World Value", "USD", "tilt"),
        ("equity", None, "USD", "no benchmark"),
        ("money_market", None, "USD", "no rule"),
        ("fixed_income", "Bloomberg Euro Aggregate", "EUR", "no rule"),
        ("fixed_income", "US Treasury 7-10", "USD", "no rule"),
    ],
)
def test_no_suggestion(asset_class: str, benchmark: str | None, currency: str, reason: str) -> None:
    suggestion = suggest_blocks(asset_class, benchmark, currency)
    assert suggestion.blocks == ()
    assert reason in suggestion.reason
    assert suggestion.text == "none"
    assert suggestion.agrees({"developed_equity": 1.0}) is None


def test_the_suggestion_never_gives_a_split_or_a_maturity() -> None:
    pair = suggest_blocks("equity", "FTSE All-World", "USD")
    assert "factsheet" in pair.text
    assert "factsheet" in pair.reason
    assert pair.agrees({"developed_equity": 0.9, "emerging_equity": 0.1}) is True
    assert pair.agrees({"developed_equity": 1.0}) is False
    bonds = suggest_blocks("fixed_income", "Bloomberg Euro Treasury", "EUR")
    assert "duration" in bonds.reason
    assert bonds.agrees({"euro_gov_10y": 1.0}) is True
    assert bonds.agrees({"euro_gov_5y": 0.5, "euro_gov_10y": 0.5}) is True  # a ladder
    assert bonds.agrees({"euro_cash": 1.0}) is False
    single = suggest_blocks("equity", "MSCI World", "USD")
    assert single.text == "developed_equity"
    assert single.agrees({"developed_equity": 1.0}) is True
    assert single.agrees({"developed_equity": 0.5, "us_equity": 0.5}) is False


# ------------------------------------------------------------------ what a block leaves out
def test_left_out_for_an_accumulating_unhedged_etf() -> None:
    items = fund_left_out(
        instrument_type="etf", ter=0.0020, hedged_to=None, distribution="accumulating",
        benchmark="FTSE All-World", blocks=["developed_equity", "emerging_equity"],
    )  # fmt: skip
    assert [item for item, _ in items] == ["costs", "tracking", "index", "index"]
    assert items[0][1] == "TER 0.20 % a year; the blocks have no fund costs"
    assert "developed_equity" in items[2][1]
    assert "FTSE All-World" in items[2][1]


def test_left_out_for_a_hedged_distributing_fund_with_no_ter() -> None:
    items = dict(
        fund_left_out(
            instrument_type="fund", ter=None, hedged_to="EUR", distribution="distributing",
            benchmark=None, blocks=["us_equity"],
        )
    )  # fmt: skip
    assert set(items) == {"costs", "hedging", "tracking", "index", "distributions"}
    assert "not in the instruments file" in items["costs"]
    assert "hedged to EUR" in items["hedging"]
    assert "not given" in items["index"]


def test_left_out_for_a_single_stock_and_an_unknown_instrument() -> None:
    stock = fund_left_out(
        instrument_type="stock", ter=None, hedged_to=None, distribution=None, benchmark=None,
        blocks=["us_equity"],
    )  # fmt: skip
    assert [item for item, _ in stock] == ["single_security"]
    unknown = fund_left_out(
        instrument_type=None, ter=None, hedged_to=None, distribution=None, benchmark=None,
        blocks=["us_equity"],
    )  # fmt: skip
    assert [item for item, _ in unknown] == ["master_data"]


def test_left_out_for_cash() -> None:
    assert cash_left_out("EUR", ["euro_cash"]) == []
    usd = cash_left_out("USD", ["euro_cash"])
    assert [item for item, _ in usd] == ["currency"]
    assert "USD cash" in usd[0][1]
    assert "EUR" in usd[0][1]
    equity = cash_left_out("EUR", ["developed_equity"])
    assert [item for item, _ in equity] == ["currency", "asset_class"]


def test_no_rule_for_an_equity_benchmark_of_no_region_in_the_catalogue() -> None:
    assert suggest_blocks("equity", "Nikkei 225", "JPY").blocks == ()


def test_nothing_left_out_for_a_cash_instrument() -> None:
    assert (
        fund_left_out(
            instrument_type="cash", ter=None, hedged_to=None, distribution=None, benchmark=None,
            blocks=["euro_cash"],
        )
        == []
    )  # fmt: skip

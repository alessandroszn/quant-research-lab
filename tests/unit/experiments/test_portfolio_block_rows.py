"""A portfolio folder's blocks file as rows of text, for the desktop app (design note 15.2b)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from qrlab.blocks import parse_block_mapping
from qrlab.core.errors import ValidationError
from qrlab.experiments.portfolios import (
    BLOCK_COLUMNS,
    BLOCKS_FILE,
    block_suggestions,
    check_block_rows,
    read_block_rows,
    write_block_rows,
)

WORLD = "IE0000000012"
ROWS = [
    {"holding": WORLD, "block": "developed_equity", "share": "0.9"},
    {"holding": WORLD, "block": "emerging_equity", "share": "0,1"},  # a decimal comma
    {"holding": "EUR", "block": "euro_cash", "share": "1"},
]


def test_rows_are_written_and_read_back(tmp_path: Path) -> None:
    assert BLOCK_COLUMNS == ("holding", "block", "share")
    assert read_block_rows(tmp_path) == []  # no file: no rows
    write_block_rows(tmp_path, ROWS)
    raw = tomllib.loads((tmp_path / BLOCKS_FILE).read_text(encoding="utf-8"))
    assert parse_block_mapping(raw).funds == {
        WORLD: {"developed_equity": 0.9, "emerging_equity": 0.1}
    }
    assert raw["cash"] == {"EUR": {"euro_cash": 1.0}}
    assert read_block_rows(tmp_path) == [
        {"holding": WORLD, "block": "developed_equity", "share": "0.9"},
        {"holding": WORLD, "block": "emerging_equity", "share": "0.1"},
        {"holding": "EUR", "block": "euro_cash", "share": "1.0"},
    ]


def test_no_rows_remove_the_file(tmp_path: Path) -> None:
    write_block_rows(tmp_path, ROWS)
    write_block_rows(tmp_path, [{"holding": " ", "block": "", "share": ""}])  # blank rows
    assert not (tmp_path / BLOCKS_FILE).exists()


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([{"holding": WORLD, "block": "developed_equity", "share": "0.9"}], "add up to 0.9"),
        ([{"holding": WORLD, "block": "developed_equity", "share": "ninety"}], "row 1: the share"),
        ([{"holding": WORLD, "block": "", "share": "1"}], "row 1: a block"),
        ([{"holding": "", "block": "euro_cash", "share": "1"}], "row 1: a fund's ISIN"),
        ([{"holding": "IE0000000013", "block": "developed_equity", "share": "1"}],
         "invalid ISIN"),
        ([{"holding": WORLD, "block": "developed_equity", "share": "0.5"},
          {"holding": WORLD, "block": "developed_equity", "share": "0.5"}],
         "to developed_equity twice"),
    ],
)  # fmt: skip
def test_rows_are_checked(rows: list[dict[str, str]], message: str, tmp_path: Path) -> None:
    problem = check_block_rows(rows)
    assert problem is not None
    assert message in problem
    with pytest.raises(ValidationError, match="blocks"):
        write_block_rows(tmp_path, rows)
    assert not (tmp_path / BLOCKS_FILE).exists()
    assert check_block_rows(ROWS) is None


def test_suggestions_from_the_instrument_rows() -> None:
    instruments = [
        {"isin": WORLD, "name": "World", "asset_class": "equity", "benchmark": "MSCI World",
         "currency": "USD", "hedged_to": "none"},
        {"isin": "IE0000000020", "name": "Hedged", "asset_class": "money_market",
         "benchmark": "unknown", "currency": "USD", "hedged_to": "EUR"},
    ]  # fmt: skip
    assert block_suggestions(instruments) == {
        WORLD: ("developed_equity", "the benchmark is of developed markets"),
        "IE0000000020": ("euro_cash", "money market or cash in euro"),  # exposed to EUR
    }

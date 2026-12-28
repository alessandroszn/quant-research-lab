"""Price files recognised by their layout, and two files of one fund joined (design note 22.20).

All content is synthetic. By hand, joining: the older file has 100 and 102 on Thursday and Friday
(17 and 18 December 2026), the newer one 102 and 101 on Friday and Monday 21. Joined: 100, 102,
101. With 51 for Friday in the newer file, after a split, nothing is joined.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.data import (
    ParseError,
    csv_mapping_of,
    join_prices,
    load_csv_mapping,
    price_layouts,
    price_mapping_text,
    read_stated,
    recognise_prices,
)
from qrlab.data.user_csv import StatedCell
from support.price_files import amundi_prices, euronext_prices, ishares_prices, vanguard_prices

ROOT = Path(__file__).parents[3]
MAPPINGS = ROOT / "configs" / "csv_mappings"
PACKAGED = ROOT / "src" / "qrlab" / "data" / "price_files"
FUND = "IE0000000020"
DAYS = {"2026-12-16": 99.5, "2026-12-17": 100.0, "2026-12-18": 102.25}


def _series(values: dict[str, float]) -> pd.Series:
    return pd.Series(list(values.values()), index=pd.DatetimeIndex(list(values)), dtype="float64")


# ------------------------------------------------------------------------------ the layouts
def test_the_packaged_layouts_are_the_repositorys_mappings() -> None:
    keys = [layout.key for layout in price_layouts()]
    assert keys == sorted(p.stem for p in PACKAGED.glob("*.toml"))
    for key in keys:
        assert (PACKAGED / f"{key}.toml").read_bytes() == (MAPPINGS / f"{key}.toml").read_bytes()
    assert {layout.source for layout in price_layouts()} == {
        "Amundi ETF", "Euronext (Borsa Italiana)", "Vanguard (Europe)", "iShares (BlackRock)",
    }  # fmt: skip


def test_no_layout_reads_reinvested_prices() -> None:
    """They are not prices one can pay, so they cannot value a portfolio."""
    kinds = {c.price_type.value for x in price_layouts() for c in x.mapping.columns.values()}
    assert kinds == {"price", "nav"}


@pytest.mark.parametrize(
    ("content", "key", "currency", "isin", "name"),
    [
        (euronext_prices(DAYS), "euronext_prices", "EUR", "", "TESTETFMI Historical price"),
        (amundi_prices(DAYS, isin=FUND), "amundi_nav", "EUR", FUND, "Example UCITS ETF Acc"),
        (amundi_prices(DAYS, isin=FUND, currency="JPY"), "amundi_nav", "JPY", FUND,
         "Example UCITS ETF Acc"),
        (amundi_prices(DAYS, isin=FUND, currency="USD", tab="Serie storica dei prezzi"),
         "amundi_etc_nav", "USD", FUND, "Example UCITS ETF Acc"),
        (ishares_prices(DAYS, isin=FUND), "ishares_nav", "USD", FUND, "Example World UCITS ETF"),
    ],
)  # fmt: skip
def test_each_file_is_recognised(
    content: bytes, key: str, currency: str, isin: str, name: str
) -> None:
    (found,) = recognise_prices(content)
    assert (found.layout.key, found.currency.code) == (key, currency)
    assert (found.isin, found.name) == (isin, name)
    pd.testing.assert_series_equal(found.prices, _series(DAYS), check_names=False, check_freq=False)


def test_vanguards_file_holds_two_currencies() -> None:
    euros = {"2026-12-17": 90.0, "2026-12-18": 91.5}  # listed a day after the fund began
    found = {f.currency.code: f for f in recognise_prices(vanguard_prices(euros, DAYS))}
    assert set(found) == {"EUR", "USD"}
    assert found["EUR"].prices.tolist() == [90.0, 91.5]
    assert found["USD"].prices.tolist() == [99.5, 100.0, 102.25]
    assert {f.name for f in found.values()} == {"Example World ETF"}


def test_a_file_no_layout_reads_says_why() -> None:
    with pytest.raises(ParseError, match=r"no known layout.*euronext_prices: "):
        recognise_prices(b"a,b\n1,2\n")
    with pytest.raises(ParseError, match="column 'Close' not found"):
        recognise_prices(euronext_prices(DAYS, close="Last"))
    with pytest.raises(ParseError, match="file has no rows"):
        recognise_prices(vanguard_prices({}, {}))


def test_a_column_without_a_price_is_not_recognised() -> None:
    (found,) = recognise_prices(vanguard_prices({}, DAYS))  # never listed in euros
    assert found.currency.code == "USD"


def test_two_layouts_of_one_currency_are_refused() -> None:
    (layout,) = (x for x in price_layouts() if x.key == "euronext_prices")
    with pytest.raises(ParseError, match="more than one layout: euronext_prices, euronext_prices"):
        recognise_prices(euronext_prices(DAYS), layouts=[layout, layout])


# ----------------------------------------------------------------------- what a file states
def test_the_mapping_written_for_a_fund_reads_its_file(tmp_path: Path) -> None:
    (found,) = recognise_prices(amundi_prices(DAYS, isin=FUND, currency="JPY"))
    text = price_mapping_text(found.layout, isin=FUND, currency=found.currency)
    path = tmp_path / "m.toml"
    path.write_text(text, encoding="utf-8")
    mapping = load_csv_mapping(path)
    assert mapping.currency == Currency("JPY")
    assert [c.instrument for c in mapping.columns.values()] == [FUND]
    assert mapping.source is found.layout.mapping.source


def test_a_file_in_another_currency_than_its_mapping_is_refused(tmp_path: Path) -> None:
    content = ishares_prices(DAYS, isin=FUND, currency="EUR")
    (layout,) = (x for x in price_layouts() if x.key == "ishares_nav")
    mapping = csv_mapping_of(tomllib.loads(layout.text), "m")
    assert read_stated(content, mapping, only=("isin",)) == {"isin": FUND}
    from qrlab.data.price_layouts import _in_memory
    from qrlab.data.user_csv import parse_price_csv

    with pytest.raises(ParseError, match="the file says its currency is EUR, the mapping USD"):
        parse_price_csv(content, _in_memory(content), mapping)


@pytest.mark.parametrize(
    ("states", "match"),
    [
        ({"ticker": {"row": 1}}, "unexpected keys"),
        ({"name": {"row": 1, "label": "x"}}, "either a label or a row"),
        ({"name": {}}, "either a label or a row"),
        ({"name": {"row": 0}}, "row must be an int from 1"),
        ({"name": {"cell": "A1"}}, "takes label or row"),
        ({"name": 4}, "takes label or row"),
    ],
)
def test_wrong_stated_cells(states: dict[str, object], match: str) -> None:
    raw = tomllib.loads((MAPPINGS / "euronext_prices.toml").read_text(encoding="utf-8"))
    with pytest.raises(ValidationError, match=match):
        csv_mapping_of({**raw, "states": states}, "m")


def test_a_csv_file_states_nothing() -> None:
    raw = tomllib.loads((MAPPINGS / "example_prices.toml").read_text(encoding="utf-8"))
    with pytest.raises(ValidationError, match="not for a CSV file"):
        csv_mapping_of({**raw, "states": {"name": {"row": 1}}}, "m")


@pytest.mark.parametrize("cell", [StatedCell(row=99), StatedCell(row=2, sheet="Sheet1"),
                                  StatedCell(label="ISIN")])  # fmt: skip
def test_a_stated_cell_that_is_not_there(cell: StatedCell) -> None:
    raw = tomllib.loads((MAPPINGS / "euronext_prices.toml").read_text(encoding="utf-8"))
    where = {k: v for k, v in vars(cell).items() if v is not None}
    mapping = csv_mapping_of({**raw, "states": {"isin": where}}, "m")
    content = euronext_prices(DAYS)
    if cell.row == 2:
        assert read_stated(content, mapping) == {"isin": "Date"}
    else:
        with pytest.raises(ParseError, match="does not state its isin"):
            read_stated(content, mapping)


# --------------------------------------------------------------------------------- joining
OLD = _series({"2026-12-17": 100.0, "2026-12-18": 102.0})
NEW = _series({"2026-12-18": 102.0, "2026-12-21": 101.0})


def test_a_newer_file_continues_the_older_by_hand() -> None:
    joined = join_prices([OLD, NEW])
    assert joined.tolist() == [100.0, 102.0, 101.0]
    assert [f"{d:%d}" for d in joined.index] == ["17", "18", "21"]
    pd.testing.assert_series_equal(join_prices([NEW, OLD]), joined)  # whatever the order
    pd.testing.assert_series_equal(join_prices([joined, NEW]), joined)  # one inside the other
    pd.testing.assert_series_equal(join_prices([OLD]), OLD)
    assert OLD.tolist() == [100.0, 102.0]  # not changed


def test_files_that_differ_or_do_not_meet_are_not_joined() -> None:
    split = _series({"2026-12-18": 51.0, "2026-12-21": 50.5})
    with pytest.raises(ValidationError, match="differ on 2026-12-18: 102 and 51"):
        join_prices([OLD, split])
    later = _series({"2026-12-21": 101.0})
    with pytest.raises(ValidationError, match="one ends on 2026-12-18, the next starts on 2026-12"):
        join_prices([OLD, later])
    with pytest.raises(ValidationError, match="no prices to join"):
        join_prices([OLD * float("nan")])


def test_a_day_without_a_price_is_not_a_shared_day() -> None:
    hole = _series({"2026-12-18": float("nan"), "2026-12-21": 101.0})
    with pytest.raises(ValidationError, match="share no day"):
        join_prices([OLD, hole])

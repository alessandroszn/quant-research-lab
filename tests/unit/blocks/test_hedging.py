"""A block hedged into the portfolio's currency with one-month forwards (design note 22.8)."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from qrlab.blocks import (
    CASH_BLOCKS,
    Hedge,
    block,
    block_returns,
    hedge_parts,
    needed_datasets,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.data.ecb import FX_DATASET
from qrlab.data.provenance import Dataset, Provenance, Unit

MONTHS = pd.date_range("2024-01-31", periods=4, freq="ME")  # January to April 2024


def _dataset(name: str, frame: pd.DataFrame, unit: Unit, frequency: Frequency) -> Dataset:
    provenance = Provenance(
        source="test",
        dataset=name,
        url=f"file:{name}.csv",
        retrieved_at=datetime(2026, 12, 20, tzinfo=UTC),
        sha256="0" * 64,
        size_bytes=1,
        terms="test",
    )
    kind = ReturnKind.SIMPLE if unit is Unit.RETURN else None
    return Dataset(frame, provenance, frequency, unit, kind, None, "test")


def _data() -> dict[str, Dataset]:
    """US market and bills, FX, €STR, EONIA and HICP for January to April 2024, by hand."""
    us = pd.DataFrame(
        {"Mkt-RF": [0.0200, 0.0100, -0.0300, 0.0050], "RF": [0.0040] * 4}, index=MONTHS
    )
    fx_days = pd.DatetimeIndex(["2023-12-29", *MONTHS])
    fx = pd.DataFrame({"USD": [1.10, 1.10, 1.00, 1.00, 1.05]}, index=fx_days)
    days = pd.bdate_range("2023-12-01", "2024-04-30")
    hicp = pd.DataFrame(
        {"HICP": [100.0, 100.0, 100.5, 100.5, 101.0]},
        index=pd.date_range("2023-12-31", periods=5, freq="ME"),
    )
    return {
        "F-F_Research_Data_Factors": _dataset(
            "F-F_Research_Data_Factors", us, Unit.RETURN, Frequency.MONTHLY
        ),
        FX_DATASET: _dataset(FX_DATASET, fx, Unit.FX_RATE, Frequency.DAILY),
        "estr": _dataset(
            "estr", pd.DataFrame({"ESTR": 0.036}, index=days), Unit.RATE_PER_YEAR, Frequency.DAILY
        ),
        "eonia": _dataset(
            "eonia", pd.DataFrame({"EONIA": 0.04}, index=days), Unit.RATE_PER_YEAR, Frequency.DAILY
        ),
        "hicp_euro_area": _dataset("hicp_euro_area", hicp, Unit.INDEX_LEVEL, Frequency.MONTHLY),
    }


def _example_c(ratio: float = 1.0, cost: float = 0.001) -> pd.DataFrame:
    """Return example C of the note: 2 % in dollars, the dollar down 3 %, cash 0.25 % and 0.40 %."""
    day = pd.DatetimeIndex([pd.Timestamp("2026-10-31")], name="date")
    fx = pd.DataFrame({"USD": [1.0, 1.0 / 0.97]}, index=pd.DatetimeIndex(["2026-09-30", day[0]]))
    return hedge_parts(
        pd.Series([0.02], index=day), fx, source="USD", target="EUR",
        home_cash=pd.Series([0.0025], index=day), foreign_cash=pd.Series([0.0040], index=day),
        ratio=ratio, cost=cost, periods_per_year=12,
    )  # fmt: skip


def test_example_c_by_hand() -> None:
    row = _example_c().iloc[0]
    assert row["spot"] == pytest.approx(-0.03, abs=1e-15)
    assert row["forward_premium"] == pytest.approx(-0.0014940239043825, abs=1e-15)
    assert row["unhedged"] == pytest.approx(-0.0106, abs=1e-15)
    assert row["hedge_result"] == pytest.approx(0.0285059760956175, abs=1e-15)
    assert row["cost"] == pytest.approx(0.001 / 12, abs=1e-18)
    assert row["hedged"] == pytest.approx(0.0178226427622840, abs=1e-15)
    # r_L + f + r_L s - c/12, the note's decomposition.
    assert row["hedged"] == pytest.approx(0.02 - 0.0014940239043825 - 0.0006 - 0.001 / 12)


def test_hedged_foreign_cash_is_home_cash_but_for_the_cross_term() -> None:
    day = pd.DatetimeIndex([pd.Timestamp("2026-10-31")])
    fx = pd.DataFrame({"USD": [1.0, 1.0 / 0.97]}, index=pd.DatetimeIndex(["2026-09-30", day[0]]))
    cash = hedge_parts(
        pd.Series([0.004], index=day), fx, source="USD", target="EUR",
        home_cash=pd.Series([0.0025], index=day), foreign_cash=pd.Series([0.004], index=day),
        ratio=1.0, cost=0.0, periods_per_year=12,
    )  # fmt: skip
    assert cash["hedged"].iloc[0] == pytest.approx(0.0023859760956175, abs=1e-15)
    premium = cash["forward_premium"].iloc[0]
    # (1 + c_F)(1 + s) - 1 - (s - f) = c_H + c_F (s - f): exact, from f's definition.
    assert cash["hedged"].iloc[0] == pytest.approx(0.0025 + 0.004 * (-0.03 - premium), abs=1e-15)


def test_a_half_hedge_and_no_hedge() -> None:
    half = _example_c(ratio=0.5).iloc[0]
    assert half["hedged"] == pytest.approx(-0.0106 + 0.5 * 0.0285059760956175 - 0.0005 / 12)
    none = _example_c(ratio=0.0)
    assert none["hedged"].iloc[0] == none["unhedged"].iloc[0]  # exactly


@pytest.mark.parametrize(
    ("ratio", "cost", "message"),
    [(1.2, 0.0, "hedge ratio must be between 0 and 1"), (-0.1, 0.0, "hedge ratio"),
     (1.0, -0.001, "cost must be at least 0"), (1.0, 1.0, "below 1 a year")],
)  # fmt: skip
def test_bad_hedges_are_refused(ratio: float, cost: float, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _example_c(ratio, cost)


# --- In block_returns ----------------------------------------------------------------------


def test_a_hedged_block_in_block_returns_by_hand() -> None:
    data = _data()
    hedge = {"us_equity": Hedge(1.0, 0.001)}
    history = block_returns(["us_equity", "euro_cash"], data, currency="EUR", real=False,
                            hedged=hedge)  # fmt: skip
    euro_cash = block("euro_cash").returns(data)
    feb = pd.Timestamp("2024-02-29")
    premium = (1 + euro_cash[feb]) / 1.004 - 1
    unhedged = 1.014 * 1.10 - 1  # 1.4 % in dollars; the dollar up 10 % against the euro
    expected = unhedged - (0.10 - premium) - 0.001 / 12
    assert history.returns.loc[feb, "us_equity"] == pytest.approx(expected, abs=1e-14)
    assert history.returns["euro_cash"].tolist() == euro_cash.loc[MONTHS].tolist()
    parts = history.hedges["us_equity"]
    assert parts.index.tolist() == history.returns.index.tolist()
    assert parts.loc[feb, "spot"] == pytest.approx(0.10)


def test_ratio_zero_is_the_unhedged_block_to_the_last_digit() -> None:
    data = _data()
    plain = block_returns(["us_equity"], data, currency="EUR", real=True)
    none = block_returns(["us_equity"], data, currency="EUR", real=True,
                         hedged={"us_equity": Hedge(0.0, 0.003)})  # fmt: skip
    common = plain.returns.index.intersection(none.returns.index)
    assert len(common) == 4
    assert none.returns.loc[common].equals(plain.returns.loc[common])


def test_real_terms_deflate_the_hedged_return() -> None:
    data = _data()
    hedge = {"us_equity": Hedge(1.0, 0.0)}
    nominal = block_returns(["us_equity"], data, currency="EUR", real=False, hedged=hedge)
    real = block_returns(["us_equity"], data, currency="EUR", real=True, hedged=hedge)
    feb = pd.Timestamp("2024-02-29")
    expected = (1 + float(nominal.returns["us_equity"][feb])) / 1.005 - 1
    assert float(real.returns["us_equity"][feb]) == pytest.approx(expected, abs=1e-15)


def test_the_data_a_hedge_needs() -> None:
    plain = needed_datasets(["us_equity"], currency="EUR", real=False)
    hedged = needed_datasets(["us_equity"], currency="EUR", real=False,
                             hedged={"us_equity": Hedge(1.0, 0.0)})  # fmt: skip
    assert sorted(set(hedged) - set(plain)) == ["eonia", "estr"]  # US bills share the file
    # Cash from policy rates (CAD, AUD, SEK, NOK) is approximate and prices no forward (22.16).
    assert CASH_BLOCKS == {
        "EUR": "euro_cash", "USD": "us_cash", "GBP": "uk_cash", "CHF": "swiss_cash",
        "JPY": "japan_cash",
    }  # fmt: skip


@pytest.mark.parametrize(
    ("blocks", "currency", "hedged", "message"),
    [
        (["us_equity"], "native", ["us_equity"], 'not "native"'),
        (["euro_cash"], "EUR", ["euro_cash"], "published in EUR: it needs no hedge"),
        (["us_equity"], "EUR", ["developed_equity"], "among the chosen blocks"),
        (["us_equity"], "SEK", ["us_equity"], "no cash block in SEK"),
        (["sweden_cash"], "EUR", ["sweden_cash"], "no cash block in SEK"),
    ],
)
def test_hedges_that_cannot_be_priced_are_refused(
    blocks: list[str], currency: str, hedged: list[str], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        block_returns(blocks, _data(), currency=currency, real=False,
                      hedged=dict.fromkeys(hedged, Hedge(1.0, 0.0)))  # fmt: skip

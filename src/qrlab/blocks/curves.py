"""The zero curves a swap can be valued on, read from the stored data (design note 22.8).

Each curve gives continuously compounded zero rates at whole years of 1 to 30, in decimals, on
one day: the last day on or before the requested one on which every maturity has a rate, in
the same month. The government curves are those the bond models read; ``eiopa_euro`` is EIOPA's
risk-free curve of the euro, built from swaps, one stored file per month end.

No curve is a market swap curve: on the government curves the swap spread is missing, and
EIOPA's carries its own credit-risk adjustment and, past 20 years, its extrapolation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.data.bank_of_england import UK_CURVE_DATASET
from qrlab.data.eiopa import eiopa_dataset
from qrlab.data.federal_reserve import US_CURVE_DATASET
from qrlab.data.provenance import Dataset

__all__ = [
    "CURVES",
    "CURVE_YEARS",
    "CurveRates",
    "CurveSource",
    "curve_datasets",
    "curve_rates",
]

CURVE_YEARS = tuple(range(1, 31))
"""The maturities (years) of every curve."""


@dataclass(frozen=True)
class CurveSource:
    """A curve: its currency, its names and where each maturity's rate is read."""

    currency: str
    name_en: str
    name_it: str
    datasets: Callable[[date | None], tuple[str, ...]]
    column: Callable[[int], tuple[str, str]]  # years -> (dataset, column)
    dated: bool = False  # one file per date (EIOPA): the day must be given


def _eiopa(day: date | None) -> tuple[str, ...]:
    if day is None:
        raise ValidationError("the eiopa_euro curve needs as_of: one stored file per month end")
    return (eiopa_dataset(day),)


CURVES: Mapping[str, CurveSource] = {
    "euro_aaa": CurveSource(
        "EUR", "ECB, AAA euro-area government bonds", "BCE, titoli di Stato AAA dell'area euro",
        lambda _: tuple(f"yc_aaa_spot_{y}y" for y in CURVE_YEARS),
        lambda y: (f"yc_aaa_spot_{y}y", f"SR_{y}Y"),
    ),
    "german": CurveSource(
        "EUR", "Bundesbank, German government bonds", "Bundesbank, titoli di Stato tedeschi",
        lambda _: tuple(f"bund_spot_{y}y" for y in CURVE_YEARS),
        lambda y: (f"bund_spot_{y}y", f"R{y:02d}"),
    ),
    "us": CurveSource(
        "USD", "Federal Reserve, US Treasuries (GSW)", "Federal Reserve, Treasury USA (GSW)",
        lambda _: (US_CURVE_DATASET,),
        lambda y: (US_CURVE_DATASET, f"SVENY{y:02d}"),
    ),
    "uk": CurveSource(
        "GBP", "Bank of England, gilts", "Bank of England, gilt britannici",
        lambda _: (UK_CURVE_DATASET,),
        lambda y: (UK_CURVE_DATASET, f"GLC{y:02d}"),
    ),
    "eiopa_euro": CurveSource(
        "EUR", "EIOPA, euro risk-free rate (swaps)", "EIOPA, tasso privo di rischio in euro (swap)",
        _eiopa,
        lambda y: ("eiopa", f"R{y:03d}"),
        dated=True,
    ),
}  # fmt: skip
"""Name -> curve."""


@dataclass(frozen=True)
class CurveRates:
    """One curve on one day: continuously compounded zero rates at whole years."""

    name: str
    day: date
    maturities: tuple[float, ...]
    rates: tuple[float, ...]
    currency: str


def _source(name: str) -> CurveSource:
    if name not in CURVES:
        raise ValidationError(f"curve must be one of {sorted(CURVES)}, got {name!r}")
    return CURVES[name]


def curve_datasets(name: str, as_of: date | None) -> tuple[str, ...]:
    """Return the datasets a curve reads on a day (``as_of`` may be omitted but for EIOPA)."""
    return _source(name).datasets(as_of)


def curve_rates(name: str, datasets: Mapping[str, Dataset], as_of: date | None) -> CurveRates:
    """Return a curve on the last day on or before ``as_of`` on which it is complete.

    Without ``as_of``, the last day on which every maturity has a rate. With it, that day must
    fall in ``as_of``'s month: a curve is never carried from an earlier month.
    """
    source = _source(name)
    needed = source.datasets(as_of)
    missing = [d for d in needed if d not in datasets]
    if missing:
        raise ValidationError(f"curve {name}: missing source data {missing}")
    columns = {}
    for years in CURVE_YEARS:
        dataset, column = source.column(years)
        frame = datasets[needed[0] if source.dated else dataset].data
        if column not in frame.columns:
            raise ValidationError(f"curve {name}: no {years}-year rate in {dataset}")
        columns[years] = frame[column]
    table = pd.concat(columns, axis=1).dropna()
    if as_of is not None:
        table = table.loc[: pd.Timestamp(as_of)]
    if table.empty:
        when = "" if as_of is None else f" on or before {as_of}"
        raise ValidationError(f"curve {name}: no day with every maturity of 1 to 30 years{when}")
    day = pd.Timestamp(table.index[-1]).date()
    if as_of is not None and (day.year, day.month) != (as_of.year, as_of.month):
        raise ValidationError(
            f"curve {name}: its last complete day before {as_of} is {day}, in another month"
        )
    rates = table.iloc[-1].to_numpy(dtype=np.float64)
    return CurveRates(
        name, day, tuple(float(y) for y in CURVE_YEARS), tuple(map(float, rates)), source.currency
    )

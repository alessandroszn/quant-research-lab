"""Ministry of Finance Japan: interest rates of Japanese government bonds (design note 22.4).

Terms (read 2026-12-17 and 2026-12-19): the Ministry's website content is under the Public Data
License (Version 1.0) of 5 July 2024, compatible with CC BY 4.0, commercial use included. Cite
"Source: Ministry of Finance Japan, Interest Rate"; a series derived from it says it was created
by editing the source.

Source: two CSV files of the same layout, the history to the last month (``jgbcme_all``) and the
current month (``jgbcme``): a title line, a header ``Date,1Y,...,10Y,15Y,20Y,25Y,30Y,40Y``, then one
row a business day, dates ``YYYY/M/D``, ``-`` for a missing value; the current month's file ends
with a note in Shift-JIS, skipped. Daily from 24 September 1974;
10 years from July 1986, 20 years from December 1986, 15 years from August 1991, 30 years from
September 1999, 25 years from March 2004 and 40 years from November 2007. Saturdays carry values
until 1989, when the market still traded on them.

The Ministry calls them constant-maturity yields of coupon JGBs, semi-annually compounded, read on
a cubic spline through the market's prices (the source of prices changed in 1998 and 2002). The
blocks take them as par yields of semi-annual-coupon bonds.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Callable
from datetime import datetime

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "JGB_CURRENT_DATASET",
    "JGB_DATASETS",
    "JGB_HISTORY_DATASET",
    "JGB_MATURITIES",
    "SOURCE",
    "TERMS",
    "combine_jgb_curves",
    "download_jgb_curve",
    "parse_jgb_curve",
]

SOURCE = "mof_japan"
TERMS = "Ministry of Finance Japan: Public Data License 1.0; cite the source"
JGB_HISTORY_DATASET = "jgbcme_all"
JGB_CURRENT_DATASET = "jgbcme"
_BASE = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/"
JGB_DATASETS = {
    JGB_HISTORY_DATASET: f"{_BASE}historical/jgbcme_all.csv",
    JGB_CURRENT_DATASET: f"{_BASE}jgbcme.csv",
}
"""Dataset -> address, the history and the current month."""
JGB_MATURITIES = (*range(1, 11), 15, 20, 25, 30, 40)
"""The curve's maturities, in years."""
_HEADER = ["Date", *(f"{m}Y" for m in JGB_MATURITIES)]
_DAY = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$")


def download_jgb_curve(
    fetcher: Fetcher, store: RawStore, dataset: str, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download one of the two files (:data:`JGB_DATASETS`) into the raw store."""
    if dataset not in JGB_DATASETS:
        raise ParseError(f"unknown Japanese dataset {dataset!r}; known: {sorted(JGB_DATASETS)}")
    return download(
        fetcher, store, url=JGB_DATASETS[dataset], source=SOURCE, dataset=dataset, terms=TERMS,
        now=now,
    )  # fmt: skip


def parse_jgb_curve(content: bytes, provenance: Provenance) -> Dataset:
    """Parse one file: one column ``Y<nn>`` per maturity, yields in decimals, by day.

    A ``-`` is a missing value. A file whose title or columns differ, a repeated or unordered
    day, and a value that is not a number raise.
    """
    if provenance.source != SOURCE or provenance.dataset not in JGB_DATASETS:
        raise ParseError(
            f"expected provenance {SOURCE}/{sorted(JGB_DATASETS)}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    try:
        text = content.decode("cp932")  # ASCII, but for a note in Shift-JIS at the end
    except UnicodeDecodeError as exc:
        raise ParseError("content is not Shift-JIS (cp932) text") from exc
    text = text.removeprefix("\ufeff")
    rows = [row for row in csv.reader(io.StringIO(text)) if any(cell.strip() for cell in row)]
    if len(rows) < 2 or not rows[0][0].startswith("Interest Rate"):
        raise ParseError(f"not the Ministry's interest-rate file: first line {rows[:1]}")
    if rows[1] != _HEADER:
        raise ParseError(f"the columns are not {_HEADER}: {rows[1]}")
    days: list[pd.Timestamp] = []
    values: list[list[float]] = []
    for number, row in enumerate(rows[2:], start=3):
        match = _DAY.match(row[0])
        if not match and days and not any(cell.strip() for cell in row[1:]):
            continue  # a note after the data, in its first cell only
        if len(row) != len(_HEADER):
            raise ParseError(f"line {number}: expected {len(_HEADER)} fields: {row}")
        if not match:
            raise ParseError(f"line {number}: {row[0]!r} is not a day")
        try:
            day = pd.Timestamp(int(match[1]), int(match[2]), int(match[3]))
        except ValueError:
            raise ParseError(f"line {number}: {row[0]!r} is not a day") from None
        if days and day <= days[-1]:
            raise ParseError(f"line {number}: {row[0]} is not after the day before")
        rates = []
        for cell in row[1:]:
            if cell.strip() == "-":
                rates.append(math.nan)
                continue
            try:
                rate = float(cell) / 100.0
            except ValueError:
                raise ParseError(f"line {number}: {cell!r} is not a number") from None
            if not math.isfinite(rate):
                raise ParseError(f"line {number}: {cell!r} is not a number")
            rates.append(rate)
        days.append(day)
        values.append(rates)
    if not days:
        raise ParseError("the file has no observations")
    frame = pd.DataFrame(
        values, index=pd.DatetimeIndex(days), columns=[f"Y{m:02d}" for m in JGB_MATURITIES]
    )
    return Dataset(
        data=frame,
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("JPY"),
        availability="Published each Japanese business day; the history file once a month.",
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Constant-maturity yields of coupon JGBs, semi-annually compounded (cubic spline); "
            "taken as par yields of semi-annual-coupon bonds.",
            "Source: Ministry of Finance Japan, Interest Rate.",
        ),
    )


def combine_jgb_curves(history: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Return the history continued by the current month's file.

    A day in both files must carry the same values (missing ones included); otherwise it raises.
    """
    both = history.index.intersection(current.index)
    if len(both):
        left, right = history.loc[both], current.loc[both]
        same = (left == right) | (left.isna() & right.isna())
        if not same.to_numpy().all():
            day = both[~same.all(axis=1).to_numpy()][0]
            raise ParseError(f"the two Japanese files differ on {day:%Y-%m-%d}")
    return pd.concat([history, current.drop(both)]).sort_index()

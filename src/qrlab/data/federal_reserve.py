"""Federal Reserve Board: the US Treasury zero-coupon curves, nominal and real (design note 22.2).

Terms (read 2026-12-16): information on the Board's public website is in the public domain unless
stated otherwise; the Board asks to be cited. The curve (Gürkaynak, Sack and Wright, FEDS 2006-28)
is **a staff research product, not an official statistical release**: it is subject to delay,
revision and changes of method without notice.

Source: one CSV file, replaced whole about once a week with data to the previous Friday: a note, a
table of the series and their compounding, then one row per weekday from 14 June 1961. Only the
zero-coupon yields ``SVENY01`` to ``SVENY30`` are read: percent a year, **continuously
compounded**, fitted to coupon Treasuries without the bills and the two newest issues of each
maturity. The published rates equal Svensson's formula on the published parameters.

Days without a curve (holidays) are rows of ``NA`` and are left out. A maturity beyond the longest
bond of its time is ``NA`` and stays missing: 9 and 10 years start in August 1971, 19 and 20 in July
1981, 30 in November 1985.

The real curve (Gürkaynak, Sack and Wright, FEDS 2008-05) is fitted to TIPS in the same layout:
``TIPSY02`` to ``TIPSY20``, continuously compounded real zero-coupon yields, every maturity from 4
January 1999. Its notes warn that the real yields carry the differential liquidity of TIPS.

The **excess bond premium** (Gilchrist and Zakrajsek, 2012; Favara, Gilchrist, Lewis and Zakrajsek,
FEDS Notes 2016; terms read again on 2026-12-31, the same) is monthly from January 1973: the spread
of US companies' bonds over Treasuries, and the part of it that expected defaults do not explain.
The Board computes the whole past again with each update (design note 22.22, D1).
"""

from __future__ import annotations

import math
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
    "BOND_PREMIUM_COLUMNS",
    "BOND_PREMIUM_DATASET",
    "BOND_PREMIUM_URL",
    "SOURCE",
    "TERMS",
    "US_CURVE_DATASET",
    "US_CURVE_MATURITIES",
    "US_CURVE_URL",
    "US_REAL_CURVE_DATASET",
    "US_REAL_CURVE_MATURITIES",
    "US_REAL_CURVE_URL",
    "download_bond_premium",
    "download_us_curve",
    "download_us_real_curve",
    "parse_bond_premium",
    "parse_us_curve",
    "parse_us_real_curve",
]

SOURCE = "federal_reserve"
TERMS = (
    "Board of Governors of the Federal Reserve System: public domain unless stated otherwise; "
    "staff research product, not an official statistical release"
)
US_CURVE_DATASET = "feds200628"
"""The nominal Treasury curve, named after its file and its paper."""
US_CURVE_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
US_CURVE_MATURITIES = tuple(range(1, 31))
"""Whole maturities (years) of the curve."""
US_REAL_CURVE_DATASET = "feds200805"
"""The real (TIPS) curve, named after its file and its paper."""
US_REAL_CURVE_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv"
US_REAL_CURVE_MATURITIES = tuple(range(2, 21))
"""Whole maturities (years) of the real curve."""
BOND_PREMIUM_DATASET = "ebp"
"""The excess bond premium and the spread it is part of."""
BOND_PREMIUM_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"
BOND_PREMIUM_COLUMNS = {"gz_spread": "credit_spread", "ebp": "excess_premium"}
"""The file's column -> ours."""
_COMPOUNDING = "Zero-coupon yield,Continuously Compounded,SVENYXX"
_REAL_COMPOUNDING = "Zero-coupon,Continuously Compounded,TIPSYXX"
_MISSING = "NA"


def download_us_curve(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the nominal Treasury curve into the raw store."""
    return download(
        fetcher,
        store,
        url=US_CURVE_URL,
        source=SOURCE,
        dataset=US_CURVE_DATASET,
        terms=TERMS,
        now=now,
    )


def download_us_real_curve(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the real (TIPS) Treasury curve into the raw store."""
    return download(
        fetcher,
        store,
        url=US_REAL_CURVE_URL,
        source=SOURCE,
        dataset=US_REAL_CURVE_DATASET,
        terms=TERMS,
        now=now,
    )


def download_bond_premium(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the excess bond premium into the raw store."""
    return download(
        fetcher,
        store,
        url=BOND_PREMIUM_URL,
        source=SOURCE,
        dataset=BOND_PREMIUM_DATASET,
        terms=TERMS,
        now=now,
    )


def parse_bond_premium(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the monthly spread and excess premium of US companies' bonds, in decimals a year.

    Columns ``credit_spread`` and ``excess_premium``, by month end. The model's probability of a
    recession, also in the file, is not read: it is the staff's estimate of something else.
    """
    if (provenance.source, provenance.dataset) != (SOURCE, BOND_PREMIUM_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{BOND_PREMIUM_DATASET}, got "
            f"{provenance.source}/{provenance.dataset}"
        )
    try:
        lines = content.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    header = lines[0].split(",") if lines else []
    if missing := [name for name in ("date", *BOND_PREMIUM_COLUMNS) if name not in header]:
        raise ParseError(f"the file lacks the columns {missing}")
    at = [header.index(name) for name in BOND_PREMIUM_COLUMNS]
    months: list[pd.Period] = []
    values: list[list[float]] = []
    for number, line in enumerate(lines[1:], start=2):
        if not line:
            continue
        cells = line.split(",")
        if len(cells) != len(header):
            raise ParseError(f"line {number}: {len(cells)} fields, expected {len(header)}")
        try:
            when = datetime.strptime(cells[header.index("date")], "%Y-%m-%d")
        except ValueError:
            raise ParseError(f"line {number}: {cells[0]!r} is not a date") from None
        month = pd.Period(when, freq="M")
        if months and month != months[-1] + 1:
            raise ParseError(f"line {number}: {month} comes after {months[-1]}")
        row = [_rate(cells[position], number) for position in at]
        if any(math.isnan(rate) for rate in row):
            raise ParseError(f"line {number}: {month} has no value")
        months.append(month)
        values.append(row)
    if not months:
        raise ParseError("the file has no month")
    return Dataset(
        data=pd.DataFrame(
            values,
            index=pd.PeriodIndex(months).to_timestamp(how="end").normalize(),
            columns=list(BOND_PREMIUM_COLUMNS.values()),
        ),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("USD"),
        availability="Published in the first half of the next month; the past is computed again.",
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Spread of US companies' bonds over Treasuries, and the part of it that expected "
            "defaults do not explain.",
            "Source: Board of Governors of the Federal Reserve System, staff research product.",
        ),
    )


def parse_us_curve(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the daily zero-coupon yields, one column ``SVENY<nn>`` per maturity, in decimals.

    Continuously compounded: a zero with maturity :math:`T` years is priced :math:`e^{-zT}`.
    """
    names = [f"SVENY{years:02d}" for years in US_CURVE_MATURITIES]
    frame = _parse_curve(content, provenance, US_CURVE_DATASET, names, _COMPOUNDING)
    return Dataset(
        data=frame,
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("USD"),
        availability=_AVAILABILITY,
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Continuously compounded zero-coupon rate (Nelson-Siegel before 1980, Svensson "
            "after), US Treasury notes and bonds without the newest issues.",
            "Days without a curve are left out. Source: Board of Governors of the Federal "
            "Reserve System, staff research product.",
        ),
    )


def parse_us_real_curve(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the daily real zero-coupon yields, one column ``TIPSY<nn>`` per maturity, in decimals.

    Continuously compounded real rates: a real zero of :math:`T` years is priced :math:`e^{-zT}`
    in dollars of constant purchasing power.
    """
    names = [f"TIPSY{years:02d}" for years in US_REAL_CURVE_MATURITIES]
    frame = _parse_curve(content, provenance, US_REAL_CURVE_DATASET, names, _REAL_COMPOUNDING)
    return Dataset(
        data=frame,
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("USD"),
        availability=_AVAILABILITY,
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "Continuously compounded real zero-coupon rate, fitted to TIPS (Svensson); it "
            "carries the differential liquidity of TIPS.",
            "Days without a curve are left out. Source: Board of Governors of the Federal "
            "Reserve System, staff research product.",
        ),
    )


_AVAILABILITY = (
    "Published about once a week with data to the previous Friday; past values can be revised "
    "without notice."
)


def _parse_curve(
    content: bytes, provenance: Provenance, dataset: str, names: list[str], compounding: str
) -> pd.DataFrame:
    """Return the columns ``names`` of one of the Board's curve files, one row per day."""
    if (provenance.source, provenance.dataset) != (SOURCE, dataset):
        raise ParseError(
            f"expected provenance {SOURCE}/{dataset}, got {provenance.source}/{provenance.dataset}"
        )
    try:
        lines = content.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    start = next((i for i, line in enumerate(lines) if line.startswith("Date,")), None)
    if start is None:
        raise ParseError("no header line starting with 'Date,'")
    if compounding not in lines[:start]:
        raise ParseError(
            f"the file no longer says that zero-coupon yields are continuously compounded "
            f"({compounding!r})"
        )
    header = lines[start].split(",")
    if missing := [name for name in names if name not in header]:
        raise ParseError(f"the file lacks the columns {missing}")
    positions = [header.index(name) for name in names]
    days: list[pd.Timestamp] = []
    values: list[list[float]] = []
    for number, line in enumerate(lines[start + 1 :], start=start + 2):
        if not line:
            continue
        cells = line.split(",")
        if len(cells) != len(header):
            raise ParseError(f"line {number}: {len(cells)} fields, expected {len(header)}")
        row = [_rate(cells[position], number) for position in positions]
        if all(math.isnan(rate) for rate in row):
            continue
        try:
            days.append(pd.Timestamp(datetime.strptime(cells[0], "%Y-%m-%d")))
        except ValueError:
            raise ParseError(f"line {number}: {cells[0]!r} is not a date") from None
        values.append(row)
    if not days:
        raise ParseError("the file has no day with a curve")
    index = pd.DatetimeIndex(days)
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ParseError("days must be strictly increasing")
    return pd.DataFrame(values, index=index, columns=names)


def _rate(cell: str, number: int) -> float:
    if cell == _MISSING:
        return math.nan
    try:
        rate = float(cell)
    except ValueError:
        raise ParseError(f"line {number}: {cell!r} is not a number") from None
    if not -50.0 < rate < 100.0:  # -999.99 marks an unused parameter in this file
        raise ParseError(f"line {number}: {cell} is no valid rate in percent")
    return rate / 100.0

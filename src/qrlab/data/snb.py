"""Swiss National Bank: Confederation bond rates (22.2), gold reserves (22.3), SARON (22.16).

Terms (read 2026-12-16): information and data on the SNB's website may be saved, translated,
transmitted or used in other ways for non-commercial purposes, with reference to the source; data
from outside sources keep their owners' rights. The curve is the SNB's own estimate.

Source: the data portal's API in CSV, cube ``SNB1A@SNB.NSS.KZS.EID``, month-end values from January
1988: the cube and publishing lines, a header, then one row per month and maturity.

**The published rates are annually compounded.** The SNB's notes describe a continuous model and do
not say that the table differs. Checked on 2026-12-16: 1,600 rates of November and December 2026
and 50 of 1990, 1995 and 2007 equal ``exp(z) - 1``, where ``z`` is Svensson's formula on the
published parameters, and differ from ``z``. The parser converts them with ``ln(1 + R)``, so that
the curve is used as every other.

The curve uses prices of 11 in the morning. Its method changed in August 2025. The 19-year rate
starts that month, so a 20-year block is not possible.

**Gold reserves (design note 22.3).** Cube ``snbimfra``, the reserves in the IMF's template, items
``T7`` (gold, including gold deposits and gold swaps, in millions of francs ``T0`` and of dollars
``T1``) and ``GF`` (the weight of that gold in thousands of fine ounces, the same in both columns),
monthly from June 1999, the ounces from March 2000. The CSV carries only these codes; their names
were read in the cube's list of dimensions on 2026-12-18. Until 2010 the SNB valued its gold at
market prices only at quarter ends, so the gold block uses this file from December 2010.

**SARON (design note 22.16).** Cube ``zirepo``, item ``H0``, the overnight rate of the Swiss franc
repo market, percent a year, daily from 21 June 1999. SIX, which owns the rate, states that values
at least one business day old need no licence (read 2026-12-22): the file holds only closed days.
Days before the first rate and closing days are empty.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import defaultdict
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
    "GOLD_DATASET",
    "GOLD_URL",
    "SARON_DATASET",
    "SARON_URL",
    "SOURCE",
    "SWISS_CURVE_DATASET",
    "SWISS_CURVE_MATURITIES",
    "SWISS_CURVE_URL",
    "TERMS",
    "download_gold_reserves",
    "download_saron",
    "download_swiss_curve",
    "parse_gold_reserves",
    "parse_saron",
    "parse_swiss_curve",
]

SOURCE = "snb"
TERMS = (
    "Swiss National Bank: may be saved and used for non-commercial purposes, with reference to "
    "the source"
)
SWISS_CURVE_DATASET = "confederation_spot_rates"
SWISS_CURVE_MATURITIES = (1, 2, 4, 5, 9, 10)
"""The maturities (years) the blocks need."""
_CUBE = "SNB1A@SNB.NSS.KZS.EID"
_CODES = {f"J{years:02d}M0": years for years in SWISS_CURVE_MATURITIES}
SWISS_CURVE_URL = (
    f"https://data.snb.ch/api/warehouse/cube/{_CUBE.replace('@', '.')}/data/csv/en"
    f"?dimSel=LAUFZEIT({','.join(_CODES)}),ZEITPUNKT(A1100),frequency(P1M),"
    "AGGREGATIONSMETHODE(ZH)&fromDate=1988-01"
)
_HEADER = ["Date", "LAUFZEIT", "ZEITPUNKT", "frequency", "AGGREGATIONSMETHODE", "Value"]
_MONTH_END = ["A1100", "P1M", "ZH"]  # at 11 am, monthly, end of period
_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")
GOLD_DATASET = "snbimfra_gold"
_GOLD_CUBE = "snbimfra"
GOLD_URL = (
    f"https://data.snb.ch/api/cube/{_GOLD_CUBE}/data/csv/en?fromDate=1990-01&dimSel=D0(T7,GF)"
)
_GOLD_HEADER = ["Date", "D0", "D1", "Value"]
_GOLD_ITEMS = frozenset({("T7", "T0"), ("T7", "T1"), ("GF", "T0"), ("GF", "T1")})
"""Gold in francs and in dollars (millions); its weight in thousand fine ounces, in both."""


SARON_DATASET = "saron"
_SARON_CUBE = "zirepo"
SARON_URL = f"https://data.snb.ch/api/cube/{_SARON_CUBE}/data/csv/en?fromDate=1999-01&dimSel=D0(H0)"
_SARON_HEADER = ["Date", "D0", "Value"]


def download_swiss_curve(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the Confederation curve into the raw store."""
    return download(
        fetcher,
        store,
        url=SWISS_CURVE_URL,
        source=SOURCE,
        dataset=SWISS_CURVE_DATASET,
        terms=TERMS,
        now=now,
    )


def download_gold_reserves(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the gold reserves (value and fine ounces) into the raw store."""
    return download(
        fetcher, store, url=GOLD_URL, source=SOURCE, dataset=GOLD_DATASET, terms=TERMS, now=now
    )


def download_saron(fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]) -> StoredFile:
    """Download SARON, every day since 1999, into the raw store."""
    return download(
        fetcher, store, url=SARON_URL, source=SOURCE, dataset=SARON_DATASET, terms=TERMS, now=now
    )


def parse_saron(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the daily SARON: one column ``SARON`` in decimals, on the days with a rate."""
    if (provenance.source, provenance.dataset) != (SOURCE, SARON_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{SARON_DATASET}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    rows = list(csv.reader(io.StringIO(text), delimiter=";"))
    if not rows or rows[0] != ["CubeId", _SARON_CUBE]:
        raise ParseError(f"not the cube {_SARON_CUBE}: first line {rows[:1]}")
    if _SARON_HEADER not in rows:
        raise ParseError(f"the columns are not {_SARON_HEADER}")
    start = rows.index(_SARON_HEADER)
    days: list[pd.Timestamp] = []
    rates: list[float] = []
    for number, row in enumerate(rows[start + 1 :], start=start + 2):
        if not row:
            continue
        if len(row) != len(_SARON_HEADER) or row[1] != "H0":
            raise ParseError(f"line {number}: not a SARON value: {row}")
        try:
            days.append(pd.Timestamp(datetime.strptime(row[0], "%Y-%m-%d")))
            rates.append(math.nan if row[2] == "" else float(row[2]) / 100.0)
            if math.isinf(rates[-1]):
                raise ValueError
        except ValueError:
            raise ParseError(f"line {number}: expected a day and a rate: {row}") from None
    series = pd.Series(rates, index=pd.DatetimeIndex(days), dtype=float)
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ParseError("days must be strictly increasing")
    series = series.dropna()
    if series.empty:
        raise ParseError("the file has no rate")
    return Dataset(
        data=pd.DataFrame({"SARON": series}),
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("CHF"),
        availability="The day's fixing at the close of trading, about 18:00 Zurich time.",
        notes=(
            "Converted from percent per year to decimal (divided by 100); empty days left out.",
            "Simple annual rate, ACT/360. Source: Swiss National Bank.",
        ),
    )


def parse_gold_reserves(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the gold reserves: ``VALUE_USD`` in USD million and ``OUNCES`` in million fine ounces.

    The ounces are converted from thousands to millions, as the ECB publishes them. Months before
    the first ounce count have ``OUNCES`` missing; any other missing value, a missing month, an
    unexpected item, a value or count that is not positive, and ounces that differ between the
    franc and the dollar columns raise.
    """
    if (provenance.source, provenance.dataset) != (SOURCE, GOLD_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{GOLD_DATASET}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    rows = list(csv.reader(io.StringIO(text), delimiter=";"))
    if not rows or rows[0] != ["CubeId", _GOLD_CUBE]:
        raise ParseError(f"not the cube {_GOLD_CUBE}: first line {rows[:1]}")
    start = next((i for i, row in enumerate(rows) if row[:1] == ["Date"]), None)
    if start is None or rows[start] != _GOLD_HEADER:
        raise ParseError(f"the columns are not {_GOLD_HEADER}")
    found: dict[str, dict[tuple[str, str], float | None]] = defaultdict(dict)
    for number, row in enumerate(rows[start + 1 :], start=start + 2):
        if not row:
            continue
        if len(row) != len(_GOLD_HEADER):
            raise ParseError(f"line {number}: expected {len(_GOLD_HEADER)} fields: {row}")
        if not _MONTH.match(row[0]):
            raise ParseError(f"line {number}: {row[0]!r} is not a month")
        item = (row[1], row[2])
        if item not in _GOLD_ITEMS:
            raise ParseError(f"line {number}: unexpected item {row[1]};{row[2]}")
        if item in found[row[0]]:
            raise ParseError(f"line {number}: {row[0]} {row[1]};{row[2]} is there twice")
        found[row[0]][item] = _positive(row[3], number)
    if not found:
        raise ParseError("the file has no monthly rows")
    months = sorted(found)
    expected = pd.period_range(months[0], months[-1], freq="M").strftime("%Y-%m")
    gap = sorted(set(expected) - set(months))
    if gap:
        raise ParseError(f"no gold reserves for {gap[0]}")
    value: list[float] = []
    ounces: list[float] = []
    counted = False
    for month in months:
        items = found[month]
        lacking = sorted(f"{d0};{d1}" for d0, d1 in _GOLD_ITEMS - set(items))
        if lacking:
            raise ParseError(f"{month}: no {', '.join(lacking)}")
        in_dollars = items[("T7", "T1")]
        if items[("T7", "T0")] is None or in_dollars is None:
            raise ParseError(f"{month}: the value of gold is missing")
        weight = items[("GF", "T0")]
        if weight != items[("GF", "T1")]:
            raise ParseError(f"{month}: the fine ounces differ between the two currencies")
        if weight is None and counted:
            raise ParseError(f"{month}: the fine ounces are missing")
        counted = counted or weight is not None
        value.append(in_dollars)
        ounces.append(math.nan if weight is None else weight / 1000.0)
    if not counted:
        raise ParseError("the file has no fine ounces")
    index = pd.DatetimeIndex([pd.Timestamp(f"{m}-01") + pd.offsets.MonthEnd(0) for m in months])
    return Dataset(
        data=pd.DataFrame({"VALUE_USD": value, "OUNCES": ounces}, index=index),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.AMOUNT,
        return_kind=None,
        currency=Currency("USD"),
        availability="Published about four weeks after the month's end; past months can be "
        "revised.",
        notes=(
            "VALUE_USD: item T7;T1, gold including gold deposits and gold swaps, USD million.",
            "OUNCES: item GF, the weight of that gold, converted from thousand to million fine "
            "ounces; missing before the first count (March 2000).",
            "Market value at each month end from 2011; until 2010 at quarter ends only.",
            "Reference months labelled by month end. Source: Swiss National Bank.",
        ),
    )


def _positive(text: str, number: int) -> float | None:
    """Return a positive number, or None for an empty field."""
    if text == "":
        return None
    try:
        value = float(text)
    except ValueError:
        raise ParseError(f"line {number}: {text!r} is not a number") from None
    if not (math.isfinite(value) and value > 0.0):
        raise ParseError(f"line {number}: {text!r} is not a positive number")
    return value


def parse_swiss_curve(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the month-end spot rates, one column ``R<nn>`` per maturity, in decimals.

    The annually compounded rates of the file are returned **continuously compounded**,
    ``ln(1 + R)``: a zero with maturity :math:`T` years is priced :math:`e^{-zT}`.
    """
    if (provenance.source, provenance.dataset) != (SOURCE, SWISS_CURVE_DATASET):
        raise ParseError(
            f"expected provenance {SOURCE}/{SWISS_CURVE_DATASET}, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc
    rows = list(csv.reader(io.StringIO(text), delimiter=";"))
    if not rows or rows[0] != ["CubeId", _CUBE]:
        raise ParseError(f"not the cube {_CUBE}: first line {rows[:1]}")
    start = next((i for i, row in enumerate(rows) if row[:1] == ["Date"]), None)
    if start is None or rows[start] != _HEADER:
        raise ParseError(f"the columns are not {_HEADER}")
    rates: dict[pd.Timestamp, dict[int, float]] = {}
    for number, row in enumerate(rows[start + 1 :], start=start + 2):
        if not row:
            continue
        if len(row) != len(_HEADER) or row[2:5] != _MONTH_END:
            raise ParseError(f"line {number}: not a month-end value at 11 am: {row}")
        if not _MONTH.match(row[0]):
            raise ParseError(f"line {number}: {row[0]!r} is not a month")
        if row[1] not in _CODES:
            raise ParseError(f"line {number}: unexpected maturity {row[1]!r}")
        try:
            annual = float(row[5]) / 100.0
            if not (math.isfinite(annual) and annual > -1.0):
                raise ValueError
        except ValueError:
            raise ParseError(f"line {number}: {row[5]!r} is not a number") from None
        month = pd.Timestamp(f"{row[0]}-01") + pd.offsets.MonthEnd(0)
        of_month = rates.setdefault(month, {})
        if _CODES[row[1]] in of_month:
            raise ParseError(f"line {number}: {row[0]} {row[1]} is there twice")
        of_month[_CODES[row[1]]] = math.log1p(annual)
    if not rates:
        raise ParseError("the file has no monthly rows")
    for month, of_month in rates.items():
        for years in SWISS_CURVE_MATURITIES:
            if years not in of_month:
                raise ParseError(f"no rate for {years} years in {month:%Y-%m}")
    frame = pd.DataFrame.from_dict(rates, orient="index").sort_index()
    frame = frame[list(SWISS_CURVE_MATURITIES)]
    frame.columns = [f"R{years:02d}" for years in SWISS_CURVE_MATURITIES]
    return Dataset(
        data=frame,
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("CHF"),
        availability="The month's last curve, at 11:00 Zurich time.",
        notes=(
            "Converted from percent per year to decimal (divided by 100) and from annually "
            "compounded to continuously compounded, ln(1 + R).",
            "Zero-coupon rate of Swiss Confederation bonds (Nelson-Siegel-Svensson model; the "
            "2002 method to July 2025).",
            "Reference months labelled by month end. Source: Swiss National Bank.",
        ),
    )

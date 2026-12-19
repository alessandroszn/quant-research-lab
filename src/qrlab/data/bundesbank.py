"""Deutsche Bundesbank: the term structure of listed Federal securities (design note 14.1b).

Terms (checked 2026-11-17, the Bundesbank's terms of use, section 4.1, and its terms for the
reuse of ESCB statistics): information may be saved, forwarded or reproduced for personal or
professional use if it is not altered and "Source: Deutsche Bundesbank" is stated; the free
reuse does not cover third-party data. The term structure is the Bundesbank's own estimate.

Source: the Bundesbank's time-series API in CSV (``format=csv&lang=en``), one file per series:
a line with the series key, a title line, metadata lines (unit, decimals, time format, unit
multiplier, last update; the set varies), then ``YYYY-MM,value,flag`` rows.

The monthly series are **zero-coupon rates of the Svensson model, continuously compounded**,
in percent, for residual maturities of 1 to 30 years. Both facts were checked on 2026-11-17:
the monthly 10-year rate equals the last daily value of August, September and October 2026
(month-end observations, not averages), and twelve published daily rates (1, 2, 5 and 10
years on three days) equal Svensson's formula applied to the published parameters, while none
equals ``exp(z) - 1``. Maturities of 1 to 10 years start in September 1972, longer ones later
(19 and 20 years in June 1986). Values have two decimals.

Nothing is filled: a row without a number is refused.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "BUNDESBANK_SERIES",
    "CURVE_MATURITIES",
    "SOURCE",
    "TERMS",
    "bundesbank_series_url",
    "download_bundesbank_series",
    "parse_bundesbank_curve",
]

SOURCE = "bundesbank"
TERMS = (
    "Deutsche Bundesbank: may be saved and reproduced for personal or professional use, "
    "unaltered, with 'Source: Deutsche Bundesbank'; third-party data excluded"
)
CURVE_MATURITIES = tuple(range(1, 31))
"""Whole residual maturities (years) of the monthly term structure that can be read."""
_API = "https://api.statistiken.bundesbank.de/rest/data/"
_FLOW = "BBSIS"
_TITLE = "Term structure of interest rates on listed Federal securities (method by Svensson)"
_MONTH = re.compile(r"^\d{4}-\d{2}$")
_UNIT_KEYS = ("BBK_UNIT_ENG", "unit")
_UNITS = ("percent", "Prozent")


def _key(years: int) -> str:
    return f"M.I.ZST.ZI.EUR.S1311.B.A604.R{years:02d}XX.R.A.A._Z._Z.A"


BUNDESBANK_SERIES: Mapping[str, str] = MappingProxyType(
    {f"bund_spot_{years}y": _key(years) for years in CURVE_MATURITIES}
)
"""Dataset name -> series key (within the ``BBSIS`` flow) of each supported monthly series."""


def bundesbank_series_url(name: str) -> str:
    """Return the CSV URL of a supported series (English labels)."""
    return f"{_API}{_FLOW}/{_series_key(name)}?format=csv&lang=en"


def download_bundesbank_series(
    fetcher: Fetcher, store: RawStore, name: str, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download a supported series into the raw store."""
    return download(
        fetcher,
        store,
        url=bundesbank_series_url(name),
        source=SOURCE,
        dataset=name,
        terms=TERMS,
        now=now,
    )


def parse_bundesbank_curve(content: bytes, provenance: Provenance) -> Dataset:
    """Parse a monthly zero-coupon rate (``bund_spot_<n>y``, ``n`` from 1 to 30).

    Returns a monthly :class:`Dataset` labelled by calendar month end, one column ``R<nn>``
    in decimals, continuously compounded (a zero with maturity :math:`T` years is priced
    :math:`e^{-zT}`). The flag column is kept as the status of each value.
    """
    name = provenance.dataset
    key = _series_key(name)
    if provenance.source != SOURCE:
        raise ParseError(f"expected provenance {SOURCE}/{name}, got {provenance.source}/{name}")
    years = int(key.split(".R", 1)[1][:2])
    rows = list(csv.reader(io.StringIO(content.decode("utf-8-sig"))))
    if len(rows) < 3 or len(rows[0]) != 3 or rows[0][1] != f"{_FLOW}.{key}":
        found = rows[0][1:2] if rows and len(rows[0]) > 1 else rows[:1]
        raise ParseError(f"not the single series {_FLOW}.{key}: first line {found}")
    title = rows[1][1] if len(rows[1]) > 1 else ""
    noun = "year" if years == 1 else "years"
    expected_title = f"{_TITLE} / residual maturity of {years}.0 {noun} / monthly data"
    if title != expected_title:
        raise ParseError(f"title {title!r} is not {expected_title!r} (download with lang=en)")
    first_data = next((i for i, row in enumerate(rows) if row and _MONTH.match(row[0])), None)
    if first_data is None:
        raise ParseError("the file has no monthly rows")
    metadata = {row[0]: row[1] for row in rows[2:first_data] if len(row) > 1}
    unit = next((metadata[k] for k in _UNIT_KEYS if k in metadata), None)
    if unit not in _UNITS:
        raise ParseError(f"unit {unit!r} is not percent")
    for field, wanted in (("unit multiplier", "One"), ("Time format code", "P1M")):
        if metadata.get(field) != wanted:
            raise ParseError(f"{field} {metadata.get(field)!r} is not {wanted!r}")
    dates: list[pd.Timestamp] = []
    values: list[float] = []
    flags: list[str] = []
    for number, row in enumerate(rows[first_data:], start=first_data + 1):
        if not row:
            continue
        if len(row) != 3 or not _MONTH.match(row[0]):
            raise ParseError(f"line {number}: expected 'YYYY-MM,value,flag', got {row}")
        try:
            value = float(row[1])
        except ValueError:
            raise ParseError(f"line {number}: {row[1]!r} is not a number") from None
        dates.append(pd.Timestamp(f"{row[0]}-01") + pd.offsets.MonthEnd(0))
        values.append(value / 100.0)
        flags.append(row[2])
    index = pd.DatetimeIndex(dates)
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ParseError("months must be strictly increasing")
    return Dataset(
        data=pd.DataFrame({f"R{years:02d}": values}, index=index),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("EUR"),
        availability=(
            "The month's last daily estimate; the source does not state when the monthly value "
            "is published."
        ),
        notes=(
            "Converted from percent per year (two decimals) to decimal (divided by 100).",
            "Continuously compounded zero-coupon rate (Svensson model, listed Federal "
            "securities); Deutsche Mark securities before 1999.",
            "Reference months labelled by month end. Source: Deutsche Bundesbank.",
        ),
        status=pd.Series(flags, index=index, dtype=object),
    )


def _series_key(name: str) -> str:
    try:
        return BUNDESBANK_SERIES[name]
    except KeyError:
        raise ParseError(f"unknown Bundesbank series {name!r}") from None

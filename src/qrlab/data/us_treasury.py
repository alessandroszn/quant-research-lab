"""US Treasury: the High Quality Market (HQM) corporate bond curve, end of month (22.16).

Terms (read 2026-12-22): the data pages and the site's policy page state no condition and no
express permission; works of the US government are generally free of copyright, but the supplier
of the bond prices is not named. The files are used for private research and the curve is not
republished (the owner's decision of 2026-12-22).

Source: nine Excel files (the old ``.xls`` format, read with ``xlrd``), one per five years, of **end
of month** spot rates from January 1984. The Treasury's plain "monthly" files are averages of the
days, which hide part of the volatility: they are not read.

The curve prices high-quality corporate bonds, rated AAA, AA or A. Its spot rates are compounded
**twice a year** and printed in percent with two decimals; the parser returns them continuously
compounded, ``2 ln(1 + R / 2)``. The rounding moves a 10-year block by up to 0.05 % a month.

Each sheet has a title, the years, the months and then one row per maturity (every half year to
100 years) and one column per month. Months not yet published are empty.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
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
    "HQM_DATASETS",
    "HQM_MATURITIES",
    "HQM_URLS",
    "SOURCE",
    "TERMS",
    "combine_hqm",
    "download_hqm",
    "parse_hqm",
]

SOURCE = "us_treasury"
TERMS = (
    "US Department of the Treasury, HQM corporate bond yield curve: no condition stated; private "
    "research, the curve is not republished"
)
_FILES = {
    1984: "84_88_0", 1989: "89_93", 1994: "94_98", 1999: "99_03", 2004: "04_08", 2009: "09_13",
    2014: "14_18", 2019: "19_23", 2024: "24_28",
}  # fmt: skip
HQM_URLS: Mapping[str, str] = MappingProxyType(
    {
        f"hqm_end_of_month_{first}_{first + 4}": "https://home.treasury.gov/system/files/226/"
        f"hqmeom_{name}.xls"
        for first, name in _FILES.items()
    }
)
"""Dataset (five years each, oldest first) -> its address."""
HQM_DATASETS = tuple(HQM_URLS)
HQM_MATURITIES = (4, 5, 9, 10, 19, 20)
"""The maturities (years) the blocks need."""
_TITLE = "The Treasury High Quality Market (HQM) Corporate Bond Yield Curve"
_KIND = "End of Month Spot Rates, Percent"
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_YEARS_ROW, _MONTHS_ROW, _FIRST_RATE = 3, 4, 6


def download_hqm(
    fetcher: Fetcher, store: RawStore, dataset: str, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download five years of the curve into the raw store."""
    if dataset not in HQM_URLS:
        raise ParseError(f"unknown HQM file {dataset!r}")
    return download(
        fetcher, store, url=HQM_URLS[dataset], source=SOURCE, dataset=dataset, terms=TERMS, now=now
    )


def parse_hqm(content: bytes, provenance: Provenance) -> Dataset:
    """Parse five years of month-end spot rates, a column ``HQM<nn>`` per maturity, in decimals.

    The semi-annual rates of the file are returned **continuously compounded**: a zero with
    maturity :math:`T` years is priced :math:`e^{-zT}`. Months not yet published are left out; one
    missing before a published month raises.
    """
    if provenance.source != SOURCE or provenance.dataset not in HQM_URLS:
        raise ParseError(
            f"expected provenance {SOURCE}/hqm_end_of_month_*, "
            f"got {provenance.source}/{provenance.dataset}"
        )
    rows = _sheet(content)
    return Dataset(
        data=_curve(rows, first_year=int(provenance.dataset.split("_")[-2])),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=Currency("USD"),
        availability="Published in the first days of the next month.",
        notes=(
            "Converted from percent per year to decimal (divided by 100) and from semi-annually "
            "to continuously compounded, 2 ln(1 + R / 2); printed with two decimals.",
            "Zero-coupon rate of US corporate bonds rated AAA, AA or A, on the last business day.",
            "Months labelled by calendar month end. Source: US Department of the Treasury.",
        ),
    )


def _sheet(content: bytes) -> list[list[object]]:
    """Return the cells of the first sheet of an ``.xls`` workbook."""
    import xlrd  # here, not at the top: only these blocks need it
    from xlrd.biffh import XLRDError
    from xlrd.compdoc import CompDocError

    try:
        with xlrd.open_workbook(file_contents=content, on_demand=True) as book:
            sheet = book.sheet_by_index(0)
            return [list(sheet.row_values(i)) for i in range(sheet.nrows)]
    except (XLRDError, CompDocError) as exc:
        raise ParseError(f"content is not an .xls workbook: {exc}") from exc


def _curve(rows: Sequence[Sequence[object]], *, first_year: int) -> pd.DataFrame:
    """Return the continuous rates of :data:`HQM_MATURITIES` by month end from a sheet's cells."""
    if len(rows) <= _FIRST_RATE:
        raise ParseError(f"the sheet has only {len(rows)} rows")
    if rows[0][0] != _TITLE or rows[1][0] != _KIND:
        raise ParseError(f"not the end-of-month HQM spot rates: {rows[0][0]!r}, {rows[1][0]!r}")
    if rows[_MONTHS_ROW][0] != "Maturity":
        raise ParseError(f"no line of months: {rows[_MONTHS_ROW][:3]}")
    months = [str(cell).strip() for cell in rows[_MONTHS_ROW][2:]]
    if months != list(_MONTHS) * 5:
        raise ParseError(f"the columns are not the months of five years: {months[:13]}")
    years = [str(cell).removesuffix(".0") for cell in rows[_YEARS_ROW][2:] if cell != ""]
    if years != [str(first_year + i) for i in range(5)]:  # text in some files, numbers in others
        raise ParseError(f"the years are {years}, not {first_year} to {first_year + 4}")
    maturities = [row[0] for row in rows[_FIRST_RATE:] if row[0] != ""]
    if maturities != [half / 2 for half in range(1, len(maturities) + 1)]:
        raise ParseError("the maturities are not every half year")
    if len(maturities) < 2 * max(HQM_MATURITIES):
        raise ParseError(f"the maturities stop at {len(maturities) / 2} years")
    index = pd.date_range(f"{first_year}-01-31", periods=60, freq="ME")
    columns = {
        f"HQM{years:02d}": [
            _continuous(cell, f"{years} years, {month:%Y-%m}")
            for cell, month in zip(rows[_FIRST_RATE + 2 * years - 1][2:], index, strict=True)
        ]
        for years in HQM_MATURITIES
    }
    frame = pd.DataFrame(columns, index=index)
    published = frame.dropna(how="all")
    if published.empty:
        raise ParseError("the file has no rate")
    frame = frame.loc[: published.index[-1]]
    if frame.isna().to_numpy().any():
        month = frame.index[frame.isna().any(axis=1)][0]
        raise ParseError(f"no rate for {month:%Y-%m}")
    return frame


def _continuous(cell: object, where: str) -> float:
    """Return a semi-annual percent rate as a continuous decimal one; empty is missing."""
    if cell == "":
        return math.nan
    if isinstance(cell, bool) or not isinstance(cell, int | float):
        raise ParseError(f"{where}: {cell!r} is not a number")
    if not (math.isfinite(cell) and cell > -100.0):
        raise ParseError(f"{where}: unexpected rate {cell!r}")
    return 2.0 * math.log1p(float(cell) / 200.0)


def combine_hqm(parts: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Join the files' curves, oldest first; months shared or missing between two files raise."""
    frame = pd.concat(parts)
    expected = pd.date_range(frame.index[0], frame.index[-1], freq="ME")
    if not frame.index.equals(expected):
        raise ParseError("the HQM files do not follow each other month by month")
    return frame

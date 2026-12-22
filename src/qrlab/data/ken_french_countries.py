"""Kenneth R. French Data Library: the market returns of single countries (design note 22.1).

One zip file holds a text file per country, in fixed columns without commas. Each has four
monthly sections, then four annual ones under the same titles, then tables of ratios. A
section is its title, two lines of column names, and rows ``YYYYMM value ...`` until a blank
line. The titles name the currency (dollar or local) and the firms: those with all four
ratios (book-to-market, earnings, cash earnings and dividend yield), or all those with
book-to-market data.

qrlab reads the value-weighted market (``Mkt``) **in dollars, of all firms with book-to-market
data**: the section of the other set has years without values (Spain, 48 months). Returns
include dividends. The annual returns of the file are not the compounded monthly ones: in some
years they differ by some points, and the library does not say why.

Terms and source are those of :mod:`qrlab.data.ken_french`. Parsing is strict: a changed
title, column or row raises :class:`~qrlab.data.errors.ParseError`.
"""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.core.returns import ReturnKind
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.ken_french import SOURCE, TERMS
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "COUNTRIES_DATASET",
    "COUNTRIES_URL",
    "COUNTRY_FILES",
    "download_ken_french_countries",
    "parse_ken_french_countries",
]

COUNTRIES_DATASET = "F-F_International_Countries"
COUNTRIES_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_International_Countries.zip"
)
COUNTRY_FILES: Mapping[str, str] = MappingProxyType(
    {
        "italy": "Italy.Dat",
        "germany": "Germany.Dat",
        "france": "France.Dat",
        "spain": "Spain.Dat",
        "switzerland": "Swtzrlnd.Dat",
        "uk": "UK.Dat",
        "canada": "Canada.Dat",
        "australia": "Austrlia.Dat",
        # design note 22.16
        "netherlands": "Nethrlnd.Dat",
        "sweden": "Sweden.Dat",
        "belgium": "Belgium.Dat",
        "denmark": "Denmark.Dat",
        "norway": "Norway.Dat",
        "finland": "Finland.Dat",
        "austria": "Austria.Dat",
        "ireland": "Ireland.Dat",
        "hong_kong": "HongKong.Dat",
        "singapore": "Singapor.Dat",
        "new_zealand": "NewZland.Dat",
        "japan": "Japan.Dat",
    }
)
"""The countries read, and their files in the zip (spelled as published)."""

_TITLE = "Value-Weight Dollar Returns All 4 Data Items Not Reqd"
_HEADER = (
    "-- BE/ME -- --- E/P --- --- CE/P -- ------ Yld -----",
    "Mkt High Low High Low High Low High Low Zero",
)
_VALUES = 10
_MISSING = -99.99
_MONTH_ROW = re.compile(r"^\s*\d{6}\s")


def download_ken_french_countries(
    fetcher: Fetcher, store: RawStore, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download the country file into the raw store (deduplicated by hash)."""
    return download(
        fetcher,
        store,
        url=COUNTRIES_URL,
        source=SOURCE,
        dataset=COUNTRIES_DATASET,
        terms=TERMS,
        now=now,
    )


def parse_ken_french_countries(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the monthly dollar market returns of :data:`COUNTRY_FILES`, one column each.

    Returns
    -------
    Dataset
        Simple total returns in decimals, US dollars, by calendar month end. A country that
        starts later than the others has NaN before its first month; nothing is filled.
    """
    if (provenance.source, provenance.dataset) != (SOURCE, COUNTRIES_DATASET):
        raise ParseError(
            f"provenance must be of {SOURCE} {COUNTRIES_DATASET}, "
            f"got {provenance.source} {provenance.dataset}"
        )
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = set(archive.namelist())
            lacking = sorted(set(COUNTRY_FILES.values()) - names)
            if lacking:
                raise ParseError(f"the country file lacks {lacking}")
            markets = {
                country: _market(name, archive.read(name).decode("latin-1"))
                for country, name in COUNTRY_FILES.items()
            }
    except zipfile.BadZipFile as exc:
        raise ParseError("content is not a valid zip file") from exc
    return Dataset(
        data=pd.concat(markets, axis=1).sort_index(),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.RETURN,
        return_kind=ReturnKind.SIMPLE,
        currency=Currency("USD"),
        availability="Updated about once a year, with the returns to the previous December.",
        notes=(
            "Value-weighted market of all firms with book-to-market data, dividends included.",
            "Converted from percent to decimal (divided by 100).",
            "Missing-value code -99.99 replaced by NaN.",
        ),
    )


def _market(name: str, text: str) -> pd.Series:
    """Return one country's market, from the one monthly section with the title wanted."""
    lines = text.splitlines()
    starts = [
        i
        for i, line in enumerate(lines)
        if " ".join(line.split()) == _TITLE
        and i + 3 < len(lines)
        and _MONTH_ROW.match(lines[i + 3])
    ]
    if len(starts) != 1:
        raise ParseError(f"{name}: expected one monthly section {_TITLE!r}, found {len(starts)}")
    first = starts[0] + 1
    header = tuple(" ".join(line.split()) for line in lines[first : first + 2])
    if header != _HEADER:
        raise ParseError(f"{name}: unexpected columns {header}, expected {_HEADER}")
    dates: list[pd.Timestamp] = []
    values: list[float] = []
    for number, line in enumerate(lines[first + 2 :], start=first + 3):
        if not line.strip():
            break
        date, *cells = line.split()
        if len(cells) != _VALUES:
            raise ParseError(f"{name} line {number}: expected {_VALUES} values, got {len(cells)}")
        dates.append(_month_end(date, f"{name} line {number}"))
        try:
            row = [float(cell) for cell in cells]
        except ValueError as exc:
            raise ParseError(f"{name} line {number}: not a number ({exc})") from exc
        values.append(row[0])  # Mkt
    index = pd.DatetimeIndex(dates)
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ParseError(f"{name}: the months are not increasing")
    market = pd.Series(values, index=index, dtype=float)
    return market.mask(market == _MISSING) / 100.0


def _month_end(text: str, where: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(datetime.strptime(text, "%Y%m")) + pd.offsets.MonthEnd(0)
    except ValueError as exc:
        raise ParseError(f"{where}: invalid MONTHLY date {text!r}") from exc

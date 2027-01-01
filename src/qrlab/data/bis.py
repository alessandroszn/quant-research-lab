"""Bank for International Settlements: exchange rates, policy rates, consumer prices (22.16).

Terms (read 2026-12-17): the BIS allows downloading and redistributing its statistics for
non-commercial purposes, with the BIS named as the source.

Source: the bulk files of the BIS Data Portal, one zip with one large CSV per dataflow
(``WS_XRU``: 450 MB unzipped). The file is read line by line and only the series named here are
kept, so reading one takes about a second.

- **Exchange rates** (``WS_XRU``): units of currency per US dollar, end of month. The countries of
  the euro have their old currency divided by its fixed conversion rate, so that Germany before
  1999 is ``DEM per USD / 1.95583``. The **euro area** series starts in June 1974 and its title does
  not say what it holds before 1999. Checked on 2026-12-22 against the official baskets, rebuilt
  from the national series of the same file: from September 1984 to December 1998 it is the ECU to
  the last printed digit (172 months), and before it the first basket, which was the European unit
  of account's, to 0.03 % on average (0.41 % at most, in December 1974).
- **Policy rates** (``WS_CBPOL``): daily, percent a year. The parser reads the four currencies whose
  cash the blocks approximate with them.
- **Consumer prices** (``WS_LONG_CPI``): monthly index, 2010 = 100, of Germany, Italy and the euro
  area, for real terms before the HICP starts. Over the 369 months both have, the euro-area series
  changes as the HICP, to 0.011 points a month.
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.data.errors import ParseError
from qrlab.data.fetch import Fetcher
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.store import RawStore, StoredFile, download

__all__ = [
    "BIS_CPI_DATASET",
    "BIS_DATASETS",
    "BIS_FX_DATASET",
    "POLICY_CURRENCIES",
    "POLICY_RATES_DATASET",
    "SOURCE",
    "TERMS",
    "download_bis",
    "parse_bis_cpi",
    "parse_bis_fx",
    "parse_policy_rates",
]

SOURCE = "bis"
TERMS = (
    "Bank for International Settlements: download and redistribution allowed for non-commercial "
    "purposes, source BIS"
)
BIS_FX_DATASET = "WS_XRU"
POLICY_RATES_DATASET = "WS_CBPOL"
BIS_CPI_DATASET = "WS_LONG_CPI"
BIS_DATASETS: Mapping[str, str] = MappingProxyType(
    {
        name: f"https://data.bis.org/static/bulk/{name}_csv_flat.zip"
        for name in (
            BIS_FX_DATASET,
            POLICY_RATES_DATASET,
            BIS_CPI_DATASET,
            *("WS_SPP", "WS_CPP", "WS_EER", "WS_TC", "WS_DSR"),  # for bis_economy (22.22)
        )
    }
)
"""Dataset -> the address of its bulk file."""
_FX_AREAS = {
    # area: the currency the file gives, the column
    "XM: Euro area": ("EUR", "XM"), "DE: Germany": ("EUR", "DE"), "IT: Italy": ("EUR", "IT"),
    "BE: Belgium": ("EUR", "BE"), "GB: United Kingdom": ("GBP", "GBP"),
    "CH: Switzerland": ("CHF", "CHF"), "JP: Japan": ("JPY", "JPY"), "CA: Canada": ("CAD", "CAD"),
    "AU: Australia": ("AUD", "AUD"), "SE: Sweden": ("SEK", "SEK"), "NO: Norway": ("NOK", "NOK"),
    "DK: Denmark": ("DKK", "DKK"), "NZ: New Zealand": ("NZD", "NZD"),
}  # fmt: skip
POLICY_CURRENCIES: Mapping[str, str] = MappingProxyType(
    {"CA: Canada": "CAD", "AU: Australia": "AUD", "SE: Sweden": "SEK", "NO: Norway": "NOK"}
)
"""Area in the file -> the currency of its policy rate."""
_CPI_AREAS = {"DE: Germany": "DE", "IT: Italy": "IT", "XM: Euro area": "XM"}
_KEY = ["FREQ:Frequency", "REF_AREA:Reference area"]
_TIME = "TIME_PERIOD:Time period or range"
_VALUE = "OBS_VALUE:Observation Value"


def download_bis(
    fetcher: Fetcher, store: RawStore, dataset: str, *, now: Callable[[], datetime]
) -> StoredFile:
    """Download one bulk file into the raw store."""
    if dataset not in BIS_DATASETS:
        raise ParseError(f"unknown BIS dataset {dataset!r}")
    return download(
        fetcher, store, url=BIS_DATASETS[dataset], source=SOURCE, dataset=dataset, terms=TERMS,
        now=now,
    )  # fmt: skip


def parse_bis_fx(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the month-end exchange rates, units of each currency per US dollar.

    Columns: the ISO currencies, and ``XM`` (euro area), ``DE``, ``IT`` and ``BE`` in euros, before
    1999 at the fixed conversion rates. A month missing inside a series raises.
    """
    values: dict[str, dict[str, float]] = {column: {} for _, column in _FX_AREAS.values()}
    fields = ["CURRENCY:Currency", "COLLECTION:Collection", _TIME, _VALUE]
    words = ("M: Monthly", "E: End of period")
    for freq, area, currency, kind, month, value in _rows(
        content, provenance, BIS_FX_DATASET, fields, words, _FX_AREAS
    ):
        if freq != "M: Monthly" or kind != "E: End of period":
            continue
        code, column = _FX_AREAS[area]
        if currency[:3] != code:
            raise ParseError(f"{area}: the rate is in {currency!r}, not {code}")
        _keep(values[column], month, value, column, positive=True)
    return Dataset(
        data=pd.DataFrame({name: _monthly(found, name) for name, found in values.items()}),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.FX_RATE,
        return_kind=None,
        currency=None,
        availability="Market rates of the last working day of each month.",
        notes=(
            "Units of each currency per US dollar, end of month; months labelled by month end.",
            "XM, DE, IT and BE are in euros: before 1999 the old currency over its fixed "
            "conversion rate; XM before 1999 is the ECU (the European unit of account to 1979).",
            "Source: Bank for International Settlements.",
        ),
    )


def parse_policy_rates(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the daily policy rates of :data:`POLICY_CURRENCIES`, one column each, in decimals.

    Days without a value (closing days, for some countries) stay missing.
    """
    values: dict[str, dict[str, float]] = {code: {} for code in POLICY_CURRENCIES.values()}
    fields = [_TIME, _VALUE, "UNIT_MEASURE:Unit of measure"]
    for freq, area, day, value, unit in _rows(
        content, provenance, POLICY_RATES_DATASET, fields, ("D: Daily",), POLICY_CURRENCIES
    ):
        if freq != "D: Daily":
            continue
        if unit != "368: Per cent per year":
            raise ParseError(f"{area}: the policy rate is in {unit!r}")
        _keep(values[POLICY_CURRENCIES[area]], day, value, area, positive=False)
    for code, found in values.items():
        if not found:
            raise ParseError(f"no daily policy rate for {code}")
    frame = pd.DataFrame({code: pd.Series(found) for code, found in values.items()}) / 100.0
    frame.index = _days(list(frame.index))
    return Dataset(
        data=frame.sort_index(),
        provenance=provenance,
        frequency=Frequency.DAILY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=None,
        availability="Announced by each central bank before or on the day it applies.",
        notes=(
            "Converted from percent per year to decimal (divided by 100).",
            "The rate each central bank steers with, not a market rate; days without a value "
            "stay missing. Source: Bank for International Settlements.",
        ),
    )


def parse_bis_cpi(content: bytes, provenance: Provenance) -> Dataset:
    """Parse the monthly consumer prices (2010 = 100) of Germany, Italy and the euro area.

    Columns ``DE``, ``IT`` and ``XM``. A month missing inside a series raises.
    """
    values: dict[str, dict[str, float]] = {column: {} for column in _CPI_AREAS.values()}
    fields = ["UNIT_MEASURE:Unit of measure", _TIME, _VALUE]
    for freq, area, unit, month, value in _rows(
        content, provenance, BIS_CPI_DATASET, fields, ("M: Monthly", "628: "), _CPI_AREAS
    ):
        if freq != "M: Monthly" or not unit.startswith("628: "):
            continue
        if unit != "628: Index, 2010 = 100":
            raise ParseError(f"{area}: the index is {unit!r}")
        _keep(values[_CPI_AREAS[area]], month, value, area, positive=True)
    return Dataset(
        data=pd.DataFrame({name: _monthly(found, name) for name, found in values.items()}),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.INDEX_LEVEL,
        return_kind=None,
        currency=None,
        availability="Published by the statistics offices in the middle of the next month.",
        notes=(
            "Index 2010 = 100, not seasonally adjusted; months labelled by month end.",
            "Source: Bank for International Settlements, consumer prices.",
        ),
    )


def _rows(
    content: bytes,
    provenance: Provenance,
    dataset: str,
    fields: Sequence[str],
    words: tuple[str, ...],
    areas: Collection[str],
) -> Iterator[list[str]]:
    """Yield frequency, area and ``fields`` of the lines of ``areas`` that hold all of ``words``.

    The columns are found by their full names in the header; one that is missing raises.
    """
    if (provenance.source, provenance.dataset) != (SOURCE, dataset):
        raise ParseError(
            f"expected provenance {SOURCE}/{dataset}, got {provenance.source}/{provenance.dataset}"
        )
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = archive.namelist()
            if names != [f"{dataset}_csv_flat.csv"]:
                raise ParseError(f"the zip must hold {dataset}_csv_flat.csv only, found {names}")
            with archive.open(names[0]) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                header = next(csv.reader([text.readline()]), [])
                wanted = [*_KEY, *fields]
                if lacking := [name for name in wanted if name not in header]:
                    raise ParseError(f"{dataset}: the file lacks the columns {lacking}")
                at = [header.index(name) for name in wanted]
                marks = [f",{area}," for area in areas]
                lines = (
                    line
                    for line in text
                    if all(word in line for word in words) and any(mark in line for mark in marks)
                )
                for row in csv.reader(lines):
                    if len(row) != len(header):
                        raise ParseError(f"{dataset}: a row of {len(row)} fields: {row[:8]}")
                    if row[at[1]] in areas:
                        yield [row[i] for i in at]
    except zipfile.BadZipFile as exc:
        raise ParseError("content is not a valid zip file") from exc
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc


def _keep(found: dict[str, float], when: str, text: str, what: str, *, positive: bool) -> None:
    """Add one value, leaving out a missing one; a repeated date or a wrong number raises."""
    if when in found:
        raise ParseError(f"{what}: {when} is there twice")
    if text in ("", "NaN"):
        return
    try:
        value = float(text)
    except ValueError:
        raise ParseError(f"{what}, {when}: {text!r} is not a number") from None
    if not math.isfinite(value) or (positive and value <= 0.0):
        raise ParseError(f"{what}, {when}: unexpected value {text!r}")
    found[when] = value


def _monthly(found: Mapping[str, float], what: str) -> pd.Series:
    """Return a monthly series by month end, without a hole inside."""
    if not found:
        raise ParseError(f"no monthly value for {what}")
    try:
        months = pd.PeriodIndex(sorted(found), freq="M")
    except ValueError as exc:
        raise ParseError(f"{what}: not a month: {exc}") from exc
    if len(gap := pd.period_range(months[0], months[-1], freq="M").difference(months)):
        raise ParseError(f"{what}: no value for {gap[0]}")
    index = months.to_timestamp(how="end").normalize()
    return pd.Series([found[key] for key in sorted(found)], index=index)


def _days(texts: list[str]) -> pd.DatetimeIndex:
    try:
        return pd.DatetimeIndex([datetime.strptime(text, "%Y-%m-%d") for text in texts])
    except ValueError as exc:
        raise ParseError(f"not a day: {exc}") from exc

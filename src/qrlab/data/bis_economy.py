"""Bank for International Settlements: property, currencies, credit (design note 22.22, D).

Series that describe an economy, never something one could have held: no building block is made
of them. The files are the bulk downloads of :mod:`qrlab.data.bis`, whose terms and source they
share, and are read line by line: only one group of series is kept, a column for each area.

- **House prices** (``WS_SPP``): quarterly, 2010 = 100, nominal and after inflation.
- **Office and shop prices** (``WS_CPP``): the countries measure different things, each with its
  own base and history. :data:`COMMERCIAL_SERIES` says which series stands for each area: the
  widest one published at least every quarter. Land and rented homes are left out.
- **Effective exchange rates** (``WS_EER``): monthly averages against 64 partners, an index (its
  base is not on the rows of the values); a higher value is a stronger currency; nominal and after
  inflation differences.
- **Credit** (``WS_TC``): credit from every lender over GDP, adjusted for breaks, quarterly.
- **Debt service** (``WS_DSR``): interest and repayments over income, quarterly.
"""

from __future__ import annotations

import csv
import io
import math
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.data.bis import SOURCE
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Dataset, Provenance, Unit

__all__ = [
    "BIS_COMMERCIAL_DATASET",
    "BIS_CREDIT_DATASET",
    "BIS_DEBT_SERVICE_DATASET",
    "BIS_EFFECTIVE_FX_DATASET",
    "BIS_HOUSES_DATASET",
    "BIS_INDICATORS",
    "COMMERCIAL_SERIES",
    "parse_bis_indicator",
]

BIS_HOUSES_DATASET = "WS_SPP"
BIS_COMMERCIAL_DATASET = "WS_CPP"
BIS_EFFECTIVE_FX_DATASET = "WS_EER"
BIS_CREDIT_DATASET = "WS_TC"
BIS_DEBT_SERVICE_DATASET = "WS_DSR"

_AREA = "REF_AREA:Reference area"
_BORROWER = "BORROWERS_CTY:Borrowers' country"
_FREQ = "FREQ:Frequency"
_UNIT = "UNIT_MEASURE:Unit of measure"
_TIME = "TIME_PERIOD:Time period or range"
_VALUE = "OBS_VALUE:Observation Value"
_QUARTERLY = "Q: Quarterly"


@dataclass(frozen=True)
class _Indicator:
    dataset: str
    area: str  # the column of the area
    where: Mapping[str, str]  # column -> the value its rows must have
    frequency: Frequency
    unit: Unit
    availability: str
    note: str

    @property
    def is_index(self) -> bool:
        """Whether the values are an index, and not a share of something."""
        return self.unit is Unit.INDEX_LEVEL


_LATE = "Published three to six months after the quarter; past values are revised."


def _houses(value: str, words: str) -> _Indicator:
    return _Indicator(
        BIS_HOUSES_DATASET, _AREA,
        {_FREQ: _QUARTERLY, "VALUE:Value": value, _UNIT: "628: Index, 2010 = 100"},
        Frequency.QUARTERLY, Unit.INDEX_LEVEL, _LATE, words,
    )  # fmt: skip


def _currency(kind: str, words: str) -> _Indicator:
    return _Indicator(
        BIS_EFFECTIVE_FX_DATASET, _AREA,
        {_FREQ: "M: Monthly", "EER_TYPE:Type": kind, "EER_BASKET:Basket": "B: Broad (64 economies)",
         "COLLECTION:Collection Indicator": "A: Average of observations through period"},
        Frequency.MONTHLY, Unit.INDEX_LEVEL, "Published in the middle of the next month.", words,
    )  # fmt: skip


def _credit(borrower: str, words: str) -> _Indicator:
    return _Indicator(
        BIS_CREDIT_DATASET, _BORROWER,
        {_FREQ: _QUARTERLY, "TC_BORROWERS:Borrowing sector": borrower,
         "TC_LENDERS:Lending sector": "A: All sectors", "VALUATION:Valuation method":
         "M: Market value", "UNIT_TYPE:Unit type": "770: Percentage of GDP",
         "TC_ADJUST:Adjustment": "A: Adjusted for breaks"},
        Frequency.QUARTERLY, Unit.RATIO, _LATE, words,
    )  # fmt: skip


def _service(borrower: str, words: str) -> _Indicator:
    return _Indicator(
        BIS_DEBT_SERVICE_DATASET, _BORROWER,
        {_FREQ: _QUARTERLY, "DSR_BORROWERS:Borrowers": borrower, _UNIT: "367: Per cent"},
        Frequency.QUARTERLY, Unit.RATIO, _LATE, words,
    )  # fmt: skip


BIS_INDICATORS: Mapping[str, _Indicator] = MappingProxyType(
    {
        "house_prices": _houses("N: Nominal", "House prices, 2010 = 100."),
        "house_prices_real": _houses(
            "R: Real", "House prices after consumer-price inflation, 2010 = 100."
        ),
        "commercial_prices": _Indicator(
            BIS_COMMERCIAL_DATASET, _AREA, {}, Frequency.QUARTERLY, Unit.INDEX_LEVEL, _LATE,
            "Prices of offices and shops: each country with its own definition and base.",
        ),
        "currency_strength": _currency(
            "N: Nominal", "Value of the currency against 64 others: an index."
        ),
        "currency_strength_real": _currency(
            "R: Real", "Value of the currency against 64 others after inflation: an index."
        ),
        "credit_private": _credit(
            "P: Private non-financial sector", "Debt of households and companies over GDP."
        ),
        "credit_households": _credit("H: Households & NPISHs", "Debt of households over GDP."),
        "credit_companies": _credit(
            "N: Non-financial corporations", "Debt of non-financial companies over GDP."
        ),
        "credit_government": _credit("G: General government", "Public debt over GDP."),
        "debt_service": _service(
            "P: Private non-financial sector",
            "Interest and repayments of households and companies over their income.",
        ),
        "debt_service_households": _service(
            "H: Households & NPISHs", "Interest and repayments of households over their income."
        ),
    }
)  # fmt: skip
"""The groups of series read, by name."""

_WHOLE, _CAPITAL, _CENTRE, _CITIES = (
    "0: Whole country",
    "2: Capital city/biggest city/financial center",
    "3: Capital/biggest city/financial center and suburbs",
    "4: Big cities",
)
_ALL_TYPES = "A: Commercial property"
_OFFICES = "B: Commercial property - office premises"
_SHOPS = "C: Commercial property - retail premises"
_OFFICES_SHOPS = "D: Office & Retail"
_MONTHLY_WORD = "M: Monthly"
COMMERCIAL_SERIES: Mapping[str, tuple[str, str, str]] = MappingProxyType(
    {
        "AE": (_CAPITAL, _OFFICES, _QUARTERLY), "AR": (_CAPITAL, _OFFICES, _QUARTERLY),
        "BR": (_CITIES, _OFFICES_SHOPS, _MONTHLY_WORD), "DE": (_WHOLE, _ALL_TYPES, _QUARTERLY),
        "DK": (_WHOLE, _ALL_TYPES, _QUARTERLY), "ES": (_WHOLE, _ALL_TYPES, _QUARTERLY),
        "FR": (_WHOLE, _ALL_TYPES, _QUARTERLY), "HK": (_WHOLE, _OFFICES, _MONTHLY_WORD),
        "ID": (_CITIES, _ALL_TYPES, _QUARTERLY), "IS": (_CENTRE, _ALL_TYPES, _QUARTERLY),
        "JP": (_WHOLE, _ALL_TYPES, _QUARTERLY), "MA": (_WHOLE, _OFFICES_SHOPS, _QUARTERLY),
        "NL": (_WHOLE, _OFFICES, _QUARTERLY), "SA": (_WHOLE, _SHOPS, _QUARTERLY),
        "SG": (_WHOLE, _OFFICES, _QUARTERLY), "SI": (_WHOLE, _OFFICES_SHOPS, _QUARTERLY),
        "TR": (_WHOLE, _OFFICES_SHOPS, _QUARTERLY), "US": (_WHOLE, _ALL_TYPES, _QUARTERLY),
        "XM": (_WHOLE, _ALL_TYPES, _QUARTERLY),
    }
)  # fmt: skip
"""Area -> the place, the kind of property and the frequency of the series that stands for it."""
_REAL_VALUES = "8: Real price per square meter"  # Iceland's second series


def parse_bis_indicator(content: bytes, provenance: Provenance, name: str) -> Dataset:
    """Parse one group of series (a key of :data:`BIS_INDICATORS`), a column for each area.

    The columns are the BIS's two-letter codes (``IT``, ``XM`` the euro area, ``5R`` advanced
    economies). Shares of GDP or of income are decimals. A date the file gives without a value (Hong
    Kong's offices in March 2022: too few sales) stays missing; one the file skips inside a series
    raises, and so does a date given twice.
    """
    if name not in BIS_INDICATORS:
        raise ParseError(f"unknown BIS indicator {name!r}: one of {sorted(BIS_INDICATORS)}")
    spec = BIS_INDICATORS[name]
    if (provenance.source, provenance.dataset) != (SOURCE, spec.dataset):
        raise ParseError(
            f"expected provenance {SOURCE}/{spec.dataset}, got "
            f"{provenance.source}/{provenance.dataset}"
        )
    found: dict[str, dict[str, float]] = {}
    rows = _commercial(content) if name == "commercial_prices" else _chosen(content, spec)
    for area, when, text in rows:
        values = found.setdefault(area, {})
        if when in values:
            raise ParseError(f"{name}, {area}: {when} is there twice")
        missing = text in ("", "NaN")
        values[when] = math.nan if missing else _number(text, f"{name}, {area}, {when}")
    columns = {
        area: _dated(values, spec.frequency, f"{name}, {area}")
        for area, values in sorted(found.items())
        if not all(math.isnan(v) for v in values.values())
    }
    if not columns:
        raise ParseError(f"{name}: the file has none of its series")
    data = pd.DataFrame(columns).sort_index()
    return Dataset(
        data=data / 100.0 if spec.unit is Unit.RATIO else data,
        provenance=provenance,
        frequency=spec.frequency,
        unit=spec.unit,
        return_kind=None,
        currency=None,
        availability=spec.availability,
        notes=(spec.note, "Source: Bank for International Settlements."),
    )


def _table(
    content: bytes, dataset: str, columns: list[str], words: list[str]
) -> Iterator[list[str]]:
    """Yield ``columns`` of the lines that hold all of ``words``."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = archive.namelist()
            if names != [f"{dataset}_csv_flat.csv"]:
                raise ParseError(f"the zip must hold {dataset}_csv_flat.csv only, found {names}")
            with archive.open(names[0]) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                header = next(csv.reader([text.readline()]), [])
                if lacking := [name for name in columns if name not in header]:
                    raise ParseError(f"{dataset}: the file lacks the columns {lacking}")
                at = [header.index(name) for name in columns]
                for row in csv.reader(x for x in text if all(word in x for word in words)):
                    if len(row) != len(header):
                        raise ParseError(f"{dataset}: a row of {len(row)} fields: {row[:8]}")
                    yield [row[i] for i in at]
    except zipfile.BadZipFile as exc:
        raise ParseError("content is not a valid zip file") from exc
    except UnicodeDecodeError as exc:
        raise ParseError("content is not UTF-8 text") from exc


def _chosen(content: bytes, spec: _Indicator) -> Iterator[tuple[str, str, str]]:
    """Yield area, date and value of the rows with every value of ``where``."""
    columns, wanted = [*spec.where], [*spec.where.values()]
    for row in _table(content, spec.dataset, [*columns, spec.area, _TIME, _VALUE], wanted):
        if row[: len(wanted)] == wanted and row[-2]:
            yield row[-3][:2], row[-2], row[-1]


def _commercial(content: bytes) -> Iterator[tuple[str, str, str]]:
    """Yield area, quarter and value of the series of :data:`COMMERCIAL_SERIES`.

    A monthly series gives each quarter its last month's value.
    """
    columns = [
        "COVERED_AREA:Covered area", "RE_TYPE:Real estate type", _FREQ,
        "PRICED_UNIT:Priced unit", _AREA, _TIME, _VALUE,
    ]  # fmt: skip
    for *series, unit, area, when, text in _table(content, BIS_COMMERCIAL_DATASET, columns, []):
        code = area[:2]
        if COMMERCIAL_SERIES.get(code) != tuple(series) or unit == _REAL_VALUES or not when:
            continue
        if series[-1] == _MONTHLY_WORD:
            year, month = when.split("-")
            if int(month) % 3:
                continue
            when = f"{year}-Q{int(month) // 3}"
        yield code, when, text


def _number(text: str, what: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ParseError(f"{what}: {text!r} is not a number") from None
    if not math.isfinite(value) or value <= 0.0:
        raise ParseError(f"{what}: unexpected value {text!r}")
    return value


def _dated(found: Mapping[str, float], frequency: Frequency, what: str) -> pd.Series:
    """Return a series by the end of its month or quarter; a skipped date raises."""
    freq = "M" if frequency is Frequency.MONTHLY else "Q"
    keys = sorted(found)
    try:
        periods = pd.PeriodIndex([key.replace("-Q", "Q") for key in keys], freq=freq)
    except ValueError as exc:
        raise ParseError(f"{what}: not a date: {exc}") from exc
    if len(gap := pd.period_range(periods[0], periods[-1], freq=freq).difference(periods)):
        raise ParseError(f"{what}: no value for {gap[0]}")
    return pd.Series([found[k] for k in keys], index=periods.to_timestamp(how="end").normalize())

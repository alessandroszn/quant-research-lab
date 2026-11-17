"""Jordà-Schularick-Taylor Macrohistory Database, release 6 (design note 14.1c).

Terms (read 2026-11-17, the release's documentation, p. 2): a Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 licence. Use must be non-commercial; the dataset must
be cited as Jordà, Schularick and Taylor (2017), and data on asset prices or rates of return as
Jordà, Knoll, Kuvshinov, Schularick and Taylor (2019); it may be shared only under the same
licence; commercial data providers may not integrate or resell it. The file is downloaded by
hand from macrohistory.net (an Excel workbook, not an API) and imported.

Source: ``JSTdatasetR6.xlsx``, one sheet ``Sheet1``, one row per country and year from 1870 to
2020, release 6 of July 2022. The header is pinned to release 6's 59 columns, so another
release is refused rather than read wrongly. Variables used (documentation, pp. 6-7), all
nominal and in the local currency of the time:

- ``eq_tr``: equity total return, ``[(p[t] + d[t]) / p[t-1]] - 1``;
- ``bond_tr``: government bond total return, ``[(p[t] + coupon[t]) / p[t-1]] - 1``;
- ``bill_rate``: the bill return of the year, ``coupon[t] / p[t-1]``;
- ``cpi``: consumer prices, index 1990 = 100;
- ``eq_tr_interp``, ``eq_capgain_interp``, ``eq_dp_interp``: 1 where JST interpolated the
  equity return, capital gain or dividend (exchange closures).

Nothing is filled: an empty cell stays missing.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.core.returns import ReturnKind
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.sheets import read_xlsx_rows
from qrlab.data.store import RawStore, StoredFile
from qrlab.data.user_csv import import_local_file

__all__ = [
    "DATASET",
    "JST_HEADER",
    "SOURCE",
    "TERMS",
    "import_jst",
    "parse_jst",
]

SOURCE = "jst"
DATASET = "JSTdatasetR6"
TERMS = (
    "Jorda-Schularick-Taylor Macrohistory Database, release 6: CC BY-NC-SA 4.0; non-commercial "
    "use only; cite Jorda, Schularick and Taylor (2017) and, for rates of return, Jorda, Knoll, "
    "Kuvshinov, Schularick and Taylor (2019); share only under the same licence"
)
JST_HEADER = (
    "year", "country", "iso", "ifs", "pop", "rgdpmad", "rgdpbarro", "rconsbarro", "gdp", "iy",
    "cpi", "ca", "imports", "exports", "narrowm", "money", "stir", "ltrate", "hpnom", "unemp",
    "wage", "debtgdp", "revenue", "expenditure", "xrusd", "tloans", "tmort", "thh", "tbus",
    "bdebt", "lev", "ltd", "noncore", "crisisJST", "crisisJST_old", "peg", "peg_strict",
    "peg_type", "peg_base", "JSTtrilemmaIV", "eq_tr", "housing_tr", "bond_tr", "bill_rate",
    "rent_ipolated", "housing_capgain_ipolated", "housing_capgain", "housing_rent_rtn",
    "housing_rent_yd", "eq_capgain", "eq_dp", "eq_capgain_interp", "eq_tr_interp",
    "eq_dp_interp", "bond_rate", "eq_div_rtn", "capital_tr", "risky_tr", "safe_tr",
)  # fmt: skip
"""Release 6's columns, in order."""
_SHEET = "Sheet1"
_RETURNS = ("eq_tr", "bond_tr", "bill_rate")
_FLAGS = ("eq_tr_interp", "eq_capgain_interp", "eq_dp_interp")


def import_jst(path: Path, store: RawStore, *, now: Callable[[], datetime]) -> StoredFile:
    """Copy the hand-downloaded workbook into the raw store with JST's source and terms."""
    return import_local_file(path, store, dataset=DATASET, now=now, source=SOURCE, terms=TERMS)


def parse_jst(content: bytes, provenance: Provenance) -> Dataset:
    """Parse release 6 into annual simple returns, one column per country and series.

    Columns are ``<ISO>.eq_tr``, ``<ISO>.bond_tr``, ``<ISO>.bill_rate`` and
    ``<ISO>.inflation``, the year-on-year change of JST's CPI (empty where either year's CPI
    is). The index is each year's 31 December. ``status`` lists, per year, the equity flags
    JST sets (``<ISO>.eq_tr_interp`` and so on, separated by spaces; empty when none).
    """
    if provenance.source != SOURCE or provenance.dataset != DATASET:
        raise ParseError(
            f"expected provenance {SOURCE}/{DATASET}, got {provenance.source}/{provenance.dataset}"
        )
    rows = read_xlsx_rows(content, sheet=_SHEET, skip_rows=0)
    header = tuple(rows[0])
    if header != JST_HEADER:
        raise ParseError(
            f"the header is not release 6's {len(JST_HEADER)} columns (got {len(header)}); "
            "another release is a new dataset"
        )
    position = {name: i for i, name in enumerate(JST_HEADER)}
    values: dict[tuple[int, str], dict[str, float]] = {}
    flags: dict[int, list[str]] = {}
    for line, row in enumerate(rows[1:], start=2):
        if not any(cell is not None for cell in row):
            continue
        year, iso = row[position["year"]], row[position["iso"]]
        if type(year) is not int or not isinstance(iso, str) or len(iso) != 3:
            raise ParseError(f"line {line}: year {year!r} and iso {iso!r} are not valid")
        if (year, iso) in values:
            raise ParseError(f"line {line}: {iso} {year} appears twice")
        record = {name: _number(row[position[name]], line, name) for name in (*_RETURNS, "cpi")}
        values[year, iso] = record
        for name in _FLAGS:
            flag = row[position[name]]
            if flag not in (None, 0, 1):
                raise ParseError(f"line {line}: {name} must be empty, 0 or 1, got {flag!r}")
            if flag == 1:
                flags.setdefault(year, []).append(f"{iso}.{name}")
    if not values:
        raise ParseError("the workbook has no data rows")
    years = sorted({year for year, _ in values})
    countries = sorted({iso for _, iso in values})
    index = pd.DatetimeIndex([pd.Timestamp(year=y, month=12, day=31) for y in years])
    columns: dict[str, list[float]] = {}
    for iso in countries:
        for name in _RETURNS:
            columns[f"{iso}.{name}"] = [values.get((y, iso), {}).get(name, math.nan) for y in years]
        cpi = pd.Series([values.get((y, iso), {}).get("cpi", math.nan) for y in years])
        columns[f"{iso}.inflation"] = (cpi / cpi.shift(1) - 1.0).tolist()
    status = pd.Series([" ".join(flags.get(y, [])) for y in years], index=index, dtype=object)
    return Dataset(
        data=pd.DataFrame(columns, index=index),
        provenance=provenance,
        frequency=Frequency.ANNUAL,
        unit=Unit.RETURN,
        return_kind=ReturnKind.SIMPLE,
        currency=None,
        availability="Annual history; release 6 of July 2022, revised in later releases.",
        notes=(
            "Nominal returns in each country's local currency of the time, as published.",
            "inflation: the year-on-year change of JST's CPI (index 1990 = 100), computed here.",
            "Years labelled by 31 December. Empty cells kept as missing; nothing interpolated "
            "here (JST's own interpolations are in the status).",
            "Cite Jorda, Schularick and Taylor (2017) and Jorda, Knoll, Kuvshinov, Schularick "
            "and Taylor (2019). CC BY-NC-SA 4.0.",
        ),
        status=status,
    )


def _number(cell: object, line: int, name: str) -> float:
    if cell is None:
        return math.nan
    if type(cell) not in (int, float):
        raise ParseError(f"line {line}: {name} {cell!r} is not a number")
    return float(cell)  # type: ignore[arg-type]  # an xlsx number is always finite

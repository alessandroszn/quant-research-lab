"""EIOPA: the monthly risk-free curve of the euro, built from euro swaps (design note 22.8).

Terms (recorded 2026-12-16): reproduction is authorised if the source is acknowledged.

Source: one ZIP a month, ``EIOPA_RFR_<YYYYMMDD>.zip``, downloaded by hand and stored as it is.
The file ``EIOPA_RFR_<YYYYMMDD>_Term_Structures.xlsx`` inside holds the sheet ``RFR_spot_no_VA``:
a menu row naming each currency's column (``Euro``), a row with the curve's code
(``EUR_<D>_<M>_<YYYY>_SWP_LLP_20_EXT_40_UFR_3.30``, day and month not padded), the parameters
(coupon frequency, last liquid point, convergence, ultimate forward rate, alpha, credit-risk
adjustment in basis points, volatility adjustment) and one rate for each maturity of 1 to 150
years.

**The rates are annually compounded spot rates, in decimals**, after the credit-risk adjustment
and without the volatility adjustment. The parser converts them with ``ln(1 + r)`` into
continuously compounded rates, as every other curve. Past the last liquid point (20 years for the
euro) the curve is EIOPA's Smith-Wilson extrapolation towards the ultimate forward rate, not market
rates; :data:`LIQUID_YEARS` says where. Only the euro's column is read.
"""

from __future__ import annotations

import io
import math
import re
import zipfile
from datetime import date

import pandas as pd

from qrlab.core.calendar import Frequency
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.data.sheets import MAX_PART_BYTES, read_xlsx_values_rows

__all__ = [
    "EIOPA_MATURITIES",
    "LIQUID_YEARS",
    "SOURCE",
    "TERMS",
    "eiopa_dataset",
    "parse_eiopa_curve",
]

SOURCE = "eiopa"
TERMS = "EIOPA: reproduction authorised if the source is acknowledged"
EIOPA_MATURITIES = tuple(range(1, 151))
"""The maturities (years) of the published curve."""
LIQUID_YEARS = 20
"""The euro curve's last liquid point: beyond it the rates are extrapolated."""
_SHEET = "RFR_spot_no_VA"
_COLUMN = "Euro"
_CODE = re.compile(r"^EUR_(\d{1,2})_(\d{1,2})_(\d{4})_SWP_LLP_(\d+)_")
_DATASET = re.compile(r"^EIOPA_RFR_(\d{8})$")
_PARAMETERS = ("Coupon_freq", "LLP", "Convergence", "UFR", "alpha", "CRA", "VA")


def eiopa_dataset(day: date) -> str:
    """Return the raw store's dataset name of the file for one month end."""
    return f"EIOPA_RFR_{day:%Y%m%d}"


def _workbook(content: bytes) -> bytes:
    try:
        archive = zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as exc:
        raise ParseError("content is not an EIOPA ZIP file") from exc
    with archive:
        names = [n for n in archive.namelist() if n.endswith("_Term_Structures.xlsx")]
        if len(names) != 1:
            raise ParseError(f"the ZIP holds {len(names)} Term_Structures workbooks, not one")
        info = archive.getinfo(names[0])
        if info.file_size > MAX_PART_BYTES:
            raise ParseError(f"{names[0]} is larger than {MAX_PART_BYTES} bytes once unpacked")
        return archive.read(info)


def _cells(rows: list[list[object]]) -> tuple[int, dict[str, object], dict[int, object], str]:
    """Return the euro's column, its parameters, its rates by maturity and its code."""
    menu = next((r for r in rows if "Main menu" in r), None)
    if menu is None or _COLUMN not in menu:
        raise ParseError(f"no menu row with a {_COLUMN!r} column in {_SHEET}")
    column = menu.index(_COLUMN)
    code = next(
        (str(r[column]) for r in rows if len(r) > column and _CODE.match(str(r[column]))), None
    )
    if code is None:
        raise ParseError(f"no curve code EUR_<D>_<M>_<YYYY>_SWP_... in the {_COLUMN} column")
    parameters: dict[str, object] = {}
    rates: dict[int, object] = {}
    for row in rows:
        if len(row) <= column:
            continue
        key = row[1] if len(row) > 1 else None
        if isinstance(key, str) and key in _PARAMETERS:
            parameters[key] = row[column]
        elif isinstance(key, (int, float)) and not isinstance(key, bool) and key == int(key):
            rates[int(key)] = row[column]
    return column, parameters, rates, code


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def parse_eiopa_curve(content: bytes, provenance: Provenance) -> Dataset:
    """Parse one month's EIOPA file into the euro's continuously compounded spot rates.

    One row, dated the curve's reference day, with one column ``R<nnn>`` per maturity of 1 to
    150 years, in decimals. The curve's code must give that day, and the raw store's dataset
    name, ``EIOPA_RFR_<YYYYMMDD>``, the same; the parameters must be the euro's documented ones
    (annual coupons, last liquid point 20 years).
    """
    rows = read_xlsx_values_rows(_workbook(content), sheet=_SHEET, skip_rows=0)
    _, parameters, rates, code = _cells(rows)
    match = _CODE.match(code)
    assert match is not None  # found by _cells
    day = date(int(match.group(3)), int(match.group(2)), int(match.group(1)))
    named = _DATASET.match(provenance.dataset)
    if named is None or named.group(1) != f"{day:%Y%m%d}":
        raise ParseError(
            f"the curve's code {code!r} is for {day}, the file's dataset is {provenance.dataset!r}"
        )
    if (
        _number(parameters.get("Coupon_freq")) != 1
        or _number(parameters.get("LLP")) != LIQUID_YEARS
    ):
        raise ParseError(
            f"the euro curve should have annual coupons and a last liquid point of "
            f"{LIQUID_YEARS} years, got {parameters.get('Coupon_freq')!r} and "
            f"{parameters.get('LLP')!r}"
        )
    if sorted(rates) != list(EIOPA_MATURITIES):
        raise ParseError(
            f"the euro curve should give maturities 1 to 150 years, got {len(rates)} of them"
        )
    values = {}
    for years in EIOPA_MATURITIES:
        rate = rates[years]
        if type(rate) is not float or not -0.1 < rate < 0.3:
            raise ParseError(f"the {years}-year rate is not a rate in decimals: {rate!r}")
        values[f"R{years:03d}"] = [math.log1p(rate)]
    cra = parameters.get("CRA")
    ufr = parameters.get("UFR")
    return Dataset(
        data=pd.DataFrame(values, index=pd.DatetimeIndex([pd.Timestamp(day)], name="date")),
        provenance=provenance,
        frequency=Frequency.MONTHLY,
        unit=Unit.RATE_PER_YEAR,
        return_kind=None,
        currency=None,
        availability="Published in the first days of the following month.",
        notes=(
            "Continuously compounded spot rates, ln(1 + r) of EIOPA's annually compounded ones, "
            "without the volatility adjustment.",
            f"Credit-risk adjustment {cra!r} basis points; ultimate forward rate {ufr!r} %; "
            f"extrapolated by Smith-Wilson beyond {LIQUID_YEARS} years.",
        ),
    )

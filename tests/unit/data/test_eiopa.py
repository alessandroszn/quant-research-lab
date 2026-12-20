"""EIOPA's monthly euro risk-free curve, on synthetic workbooks (design note 22.8)."""

from __future__ import annotations

import hashlib
import io
import math
import zipfile
from datetime import UTC, date, datetime

import openpyxl
import pytest

from qrlab.data.eiopa import (
    EIOPA_MATURITIES,
    LIQUID_YEARS,
    SOURCE,
    TERMS,
    eiopa_dataset,
    parse_eiopa_curve,
)
from qrlab.data.errors import ParseError
from qrlab.data.provenance import Provenance, Unit


def _rate(years: int) -> float:
    return 0.02 + 0.0005 * min(years, 40)


def _workbook(
    *, code: str = "EUR_31_10_2026_SWP_LLP_20_EXT_40_UFR_3.30", llp: float = 20.0,
    rates: dict[int, object] | None = None, column: str = "Euro",
) -> bytes:  # fmt: skip
    """Return a Term_Structures workbook laid out like EIOPA's, with a second currency beside."""
    book = openpyxl.Workbook()
    sheet = book.active
    assert sheet is not None
    sheet.title = "RFR_spot_no_VA"
    values = rates if rates is not None else {y: _rate(y) for y in EIOPA_MATURITIES}
    sheet.append([None])
    sheet.append([None, "Main menu", column, "Austria"])
    sheet.append([None, None, code, code.replace("EUR", "AT")])
    parameters: list[tuple[str, float | None]] = [
        ("Coupon_freq", 1), ("LLP", llp), ("Convergence", 40), ("UFR", 3.3), ("alpha", 0.06),
        ("CRA", 10), ("VA", None),
    ]  # fmt: skip
    for key, parameter in parameters:
        sheet.append([None, key, parameter, parameter])
    for years, rate in values.items():
        sheet.append([None, years, rate, 0.5])
    book.create_sheet("README-Production Notes")
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _zip(workbook: bytes, name: str = "EIOPA_RFR_20261031_Term_Structures.xlsx") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, workbook)
        archive.writestr("EIOPA_RFR_20261031_PD_CoD.xlsx", b"not read")
    return buffer.getvalue()


def _parse(content: bytes, dataset: str = "EIOPA_RFR_20261031") -> object:
    provenance = Provenance(
        source=SOURCE,
        dataset=dataset,
        url="file:EIOPA_RFR_20261031.zip",
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )
    return parse_eiopa_curve(content, provenance)


def test_the_euro_column_in_continuous_rates() -> None:
    dataset = _parse(_zip(_workbook()))
    frame = dataset.data  # type: ignore[attr-defined]
    assert frame.index.tolist() == [datetime(2026, 10, 31)]
    assert list(frame.columns) == [f"R{y:03d}" for y in EIOPA_MATURITIES]
    assert frame.loc["2026-10-31", "R010"] == pytest.approx(math.log(1.025), abs=1e-15)
    assert frame.loc["2026-10-31", "R150"] == pytest.approx(math.log(1.04), abs=1e-15)
    assert dataset.unit is Unit.RATE_PER_YEAR  # type: ignore[attr-defined]
    assert "Credit-risk adjustment 10" in dataset.notes[1]  # type: ignore[attr-defined]
    assert LIQUID_YEARS == 20


def test_unpadded_day_and_month_in_the_code() -> None:
    content = _zip(_workbook(code="EUR_31_1_2023_SWP_LLP_20_EXT_40_UFR_3.45"))
    dataset = _parse(content, "EIOPA_RFR_20230131")
    assert dataset.data.index[0] == datetime(2023, 1, 31)  # type: ignore[attr-defined]
    assert eiopa_dataset(date(2023, 1, 31)) == "EIOPA_RFR_20230131"


@pytest.mark.parametrize(
    ("content", "dataset", "message"),
    [
        (b"not a zip", "EIOPA_RFR_20261031", "not an EIOPA ZIP file"),
        (_zip(_workbook(), name="other.xlsx"), "EIOPA_RFR_20261031", "0 Term_Structures"),
        (_zip(_workbook()), "EIOPA_RFR_20261130", "is for 2026-10-31"),
        (_zip(_workbook(column="Euro area")), "EIOPA_RFR_20261031", "no menu row with a 'Euro'"),
        (_zip(_workbook(code="EUR_31_10_2026_OTHER")), "EIOPA_RFR_20261031", "no curve code"),
        (_zip(_workbook(llp=30.0)), "EIOPA_RFR_20261031", "last liquid point of 20"),
        (_zip(_workbook(rates=dict.fromkeys(range(1, 100), 0.03))), "EIOPA_RFR_20261031",
         "maturities 1 to 150 years, got 99"),
        (_zip(_workbook(rates={**dict.fromkeys(EIOPA_MATURITIES, 0.03), 7: 3.0})),
         "EIOPA_RFR_20261031", "7-year rate is not a rate in decimals"),
        (_zip(_workbook(rates={**dict.fromkeys(EIOPA_MATURITIES, 0.03), 7: "n/a"})),
         "EIOPA_RFR_20261031", "7-year rate"),
    ],
)  # fmt: skip
def test_a_changed_layout_is_refused(content: bytes, dataset: str, message: str) -> None:
    with pytest.raises(ParseError, match=message):
        _parse(content, dataset)

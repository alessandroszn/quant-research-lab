"""The Federal Reserve Board's nominal Treasury curve (design note 22.2).

Synthetic files in the real layout, read on 2026-12-16.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pytest

from qrlab.core.calendar import Frequency
from qrlab.data.errors import ParseError
from qrlab.data.federal_reserve import (
    SOURCE,
    TERMS,
    US_CURVE_DATASET,
    US_CURVE_MATURITIES,
    US_CURVE_URL,
    US_REAL_CURVE_DATASET,
    US_REAL_CURVE_MATURITIES,
    US_REAL_CURVE_URL,
    download_us_curve,
    download_us_real_curve,
    parse_us_curve,
    parse_us_real_curve,
)
from qrlab.data.provenance import Provenance, Unit
from qrlab.data.store import RawStore

PREAMBLE = [
    '"Note: This is not an official Federal Reserve statistical release."',
    "",
    "Series,Compounding Convention,Mnemonic(s)",
    "Zero-coupon yield,Continuously Compounded,SVENYXX",
    "Par yield,Coupon-Equivalent,SVENPYXX",
    "Parameters,N/A,BETA0 to TAU2",
    "",
]
COLUMNS = ["Date", "BETA0", "SVENPY01", *(f"SVENY{m:02d}" for m in US_CURVE_MATURITIES), "TAU2"]


def _row(day: str, rate: float | None, *, up_to: int = 30) -> str:
    """One day: ``rate`` plus a hundredth per year of maturity, blank beyond ``up_to``."""
    cells = [
        "NA" if rate is None or m > up_to else f"{rate + m / 100:.4f}" for m in US_CURVE_MATURITIES
    ]
    return ",".join([day, "3.9", "9.9999", *cells, "-999.99"])


ROWS = [_row("2026-11-27", 4.5), _row("2026-11-30", 4.6), _row("2026-12-01", 4.7)]


def _csv(
    rows: list[str] = ROWS, preamble: list[str] = PREAMBLE, columns: list[str] = COLUMNS
) -> bytes:
    return "\r\n".join([*preamble, ",".join(columns), *rows, ""]).encode()


def _provenance(content: bytes, dataset: str = US_CURVE_DATASET) -> Provenance:
    return Provenance(
        source=SOURCE,
        dataset=dataset,
        url=US_CURVE_URL,
        retrieved_at=datetime(2026, 12, 16, tzinfo=UTC),
        sha256=hashlib.sha256(content).hexdigest(),
        size_bytes=len(content),
        terms=TERMS,
    )


def _parse(content: bytes) -> object:
    return parse_us_curve(content, _provenance(content))


def test_the_zero_coupon_columns_are_read_and_no_other() -> None:
    content = _csv()
    dataset = parse_us_curve(content, _provenance(content))
    assert dataset.frequency is Frequency.DAILY
    assert dataset.unit is Unit.RATE_PER_YEAR
    assert dataset.currency is not None
    assert dataset.currency.code == "USD"
    assert list(dataset.data.columns) == [f"SVENY{m:02d}" for m in range(1, 31)]
    assert dataset.data.loc["2026-11-30", "SVENY10"] == pytest.approx(0.0470)
    assert dataset.data.loc["2026-12-01", "SVENY01"] == pytest.approx(0.0471)


def test_days_without_a_curve_are_left_out_and_short_curves_stay_blank() -> None:
    """Holidays are rows of NA; in 1961 the curve stops at seven years."""
    content = _csv(
        [_row("1961-06-30", 3.0, up_to=7), _row("1961-07-04", None), _row("1961-07-05", 3.1)]
    )
    frame = parse_us_curve(content, _provenance(content)).data
    assert [f"{d:%Y-%m-%d}" for d in frame.index] == ["1961-06-30", "1961-07-05"]
    assert frame.loc["1961-06-30", "SVENY07"] == pytest.approx(0.0307)
    assert frame["SVENY08"].isna().tolist() == [True, False]


def test_a_changed_file_is_refused() -> None:
    annual = [line.replace("Continuously Compounded", "Coupon-Equivalent") for line in PREAMBLE]
    with pytest.raises(ParseError, match="continuously compounded"):
        _parse(_csv(preamble=annual))
    with pytest.raises(ParseError, match="no header line"):
        _parse(_csv(columns=["Day", *COLUMNS[1:]]))
    with pytest.raises(ParseError, match="SVENY30"):
        _parse(_csv(columns=[c.replace("SVENY30", "OTHER") for c in COLUMNS]))
    with pytest.raises(ParseError, match="not a number"):
        _parse(_csv([ROWS[0].replace("4.6000", "n.a.", 1)]))
    with pytest.raises(ParseError, match="no valid rate"):
        _parse(_csv([ROWS[0].replace("4.6000", "-999.99", 1)]))
    with pytest.raises(ParseError, match="not a date"):
        _parse(_csv([ROWS[0].replace("2026-11-27", "27/11/2026")]))
    with pytest.raises(ParseError, match="strictly increasing"):
        _parse(_csv([ROWS[1], ROWS[0]]))
    with pytest.raises(ParseError, match="fields"):
        _parse(_csv([ROWS[0] + ",1"]))
    with pytest.raises(ParseError, match="no day with a curve"):
        _parse(_csv([_row("2026-11-26", None)]))
    with pytest.raises(ParseError, match="UTF-8"):
        _parse(b"\xff\xfe")


def test_the_provenance_must_name_the_file() -> None:
    content = _csv()
    with pytest.raises(ParseError, match="expected provenance"):
        parse_us_curve(content, _provenance(content, "feds200805"))


def test_the_download_is_recorded_with_its_terms(tmp_path: Path) -> None:
    class Fake:
        def fetch(self, url: str) -> bytes:
            assert url == US_CURVE_URL
            return _csv()

    stored = download_us_curve(
        Fake(), RawStore(tmp_path), now=lambda: datetime(2026, 12, 16, tzinfo=UTC)
    )
    assert stored.path.parent == tmp_path / "raw" / SOURCE / US_CURVE_DATASET
    assert stored.provenance.terms == TERMS


REAL_PREAMBLE = [
    '"Note: This is not an official Federal Reserve statistical release."',
    "",
    "Series,Compounding Convention,Mnemonic(s)",
    "TIPS Yields",
    "Zero-coupon,Continuously Compounded,TIPSYXX",
    "Par,Coupon-Equivalent,TIPSPYXX",
    "Inflation Compensation",
    "Zero-coupon,Continuously Compounded,BKEVENXX",
    "",
]
REAL_COLUMNS = ["Date", "BETA0", "BKEVEN10", *(f"TIPSY{m:02d}" for m in US_REAL_CURVE_MATURITIES)]


def _real_row(day: str, rate: float | None) -> str:
    cells = ["NA" if rate is None else f"{rate + m / 100:.4f}" for m in US_REAL_CURVE_MATURITIES]
    return ",".join([day, "NA" if rate is None else "3.0", "2.1", *cells])


def test_the_real_curve_reads_its_zero_coupon_columns() -> None:
    """The TIPS file of 2026-12-16: 2 to 20 years, from 4 January 1999."""
    rows = [
        _real_row("1999-01-04", 3.8),
        _real_row("1999-01-05", None),
        _real_row("1999-01-06", 3.9),
    ]
    content = _csv(rows, REAL_PREAMBLE, REAL_COLUMNS)
    dataset = parse_us_real_curve(content, _provenance(content, US_REAL_CURVE_DATASET))
    assert list(dataset.data.columns) == [f"TIPSY{m:02d}" for m in range(2, 21)]
    assert [f"{d:%Y-%m-%d}" for d in dataset.data.index] == ["1999-01-04", "1999-01-06"]
    assert dataset.data.loc["1999-01-06", "TIPSY10"] == pytest.approx(0.0400)
    assert dataset.currency is not None
    assert dataset.currency.code == "USD"
    nominal = [line.replace("TIPSYXX", "SVENYXX") for line in REAL_PREAMBLE]
    with pytest.raises(ParseError, match="continuously compounded"):
        parse_us_real_curve(
            _csv(rows, nominal, REAL_COLUMNS), _provenance(content, US_REAL_CURVE_DATASET)
        )
    with pytest.raises(ParseError, match="expected provenance"):
        parse_us_real_curve(content, _provenance(content, US_CURVE_DATASET))


def test_the_real_curve_download_is_recorded(tmp_path: Path) -> None:
    class Fake:
        def fetch(self, url: str) -> bytes:
            assert url == US_REAL_CURVE_URL
            return _csv([_real_row("1999-01-04", 3.8)], REAL_PREAMBLE, REAL_COLUMNS)

    stored = download_us_real_curve(
        Fake(), RawStore(tmp_path), now=lambda: datetime(2026, 12, 16, tzinfo=UTC)
    )
    assert stored.path.parent == tmp_path / "raw" / SOURCE / US_REAL_CURVE_DATASET

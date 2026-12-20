"""The zero curves a swap is valued on, from stored data (design note 22.8)."""

from __future__ import annotations

from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from qrlab.blocks import CURVE_YEARS, CURVES, curve_datasets, curve_rates
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.bank_of_england import UK_CURVE_DATASET
from qrlab.data.federal_reserve import US_CURVE_DATASET
from qrlab.data.provenance import Dataset, Provenance, Unit


def _dataset(name: str, frame: pd.DataFrame) -> Dataset:
    provenance = Provenance(
        source="test", dataset=name, url=f"file:{name}", sha256="0" * 64, size_bytes=1,
        retrieved_at=datetime(2026, 12, 20, tzinfo=UTC), terms="test",
    )  # fmt: skip
    return Dataset(frame, provenance, Frequency.DAILY, Unit.RATE_PER_YEAR, None, None, "test")


DAYS = pd.DatetimeIndex(["2026-09-30", "2026-10-29", "2026-10-30"])


def _rates(day: int) -> list[float]:
    return [0.02 + 0.001 * y + 0.0001 * day for y in CURVE_YEARS]


def _ecb() -> dict[str, Dataset]:
    out = {}
    for years in CURVE_YEARS:
        values = [_rates(d)[years - 1] for d in range(len(DAYS))]
        frame = pd.DataFrame({f"SR_{years}Y": values}, index=DAYS)
        out[f"yc_aaa_spot_{years}y"] = _dataset(f"yc_aaa_spot_{years}y", frame)
    return out


def _us(missing_last: bool = False) -> dict[str, Dataset]:
    table = {f"SVENY{y:02d}": [_rates(d)[y - 1] for d in range(len(DAYS))] for y in CURVE_YEARS}
    frame = pd.DataFrame(table, index=DAYS)
    if missing_last:
        frame.loc[DAYS[-1], "SVENY30"] = np.nan
    return {US_CURVE_DATASET: _dataset(US_CURVE_DATASET, frame)}


def test_the_last_complete_day_in_the_month() -> None:
    curve = curve_rates("euro_aaa", _ecb(), date(2026, 10, 31))
    assert curve.day == date(2026, 10, 30)
    assert curve.maturities == tuple(float(y) for y in CURVE_YEARS)
    assert curve.rates == pytest.approx(_rates(2), abs=1e-15)
    assert curve.currency == "EUR"
    assert curve_rates("euro_aaa", _ecb(), None).day == date(2026, 10, 30)
    assert curve_rates("euro_aaa", _ecb(), date(2026, 9, 30)).day == date(2026, 9, 30)


def test_a_day_with_a_maturity_missing_is_skipped() -> None:
    assert curve_rates("us", _us(missing_last=True), date(2026, 10, 31)).day == date(2026, 10, 29)


def test_a_curve_is_never_carried_from_another_month() -> None:
    with pytest.raises(ValidationError, match="is 2026-09-30, in another month"):
        curve_rates("euro_aaa", _ecb(), date(2026, 10, 15))
    with pytest.raises(ValidationError, match="no day with every maturity"):
        curve_rates("euro_aaa", _ecb(), date(2026, 8, 31))


def test_the_datasets_each_curve_reads() -> None:
    assert curve_datasets("euro_aaa", None) == tuple(f"yc_aaa_spot_{y}y" for y in CURVE_YEARS)
    assert curve_datasets("german", None)[9] == "bund_spot_10y"
    assert curve_datasets("us", None) == (US_CURVE_DATASET,)
    assert curve_datasets("uk", None) == (UK_CURVE_DATASET,)
    assert curve_datasets("eiopa_euro", date(2026, 10, 31)) == ("EIOPA_RFR_20261031",)
    assert {c.currency for c in CURVES.values()} == {"EUR", "USD", "GBP"}


def test_eiopa_needs_its_date() -> None:
    with pytest.raises(ValidationError, match="eiopa_euro curve needs as_of"):
        curve_datasets("eiopa_euro", None)


def test_eiopa_reads_its_one_row() -> None:
    day = pd.DatetimeIndex([pd.Timestamp("2026-10-31")])
    frame = pd.DataFrame({f"R{y:03d}": [0.03] for y in range(1, 151)}, index=day)
    data = {"EIOPA_RFR_20261031": _dataset("EIOPA_RFR_20261031", frame)}
    curve = curve_rates("eiopa_euro", data, date(2026, 10, 31))
    assert curve.day == date(2026, 10, 31)
    assert len(curve.rates) == 30


def test_unknown_curves_and_missing_data_are_refused() -> None:
    with pytest.raises(ValidationError, match="curve must be one of"):
        curve_rates("japan", {}, None)
    with pytest.raises(ValidationError, match=r"missing source data \['yc_aaa_spot_1y'"):
        curve_rates("euro_aaa", {}, None)
    partial = _us()
    partial[US_CURVE_DATASET] = _dataset(
        US_CURVE_DATASET, partial[US_CURVE_DATASET].data.drop(columns="SVENY17")
    )
    with pytest.raises(ValidationError, match="no 17-year rate"):
        curve_rates("us", partial, None)

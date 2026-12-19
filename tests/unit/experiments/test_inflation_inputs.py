"""The US and UK price indices and the TIPS curve as the building-block kinds load them (22.2b)."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pandas as pd
import pytest

from qrlab.blocks import block_returns
from qrlab.core.calendar import Frequency
from qrlab.data.automated import AUTOMATED
from qrlab.data.bls import CPI_DATASETS, DISCLAIMER
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.experiments.dataset_names import dataset_name
from qrlab.experiments.kinds import _blocks as b


def test_every_new_file_has_an_input_a_name_and_a_download() -> None:
    inputs = {"us_real_curve": "feds200805", "uk_cpi": "D7BT"}
    inputs |= {
        f"us_cpi_{first}": f"CUUR0000SA0_{first}_{first + 9}" for first in range(1921, 2022, 10)
    }
    assert len(inputs) == 13
    for name, dataset in inputs.items():
        assert b.INPUTS[name] == dataset
        assert b.source_of(dataset) == AUTOMATED[dataset]
        assert dataset_name(dataset, "en") != dataset
        assert dataset_name(dataset, "it") != dataset
    assert dataset_name("CUUR0000SA0_2021_2030", "it") == (
        "Prezzi al consumo USA, CPI-U, dal 2021 al 2030 (Bureau of Labor Statistics)"
    )


def _cpi(name: str, values: dict[str, float], retrieved: datetime) -> Dataset:
    frame = pd.DataFrame(
        {"CPI": list(values.values())},
        index=pd.DatetimeIndex([pd.Timestamp(m) + pd.offsets.MonthEnd(0) for m in values]),
    )
    provenance = Provenance(
        source="bls", dataset=name, url="https://api.bls.gov/x", retrieved_at=retrieved,
        sha256="0" * 64, size_bytes=1, terms="test",
    )  # fmt: skip
    return Dataset(frame, provenance, Frequency.MONTHLY, Unit.INDEX_LEVEL, None, None, "test")


def _us_cpi(last: str) -> dict[str, Dataset]:
    """CPI-U from August 2025, October unpublished as in the Bureau's file."""
    months = {"2025-08": 323.976, "2025-09": 324.800, "2025-10": math.nan, "2025-11": 324.122}
    months = {m: v for m, v in months.items() if m <= last}
    early = datetime(2026, 12, 1, tzinfo=UTC)
    out = {name: _cpi(name, {}, early) for name in CPI_DATASETS[:-1]}
    out[CPI_DATASETS[-1]] = _cpi(CPI_DATASETS[-1], months, datetime(2026, 12, 18, tzinfo=UTC))
    return out


def _text(last: str) -> str:
    data = _us_cpi(last)
    history = block_returns(["us_inflation"], data, currency="native", real=False)
    return " ".join(b.block_notices(history, data, {}, own=False, cut_notes=[]))


def test_the_bureau_is_cited_with_the_latest_date_of_access() -> None:
    text = _text("2025-09")
    assert "U.S. Bureau of Labor Statistics, accessed 2026-12-18. " + DISCLAIMER in text
    assert "October 2025" not in text  # the window ends in September
    assert "Federal Reserve" not in text
    assert "inflation-linked blocks are a model" not in text


def test_october_2025_is_reported_when_the_window_covers_it() -> None:
    """October +0.2475 % and November -0.4552 %: their product is 324.122 / 324.800."""
    data = _us_cpi("2025-11")
    history = block_returns(["us_inflation"], data, currency="native", real=False)
    october, november = history.returns["us_inflation"].loc[["2025-10-31", "2025-11-30"]]
    assert october == pytest.approx(325.604 / 324.800 - 1, abs=1e-12)
    assert (1 + october) * (1 + november) == pytest.approx(324.122 / 324.800, abs=1e-12)
    assert "325.604, the value the US Treasury used" in _text("2025-11")


def test_a_run_in_real_dollars_names_its_index() -> None:
    data = _us_cpi("2025-11")
    history = block_returns(["us_inflation"], data, currency="USD", real=True)
    assert history.returns["us_inflation"].abs().max() < 1e-12  # inflation in real terms is nil
    notices = b.block_notices(history, data, {}, own=False, cut_notes=[])
    assert "Real terms are deflated by the US CPI-U, month by month." in notices

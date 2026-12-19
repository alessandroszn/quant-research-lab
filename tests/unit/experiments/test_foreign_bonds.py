"""The US, UK and Swiss curves and SONIA as the building-block kinds load them (note 22.2a)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from qrlab.blocks import block_returns
from qrlab.data.automated import AUTOMATED
from qrlab.data.federal_reserve import US_CURVE_MATURITIES
from qrlab.experiments.dataset_names import DATASET_NAMES
from qrlab.experiments.kinds import _blocks as b

INPUTS = {
    "us_curve": ("feds200628", "federal_reserve"),
    "uk_curve": ("glcnominalmonthedata", "bank_of_england"),
    "swiss_curve": ("confederation_spot_rates", "snb"),
    "sonia": ("sonia", "bank_of_england"),
}


def test_every_new_file_has_an_input_a_name_and_a_download() -> None:
    for name, (dataset, source) in INPUTS.items():
        assert b.INPUTS[name] == dataset
        assert b.source_of(dataset) == AUTOMATED[dataset] == source
        assert dataset in DATASET_NAMES


def _us_file(path: Path) -> Path:
    names = [f"SVENY{m:02d}" for m in US_CURVE_MATURITIES]
    lines = ["Zero-coupon yield,Continuously Compounded,SVENYXX", "", ",".join(["Date", *names])]
    for day, nine, ten in (
        ("2026-10-30", "4.9", "4.9324"),
        ("2026-11-30", "4.9166", "4.9667"),
        ("2026-12-01", "5", "5"),
    ):
        rates = {"SVENY09": nine, "SVENY10": ten}
        lines.append(",".join([day, *(rates.get(n, "4") for n in names)]))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _sonia_file(path: Path) -> Path:
    days = pd.bdate_range("2026-09-28", "2026-12-01")
    rows = [f"{d:%d %b %Y},3.65" for d in days]
    path.write_text("\n".join(["DATE,IUDSOIA", *rows]), encoding="utf-8")
    return path


def test_a_run_gets_the_returns_and_the_sources_to_cite(tmp_path: Path) -> None:
    """US 10 years as by hand, +0.120774 %, and pound cash at 0.01 % a day.

    Cash: 2 nights from Friday 30 October, 3 over each of four weekends and 16 single nights.
    """
    data = {
        "feds200628": b.load(_us_file(tmp_path / "us.csv"), "feds200628"),
        "sonia": b.load(_sonia_file(tmp_path / "sonia.csv"), "sonia"),
    }
    assert data["sonia"].provenance.source == "bank_of_england"
    assert "Open Government Licence" in data["sonia"].provenance.terms
    history = block_returns(["us_gov_10y", "uk_cash"], data, currency="native", real=False)
    assert history.returns.index.tolist() == [pd.Timestamp("2026-11-30")]
    november = history.returns.iloc[0]
    assert november["us_gov_10y"] == pytest.approx(0.00120774128, abs=1e-10)
    assert november["uk_cash"] == pytest.approx(1.0002 * 1.0003**4 * 1.0001**16 - 1, rel=1e-9)
    text = " ".join(b.block_notices(history, data, {}, own=False, cut_notes=[]))
    assert "constant-maturity zero-coupon bond on the central bank's curve" in text
    assert "Board of Governors of the Federal Reserve System" in text
    assert "Open Government Licence v3.0" in text
    assert "Swiss National Bank" not in text
    assert "gilt" not in text

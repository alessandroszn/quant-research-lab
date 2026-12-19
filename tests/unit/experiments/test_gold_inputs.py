"""Gold as the building-block kinds load it (design note 22.3).

By hand: in euros, gold's December 2010 return is the Eurosystem's own, -0.8433 %, since the
dollar return was made from it at the same rates; January 2011 is the SNB's -5.9025 % in dollars,
times 1.3362 / 1.3692 dollars per euro: (1 - 0.059025) * 1.3362 / 1.3692 - 1 = -8.1704 %.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest

from qrlab.blocks import block_returns
from qrlab.core.calendar import Frequency
from qrlab.core.money import Currency
from qrlab.data.automated import AUTOMATED
from qrlab.data.provenance import Dataset, Provenance, Unit
from qrlab.experiments.dataset_names import dataset_name
from qrlab.experiments.kinds import _blocks as b


def test_every_new_file_has_an_input_a_name_and_a_download() -> None:
    inputs = {
        "snb_reserves": "snbimfra_gold",
        "eurosystem_gold_value": "eurosystem_gold_value",
        "eurosystem_gold_ounces": "eurosystem_gold_ounces",
    }
    for name, dataset in inputs.items():
        assert b.INPUTS[name] == dataset
        assert b.source_of(dataset) == AUTOMATED[dataset]
        assert dataset_name(dataset, "en") != dataset
        assert dataset_name(dataset, "it") != dataset


def _dataset(source: str, name: str, frame: pd.DataFrame, currency: str | None) -> Dataset:
    provenance = Provenance(
        source=source, dataset=name, url="https://example.org/x", sha256="0" * 64, size_bytes=1,
        retrieved_at=datetime(2026, 12, 18, tzinfo=UTC), terms="test",
    )  # fmt: skip
    unit = Unit.FX_RATE if name == "eurofxref-hist" else Unit.AMOUNT
    frequency = Frequency.DAILY if name == "eurofxref-hist" else Frequency.MONTHLY
    code = None if currency is None else Currency(currency)
    return Dataset(frame, provenance, frequency, unit, None, code, "test")


def _months(*months: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp(f"{m}-01") + pd.offsets.MonthEnd(0) for m in months])


DATA = {
    "snbimfra_gold": _dataset(
        "snb", "snbimfra_gold",
        pd.DataFrame({"VALUE_USD": [47161.89828803, 44378.14688192], "OUNCES": [33.439516] * 2},
                     index=_months("2010-12", "2011-01")),
        "USD",
    ),
    "eurosystem_gold_value": _dataset(
        "ecb", "eurosystem_gold_value",
        pd.DataFrame({"GOLD_EUR": [369335.42610401596, 366190.16728408926]},
                     index=_months("2010-11", "2010-12")),
        "EUR",
    ),
    "eurosystem_gold_ounces": _dataset(
        "ecb", "eurosystem_gold_ounces",
        pd.DataFrame({"OUNCES": [346.9911, 346.9621]}, index=_months("2010-11", "2010-12")), None,
    ),
    "eurofxref-hist": _dataset(
        "ecb", "eurofxref-hist",
        pd.DataFrame({"USD": [1.2998, 1.3362, 1.3692]},
                     index=pd.DatetimeIndex(["2010-11-30", "2010-12-31", "2011-01-31"])),
        "EUR",
    ),
}  # fmt: skip


def test_gold_in_dollars_and_in_euros() -> None:
    dollars = block_returns(["gold_implied"], DATA, currency="native", real=False)
    assert dollars.returns["gold_implied"].tolist() == pytest.approx(
        [0.019335, -0.059025], abs=1e-6
    )
    euros = block_returns(["gold_implied"], DATA, currency="EUR", real=False)
    assert euros.returns["gold_implied"].tolist() == pytest.approx([-0.008433, -0.081704], abs=1e-6)


def test_a_run_with_gold_says_what_it_is_and_where_it_comes_from() -> None:
    history = block_returns(["gold_implied"], DATA, currency="native", real=False)
    notices = b.block_notices(history, DATA, {}, own=False, cut_notes=[])
    text = " ".join(notices)
    assert "implied by central banks' reserves" in text
    assert "LBMA Gold Price, a licensed benchmark" in text
    assert "is not published" in text
    assert "Source: Swiss National Bank (gold reserves); for non-commercial use." in notices
    assert b.check_terms(["gold_implied"], "native", False, ()) == [history.blocks[0]]

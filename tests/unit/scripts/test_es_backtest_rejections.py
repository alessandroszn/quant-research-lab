"""The script behind the methodology page's rejection table (design note 19.1)."""

from __future__ import annotations

import es_backtest_rejections as script
import numpy as np
import pytest


def test_a_wrong_model_is_rejected_more_than_the_true_law(rng: np.random.Generator) -> None:
    settings = {"repetitions": 30, "forecasts": 250, "draws": 999, "rng": rng}
    true, _ = script.rejection_rates(script.CASES[0], **settings)  # type: ignore[arg-type]
    wrong, _ = script.rejection_rates(script.CASES[-1], **settings)  # type: ignore[arg-type]
    assert wrong > true + 0.2


def test_the_table_has_a_row_for_every_case(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(script, "FORECASTS", 250)
    assert script.main(repetitions=2) == 0
    out = capsys.readouterr().out
    assert out.count("\n| normal |") + out.count("\n| t4 |") == len(script.CASES)
    assert "| normal | true | 97.5 % | none |" in out

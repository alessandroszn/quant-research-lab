"""The synthetic daily returns of the EVT risk example (design note 16.1)."""

from __future__ import annotations

from pathlib import Path

import make_example_daily_returns as daily
import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).parents[3]


def test_the_committed_file_is_the_generated_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(daily, "OUTPUT", tmp_path / "daily_returns.csv")
    monkeypatch.setattr(daily, "ROOT", tmp_path)
    assert daily.main() == 0
    assert "wrote daily_returns.csv" in capsys.readouterr().out
    committed = (ROOT / "examples" / "data" / "daily_returns.csv").read_bytes()
    assert (tmp_path / "daily_returns.csv").read_bytes() == committed, (
        "run uv run python scripts/make_example_daily_returns.py"
    )


def test_the_returns_have_fat_tails_and_clustered_volatility() -> None:
    returns = daily.daily_returns()
    assert list(returns.columns) == ["equity_world", "equity_em", "bonds"]
    assert len(returns) == daily.DAYS
    assert returns.index.is_monotonic_increasing
    world = returns["equity_world"].to_numpy()
    assert stats.kurtosis(world) > 3.0  # a normal has 0
    squared = (world - world.mean()) ** 2
    assert np.corrcoef(squared[:-1], squared[1:])[0, 1] > 0.1  # volatility clusters

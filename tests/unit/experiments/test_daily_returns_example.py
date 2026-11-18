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


def test_garch_on_the_example_against_arch_and_the_truth() -> None:
    # equity_world is 0.0003 plus a GARCH(1,1) with omega 2e-6, alpha 0.08, beta 0.90 and
    # Student-t(4) innovations (design note 16.2). The fit equals arch's on the same data. On
    # this one history omega and beta land 3.0 and 2.6 standard errors from the truth (recorded
    # in the note's results); nu and the persistence are close to it.
    from arch import arch_model

    from qrlab.risk import GarchSpec, fit_garch

    returns = daily.daily_returns()["equity_world"]
    fit = fit_garch(returns, GarchSpec("garch", "t", "constant"))
    theirs = arch_model(returns * 100.0, mean="constant", vol="garch", p=1, q=1, dist="t",
                        rescale=False).fit(disp="off").params.to_numpy()  # fmt: skip
    ours = [fit.params["mu"] * 100.0, fit.params["omega"] * 1e4, fit.params["alpha"],
            fit.params["beta"], fit.params["nu"]]  # fmt: skip
    assert ours == pytest.approx(theirs, rel=0.01)
    assert abs(fit.params["nu"] - daily.DEGREES) < 2.0 * fit.std_errors["nu"]
    assert fit.persistence == pytest.approx(daily.ALPHA + daily.BETA, abs=0.01)

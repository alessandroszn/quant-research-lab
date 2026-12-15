"""How often the expected-shortfall tests reject at the 5 % level (design note 19.1).

Usage, from the repository root: ``uv run python scripts/es_backtest_rejections.py``

Every number is simulated from stated laws with fixed seeds: no real data. The output is the
table of ``docs/methodology/expected-shortfall-backtests.md``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from qrlab.risk import (
    TailLaw,
    es_backtest,
    historical_tail_law,
    normal_tail_law,
    rolling_tail_laws,
)

__all__ = ["CASES", "Case", "main", "rejection_rates"]

SEED = 20261215
LEVEL = 0.05
FORECASTS, DRAWS, REPETITIONS = 500, 999, 1000
DAILY = 0.01  # the true volatility of every law


@dataclass(frozen=True)
class Case:
    """One row: the law of the data, the forecasting method and its window."""

    data: str  # normal or t4
    forecast: str  # true, normal or historical
    confidence: float
    window: int


CASES = (
    Case("normal", "true", 0.975, 2),
    Case("normal", "normal", 0.975, 250),
    Case("normal", "historical", 0.975, 250),
    Case("normal", "historical", 0.975, 1000),
    Case("normal", "historical", 0.99, 500),
    Case("t4", "historical", 0.975, 250),
    Case("t4", "normal", 0.975, 250),
)


def _model(case: Case) -> Callable[[pd.Series], TailLaw]:
    if case.forecast == "historical":
        return lambda r: historical_tail_law(r, confidence=case.confidence)
    if case.forecast == "normal":
        return lambda r: normal_tail_law(r, confidence=case.confidence)
    z = float(stats.norm.ppf(1.0 - case.confidence))
    es = DAILY * float(stats.norm.pdf(z)) / (1.0 - case.confidence)
    law = TailLaw(case.confidence, -DAILY * z, es, lambda u: DAILY * stats.norm.ppf(u))
    return lambda r: law


def rejection_rates(
    case: Case, *, repetitions: int, forecasts: int, draws: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Return how often Z1 and Z2 reject at 5 %; Z1 among the histories with a hit."""
    n = case.window + forecasts
    index = pd.bdate_range("2000-01-03", periods=n)
    model = _model(case)
    pvalues = np.empty((repetitions, 2))
    for i in range(repetitions):
        draw = rng.standard_normal(n) if case.data == "normal" else rng.standard_t(4, n) / 2**0.5
        returns = pd.Series(DAILY * draw, index=index)
        laws = rolling_tail_laws(returns, window=case.window, model=model)
        test = es_backtest(
            returns.iloc[case.window :], laws, confidence=case.confidence, draws=draws, rng=rng
        )
        pvalues[i] = test.z1_pvalue, test.z2_pvalue
    rejected = pvalues <= LEVEL
    defined = np.isfinite(pvalues[:, 0])
    return float(rejected[defined, 0].mean()), float(rejected[:, 1].mean())


def main(repetitions: int = REPETITIONS) -> int:
    """Print the table in Markdown."""
    error = math.sqrt(LEVEL * (1.0 - LEVEL) / repetitions)
    print(f"{repetitions} repetitions, {FORECASTS} forecasts, {DRAWS} draws, seed {SEED}; ", end="")
    print(f"simulation error at the 5 % level: {100 * error:.1f} points\n")
    print("| Data | Forecast | Confidence | Window | Z1 | Z2 |\n|---|---|---|---|---|---|")
    for case, seed in zip(CASES, np.random.SeedSequence(SEED).spawn(len(CASES)), strict=True):
        z1, z2 = rejection_rates(case, repetitions=repetitions, forecasts=FORECASTS, draws=DRAWS,
                                 rng=np.random.default_rng(seed))  # fmt: skip
        window = "none" if case.forecast == "true" else f"{case.window:,}"
        print(
            f"| {case.data} | {case.forecast} | {100 * case.confidence:g} % | {window} "
            f"| {100 * z1:.1f} % | {100 * z2:.1f} % |",
            flush=True,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover - run by hand for the methodology page
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.exit(main())

r"""An allocation of building blocks through history (design note 14.2a).

The portfolio is held by the library's backtest engine with fixed target weights: buy and
hold, or rebalanced on a calendar or when a weight leaves its band, judged at each period's
close on the weights after that period's returns (nothing from the future is used). The net
ledger pays proportional and fixed costs and capital-gains tax; the gross ledger does not.

Real values divide the nominal values by a price index built from the period inflation of the
run's terms, :math:`I_0 = 1` and :math:`I_t = I_{t-1}(1 + \pi_t)`; costs and taxes are paid on
nominal amounts, as they are in life.

Everything here describes one historical path. Rolling windows overlap: their counts and
shares describe the past and are not probabilities.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from qrlab.backtest.engine import (
    BacktestResult,
    Financing,
    Policy,
    TradeOnSignal,
    run_backtest_targets,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.lab.episodes import Episode
from qrlab.metrics import drawdown_episodes, max_drawdown
from qrlab.optimization.rebalancing import CostModel
from qrlab.simulation.plan import TaxModel

__all__ = [
    "PERIODS_PER_YEAR",
    "check_weights",
    "deep_drawdowns",
    "episode_block_returns",
    "episode_table",
    "hold",
    "label",
    "price_index",
    "rolling_table",
]

PERIODS_PER_YEAR = {Frequency.MONTHLY: 12, Frequency.ANNUAL: 1}
_LABEL = {Frequency.MONTHLY: "%Y-%m", Frequency.ANNUAL: "%Y"}
_WEIGHT_TOLERANCE = 1e-9


def label(day: pd.Timestamp, frequency: Frequency) -> str:
    """Return a period's label: ``YYYY-MM`` for months, ``YYYY`` for years."""
    return f"{day:{_LABEL[frequency]}}"


def check_weights(
    weights: Mapping[str, float], blocks: Sequence[str], *, signed: bool = False
) -> pd.Series:
    """Return the weights in the order of ``blocks``: long only, adding up to 1.

    ``signed`` (a margin account, step 22.7): any finite weights, negative ones included, adding
    up to anything; the rest is the account's cash.
    """
    unknown = sorted(set(weights) - set(blocks))
    if unknown:
        raise ValidationError(f"weights for blocks not chosen: {unknown}")
    missing = [b for b in blocks if b not in weights]
    if missing:
        raise ValidationError(f"no weight for {missing}")
    series = pd.Series({b: float(weights[b]) for b in blocks}, dtype=float)  # empty: no weight
    if signed:
        if not np.isfinite(series.to_numpy()).all():
            raise ValidationError("weights must be finite")
        return series
    if not np.isfinite(series.to_numpy()).all() or (series < 0).any():
        raise ValidationError("weights must be finite and not negative (long only)")
    if abs(float(series.sum()) - 1.0) > _WEIGHT_TOLERANCE:
        raise ValidationError(f"weights must add up to 1, they add up to {float(series.sum())}")
    return series


def hold(
    returns: pd.DataFrame,
    weights: pd.Series,
    *,
    policy: Policy | None,
    costs: CostModel,
    tax: TaxModel | None,
    initial_value: Money,
    flows: pd.Series | None = None,
    financing: Financing | None = None,
) -> BacktestResult:
    """Hold ``weights`` through ``returns``; ``policy`` ``None`` is buy and hold.

    ``flows`` (14.2b): contributions (+) and withdrawals (-) at the start of their periods.
    ``financing`` (22.7): a margin account, for signed weights.
    """
    no_targets = pd.DataFrame(columns=returns.columns, index=pd.DatetimeIndex([]), dtype=float)
    return run_backtest_targets(
        returns,
        no_targets,
        execution_lag=1,  # no signal is ever traded: the lag never applies
        policy=TradeOnSignal() if policy is None else policy,
        costs=costs,
        taxes=tax,
        initial_weights=weights,
        initial_value=initial_value,
        long_only=financing is None,
        flows=flows,
        financing=financing,
    )


def price_index(inflation: pd.Series, periods: pd.DatetimeIndex) -> pd.Series:
    """Return the price index on ``periods``, 1 before the first, from period inflation."""
    values = inflation.reindex(periods)
    if values.isna().any():
        missing = pd.DatetimeIndex(values.index[values.isna()])[0]
        raise ValidationError(f"no inflation for {missing.date()}: real values need every period")
    return (1.0 + values).cumprod()


def rolling_table(
    returns: pd.Series, *, horizons: Sequence[int], frequency: Frequency
) -> pd.DataFrame:
    """Return, per horizon in years, statistics of every window of that length (step 1).

    Columns: ``windows``, the ``worst``, ``p5``, ``median`` and ``best`` annualised return,
    the ``worst_from`` and ``worst_to`` periods, ``share_below_zero`` and a ``note``. The 5th
    percentile interpolates linearly between order statistics. Overlapping windows are not
    independent: the share is a description, not a probability.
    """
    ppy = PERIODS_PER_YEAR[frequency]
    wealth = np.concatenate([[1.0], np.cumprod(1.0 + returns.to_numpy(dtype=np.float64))])
    dates = pd.DatetimeIndex(returns.index)
    rows = []
    for years in horizons:
        n = years * ppy
        row: dict[str, object] = {"horizon_years": years}
        if n > len(returns):
            row.update(windows=0, note=f"not enough data: {len(returns)} periods, {n} needed")
            rows.append(row)
            continue
        total = wealth[n:] / wealth[:-n] - 1.0
        annual = (1.0 + total) ** (1.0 / years) - 1.0
        worst = int(np.argmin(annual))
        row.update(
            windows=len(annual),
            worst=float(annual[worst]),
            p5=float(np.quantile(annual, 0.05)),
            median=float(np.median(annual)),
            best=float(np.max(annual)),
            worst_from=label(dates[worst], frequency),
            worst_to=label(dates[worst + n - 1], frequency),
            share_below_zero=float(np.mean(total < 0.0)),
            note="overlapping windows: a description of the past, not a probability",
        )
        rows.append(row)
    columns = ["horizon_years", "windows", "worst", "p5", "median", "best", "worst_from",
               "worst_to", "share_below_zero", "note"]  # fmt: skip
    frame = pd.DataFrame(rows).reindex(columns=columns)
    return frame.set_index("horizon_years")


def episode_table(
    nominal: pd.Series,
    real: pd.Series | None,
    episodes: Sequence[Episode],
    frequency: Frequency,
) -> pd.DataFrame:
    """Return, per episode, its coverage, returns, worst drawdown and recovery.

    The drawdown and the recovery use ``real`` when given, else ``nominal``. Recovery is the
    first period at or after the trough when the value is back to its level before the
    window's first period, searched to the end of the data.
    """
    path = nominal if real is None else real
    first_data, last_data = nominal.index[0], nominal.index[-1]
    rows = []
    for item in episodes:
        start, end = item.window(frequency)
        row: dict[str, object] = {
            "episode": item.name,
            "description": item.description,
            "window_first": label(start, frequency),
            "window_last": label(end, frequency),
            "dating": item.dating,
        }
        if start < first_data or end > last_data:
            row.update(
                covered=False,
                note=f"not covered: the data run from {label(first_data, frequency)} to "
                f"{label(last_data, frequency)}",
            )
            rows.append(row)
            continue
        window = path.loc[start:end]
        after = path.loc[start:].to_numpy(dtype=np.float64)
        wealth = np.cumprod(1.0 + after)
        inside = len(window)
        trough = int(np.argmin(wealth[:inside]))
        if wealth[trough] >= 1.0:
            recovered, periods, note = "never below its start", 0, ""
        else:
            back = np.nonzero(wealth[trough:] >= 1.0)[0]
            if len(back):
                position = trough + int(back[0])
                recovered = label(pd.DatetimeIndex(path.loc[start:].index)[position], frequency)
                periods, note = position + 1, ""
            else:
                recovered = f"not by {label(last_data, frequency)}"
                periods, note = None, "not recovered by the end of the data"
        row.update(
            covered=True,
            nominal_return=_compound(nominal.loc[start:end]),
            real_return=math.nan if real is None else _compound(real.loc[start:end]),
            worst_drawdown=max_drawdown(window),
            recovered=recovered,
            periods_to_recover=periods,
            note=note,
        )
        rows.append(row)
    columns = ["episode", "description", "window_first", "window_last", "covered",
               "nominal_return", "real_return", "worst_drawdown", "recovered",
               "periods_to_recover", "dating", "note"]  # fmt: skip
    frame = pd.DataFrame(rows).reindex(columns=columns)
    frame["periods_to_recover"] = frame["periods_to_recover"].astype("Int64")
    return frame.set_index("episode")


def episode_block_returns(
    returns: pd.DataFrame, episodes: Sequence[Episode], frequency: Frequency
) -> pd.DataFrame:
    """Return each block's compound return over each covered episode (empty if not covered)."""
    rows = {}
    for item in episodes:
        start, end = item.window(frequency)
        covered = start >= returns.index[0] and end <= returns.index[-1]
        rows[item.name] = {
            name: _compound(returns.loc[start:end, name]) if covered else math.nan
            for name in returns.columns
        }
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=list(returns.columns))
    frame.index.name = "episode"
    return frame


def deep_drawdowns(
    returns: pd.Series, frequency: Frequency, *, threshold: float = 0.10
) -> pd.DataFrame:
    """Return every drawdown deeper than ``threshold``, in chronological order."""
    episodes = drawdown_episodes(returns)
    deep = episodes[episodes["depth"] <= -threshold]
    rows = []
    for record in deep.to_dict("records"):
        recovery, to_recovery = record["recovery"], record["periods_to_recovery"]
        rows.append(
            {
                "peak": "start of the data"
                if record["peak_is_sample_start"]
                else label(pd.Timestamp(record["peak"]), frequency),
                "trough": label(pd.Timestamp(record["trough"]), frequency),
                "recovery": "not recovered"
                if pd.isna(recovery)
                else label(pd.Timestamp(recovery), frequency),
                "depth": float(record["depth"]),
                "periods_to_trough": int(record["periods_to_trough"]),
                "periods_to_recovery": None if pd.isna(to_recovery) else int(to_recovery),
            }
        )
    columns = ["peak", "trough", "recovery", "depth", "periods_to_trough", "periods_to_recovery"]
    frame = pd.DataFrame(rows, columns=columns)
    frame["periods_to_recovery"] = frame["periods_to_recovery"].astype("Int64")
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="drawdown")
    return frame


def _compound(returns: pd.Series) -> float:
    return float(np.prod(1.0 + returns.to_numpy(dtype=np.float64)) - 1.0)

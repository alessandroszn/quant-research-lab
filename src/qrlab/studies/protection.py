r"""Study 5: what protection would have cost (design note ``17.7-study-5-protection.md``).

Pure statistics on the monthly returns of European equities held unprotected, with a rolled
put and with a rolled zero-cost collar, and of euro cash. The sleeves themselves come from
:mod:`qrlab.derivatives.protection` through the study's kind; this module only measures them.

**The unit is the roll period** (a quarter): a put's payoff depends only on its own quarter, so
the paired sample is whole quarters of the four series, and the stationary bootstrap (Politis
and Romano 1994) resamples whole quarters, keeping the months of each in order. The five
pre-registered hypotheses are one-sided and judged with Holm's correction:

- **H1:** the put's mean quarterly return difference against the unprotected equities is
  below 0;
- **H2:** the ratio of their monthly standard deviations is below 1;
- **H3:** the difference of their Sharpe ratios (over euro cash, annualised) is below 0;
- **H4:** the difference of their maximum drawdowns is above 0 (a shallower fall);
- **H5:** the collar's mean quarterly return difference against the put is above 0.

For *below* θ₀ the p-value is :math:`(1 + \#\{\theta^* - \hat\theta \le \hat\theta -
\theta_0\}) / (B + 1)`, the mirror image for *above*; the interval is the 5th and 95th
percentiles of :math:`\theta^*`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.stats import Correction, adjust_pvalues, stationary_bootstrap_indices

__all__ = [
    "HYPOTHESES",
    "MONTHS_PER_YEAR",
    "SERIES",
    "Hypothesis",
    "bootstrap_pvalue",
    "break_even",
    "hypothesis_tests",
    "max_drawdown",
    "paired_quarters",
    "roll_period_returns",
    "sharpe_ratio",
    "statistics",
    "verdicts",
]

MONTHS_PER_YEAR = 12
SERIES = ("unprotected", "put", "collar", "cash")
"""The paired sample's series, in its last axis's order."""
_LOW, _HIGH = 5.0, 95.0  # the interval's percentiles


@dataclass(frozen=True)
class Hypothesis:
    """A pre-registered hypothesis: the statistic is ``side`` of ``null``."""

    key: str
    statement: str
    null: float
    side: str  # "below" or "above"


HYPOTHESES = (
    Hypothesis(
        "H1", "the put lowers the mean quarterly return (put - unprotected < 0)", 0.0, "below"
    ),
    Hypothesis("H2", "the put lowers the monthly volatility (put / unprotected < 1)", 1.0, "below"),
    Hypothesis("H3", "the put lowers the Sharpe ratio (put - unprotected < 0)", 0.0, "below"),
    Hypothesis(
        "H4", "the put makes the deepest fall shallower (put - unprotected > 0)", 0.0, "above"
    ),
    Hypothesis("H5", "the collar costs less return than the put (collar - put > 0)", 0.0, "above"),
)
"""The five hypotheses of design note 17.7-study-5, in their order."""


def roll_period_returns(monthly: np.ndarray, *, months: int) -> np.ndarray:
    """Return each whole roll period's compounded return along the last axis.

    Months after the last whole period are left out (an option not yet expired).
    """
    values = np.asarray(monthly, dtype=np.float64)
    periods = values.shape[-1] // months
    if periods < 1:
        raise ValidationError(f"need at least one whole roll period of {months} months")
    whole = values[..., : periods * months].reshape(*values.shape[:-1], periods, months)
    out: np.ndarray = np.prod(1.0 + whole, axis=-1) - 1.0
    return out


def paired_quarters(series: Mapping[str, np.ndarray], *, months: int) -> np.ndarray:
    """Return the paired sample, shape ``(periods, months, 4)``, in :data:`SERIES`' order.

    Every series has one return a month, from the first roll on, all of the same length;
    months after the last whole roll period are left out.
    """
    if set(series) != set(SERIES):
        raise ValidationError(f"the series must be {list(SERIES)}, got {sorted(series)}")
    arrays = [np.asarray(series[name], dtype=np.float64) for name in SERIES]
    if len({a.shape for a in arrays}) != 1 or arrays[0].ndim != 1:
        raise ValidationError("the series must be one-dimensional and of the same length")
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValidationError("the series must be finite")
    periods = len(arrays[0]) // months
    stacked = np.stack(arrays, axis=-1)[: periods * months]
    return stacked.reshape(periods, months, len(SERIES))


def max_drawdown(monthly: np.ndarray) -> np.ndarray | float:
    """Return the deepest fall of the value path along the last axis, starting from 1."""
    values = np.cumprod(1.0 + np.asarray(monthly, dtype=np.float64), axis=-1)
    ones = np.ones((*values.shape[:-1], 1))
    path = np.concatenate([ones, values], axis=-1)
    falls = path / np.maximum.accumulate(path, axis=-1) - 1.0
    out = falls.min(axis=-1)
    return float(out) if np.ndim(out) == 0 else out


def sharpe_ratio(monthly: np.ndarray, cash: np.ndarray) -> np.ndarray | float:
    """Return the annualised Sharpe ratio of monthly returns over cash, along the last axis."""
    excess = np.asarray(monthly, dtype=np.float64) - np.asarray(cash, dtype=np.float64)
    out = excess.mean(axis=-1) / excess.std(axis=-1, ddof=1) * math.sqrt(MONTHS_PER_YEAR)
    return float(out) if np.ndim(out) == 0 else out


def statistics(sample: np.ndarray) -> dict[str, np.ndarray | float]:
    """Return the five hypotheses' statistics of a paired sample ``(..., periods, months, 4)``."""
    months = sample.shape[-2]
    flat = sample.reshape(*sample.shape[:-3], -1, len(SERIES))
    u, p, c, cash = (flat[..., j] for j in range(len(SERIES)))

    def mean_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray | float:
        out = roll_period_returns(a, months=months) - roll_period_returns(b, months=months)
        value = out.mean(axis=-1)
        return float(value) if np.ndim(value) == 0 else value

    ratio = p.std(axis=-1, ddof=1) / u.std(axis=-1, ddof=1)
    return {
        "H1": mean_difference(p, u),
        "H2": float(ratio) if np.ndim(ratio) == 0 else ratio,
        "H3": sharpe_ratio(p, cash) - sharpe_ratio(u, cash),
        "H4": max_drawdown(p) - max_drawdown(u),
        "H5": mean_difference(c, p),
    }


def bootstrap_pvalue(estimate: float, resampled: np.ndarray, *, null: float, side: str) -> float:
    """Return the one-sided bootstrap p-value of ``estimate`` being ``side`` of ``null``."""
    shifted = np.asarray(resampled, dtype=np.float64) - estimate
    if side == "below":
        count = int(np.sum(shifted <= estimate - null))
    elif side == "above":
        count = int(np.sum(shifted >= estimate - null))
    else:
        raise ValidationError(f"side must be 'below' or 'above', got {side!r}")
    return (1 + count) / (len(shifted) + 1)


def verdicts(pvalues: Mapping[str, float], *, alpha: float) -> pd.DataFrame:
    """Return the p-values, Holm's adjusted p-values and whether each is supported."""
    series = pd.Series(dict(pvalues), dtype=float)
    result = adjust_pvalues(series, method=Correction.HOLM, alpha=alpha)
    return pd.DataFrame(
        {"p_value": series, "adjusted": result.adjusted, "supported": result.rejected}
    )


def hypothesis_tests(
    sample: np.ndarray,
    *,
    mean_block_length: float,
    n_resamples: int,
    rng: np.random.Generator,
    alpha: float,
) -> pd.DataFrame:
    """Test the five hypotheses on a paired sample by a stationary bootstrap of roll periods.

    One set of resampled indices serves every hypothesis, so the tests stay paired.
    """
    periods = sample.shape[0]
    if periods < 2:
        raise ValidationError(f"need at least 2 roll periods, got {periods}")
    estimates = statistics(sample)
    indices = stationary_bootstrap_indices(
        periods, mean_block_length=mean_block_length, n_resamples=n_resamples, rng=rng
    )
    resampled = statistics(sample[indices])
    rows = {}
    for h in HYPOTHESES:
        draws = np.asarray(resampled[h.key], dtype=np.float64)
        estimate = float(estimates[h.key])
        rows[h.key] = {
            "statement": h.statement,
            "estimate": estimate,
            "null": h.null,
            "side": h.side,
            "low": float(np.percentile(draws, _LOW)),
            "high": float(np.percentile(draws, _HIGH)),
            "p_value": bootstrap_pvalue(estimate, draws, null=h.null, side=h.side),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    judged = verdicts({str(k): float(v) for k, v in table["p_value"].items()}, alpha=alpha)
    table["adjusted"] = judged["adjusted"]
    table["supported"] = judged["supported"].astype(bool)
    table.index.name = "hypothesis"
    return table


def break_even(
    difference: Callable[[float], float], *, low: float, high: float, tolerance: float
) -> float:
    """Return the root of ``difference`` on ``[low, high]`` by bisection, to ``tolerance``.

    For the study, ``difference(ratio)`` is the put's mean quarterly return difference at a
    volatility ratio: above the root the put cost return on average, below it, it paid.
    """
    if not low < high:
        raise ValidationError("low must be below high")
    at_low, at_high = difference(low), difference(high)
    if at_low == 0.0:
        return low
    if at_high == 0.0:
        return high
    if (at_low > 0) == (at_high > 0):
        raise ValidationError(
            f"the difference does not change sign on [{low}, {high}]: no break-even there"
        )
    while high - low > tolerance:
        middle = 0.5 * (low + high)
        at_middle = difference(middle)
        if at_middle == 0.0:
            return middle
        if (at_middle > 0) == (at_low > 0):
            low, at_low = middle, at_middle
        else:
            high = middle
    return 0.5 * (low + high)

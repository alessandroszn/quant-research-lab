"""What a mix depends on, why it did better than another, and whether that may be luck (22.19).

Three questions on the monthly returns of one to four portfolios and one reference:

- :func:`exposures` regresses each portfolio's return above cash on factors, with HAC errors;
  :func:`rolling_exposures` repeats it over moving windows;
- :func:`attribution_table` splits the difference in return into weights, choices, currency and
  costs (:func:`qrlab.attribution.attribute_by_class`);
- :func:`sharpe_differences` tests the difference of the Sharpe ratios with Ledoit and Wolf's
  studentized bootstrap, for several block lengths, and says what the sample could have shown.

Every number describes the past sample it was computed on. Yearly figures are monthly means
times 12 and monthly Sharpe ratios times the root of 12.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from qrlab.attribution import attribute_by_class
from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_frame, validate_series
from qrlab.metrics.sharpe_inference import (
    detectable_difference,
    periods_to_detect,
    sharpe_difference_interval,
)
from qrlab.stats.multiple_testing import Correction, adjust_pvalues
from qrlab.stats.regression import INTERCEPT, CovType, OlsResult, ols

__all__ = [
    "BLOCK_LENGTHS",
    "MIN_MONTHS",
    "POWER",
    "SharpeDifferences",
    "attribution_table",
    "close_factors",
    "exposures",
    "monthly_cost",
    "net_of_cost",
    "rolling_exposures",
    "sharpe_differences",
]

MIN_MONTHS = 36
"""The fewest months any of the three questions is answered on."""
BLOCK_LENGTHS = (1, 3, 6, 12)
"""Block lengths, in months, the test is always repeated with."""
POWER = 0.8
"""How often the smallest visible difference would be found: four times out of five."""
_YEAR = 12
_ROUNDING = 1e-14  # a part this small in every month is a sum that should be zero


def monthly_cost(yearly: float) -> float:
    """Return the monthly cost that compounds to ``yearly``: ``1 - (1 - yearly) ** (1 / 12)``."""
    if not 0.0 <= yearly < 1.0:
        raise ValidationError(f"a yearly cost must be a fraction in [0, 1), got {yearly}")
    return 1.0 - math.pow(1.0 - yearly, 1.0 / _YEAR)


def net_of_cost(returns: pd.Series, yearly: float) -> pd.Series:
    """Return monthly returns after a yearly cost taken from each month's final value."""
    net: pd.Series = (1.0 + returns) * (1.0 - monthly_cost(yearly)) - 1.0
    return net


def close_factors(factors: pd.DataFrame, *, above: float) -> list[tuple[str, str, float]]:
    """Return the pairs of factors whose correlation is beyond ``above``, in absolute value."""
    names, table = [str(c) for c in factors.columns], factors.corr().to_numpy(dtype=np.float64)
    return [
        (names[i], names[j], float(table[i, j]))
        for i, j in combinations(range(len(names)), 2)
        if abs(table[i, j]) > above
    ]


def _checked(excess: pd.DataFrame, factors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = validate_frame(excess, nan_policy=NanPolicy.RAISE, name="excess")
    x = validate_frame(factors, nan_policy=NanPolicy.RAISE, name="factors")
    require_same_index(y, x)
    if x.shape[1] == 0:
        raise ValidationError("choose at least one factor")
    return y, x


def _fit(y: pd.Series, x: pd.DataFrame, hac_lags: int) -> OlsResult:
    return ols(y, x, add_intercept=True, cov_type=CovType.HAC, hac_lags=hac_lags)


def _holm(table: pd.DataFrame, alpha: float) -> np.ndarray:
    """Return the p-values of a table with one row per portfolio, corrected for their number."""
    given = pd.Series(table["pvalue"].to_numpy(dtype=float), index=list(table["portfolio"]))
    return adjust_pvalues(given, method=Correction.HOLM, alpha=alpha).adjusted.to_numpy()


def exposures(
    excess: pd.DataFrame, factors: pd.DataFrame, *, hac_lags: int, confidence: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Regress each portfolio's excess return on the factors, with an intercept.

    Parameters
    ----------
    excess
        Months by portfolios: returns above cash, in the investor's currency.
    factors
        Months by factors, in the same currency (:func:`qrlab.stats.factors_in_currency`).
    hac_lags, confidence
        Newey-West lags; confidence of the intervals (Student t).

    Returns
    -------
    tuple of pandas.DataFrame
        One row per portfolio and factor (the sensitivity, its error and interval, the factor's
        yearly mean and the yearly return it explains), and one per portfolio (the yearly mean
        above cash, the part the factors explain and the rest, which add up; the rest's error,
        interval and p-value, also corrected with Holm's method for the number of portfolios).
    """
    y, x = _checked(excess, factors)
    means = x.mean() * _YEAR
    rows: list[dict[str, object]] = []
    rests: list[dict[str, object]] = []
    for name in y.columns:
        fit = _fit(y[name], x, hac_lags)
        lower, upper = fit.interval(confidence)
        explained = fit.params.drop(INTERCEPT) * means
        rows.extend(
            {
                "portfolio": name, "factor": factor, "sensitivity": fit.params[factor],
                "standard_error": fit.std_errors[factor], "lower": lower[factor],
                "upper": upper[factor], "tvalue": fit.tvalues[factor],
                "pvalue": fit.pvalues[factor], "factor_return": means[factor],
                "contribution": explained[factor],
            }
            for factor in x.columns
        )  # fmt: skip
        rests.append({
            "portfolio": name, "excess_return": float(y[name].mean()) * _YEAR,
            "explained": float(explained.sum()), "unexplained": fit.params[INTERCEPT] * _YEAR,
            "standard_error": fit.std_errors[INTERCEPT] * _YEAR,
            "lower": lower[INTERCEPT] * _YEAR, "upper": upper[INTERCEPT] * _YEAR,
            "tvalue": fit.tvalues[INTERCEPT], "pvalue": fit.pvalues[INTERCEPT],
            "r_squared": fit.r_squared, "months": fit.nobs,
        })  # fmt: skip
    rest = pd.DataFrame(rests)
    rest.insert(9, "adjusted_pvalue", _holm(rest, 1.0 - confidence))
    return pd.DataFrame(rows), rest


def rolling_exposures(
    excess: pd.DataFrame, factors: pd.DataFrame, *, window: int, hac_lags: int, confidence: float
) -> pd.DataFrame:
    """Return the sensitivities over every window of ``window`` months, by its last month.

    The columns are the portfolio and, for each factor, the sensitivity and the two ends of its
    interval (``value``, ``value_lower``, ``value_upper``). Windows overlap, so next to each other
    they say almost the same thing.
    """
    y, x = _checked(excess, factors)
    if not x.shape[1] + 1 < window <= len(x):
        raise ValidationError(
            f"a window of {window} months needs more months than coefficients "
            f"({x.shape[1] + 1}) and at most the {len(x)} months there are"
        )
    rows, dates = [], []
    for name in y.columns:
        for end in range(window, len(x) + 1):
            part = slice(end - window, end)
            fit = _fit(y[name].iloc[part], x.iloc[part], hac_lags)
            lower, upper = fit.interval(confidence)
            row: dict[str, object] = {"portfolio": name}
            for factor in x.columns:
                row[str(factor)] = fit.params[factor]
                row[f"{factor}_lower"], row[f"{factor}_upper"] = lower[factor], upper[factor]
            rows.append(row)
            dates.append(x.index[end - 1])
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="date"))


def attribution_table(
    weights: Mapping[str, pd.DataFrame],
    reference: pd.DataFrame,
    local: pd.DataFrame,
    exchange: pd.DataFrame,
    *,
    classes: Mapping[str, str],
    currencies: Mapping[str, str],
    costs: Mapping[str, float],
    reference_cost: float,
) -> pd.DataFrame:
    """Split each portfolio's difference from the reference into its parts, over all the months.

    ``weights`` holds each portfolio's weights at the start of every month, ``local`` the blocks'
    returns in their own currency and ``exchange`` those of their currencies. Costs are yearly.
    Each portfolio's rows add up to its last one, ``total``, the difference of the returns
    compounded over the whole period. A part that is zero because nobody holds anything foreign
    in it is left out.
    """
    rows = []
    for name, held in weights.items():
        found = attribute_by_class(
            held, reference, local, exchange, classes=classes, currencies=currencies,
            portfolio_cost=monthly_cost(costs.get(name, 0.0)),
            benchmark_cost=monthly_cost(reference_cost),
        )  # fmt: skip
        labels = zip(*(found.by_period.columns.get_level_values(k) for k in (0, 1)), strict=True)
        present = (np.abs(found.by_period.to_numpy()) > _ROUNDING).any(axis=0)
        for label, there, value in zip(labels, present, found.totals.to_numpy(), strict=True):
            part, segment = label
            if part == "costs" or there:
                rows.append({"portfolio": name, "part": part, "segment": segment, "effect": value})
        rows.append(
            {"portfolio": name, "part": "total", "segment": "", "effect": found.active_return}
        )
    return pd.DataFrame(rows, columns=["portfolio", "part", "segment", "effect"])


@dataclass(frozen=True)
class SharpeDifferences:
    """The test of each portfolio against the reference, and the same by block length."""

    table: pd.DataFrame
    by_length: pd.DataFrame


def sharpe_differences(
    excess: pd.DataFrame,
    reference: pd.Series,
    *,
    block_length: int,
    hac_lags: int,
    resamples: int,
    confidence: float,
    seed: int,
) -> SharpeDifferences:
    """Test whether each portfolio's Sharpe ratio differs from the reference's.

    Parameters
    ----------
    excess, reference
        Monthly returns above the same cash.
    block_length
        Months drawn together by the bootstrap; the test is repeated with those of
        :data:`BLOCK_LENGTHS`, each with random numbers of its own.
    hac_lags, resamples, confidence, seed
        Of :func:`qrlab.metrics.sharpe_difference_interval`.

    Returns
    -------
    SharpeDifferences
        ``table``: the two yearly Sharpe ratios, their difference with its error, interval and
        p-value (also Holm's), the smallest true difference this sample would find with
        probability :data:`POWER`, and the years needed to find one as large as the observed.
    """
    y = validate_frame(excess, nan_policy=NanPolicy.RAISE, name="excess")
    other = validate_series(reference, nan_policy=NanPolicy.RAISE, name="reference")
    require_same_index(y, other)
    alpha, root, n = 1.0 - confidence, math.sqrt(_YEAR), len(y)
    rows, lengths = [], []
    for name in y.columns:
        if np.allclose(y[name].to_numpy(), other.to_numpy(), rtol=0.0, atol=1e-14):
            raise ValidationError(
                f"{name} has the reference's own returns: there is no difference to test"
            )
        for length in sorted({*BLOCK_LENGTHS, block_length}):
            found = sharpe_difference_interval(
                y[name], other, confidence=confidence, block_length=length, hac_lags=hac_lags,
                n_resamples=resamples, rng=np.random.default_rng([seed, length]),
            )  # fmt: skip
            assert found.interval is not None  # asked for
            ends = {"lower": found.interval[0] * root, "upper": found.interval[1] * root}
            lengths.append(
                {"portfolio": name, "block_length": length, "pvalue": found.pvalue, **ends}
            )
            if length != block_length:
                continue
            se = found.standard_error
            visible = detectable_difference(se, alpha=alpha, power=POWER)
            months = periods_to_detect(found.difference, se, n=n, alpha=alpha, power=POWER)
            rows.append({
                "portfolio": name, "sharpe": found.sharpe_1 * root,
                "reference_sharpe": found.sharpe_2 * root,
                "sharpe_difference": found.difference * root, "standard_error": se * root,
                **ends, "pvalue": found.pvalue, "smallest_visible": visible * root,
                "years_needed": months / _YEAR, "years": n / _YEAR,
            })  # fmt: skip
    table = pd.DataFrame(rows)
    table.insert(8, "adjusted_pvalue", _holm(table, alpha))
    return SharpeDifferences(table, pd.DataFrame(lengths))

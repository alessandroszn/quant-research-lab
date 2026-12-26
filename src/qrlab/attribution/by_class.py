r"""Why one mix of assets did better than another: weights, choices, currency and costs.

Each asset has a class, a currency, a local return :math:`\ell_i` and its currency's return
:math:`x_i`; in the investor's currency it earns :math:`(1+\ell_i)(1+x_i)-1`. With class weights
:math:`w`, class local returns :math:`r` and the reference's local total :math:`L_b`, a period's
difference splits exactly into:

- **weights**, per class: :math:`(w_{p,c}-w_{b,c})(r_{b,c}-L_b)`;
- **choices**, per class: :math:`w_{p,c}(r_{p,c}-r_{b,c})`, the assets held inside it;
- **currency**, per currency: :math:`\sum_i (w_{p,i}-w_{b,i})\,x_i(1+\ell_i)`;
- **costs**: :math:`-c_p(1+R_p)+c_b(1+R_b)`, for a cost :math:`c` taken from each period's value.

A class that one side does not hold has no return there: it takes the other side's, so its
whole effect goes to the weights. Over several periods the parts are linked with Carino's
factors (:mod:`qrlab.attribution.brinson`) and still add up to the difference of the compounded
returns.

The currency part is the exchange rate's effect alone. The interest-rate difference that a hedge
would earn or cost is not separated (Karnosky and Singer).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.attribution.brinson import IDENTITY_TOLERANCE, carino_factors
from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_frame

__all__ = ["ClassAttribution", "attribute_by_class"]


@dataclass(frozen=True)
class ClassAttribution:
    """The parts of a difference in return, by class and currency.

    Attributes
    ----------
    by_period
        The parts of each period, not linked; columns are (part, class or currency).
    totals
        The linked parts, with the same labels; they add up to ``active_return``.
    portfolio_returns, benchmark_returns
        Each period's returns, after the costs.
    portfolio_return, benchmark_return, active_return
        Compounded over all the periods, and their difference.
    """

    by_period: pd.DataFrame
    totals: pd.Series
    portfolio_returns: pd.Series
    benchmark_returns: pd.Series
    portfolio_return: float
    benchmark_return: float
    active_return: float


def attribute_by_class(
    portfolio_weights: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    local_returns: pd.DataFrame,
    exchange_returns: pd.DataFrame,
    *,
    classes: Mapping[str, str],
    currencies: Mapping[str, str],
    portfolio_cost: float,
    benchmark_cost: float,
) -> ClassAttribution:
    """Split the difference between two mixes of the same assets.

    Parameters
    ----------
    portfolio_weights, benchmark_weights
        Periods by assets, at the start of each period: zero or more, adding up to 1.
    local_returns
        Each asset's return in its own currency.
    exchange_returns
        The return of each asset's currency in the investor's; 0 for the investor's own.
    classes, currencies
        The class and the currency of every asset.
    portfolio_cost, benchmark_cost
        A cost per period, a fraction of the value at the period's end, in [0, 1).
    """
    names = ("portfolio_weights", "benchmark_weights", "local_returns", "exchange_returns")
    given = (portfolio_weights, benchmark_weights, local_returns, exchange_returns)
    wp, wb, local, exchange = (
        validate_frame(f, nan_policy=NanPolicy.RAISE, name=n)
        for f, n in zip(given, names, strict=True)
    )
    require_same_index(wp, wb, local, exchange)
    assets = [str(c) for c in wp.columns]
    for frame, name in zip((wb, local, exchange), names[1:], strict=True):
        if [str(c) for c in frame.columns] != assets:
            raise ValidationError(f"{name} must have the same assets in the same order: {assets}")
    if len(wp) == 0:
        raise ValidationError("attribution needs at least one period")
    for frame, name in ((wp, "portfolio"), (wb, "benchmark")):
        if (frame.to_numpy() < 0.0).any():
            raise ValidationError(f"{name} weights must be at least zero")
        if np.any(np.abs(frame.sum(axis=1).to_numpy() - 1.0) > 1e-9):
            raise ValidationError(f"{name} weights must sum to 1 in every period")
    for table, name in ((classes, "classes"), (currencies, "currencies")):
        if set(table) != set(assets):
            raise ValidationError(f"{name} must name exactly the assets {assets}")
    for cost, name in ((portfolio_cost, "portfolio"), (benchmark_cost, "benchmark")):
        if not 0.0 <= cost < 1.0:
            raise ValidationError(f"the {name} cost must be a fraction a period in [0, 1)")

    parts: dict[tuple[str, str], pd.Series] = {}
    benchmark_local = (wb * local).sum(axis=1)
    for group in dict.fromkeys(classes[a] for a in assets):
        held = [a for a in assets if classes[a] == group]
        w_p, w_b = wp[held].sum(axis=1), wb[held].sum(axis=1)
        earned_p, earned_b = (
            (weights[held] * local[held]).sum(axis=1).to_numpy() for weights in (wp, wb)
        )
        one, other = w_p.to_numpy(), w_b.to_numpy()
        r_p = np.divide(earned_p, one, out=np.full(len(one), np.nan), where=one > 0.0)
        r_b = np.divide(earned_b, other, out=np.full(len(other), np.nan), where=other > 0.0)
        r_b = np.where(np.isnan(r_b), r_p, r_b)  # only the portfolio holds the class
        neither = np.isnan(r_b)
        r_b = np.where(neither, 0.0, r_b)
        weights_part = (one - other) * (r_b - benchmark_local.to_numpy())
        parts["weights", group] = pd.Series(weights_part, index=wp.index)
        choices = np.where(one > 0.0, earned_p - one * r_b, 0.0)
        choices = np.where((one > 0.0) & (other <= 0.0), 0.0, choices)
        parts["choices", group] = pd.Series(choices, index=wp.index)
    translated = (wp - wb) * exchange * (1.0 + local)
    for code in dict.fromkeys(currencies[a] for a in assets):
        held = [a for a in assets if currencies[a] == code]
        parts["currency", code] = translated[held].sum(axis=1)
    base = (1.0 + local) * (1.0 + exchange) - 1.0
    gross_p, gross_b = (wp * base).sum(axis=1), (wb * base).sum(axis=1)
    if portfolio_cost or benchmark_cost:
        parts["costs", ""] = benchmark_cost * (1.0 + gross_b) - portfolio_cost * (1.0 + gross_p)
    r_p_net = ((1.0 + gross_p) * (1.0 - portfolio_cost) - 1.0).rename("portfolio")
    r_b_net = ((1.0 + gross_b) * (1.0 - benchmark_cost) - 1.0).rename("benchmark")

    by_period = pd.DataFrame(parts)
    by_period.columns = pd.MultiIndex.from_tuples(list(parts), names=["part", "segment"])
    gap = float((by_period.sum(axis=1) - (r_p_net - r_b_net)).abs().max())
    if gap > IDENTITY_TOLERANCE:  # pragma: no cover - an algebraic identity
        raise ValidationError(f"the parts do not add up to the difference (gap {gap})")
    if min(float(r_p_net.min()), float(r_b_net.min())) <= -1.0:
        raise ValidationError("returns of -100 % or below cannot be linked")
    total_p = float(np.prod(1.0 + r_p_net.to_numpy())) - 1.0
    total_b = float(np.prod(1.0 + r_b_net.to_numpy())) - 1.0
    scale = carino_factors(r_p_net.to_numpy(), r_b_net.to_numpy(), total_p, total_b)
    return ClassAttribution(
        by_period=by_period,
        totals=by_period.mul(scale, axis=0).sum(axis=0).rename("total"),
        portfolio_returns=r_p_net,
        benchmark_returns=r_b_net,
        portfolio_return=total_p,
        benchmark_return=total_b,
        active_return=total_p - total_b,
    )

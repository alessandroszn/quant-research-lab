r"""Why a real portfolio did better than a mix of asset blocks: mix, funds, moves, costs.

A real portfolio holds funds, trades during the month and pays for it. Each holding :math:`j` is
said in blocks with stated shares, whose return over the month is :math:`B_j`; with its weight
:math:`w_j` at the month's start, its own return :math:`F_j` and its contribution :math:`c_j`:

- **weights, choices, currency:** those of :func:`~qrlab.attribution.attribute_by_class` for the
  portfolio said in blocks at the month's start;
- **funds**, per holding: :math:`w_j(F_j-B_j)`, what it did against its blocks;
- **moves:** :math:`\sum_j (c_j-w_jF_j)`, what was bought, sold or paid in during the month;
- **costs:** the fees and taxes paid.

They add up to the difference in return exactly, in every month, whatever the blocks chosen;
over several months they are linked with Carino's factors (design note 22.19b).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from qrlab.attribution.brinson import IDENTITY_TOLERANCE, carino_factors
from qrlab.attribution.by_class import ClassAttribution, attribute_by_class
from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_frame

__all__ = ["attribute_holdings", "said_in_blocks"]


def said_in_blocks(
    weights: pd.DataFrame, shares: Mapping[str, Mapping[str, float]], blocks: list[str]
) -> pd.DataFrame:
    """Return the weights of holdings as weights of blocks; every holding held needs its shares."""
    if unknown := [h for h in weights.columns if h not in shares and (weights[h] != 0.0).any()]:
        raise ValidationError(f"{unknown} have no blocks")
    table = pd.DataFrame(
        [[shares.get(str(h), {}).get(block, 0.0) for block in blocks] for h in weights.columns],
        index=weights.columns,
        columns=blocks,
        dtype="float64",
    )
    return pd.DataFrame(weights.to_numpy() @ table.to_numpy(), index=weights.index, columns=blocks)


def attribute_holdings(
    contributions: pd.DataFrame,
    costs: pd.Series,
    starting_weights: pd.DataFrame,
    holding_returns: pd.DataFrame,
    benchmark_weights: pd.DataFrame,
    local_returns: pd.DataFrame,
    exchange_returns: pd.DataFrame,
    *,
    shares: Mapping[str, Mapping[str, float]],
    classes: Mapping[str, str],
    currencies: Mapping[str, str],
) -> ClassAttribution:
    """Split the difference between a real portfolio and a mix of blocks.

    Parameters
    ----------
    contributions, costs
        Months by holdings, and the costs' (zero or negative) contribution: together, the
        portfolio's return (:func:`qrlab.portfolio.monthly_contributions`).
    starting_weights, holding_returns
        Months by holdings: the weights at each month's start and what each holding held then did
        over the month.
    benchmark_weights, local_returns, exchange_returns
        Months by blocks, as for :func:`~qrlab.attribution.attribute_by_class`. A return may be
        missing where neither side holds the block.
    shares
        Each holding's blocks with shares adding up to 1.
    classes, currencies
        The class and the currency of every block.
    """
    held, start, own = (
        validate_frame(f, nan_policy=NanPolicy.RAISE, name=n)
        for f, n in (
            (contributions, "contributions"), (starting_weights, "starting_weights"),
            (holding_returns, "holding_returns"),
        )
    )  # fmt: skip
    require_same_index(held, start, own, benchmark_weights, local_returns, exchange_returns)
    names = [str(c) for c in held.columns]
    if [str(c) for c in start.columns] != names or [str(c) for c in own.columns] != names:
        raise ValidationError("the holdings must be the same, in the same order, in every table")
    blocks = [str(c) for c in benchmark_weights.columns]
    mix = said_in_blocks(start, shares, blocks)
    unused = (mix == 0.0) & (benchmark_weights == 0.0)
    local = local_returns[blocks].mask(unused & local_returns[blocks].isna(), 0.0)
    exchange = exchange_returns[blocks].mask(unused & exchange_returns[blocks].isna(), 0.0)
    found = attribute_by_class(
        mix, benchmark_weights, local, exchange, classes=classes, currencies=currencies,
        portfolio_cost=0.0, benchmark_cost=0.0,
    )  # fmt: skip
    base = (1.0 + local) * (1.0 + exchange) - 1.0
    labels = found.by_period.columns
    parts: dict[tuple[str, str], pd.Series] = {
        (str(labels.get_level_values(0)[i]), str(labels.get_level_values(1)[i])): (
            found.by_period.iloc[:, i]
        )
        for i in range(len(labels))
    }
    moves = np.zeros(len(held))
    for name in names:
        weight = start[name]
        if (weight != 0.0).any():
            said = sum((s * base[b] for b, s in shares[name].items()), pd.Series(0.0, base.index))
            parts["funds", name] = weight * (own[name] - said)
        moves += (held[name] - weight * own[name]).to_numpy()
    parts["moves", ""] = pd.Series(moves, index=held.index)
    parts["costs", ""] = costs.astype("float64")
    by_period = pd.DataFrame(parts)
    by_period.columns = pd.MultiIndex.from_tuples(list(parts), names=["part", "segment"])
    portfolio = (held.sum(axis=1) + costs).rename("portfolio")
    benchmark = found.benchmark_returns
    gap = float((by_period.sum(axis=1) - (portfolio - benchmark)).abs().max())
    if gap > IDENTITY_TOLERANCE:  # pragma: no cover - an algebraic identity
        raise ValidationError(f"the parts do not add up to the difference (gap {gap})")
    if min(float(portfolio.min()), float(benchmark.min())) <= -1.0:
        raise ValidationError("returns of -100 % or below cannot be linked")
    total_p = float(np.prod(1.0 + portfolio.to_numpy())) - 1.0
    total_b = float(np.prod(1.0 + benchmark.to_numpy())) - 1.0
    scale = carino_factors(portfolio.to_numpy(), benchmark.to_numpy(), total_p, total_b)
    return ClassAttribution(
        by_period=by_period,
        totals=by_period.mul(scale, axis=0).sum(axis=0).rename("total"),
        portfolio_returns=portfolio,
        benchmark_returns=benchmark,
        portfolio_return=total_p,
        benchmark_return=total_b,
        active_return=total_p - total_b,
    )

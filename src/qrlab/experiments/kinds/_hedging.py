"""Currency hedging in the lab's kinds (step 22.8): the settings and the table of each hedge.

``[parameters.hedging]`` hedges chosen blocks published in another currency into the
portfolio's, with one-month forwards priced from the two currencies' cash blocks
(:func:`qrlab.blocks.hedge_parts`, design note ``docs/design/22.8-swaps-and-hedging.md``). The
ratio and the cost a year are the owner's; ``shock_lab`` takes the ratio only, since a cost a
year means nothing in a shock applied at once.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from qrlab.blocks import NATIVE, BlockHistory, Hedge, block, needed_datasets
from qrlab.core.errors import ValidationError
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import number, table
from qrlab.experiments.schema import Field
from qrlab.metrics import annualised_geometric_return, annualised_volatility

__all__ = [
    "FIELD",
    "KEY",
    "NOTICE",
    "SHOCK_FIELD",
    "SHOCK_NOTICE",
    "HedgingSpec",
    "hedges",
    "hedging_table",
    "parse_hedging",
]

KEY = "hedging"
NOTICE = (
    "Hedged blocks: a one-month forward sold at each month's start on the stated share of the "
    "block's value then, priced by covered interest parity from the two currencies' cash blocks "
    "in that month, and settled in cash at the month's end; the month's own return stays "
    "unhedged. Overnight cash (euro, pound) is known only at the month's end, a small look-ahead "
    "in the forward's price; ECB reference rates stand for the forward's fixing, and the cost "
    "a year is an assumption."
)
SHOCK_NOTICE = (
    "Hedged blocks lose the stated share of a currency move: a forward hedge settled at once, "
    "its premium left out."
)


@dataclass(frozen=True)
class HedgingSpec:
    """The hedging table as given: the blocks, the share hedged and the cost a year."""

    blocks: tuple[str, ...]
    ratio: float
    cost: float


def parse_hedging(
    parameters: Mapping[str, object], *, blocks: Sequence[str], currency: str, with_cost: bool
) -> HedgingSpec | None:
    """Return the hedging table, or ``None`` when there is none.

    Every hedged block must be among ``blocks`` and published in another currency than the
    portfolio's; with a cost (forwards priced month by month), both currencies must have a cash
    block (EUR, USD, GBP, CHF, JPY). A shock's hedge (``with_cost=False``) needs no price.
    """
    if KEY not in parameters:
        return None
    required = {"blocks", "ratio", "cost"} if with_cost else {"blocks", "ratio"}
    spec = table(parameters, KEY, required=required, optional=set())
    raw = spec["blocks"]
    if not isinstance(raw, list) or not raw or not all(isinstance(n, str) for n in raw):
        raise ValidationError("hedging.blocks must be a non-empty list of chosen blocks")
    if len(set(raw)) != len(raw):
        raise ValidationError("hedging.blocks: a block is listed twice")
    if unknown := [n for n in raw if n not in blocks]:
        raise ValidationError(f"hedging.blocks must be among the chosen blocks: {unknown}")
    ratio = number(spec, "ratio")
    if not 0.0 <= ratio <= 1.0:
        raise ValidationError(f"hedging.ratio must be between 0 and 1, got {ratio:g}")
    cost = number(spec, "cost") if with_cost else 0.0
    if not 0.0 <= cost < 1.0:
        raise ValidationError(f"hedging.cost must be a yearly rate in [0, 1), got {cost:g}")
    out = HedgingSpec(tuple(raw), ratio, cost)
    if not with_cost:
        if currency == NATIVE:
            raise ValidationError('hedging needs a currency to hedge into, not "native"')
        if same := [n for n in out.blocks if block(n).currency == currency]:
            raise ValidationError(f"hedging: {same} are published in {currency}: no hedge")
        return out
    try:  # the blocks' and the cash blocks' currencies, checked now rather than at run time
        needed_datasets(out.blocks, currency=currency, real=False, hedged=hedges(out))
    except ValidationError as exc:
        raise ValidationError(f"hedging: {exc}") from exc
    return out


def hedges(spec: HedgingSpec | None) -> dict[str, Hedge]:
    """Return each hedged block's hedge, for :func:`qrlab.blocks.block_returns`."""
    if spec is None:
        return {}
    return {name: Hedge(spec.ratio, spec.cost) for name in spec.blocks}


def hedging_table(history: BlockHistory, periods_per_year: int) -> pd.DataFrame:
    """Return, per hedged block, its hedge's parts a year and the block with and without it.

    Means of the monthly parts times the periods a year (``forward_premium``, ``hedge_result``,
    ``cost``), and the annualised geometric return and volatility, nominal, over the window.
    """
    rows = []
    for name, parts in history.hedges.items():
        p = periods_per_year
        rows.append({
            "block": name,
            "months": len(parts),
            "forward_premium": float(parts["forward_premium"].mean()) * p,
            "hedge_result": float(parts["hedge_result"].mean()) * p,
            "cost": float(parts["cost"].mean()) * p,
            "unhedged_return": annualised_geometric_return(parts["unhedged"], periods_per_year=p),
            "hedged_return": annualised_geometric_return(parts["hedged"], periods_per_year=p),
            "unhedged_volatility": annualised_volatility(parts["unhedged"], periods_per_year=p),
            "hedged_volatility": annualised_volatility(parts["hedged"], periods_per_year=p),
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("block")


def _fields(with_cost: bool) -> tuple[Field, ...]:
    out = [
        s.listing(
            "blocks",
            "The chosen blocks published in another currency to hedge into the portfolio's "
            "(EUR, USD, GBP, CHF and JPY, which have a cash block at market rates).",
            "I blocchi scelti pubblicati in un'altra valuta da coprire in quella del "
            "portafoglio (EUR, USD, GBP, CHF e JPY, che hanno una liquidità a tassi di mercato).",
            s.text("block", "A chosen block.", "Un blocco scelto."),
        ),
        s.number(
            "ratio",
            "The share of each block's value hedged, from 0 to 1.",
            "La quota del valore di ogni blocco coperta, da 0 a 1.",
            minimum=0.0,
            maximum=1.0,
            unit="fraction",
        ),
    ]
    if with_cost:
        out.append(
            s.number(
                "cost",
                "A year, on the hedged value: the forwards' spread, an assumption.",
                "All'anno, sul valore coperto: lo spread dei forward, un'ipotesi.",
                minimum=0.0,
                maximum=1.0,
                open_maximum=True,
                unit="fraction",
            )
        )
    return tuple(out)


FIELD = s.table(
    KEY,
    "Optional: hedge blocks in another currency into the portfolio's with one-month forwards.",
    "Facoltativo: copre i blocchi in un'altra valuta in quella del portafoglio con forward a "
    "un mese.",
    _fields(with_cost=True),
    required=False,
)
SHOCK_FIELD = s.table(
    KEY,
    "Optional: blocks hedged against currency moves, at a ratio.",
    "Facoltativo: blocchi coperti dai movimenti delle valute, con una quota.",
    _fields(with_cost=False),
    required=False,
)

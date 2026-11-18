r"""What-if shocks on building blocks (design note 14.5a).

A shock is a stated what-if, applied instantaneously with the weights held: not a probability
and not a forecast. Its rules, together or alone:

- ``equity``: a simple return for every block of class *equity*;
- ``rates_bp``: a parallel move of the curve, applied to the **bond models** through their
  maturity :math:`T`, exactly for a zero-coupon bond with continuous compounding:
  :math:`e^{-\Delta z\,T} - 1`. A bond block whose maturity is not known (a JST bond) is not
  touched and is listed as unshocked;
- ``currencies``: a move of a currency against the portfolio's,
  :math:`(1 + r)(1 + \text{fx}) - 1` for every block published in it;
- ``blocks``: a return for named blocks, in the portfolio's currency, overriding every rule;
- ``inflation``: one year's inflation for the real result, :math:`(1 + r)/(1 + \pi) - 1`.

A block no rule touches keeps a return of zero and is listed as unshocked, so a shock never
hides what it does not cover.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

from qrlab.blocks import BuildingBlock
from qrlab.core.errors import ValidationError

__all__ = ["BlockFacts", "Shock", "block_facts", "shock_candidate", "shocked_returns"]

_BOND_MODEL = re.compile(r"^(euro|german)_gov_(\d+)y$")


@dataclass(frozen=True)
class BlockFacts:
    """What a shock needs to know about a block: its class, currency and model maturity."""

    id: str
    asset_class: str
    currency: str
    maturity: float | None  # years, for the zero-coupon bond models only


def block_facts(item: BuildingBlock) -> BlockFacts:
    """Return a block's facts; only the bond models have a known maturity."""
    match = _BOND_MODEL.match(item.id)
    maturity = float(match.group(2)) if match and item.construction == "model" else None
    return BlockFacts(item.id, item.asset_class, item.currency, maturity)


@dataclass(frozen=True)
class Shock:
    """A named what-if: any of the rules of the module note, at least one of them."""

    name: str
    equity: float | None = None
    rates_bp: float | None = None
    currencies: Mapping[str, float] = field(default_factory=dict)
    inflation: float | None = None
    blocks: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check that the shock says something and that its returns are above -100 %."""
        if (
            self.equity is None
            and self.rates_bp is None
            and not self.currencies
            and self.inflation is None
            and not self.blocks
        ):
            raise ValidationError(f"shock {self.name}: set at least one rule")
        returns = {"equity": self.equity, "inflation": self.inflation}
        returns |= {f"currency {k}": v for k, v in self.currencies.items()}
        returns |= {f"block {k}": v for k, v in self.blocks.items()}
        for label, value in returns.items():
            if value is not None and not (math.isfinite(value) and value > -1.0):
                raise ValidationError(f"shock {self.name}: {label} must be above -100 %")
        if self.rates_bp is not None and not math.isfinite(self.rates_bp):
            raise ValidationError(f"shock {self.name}: rates_bp must be a finite number")


def shocked_returns(shock: Shock, blocks: Sequence[BlockFacts], currency: str) -> pd.DataFrame:
    """Return each block's shocked return in ``currency``, the rules applied and a note.

    Columns: ``return``, ``rules`` (comma-separated), ``shocked`` and ``note``.
    """
    ids = {b.id for b in blocks}
    unknown = sorted(set(shock.blocks) - ids)
    if unknown:
        raise ValidationError(f"shock {shock.name}: blocks not chosen {unknown}")
    held = {b.currency for b in blocks} - {currency}
    foreign = sorted(set(shock.currencies) - held)
    if foreign:
        raise ValidationError(
            f"shock {shock.name}: no block is published in {foreign} (the portfolio's "
            f"currency is {currency})"
        )
    rows = {}
    for item in blocks:
        rules: list[str] = []
        note = ""
        if item.id in shock.blocks:
            value, rules = shock.blocks[item.id], ["block"]
        else:
            value = 0.0
            if shock.equity is not None and item.asset_class == "equity":
                value, rules = shock.equity, ["equity"]
            elif shock.rates_bp is not None and item.asset_class == "government_bond":
                if item.maturity is None:
                    note = "rates not applied: the block's maturity is not known"
                else:
                    value = math.expm1(-shock.rates_bp / 10_000 * item.maturity)
                    rules = ["rates"]
            fx = shock.currencies.get(item.currency) if item.currency != currency else None
            if fx is not None:
                value = (1.0 + value) * (1.0 + fx) - 1.0
                rules.append("currency")
        if value <= -1.0:
            raise ValidationError(f"shock {shock.name}: {item.id} would lose 100 % or more")
        rows[item.id] = {
            "return": value,
            "rules": ", ".join(rules),
            "shocked": bool(rules),
            "note": note,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "block"
    return frame


def shock_candidate(
    weights: pd.Series, returns: pd.DataFrame, inflation: float | None
) -> tuple[float, float, pd.Series]:
    """Return a candidate's nominal and real return under one shock, and each contribution.

    The contributions (weight times shocked return) add up to the nominal return; the real
    return is empty (NaN) when the shock sets no inflation.
    """
    full = weights.reindex(returns.index, fill_value=0.0).astype(float)
    contributions = full * returns["return"].astype(float)
    nominal = float(contributions.sum())
    real = math.nan if inflation is None else (1.0 + nominal) / (1.0 + inflation) - 1.0
    return nominal, real, contributions

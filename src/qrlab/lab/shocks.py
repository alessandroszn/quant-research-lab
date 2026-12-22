r"""What-if shocks on building blocks (design note 14.5a).

A shock is a stated what-if, applied instantaneously with the weights held: not a probability
and not a forecast. Its rules, together or alone:

- ``equity``: a simple return for every block of class *equity*;
- ``rates_bp``: one parallel move of every nominal curve at once, applied to the **bond
  models** (euro, German, US, UK, Swiss, Belgian and Japanese, and US corporate with its spread
  held) through their maturity :math:`T`,
  exactly for a zero-coupon bond with continuous compounding: :math:`e^{-\Delta z\,T} - 1`. A bond
  block whose maturity is not known (a JST bond) is not touched and is listed as unshocked, and so
  is an inflation-linked block (a nominal move is not a real-rate move);
- ``currencies``: a move of a currency against the portfolio's,
  :math:`(1 + r)(1 + \text{fx}) - 1` for every block published in it, less
  :math:`h \cdot \text{fx}` for a block hedged at the ratio :math:`h` (22.8: a forward hedge
  settled at once, its premium left out);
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

__all__ = [
    "BlockFacts",
    "FundFacts",
    "Shock",
    "block_facts",
    "shock_candidate",
    "shocked_returns",
]

_BOND_MODEL = re.compile(r"^(?:euro|german|us|uk|swiss|belgium|japan)_gov_(\d+)y$|^us_corp_(\d+)y$")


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
    known = match is not None and item.construction == "model"
    maturity = float(match.group(1) or match.group(2)) if match and known else None
    return BlockFacts(item.id, item.asset_class, item.currency, maturity)


@dataclass(frozen=True)
class FundFacts:
    """An own series as a shock sees it (design note 22.5): what it holds, if stated.

    ``shares`` are its blocks and shares (its ``against``), adding up to 1, and ``blocks`` those
    blocks' facts; ``None`` when the owner did not state them.
    """

    id: str
    shares: Mapping[str, float] | None
    blocks: tuple[BlockFacts, ...]

    def __post_init__(self) -> None:
        """Check that every share has its block's facts."""
        if self.shares is not None and set(self.shares) != {b.id for b in self.blocks}:
            raise ValidationError(f"{self.id}: give the facts of exactly the blocks it holds")


_BARE_NOTE = "not shocked: without against, only a typed or a propagated move reaches an own series"
_ORDER = ("block", "equity", "rates", "currency")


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


def _one(
    shock: Shock, item: BlockFacts, currency: str, hedged: Mapping[str, float] | None = None
) -> tuple[float, list[str], str]:
    """Return one block's shocked return, the rules applied and a note."""
    if item.id in shock.blocks:
        return shock.blocks[item.id], ["block"], ""
    value, rules, note = 0.0, [], ""
    if shock.equity is not None and item.asset_class == "equity":
        value, rules = shock.equity, ["equity"]
    elif shock.rates_bp is not None and item.asset_class in ("government_bond", "credit"):
        if item.maturity is None:
            note = "rates not applied: the block's maturity is not known"
        else:
            value = math.expm1(-shock.rates_bp / 10_000 * item.maturity)
            rules = ["rates"]
            if item.asset_class == "credit":
                note = "rates applied; the yield above government bonds is held as it is"
    elif shock.rates_bp is not None and item.asset_class == "inflation_linked":
        note = "rates not applied: a nominal rate move is not a real-rate move"
    fx = shock.currencies.get(item.currency) if item.currency != currency else None
    if fx is not None:
        ratio = (hedged or {}).get(item.id, 0.0)
        value = (1.0 + value) * (1.0 + fx) - 1.0 - ratio * fx
        rules.append("currency")
        if ratio:
            hedge = f"currency hedged at {ratio:.0%}"
            note = f"{note}; {hedge}" if note else hedge
    return value, rules, note


def _through(shock: Shock, fund: FundFacts, currency: str) -> tuple[float, list[str], str]:
    """Return a fund's shocked return through its blocks, the rules and a note."""
    if fund.id in shock.blocks:
        return shock.blocks[fund.id], ["block"], ""
    if fund.shares is None:
        return 0.0, [], _BARE_NOTE
    facts = {item.id: item for item in fund.blocks}
    value = 0.0
    used: list[str] = []
    notes: list[str] = []
    for block_id, share in fund.shares.items():
        part, rules, note = _one(shock, facts[block_id], currency)
        value += share * part
        used.extend(r for r in rules if r not in used)
        if note:
            notes.append(f"{block_id}: {note}")
    order = [r for r in _ORDER if r in used]
    return value, ([f"through its blocks: {', '.join(order)}"] if order else []), "; ".join(notes)


def shocked_returns(
    shock: Shock,
    blocks: Sequence[BlockFacts],
    currency: str,
    *,
    funds: Sequence[FundFacts] = (),
    hedged: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Return each block's and fund's shocked return in ``currency``, the rules and a note.

    ``hedged`` gives the hedge ratio of chosen blocks against a currency move (22.8); a fund's
    blocks are not hedged.

    Columns: ``return``, ``rules`` (comma-separated), ``shocked`` and ``note``. The blocks come
    first, then the ``funds`` (design note 22.5): a fund with its blocks is shocked through
    them, its return their mix at its shares; a ``blocks`` return named for the fund itself
    overrides that, and one named for one of its blocks reaches it through that block.
    """
    ids = {b.id for b in blocks}
    clash = sorted(ids & {f.id for f in funds})
    if clash:
        raise ValidationError(f"shock {shock.name}: own series {clash} are named like a block")
    held_blocks = [item for fund in funds for item in fund.blocks]
    known = ids | {f.id for f in funds} | {item.id for item in held_blocks}
    unknown = sorted(set(shock.blocks) - known)
    if unknown:
        raise ValidationError(f"shock {shock.name}: blocks not chosen {unknown}")
    held = {b.currency for b in (*blocks, *held_blocks)} - {currency}
    foreign = sorted(set(shock.currencies) - held)
    if foreign:
        raise ValidationError(
            f"shock {shock.name}: no block is published in {foreign} (the portfolio's "
            f"currency is {currency})"
        )
    rows = {}
    if unknown_hedges := sorted(set(hedged or {}) - ids):
        raise ValidationError(f"shock {shock.name}: hedged blocks not chosen {unknown_hedges}")
    results = [(item.id, _one(shock, item, currency, hedged)) for item in blocks]
    results += [(fund.id, _through(shock, fund, currency)) for fund in funds]
    for name, (value, rules, note) in results:
        if value <= -1.0:
            raise ValidationError(f"shock {shock.name}: {name} would lose 100 % or more")
        rows[name] = {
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

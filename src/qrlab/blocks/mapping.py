"""Funds said in building blocks: the owner's mapping and the weights it gives (design note 15.2).

A real portfolio holds funds; the Portfolio Lab compares candidates made of building blocks. The
owner types, for each fund, the blocks it stands for and their shares (an All-World fund is
mostly developed and partly emerging equities), and, for cash, a block per currency. The
mapping is an approximation the owner chooses, so everything here says what it is:

- :func:`parse_block_mapping` checks the mapping, as parsed from its TOML file;
- :func:`block_weights` turns values in the base currency into block weights, with every
  holding that is not mapped kept as ``(unmapped)``, never dropped;
- :func:`suggest_blocks` gives a suggestion from the asset class and the benchmark, with its
  reason; it is shown, never applied, and never gives a number the source does not give;
- :func:`fund_left_out` and :func:`cash_left_out` list what a block leaves out of a holding;
- :func:`fund_ter` is the value-weighted TER of the whole portfolio.

Holdings are keyed by plain text (an ISIN code, a currency code), so this package does not
depend on :mod:`qrlab.instruments`. It reads no files.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from qrlab.blocks.catalogue import BOND_MATURITIES, CATALOGUE
from qrlab.core.errors import ValidationError

__all__ = [
    "CASH_TABLE",
    "SHARE_TOLERANCE",
    "UNMAPPED",
    "BlockMapping",
    "BlockWeights",
    "Suggestion",
    "block_weights",
    "cash_left_out",
    "fund_left_out",
    "fund_ter",
    "parse_block_mapping",
    "suggest_blocks",
]

UNMAPPED = "(unmapped)"
"""The row of the block weights that holds what no mapping covers."""
CASH_TABLE = "cash"
"""The mapping file's table for cash, one entry per currency."""
SHARE_TOLERANCE = 1e-9
"""How far a holding's shares may add up from 1."""

_CURRENCY = re.compile(r"^[A-Z]{3}$")
_FUND_TYPES = frozenset({"etf", "etc", "fund"})
_SINGLE_SECURITIES = frozenset({"stock", "bond"})
_ROWS = ["holding", "kind", "value", "weight", "block", "share", "block_weight"]
_UNMAPPED_COLUMNS = ["holding", "kind", "status", "value", "weight"]


@dataclass(frozen=True)
class BlockMapping:
    """Each fund's blocks and shares, by ISIN code, and each cash currency's."""

    funds: Mapping[str, Mapping[str, float]]
    cash: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True)
class BlockWeights:
    """The block weights of a portfolio on one date.

    ``rows`` has one row per mapped holding and block (``block_weight`` = the holding's weight
    times its share). ``weights`` holds the block weights in catalogue order, then
    :data:`UNMAPPED`; they add up to 1. ``unmapped`` lists the holdings with no mapping
    (``status`` ``not_mapped``) and the mapped ones not held (``not_held``, value 0).
    """

    total: float
    rows: pd.DataFrame
    weights: pd.Series
    unmapped: pd.DataFrame
    mapped_share: float


def parse_block_mapping(raw: Mapping[str, object]) -> BlockMapping:
    """Check a mapping as parsed from its TOML file.

    Parameters
    ----------
    raw
        One table per fund (key: its ISIN code) of ``block = share``, and an optional
        :data:`CASH_TABLE` table of ``currency = { block = share }``. Every share is in (0, 1],
        a holding's shares add up to 1 within :data:`SHARE_TOLERANCE`, and every block is in
        the catalogue.

    Returns
    -------
    BlockMapping
        The shares as floats, in the order given.
    """
    funds: dict[str, dict[str, float]] = {}
    cash: dict[str, dict[str, float]] = {}
    for key, value in raw.items():
        if key == CASH_TABLE:
            if not isinstance(value, Mapping):
                raise ValidationError("[cash] must be a table: currency = { block = share }")
            if not value:
                raise ValidationError("[cash] must map at least one currency")
            for currency, shares in value.items():
                if not _CURRENCY.match(currency):
                    raise ValidationError(f"[cash] {currency!r} is not a currency code like EUR")
                cash[currency] = _shares(shares, f"[cash] {currency}")
        else:
            funds[key] = _shares(value, f"[{key}]")
    return BlockMapping(funds=funds, cash=cash)


def _shares(value: object, where: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValidationError(f"{where} must be a table: block = share")
    if not value:
        raise ValidationError(f"{where} must map at least one block")
    out: dict[str, float] = {}
    for name, share in value.items():
        if name not in CATALOGUE:
            raise ValidationError(f"{where}: {name!r} is not a building block of the catalogue")
        if type(share) not in (int, float):
            raise ValidationError(f"{where} {name}: the share must be a number")
        share = float(share)
        if not 0.0 < share <= 1.0:  # NaN fails too
            raise ValidationError(f"{where} {name}: the share must be in (0, 1], got {share}")
        out[name] = share
    total = math.fsum(out.values())
    if abs(total - 1.0) > SHARE_TOLERANCE:
        raise ValidationError(f"{where}: the shares must add up to 1, they add up to {total:.10g}")
    return out


def block_weights(
    funds: Mapping[str, float], cash: Mapping[str, float], mapping: BlockMapping
) -> BlockWeights:
    """Turn the holdings' values into block weights.

    Parameters
    ----------
    funds
        Value in the base currency of each held fund or security, by ISIN code.
    cash
        Value in the base currency of the cash in each currency, by currency code.
    mapping
        The owner's mapping (:func:`parse_block_mapping`).

    Returns
    -------
    BlockWeights
        Each holding's weight is its value over the total of all values; a holding worth
        exactly zero is not held. A negative value (an overdraft) gives a negative weight,
        shown as it is.

    Raises
    ------
    ValidationError
        When the total value is not positive.
    """
    total = math.fsum([*funds.values(), *cash.values()])
    if not total > 0.0:
        raise ValidationError(f"the total value must be positive, got {total}")
    held = [
        *(("fund", code, funds[code], mapping.funds) for code in sorted(funds) if funds[code]),
        *(("cash", code, cash[code], mapping.cash) for code in sorted(cash) if cash[code]),
    ]
    rows: list[list[object]] = []
    unmapped: list[list[object]] = []
    parts: dict[str, list[float]] = {}
    for kind, code, value, table in held:
        weight = value / total
        if code not in table:
            unmapped.append([code, kind, "not_mapped", value, weight])
            parts.setdefault(UNMAPPED, []).append(weight)
            continue
        for name, share in table[code].items():
            rows.append([code, kind, value, weight, name, share, weight * share])
            parts.setdefault(name, []).append(weight * share)
    held_codes = {(kind, code) for kind, code, _, _ in held}
    for kind, table in (("fund", mapping.funds), ("cash", mapping.cash)):
        unmapped += [
            [code, kind, "not_held", 0.0, 0.0]
            for code in sorted(table)
            if (kind, code) not in held_codes
        ]
    order = [name for name in CATALOGUE if name in parts] + [UNMAPPED]
    weights = pd.Series(
        [math.fsum(parts.get(name, [])) for name in order],
        index=pd.Index(order, name="block"),
        name="weight",
        dtype=float,
    )
    return BlockWeights(
        total=total,
        rows=pd.DataFrame(rows, columns=_ROWS),
        weights=weights,
        unmapped=pd.DataFrame(unmapped, columns=_UNMAPPED_COLUMNS),
        mapped_share=math.fsum(weights.drop(UNMAPPED)),
    )


def fund_ter(
    values: Mapping[str, float], ters: Mapping[str, float | None], total: float
) -> float | None:
    """Return the value-weighted TER as a share of the whole portfolio, or ``None``.

    A holding with no entry in ``ters`` (a stock, cash) counts at zero; a fund whose TER is
    not known (``None``) makes the result unknown.
    """
    if any(ters.get(code, 0.0) is None for code in values):
        return None
    return math.fsum(value * (ters.get(code) or 0.0) for code, value in values.items()) / total


# ------------------------------------------------------------------ suggestions
@dataclass(frozen=True)
class Suggestion:
    """A suggested mapping with its reason; shown next to the typed one, never applied.

    ``blocks`` is empty when no rule applies. With ``pick_one`` the owner picks among them (a
    maturity); otherwise the suggestion is all of them, with the shares left to the owner when
    there are several.
    """

    blocks: tuple[str, ...]
    pick_one: bool
    text: str
    reason: str

    def agrees(self, typed: Mapping[str, float]) -> bool | None:
        """Return whether a typed mapping agrees with the suggestion (``None``: no suggestion)."""
        if not self.blocks:
            return None
        chosen = set(typed)
        if self.pick_one:
            return bool(chosen) and chosen <= set(self.blocks)
        return chosen == set(self.blocks)


def _one(name: str, reason: str) -> Suggestion:
    return Suggestion((name,), False, name, reason)


_NONE_TEXT = "none"
_PAIR = ("developed_equity", "emerging_equity")
_EURO_GOV = tuple(f"euro_gov_{years}y" for years in BOND_MATURITIES)
_EX = re.compile(r"\bex[- ]", re.IGNORECASE)
_TILT = re.compile(
    r"small[- ]?cap|mid[- ]?cap|\bvalue\b|momentum|quality|min(imum)?[- ]vol|dividend|"
    r"equal[- ]weight",
    re.IGNORECASE,
)
_EQUITY_RULES: tuple[tuple[re.Pattern[str], Suggestion], ...] = (
    (
        re.compile(r"all[- ]world|\bacwi\b|all[- ]country", re.IGNORECASE),
        Suggestion(
            _PAIR,
            False,
            "developed_equity + emerging_equity, split from the fund's factsheet",
            "the benchmark covers developed and emerging markets; read the split on a dated "
            "factsheet of the fund, since it moves over time",
        ),
    ),
    (
        re.compile(r"emerging", re.IGNORECASE),
        _one("emerging_equity", "the benchmark is of emerging markets"),
    ),
    (
        re.compile(r"europe|stoxx 600", re.IGNORECASE),
        _one("europe_equity", "the benchmark is of European markets"),
    ),
    (
        re.compile(r"s&p 500|\busa?\b", re.IGNORECASE),
        _one("us_equity", "the benchmark is of the US market"),
    ),
    (
        re.compile(r"world|developed", re.IGNORECASE),
        _one("developed_equity", "the benchmark is of developed markets"),
    ),
)
_EURO = re.compile(r"\beuro|\beur\b", re.IGNORECASE)
_GOVERNMENT = re.compile(r"government|treasury|sovereign|\bgov", re.IGNORECASE)


def suggest_blocks(asset_class: str, benchmark: str | None, currency: str) -> Suggestion:
    """Suggest blocks from a holding's asset class, benchmark and exposure currency.

    The rules are tried in order; the first that applies wins. A rule never gives a number the
    source does not give: the split of an All-World fund and a bond fund's maturity are left
    to the owner.
    """
    if asset_class in ("money_market", "cash"):
        if currency == "EUR":
            return _one("euro_cash", "money market or cash in euro")
        return Suggestion((), False, _NONE_TEXT, f"no rule for cash in {currency}: no block")
    if benchmark is None:
        return Suggestion((), False, _NONE_TEXT, "no benchmark in the instruments file")
    if asset_class == "equity":
        if _EX.search(benchmark):
            return Suggestion((), False, _NONE_TEXT, "an index ex a region has no block of its own")
        if _TILT.search(benchmark):
            return Suggestion(
                (), False, _NONE_TEXT, "a size or factor tilt has no block of its own"
            )
        for pattern, suggestion in _EQUITY_RULES:
            if pattern.search(benchmark):
                return suggestion
    if asset_class == "fixed_income" and _EURO.search(benchmark) and _GOVERNMENT.search(benchmark):
        return Suggestion(
            _EURO_GOV,
            True,
            f"one of {', '.join(_EURO_GOV)}, by the fund's duration",
            "the benchmark is of euro government bonds; pick the maturity nearest the fund's "
            "duration, read on its factsheet",
        )
    return Suggestion((), False, _NONE_TEXT, "no rule applies to this asset class and benchmark")


# ------------------------------------------------------------------ what a block leaves out
def fund_left_out(
    *,
    instrument_type: str | None,
    ter: float | None,
    hedged_to: str | None,
    distribution: str | None,
    benchmark: str | None,
    blocks: Sequence[str],
) -> list[tuple[str, str]]:
    """List what the blocks a fund is mapped to leave out of it, as ``(item, detail)``.

    ``instrument_type`` is ``None`` when the instrument is not in the instruments file.
    """
    if instrument_type is None:
        return [("master_data", "not in the instruments file: what its blocks leave out is "
                 "not known")]  # fmt: skip
    if instrument_type in _SINGLE_SECURITIES:
        return [("single_security", "a single security is much riskier than the block it is "
                 "mapped to")]  # fmt: skip
    if instrument_type not in _FUND_TYPES:
        return []
    items = [
        (
            "costs",
            "TER not in the instruments file; the blocks have no fund costs"
            if ter is None
            else f"TER {ter * 100:.2f} % a year; the blocks have no fund costs",
        )
    ]
    if hedged_to is not None:
        items.append(("hedging", f"hedged to {hedged_to}; the lab converts each block unhedged"))
    items.append(
        ("tracking", "the fund's tracking difference against its index is not modelled (15.4)")
    )
    index = benchmark if benchmark is not None else "not given"
    for name in blocks:
        entry = CATALOGUE[name]
        items.append(
            (
                "index",
                f"{name}: {entry.name_en}, built from its source ({entry.construction}), not "
                f"the fund's index ({index})",
            )
        )
    if distribution == "distributing":
        items.append(
            ("distributions", "distributions are taxed when paid; the blocks reinvest them "
             "gross")
        )  # fmt: skip
    return items


def cash_left_out(currency: str, blocks: Sequence[str]) -> list[tuple[str, str]]:
    """List what the blocks cash in ``currency`` is mapped to leave out of it."""
    items: list[tuple[str, str]] = []
    for name in blocks:
        entry = CATALOGUE[name]
        if entry.currency != currency:
            items.append(
                (
                    "currency",
                    f"{currency} cash mapped to {name}, a block in {entry.currency}: the "
                    "currency risk of the cash is lost",
                )
            )
        if entry.asset_class != "cash":
            items.append(("asset_class", f"cash mapped to {name}, a block of {entry.asset_class}"))
    return items

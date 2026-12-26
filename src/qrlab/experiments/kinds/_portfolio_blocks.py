"""The portfolio report's optional ``blocks`` input: the funds said in building blocks (15.2).

The owner's mapping file (TOML, :func:`qrlab.blocks.parse_block_mapping`) is applied to the
report's own valuation on its last valuation date: each position's value and each cash
balance, in the base currency, as the report computed them. Nothing is valued twice.
"""

from __future__ import annotations

import tomllib
from collections.abc import Collection, Mapping
from decimal import Decimal
from pathlib import Path

import pandas as pd

from qrlab.blocks import (
    CATALOGUE,
    BlockMapping,
    block_weights,
    cash_left_out,
    fund_left_out,
    fund_ter,
    parse_block_mapping,
    suggest_blocks,
)
from qrlab.checks.context import CheckContext
from qrlab.core.errors import ValidationError
from qrlab.core.money import Money
from qrlab.experiments.registry import Tagged
from qrlab.instruments.identifiers import Isin
from qrlab.instruments.master import FUND_TYPES, AssetClass, Instrument

__all__ = ["BLOCKS_NOTE", "block_outputs", "held_classes", "read_block_mapping"]

BLOCKS_NOTE = (
    "The block weights say each holding in building blocks as typed in the blocks file: an "
    "approximation the owner chooses, which leaves out what block_left_out lists (fund costs, "
    "currency hedging, tracking)."
)
_D = "descriptive"


def read_block_mapping(path: Path) -> BlockMapping:
    """Read and check a blocks file; every fund key must be a valid ISIN."""
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValidationError(f"blocks file {path.name}: cannot be read as TOML ({exc})") from exc
    mapping = parse_block_mapping(raw)
    for code in mapping.funds:
        Isin(code)  # refuses a typo with its reason
    return mapping


def held_classes(
    traded: Collection[str], instruments: Mapping[str, Instrument], mapping: BlockMapping | None
) -> set[str]:
    """Return the asset classes of the funds ever traded, by ISIN code (design note 22.19b).

    By the blocks a fund is said in, else by its master data: bonds, and commodities whose name
    or benchmark says gold.
    """
    out: set[str] = set()
    for code in traded:
        if mapping is not None and code in mapping.funds:
            out |= {CATALOGUE[name].asset_class for name in mapping.funds[code]}
            continue
        instrument = instruments.get(code)
        if instrument is None:
            continue
        if instrument.asset_class is AssetClass.FIXED_INCOME:
            out.add("government_bond")
        elif instrument.asset_class is AssetClass.COMMODITY and (
            "gold" in f"{instrument.name} {instrument.benchmark}".lower()
        ):
            out.add("gold")
    return out


def _values(context: CheckContext) -> tuple[dict[str, float], dict[str, float]]:
    """Return each fund's and each cash currency's value in the base currency on ``as_of``."""
    day = context.as_of
    funds: dict[str, Decimal] = {}
    for (_, isin), value in context.valuation.positions[day].items():
        funds[isin.code] = funds.get(isin.code, Decimal(0)) + value
    cash: dict[str, Decimal] = {}
    for (_, currency), balance in context.history.state_on(day).cash.items():
        value = context.to_base(Money(balance, currency), day).amount
        cash[currency.code] = cash.get(currency.code, Decimal(0)) + value
    return (
        {code: float(value) for code, value in funds.items()},
        {code: float(value) for code, value in cash.items()},
    )


def _typed(shares: Mapping[str, float] | None) -> str:
    if shares is None:
        return ""
    return " + ".join(f"{name} {share:g}" for name, share in shares.items())


def block_outputs(
    path: Path, context: CheckContext, instruments: Mapping[Isin, Instrument]
) -> tuple[dict[str, Tagged], dict[str, Tagged]]:
    """Return the block tables and scalars of a report run.

    Tables: ``block_mapping``, ``block_weights``, ``block_unmapped``, ``block_suggestions``
    and ``block_left_out``; scalars ``block_mapped_share`` and, when every held fund's TER is
    known, ``block_fund_ter``. All are descriptive.
    """
    mapping = read_block_mapping(path)
    funds, cash = _values(context)
    result = block_weights(funds, cash, mapping)
    by_code = {isin.code: instrument for isin, instrument in instruments.items()}

    def name(code: str, kind: str) -> str:
        if kind == "cash":
            return f"cash {code}"
        instrument = by_code.get(code)
        return "" if instrument is None else instrument.name

    rows = result.rows.copy()
    rows.insert(2, "name", [name(c, k) for c, k in zip(rows["holding"], rows["kind"], strict=True)])
    unmapped = result.unmapped.copy()
    unmapped.insert(
        2, "name", [name(c, k) for c, k in zip(unmapped["holding"], unmapped["kind"], strict=True)]
    )
    weights = pd.DataFrame(
        {"value": result.weights * result.total, "weight": result.weights},
        index=result.weights.index,
    )
    suggestions: list[list[object]] = []
    left_out: list[list[object]] = []
    held = [("fund", code) for code in sorted(funds) if funds[code]]
    held += [("cash", code) for code in sorted(cash) if cash[code]]
    for kind, code in held:
        typed = (mapping.funds if kind == "fund" else mapping.cash).get(code)
        instrument = by_code.get(code) if kind == "fund" else None
        if kind == "cash":
            suggestion = suggest_blocks("cash", None, code)
            items = [] if typed is None else cash_left_out(code, list(typed))
        elif instrument is None:
            suggestion = None
            items = (
                []
                if typed is None
                else fund_left_out(
                    instrument_type=None, ter=None, hedged_to=None, distribution=None,
                    benchmark=None, blocks=list(typed),
                )
            )  # fmt: skip
        else:
            exposure = instrument.hedged_to or instrument.currency
            suggestion = suggest_blocks(
                instrument.asset_class.value, instrument.benchmark, exposure.code
            )
            items = (
                []
                if typed is None
                else fund_left_out(
                    instrument_type=instrument.instrument_type.value,
                    ter=None if instrument.ter is None else float(instrument.ter),
                    hedged_to=None if instrument.hedged_to is None else instrument.hedged_to.code,
                    distribution=(
                        None if instrument.distribution is None else instrument.distribution.value
                    ),
                    benchmark=instrument.benchmark,
                    blocks=list(typed),
                )
            )
        agrees = None if suggestion is None or typed is None else suggestion.agrees(typed)
        suggestions.append(
            [
                code,
                kind,
                name(code, kind),
                "" if instrument is None else (instrument.benchmark or ""),
                "none" if suggestion is None else suggestion.text,
                "not in the instruments file" if suggestion is None else suggestion.reason,
                _typed(typed),
                "" if agrees is None else ("yes" if agrees else "no"),
            ]
        )
        left_out += [[code, kind, name(code, kind), item, detail] for item, detail in items]
    ters: dict[str, float | None] = {}
    for code in funds:
        instrument = by_code.get(code)
        if instrument is None:
            ters[code] = None
        elif instrument.instrument_type in FUND_TYPES:
            ters[code] = None if instrument.ter is None else float(instrument.ter)
    ter = fund_ter(funds, ters, result.total)
    tables = {
        "block_mapping": Tagged(rows.rename_axis("row"), _D),
        "block_weights": Tagged(weights, _D),
        "block_unmapped": Tagged(unmapped.rename_axis("row"), _D),
        "block_suggestions": Tagged(
            pd.DataFrame(
                suggestions,
                columns=[
                    "holding",
                    "kind",
                    "name",
                    "benchmark",
                    "suggestion",
                    "reason",
                    "typed",
                    "agrees",
                ],
            ).rename_axis("row"),
            _D,
        ),
        "block_left_out": Tagged(
            pd.DataFrame(
                left_out, columns=["holding", "kind", "name", "item", "detail"]
            ).rename_axis("row"),
            _D,
        ),
    }
    scalars = {"block_mapped_share": Tagged(result.mapped_share, _D)}
    if ter is not None:
        scalars["block_fund_ter"] = Tagged(ter, _D)
    return tables, scalars

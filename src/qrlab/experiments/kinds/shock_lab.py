"""Experiment kind ``shock_lab``: what-if shocks on candidate allocations (design note 14.5a).

Up to six candidates over the chosen building blocks, and named shocks: equities down, rates
up through each bond model's maturity, a currency move, one year's inflation, or a return for
named blocks, together or alone (:mod:`qrlab.lab.shocks`). No input files are needed: each
block's class, currency and maturity come from the catalogue.

Outputs, all ``descriptive`` (stated what-ifs, not probabilities):

- ``shocks``: per candidate and shock, the nominal and real return and the change in value of
  the stated ``value``;
- ``contributions``: per candidate, shock and block, the weight, the shocked return and the
  contribution, which add up to the candidate's return;
- ``coverage``: per shock and block, the rules applied, and every block left unshocked.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from qrlab.blocks import NATIVE, BuildingBlock, block
from qrlab.core.errors import ValidationError
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import number, text
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import BlockFacts, Shock, block_facts, shock_candidate, shocked_returns

__all__ = ["KIND", "SCHEMA"]

_NAME = "shock_lab"
_RULES = {"equity", "rates_bp", "currencies", "inflation", "blocks"}
_NOTICE = (
    "Shocks are stated what-ifs, applied at once with the weights held: not probabilities and "
    "not forecasts. No knock-on effects between blocks unless a shock sets them. The rate "
    "shock is exact for the zero-coupon bond models only; every block a shock does not touch "
    "is listed as unshocked. History's own shocks are the history lab's episodes."
)


@dataclass(frozen=True)
class _Parameters:
    facts: tuple[BlockFacts, ...]
    currency: str
    candidates: Mapping[str, Mapping[str, float]]
    shocks: tuple[Shock, ...]
    value: float


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "candidates", "shocks", "value"},
        optional=set(),
        where="[parameters]",
    )
    currency = text(parameters, "currency")
    chosen = _chosen(parameters["blocks"], currency)
    if currency == NATIVE:
        currencies = {c.currency for c in chosen}
        if len(currencies) > 1:
            raise ValidationError(
                f"the blocks are published in {sorted(currencies)}: set currency to an ISO code"
            )
        currency = currencies.pop()
    names = [c.id for c in chosen]
    candidates = b.parse_candidates(parameters["candidates"], names)
    facts = tuple(block_facts(block(n)) for n in names)
    shocks = _shocks(parameters["shocks"])
    for shock in shocks:  # checked against the blocks now, not at run time
        shocked_returns(shock, facts, currency)
    value = number(parameters, "value")
    if value <= 0:
        raise ValidationError("value must be positive")
    return _Parameters(facts, currency, candidates, shocks, value)


def _chosen(raw: object, currency: str) -> list[BuildingBlock]:
    """Return the chosen blocks; no data are read, so JST and monthly blocks may mix."""
    if not isinstance(raw, list) or not raw or not all(isinstance(n, str) for n in raw):
        raise ValidationError("blocks must be a non-empty list of building blocks")
    if len(set(raw)) != len(raw):
        raise ValidationError("blocks: a building block is listed twice")
    if currency != NATIVE and (len(currency) != 3 or not currency.isupper()):
        raise ValidationError(f"currency must be an ISO code or {NATIVE!r}, got {currency!r}")
    return [block(n) for n in raw]


def _shocks(value: object) -> tuple[Shock, ...]:
    if not isinstance(value, dict) or not value:
        raise ValidationError("shocks must be a table: name = { equity = -0.3, ... }")
    out = []
    for name, spec in value.items():
        where = f"shocks.{name}"
        if not isinstance(spec, dict):
            raise ValidationError(f"{where} must be a table")
        require_keys(spec, required=set(), optional=_RULES, where=where)
        out.append(
            Shock(
                str(name),
                equity=number(spec, "equity") if "equity" in spec else None,
                rates_bp=number(spec, "rates_bp") if "rates_bp" in spec else None,
                currencies=_numbers(spec, "currencies", where),
                inflation=number(spec, "inflation") if "inflation" in spec else None,
                blocks=_numbers(spec, "blocks", where),
            )
        )
    return tuple(out)


def _numbers(spec: Mapping[str, object], key: str, where: str) -> dict[str, float]:
    if key not in spec:
        return {}
    table = spec[key]
    if not isinstance(table, dict):
        raise ValidationError(f"{where}.{key} must be a table")
    return {str(k): number(table, k) for k in table}


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    results, parts, coverage = [], [], []
    for shock in p.shocks:
        returns = shocked_returns(shock, p.facts, p.currency)
        shocked = {str(k): float(v) for k, v in returns["return"].astype(float).items()}
        for block_id, row in returns.iterrows():
            coverage.append({
                "shock": shock.name, "block": block_id, "rules": row["rules"],
                "shocked": bool(row["shocked"]), "note": row["note"],
            })  # fmt: skip
        for name, weights in p.candidates.items():
            nominal, real, contributions = shock_candidate(
                pd.Series(weights, dtype=float), returns, shock.inflation
            )
            results.append({
                "candidate": name, "shock": shock.name, "nominal_return": nominal,
                "real_return": real, "value_change": p.value * nominal,
                "real_value_change": math.nan if math.isnan(real) else p.value * real,
            })  # fmt: skip
            for block_id, contribution in contributions.items():
                weight = float(weights.get(str(block_id), 0.0))
                parts.append({
                    "candidate": name, "shock": shock.name, "block": block_id,
                    "weight": weight, "shocked_return": shocked[str(block_id)],
                    "contribution": float(contribution),
                })  # fmt: skip
    tag = "descriptive"
    tables = {
        "shocks": Tagged(pd.DataFrame(results), tag),
        "contributions": Tagged(pd.DataFrame(parts), tag),
        "coverage": Tagged(pd.DataFrame(coverage), tag),
    }
    unshocked = sum(1 for row in coverage if not row["shocked"])
    scalars = {
        "shocks": Tagged(float(len(p.shocks)), tag),
        "unshocked_block_cases": Tagged(float(unshocked), tag),
    }
    notice = f"{_NOTICE} Values in {p.currency}. {ADVICE}"
    return ExperimentOutput(tables=tables, scalars=scalars, notice=notice)


SCHEMA = KindSchema(
    inputs=(),
    parameters=(
        b.BLOCKS_FIELD,
        b.CURRENCY_FIELD,
        b.CANDIDATES_FIELD,
        s.mapping(
            "shocks",
            "Named what-ifs; each sets any of its rules.",
            'Ipotesi "e se" per nome; ognuna imposta una qualsiasi delle sue regole.',
            FieldKind.TEXT,
            s.table(
                "shock",
                "One what-if.",
                "Un'ipotesi.",
                (
                    s.number(
                        "equity",
                        "A return for every equity block.",
                        "Un rendimento per ogni blocco azionario.",
                        minimum=-1.0,
                        open_minimum=True,
                        unit="fraction",
                        required=False,
                    ),
                    s.number(
                        "rates_bp",
                        "A parallel move of the curve, in basis points.",
                        "Uno spostamento parallelo della curva, in punti base.",
                        unit="basis points",
                        required=False,
                    ),
                    s.mapping(
                        "currencies",
                        "A move of a currency against the portfolio's.",
                        "Uno spostamento di una valuta rispetto a quella del portafoglio.",
                        FieldKind.CURRENCY,
                        s.number("move", "The move.", "Lo spostamento.", unit="fraction"),
                        required=False,
                    ),
                    s.number(
                        "inflation",
                        "One year's inflation, for the real result.",
                        "L'inflazione di un anno, per il risultato reale.",
                        minimum=-1.0,
                        open_minimum=True,
                        unit="fraction",
                        required=False,
                    ),
                    s.mapping(
                        "blocks",
                        "A return for named blocks, overriding every rule.",
                        "Un rendimento per blocchi indicati, al posto di ogni regola.",
                        FieldKind.TEXT,
                        s.number("return", "The return.", "Il rendimento.", unit="fraction"),
                        required=False,
                    ),
                ),
            ),
        ),
        s.number(
            "value",
            "The amount whose change each shock reports.",
            "L'importo di cui ogni ipotesi riporta la variazione.",
            minimum=0.0,
            open_minimum=True,
            unit="currency units",
        ),
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description="What-if shocks on candidate allocations of building blocks, block by block",
    inputs=(),
    needs_seed=False,
    parameters=("blocks", "currency", "candidates", "shocks", "value"),
    parse=_parse,
    run=_run,
    schema=SCHEMA,
)

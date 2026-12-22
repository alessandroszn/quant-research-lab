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

16.5 (design note ``docs/design/16.5-reverse-and-factor-stress.md``), only when asked, on one
window of the blocks' history (``[parameters.history]``, which needs their data files):

- a shock with ``propagate = true`` spreads to the blocks it does not touch through betas
  estimated on the window (:func:`qrlab.lab.propagate`); ``propagated`` gives each such move
  with its standard error, residual volatility and R², and the shock's tables use it;
- ``[parameters.reverse]`` asks, per candidate and stated loss, for the most likely move of the
  blocks over ``horizon_periods`` that produces it (:func:`qrlab.lab.reverse_stress`):
  ``reverse`` gives its distance, its probability under the normal model and the count in the
  window; ``reverse_moves`` the move block by block.

These come from the window's estimates and are tagged ``in_sample``, as are the shocks' tables
once a shock is propagated.

22.8 (design note ``docs/design/22.8-swaps-and-hedging.md``), only when asked:

- ``[parameters.hedging]`` hedges chosen blocks against currency moves at a ratio: a block
  hedged at :math:`h` loses :math:`h` of the move (:mod:`qrlab.experiments.kinds._hedging`);
- ``[[parameters.swaps]]`` adds payer or receiver swaps to the candidates, each on a share of
  the candidate's value and valued on one stored zero curve on one day
  (:mod:`qrlab.experiments.kinds._swaps`); ``rates_bp`` revalues them on the curve moved in
  parallel, and each shock's tables give the swap's contribution as a row of its own. ``swaps``
  gives each swap's par rate, value and DV01, and ``curve_check`` EIOPA's par rates against the
  ECB AAA curve's when a swap is on EIOPA's curve. Swaps need their curves' files; reverse
  stress tests do not see swaps and are refused with them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import pandas as pd

from qrlab.blocks import (
    NATIVE,
    NO_EURO_HISTORY,
    BuildingBlock,
    block,
    block_returns,
    needed_datasets,
)
from qrlab.core.errors import ValidationError
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds import _hedging as hd
from qrlab.experiments.kinds import _swaps as sw
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, day, number, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import (
    BlockFacts,
    FundFacts,
    Shock,
    block_facts,
    propagate,
    reverse_stress,
    shock_candidate,
    shocked_returns,
)

__all__ = ["KIND", "SCHEMA"]

_NAME = "shock_lab"
_RULES = {"equity", "rates_bp", "currencies", "inflation", "blocks"}
_SPREAD_COLUMNS = ("move", "std_error", "log_move", "log_std_error", "residual_volatility",
                   "r_squared", "beta_from", "note")  # fmt: skip
_PROPAGATE_NOTICE = (
    "Shocks marked to propagate spread to the blocks they do not touch through betas estimated "
    "on the window {window}: monthly links applied at once, and in a crisis correlations rise, "
    "so calm-year betas understate the spread."
)
_REVERSE_NOTICE = (
    "The reverse stress tests give the most likely move behind each stated loss under a normal "
    "model of the window {window}, with independent periods and the weights held: the "
    "distance and its probability say how surprising the move is under that model, not how "
    "likely it truly is; the count in the window sits beside them."
)
_OWN_NOTICE = (
    "Own series are shocked through the blocks of their against, at its shares: what the fund "
    "holds as the owner states it, not the currency of its file; one without against takes "
    "only a typed or a propagated move."
)
_NOTICE = (
    "Shocks are stated what-ifs, applied at once with the weights held: not probabilities and "
    "not forecasts. No knock-on effects between blocks unless a shock sets them. The rate "
    "shock moves every nominal curve by the same amount at once and is exact for the "
    "zero-coupon bond models only (inflation-linked blocks are not touched); every block a "
    "shock does not touch "
    "is listed as unshocked. History's own shocks are the history lab's episodes."
)


@dataclass(frozen=True)
class _Parameters:
    facts: tuple[BlockFacts, ...]
    currency: str
    candidates: Mapping[str, Mapping[str, float]]
    shocks: tuple[Shock, ...]
    value: float
    data_currency: str = NATIVE
    history: tuple[date, date] | None = None
    propagated: frozenset[str] = frozenset()
    losses: tuple[float, ...] = ()
    horizon: int | None = None
    own: tuple[b.Own, ...] = ()
    funds: tuple[FundFacts, ...] = ()
    hedging: hd.HedgingSpec | None = None
    swaps: tuple[sw.SwapSpec, ...] = ()
    euro_before_1999: str = NO_EURO_HISTORY

    @property
    def ratios(self) -> dict[str, float]:
        """Each hedged block's hedge ratio against a currency move."""
        return {k: h.ratio for k, h in hd.hedges(self.hedging).items()}


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "candidates", "shocks", "value"},
        optional={"history", "reverse", "own_series", "euro_before_1999", hd.KEY, sw.KEY},
        where="[parameters]",
    )
    currency = text(parameters, "currency")
    data_currency = currency
    own = b.parse_own(parameters, exposure=True)
    b.refuse_native_own(currency, own)
    chosen = _chosen(parameters["blocks"], currency, bool(own))
    if currency == NATIVE:
        currencies = {c.currency for c in chosen}
        if len(currencies) > 1:
            raise ValidationError(
                f"the blocks are published in {sorted(currencies)}: set currency to an ISO code"
            )
        currency = currencies.pop()
    names = [c.id for c in chosen]
    candidates = b.parse_candidates(parameters["candidates"], names + [o.key for o in own])
    facts = tuple(block_facts(block(n)) for n in names)
    funds = tuple(_fund(o) for o in own)
    shocks = _shocks(parameters["shocks"])
    hedging = hd.parse_hedging(parameters, blocks=names, currency=currency, with_cost=False)
    ratios = {k: h.ratio for k, h in hd.hedges(hedging).items()}
    for shock in shocks:  # checked against the blocks now, not at run time
        shocked_returns(shock, facts, currency, funds=funds, hedged=ratios)
    swaps = sw.parse_swaps(parameters, currency=currency, candidates=list(candidates),
                           taken=set(names) | {o.key for o in own})  # fmt: skip
    value = number(parameters, "value")
    if value <= 0:
        raise ValidationError("value must be positive")
    propagated = _propagated(parameters["shocks"])
    history = None
    if "history" in parameters:
        spec = table(parameters, "history", required={"window_start", "window_end"},
                     optional=set())  # fmt: skip
        history = (day(spec, "window_start"), day(spec, "window_end"))
        if history[0] > history[1]:
            raise ValidationError("history.window_start must not be after history.window_end")
    losses: tuple[float, ...] = ()
    horizon = None
    if "reverse" in parameters:
        spec = table(parameters, "reverse", required={"losses", "horizon_periods"},
                     optional=set())  # fmt: skip
        raw = spec["losses"]
        if not isinstance(raw, list) or not raw or not all(type(x) in (int, float) for x in raw):
            raise ValidationError("reverse.losses must be a non-empty list of numbers")
        if not all(0 < x < 1 for x in raw) or len(set(raw)) != len(raw):
            raise ValidationError("reverse.losses must be distinct and strictly between 0 and 1")
        losses = tuple(sorted(float(x) for x in raw))
        horizon = whole(spec, "horizon_periods", minimum=1)
    if (propagated or losses) and history is None:
        raise ValidationError(
            "propagate and [parameters.reverse] need [parameters.history]: the window their "
            "estimates come from"
        )
    if losses and swaps:
        raise ValidationError("reverse stress tests do not see swaps: leave one of them out")
    return _Parameters(facts, currency, candidates, shocks, value, data_currency, history,
                       propagated, losses, horizon, own, funds, hedging, swaps,
                       b.parse_euro_history(parameters))  # fmt: skip


def _fund(spec: b.Own) -> FundFacts:
    """Return what a shock knows of an own series: its blocks, if ``against`` gives them."""
    if spec.against is None:
        return FundFacts(spec.key, None, ())
    return FundFacts(
        spec.key, dict(spec.against), tuple(block_facts(block(n)) for n in spec.against)
    )


def _propagated(value: object) -> frozenset[str]:
    assert isinstance(value, dict)  # checked by _shocks
    return frozenset(
        str(name)
        for name, spec in value.items()
        if "propagate" in spec and boolean(spec, "propagate")
    )


def _chosen(raw: object, currency: str, own: bool) -> list[BuildingBlock]:
    """Return the chosen blocks; no data are read, so JST and monthly blocks may mix."""
    if not isinstance(raw, list) or not (raw or own) or not all(isinstance(n, str) for n in raw):
        raise ValidationError(
            "blocks must be a list of building blocks, non-empty unless own_series are given"
        )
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
        require_keys(spec, required=set(), optional=_RULES | {"propagate"}, where=where)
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


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed: list[str] = []
    if parameters.history is not None:
        blocks = [f.id for f in parameters.facts]
        needed = needed_datasets(
            blocks,
            currency=parameters.data_currency,
            real=False,
            euro_before_1999=parameters.euro_before_1999,
        )
    b.check_inputs(needed, given, parameters.own, _NAME)
    if parameters.swaps:
        sw.check_inputs(parameters.swaps, given, _NAME)


def _window(p: _Parameters, context: RunContext) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Return the window's returns, own series included, and the own series' notices."""
    assert p.history is not None
    blocks = tuple(f.id for f in p.facts)
    data = b.run_data(
        context,
        blocks,
        p.own,
        currency=p.data_currency,
        real=False,
        kind=_NAME,
        euro_before_1999=p.euro_before_1999,
    )
    history = block_returns(blocks, data.datasets, currency=p.data_currency, real=False,
                            start=p.history[0], end=p.history[1], own=data.own,
                            euro_before_1999=p.euro_before_1999)  # fmt: skip
    return history.returns, data.notes


def _label(window: pd.DataFrame) -> str:
    first, last = pd.Timestamp(window.index[0]), pd.Timestamp(window.index[-1])
    return f"{first:%Y-%m} to {last:%Y-%m}"


def _spread(
    shock: Shock, returns: pd.DataFrame, window: pd.DataFrame, label: str
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Return the shock's returns with the untouched blocks propagated, and their rows."""
    touched = [str(k) for k, v in returns["shocked"].items() if bool(v)]
    others = [str(k) for k, v in returns["shocked"].items() if not bool(v)]
    table: dict[str, dict[str, object]] = {
        str(k): {str(c): v for c, v in r.items()} for k, r in returns.to_dict("index").items()
    }
    rows: list[dict[str, object]] = []
    if not touched or not others:
        reason = ("it touches no block: nothing to propagate from" if not touched
                  else "it touches every block: nothing to propagate to")  # fmt: skip
        for name in others or touched:
            table[name]["note"] = f"not propagated: {reason}"
    else:
        stated = returns["return"].astype(float).to_dict()
        moves = propagate(window, {k: float(stated[k]) for k in touched}, others)
        for k, record in moves.to_dict("index").items():
            row = {str(c): v for c, v in record.items()}
            name = str(k)
            table[name] |= {"return": row["move"], "rules": "propagated", "shocked": True,
                            "note": f"propagated from {row['beta_from']} over {label}"}  # fmt: skip
            spread = {key: row[key] for key in _SPREAD_COLUMNS}
            rows.append({"shock": shock.name, "block": name, **spread, "window": label})
    out = pd.DataFrame.from_dict(table, orient="index")[list(returns.columns)]
    out.index.name = returns.index.name
    return out, rows


def _reverse(
    p: _Parameters, window: pd.DataFrame, label: str
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, float]]:
    assert p.horizon is not None
    summary, moves, distances = [], [], {}
    for name, weights in p.candidates.items():
        for loss in p.losses:
            result = reverse_stress(window, pd.Series(weights, dtype=float), loss=loss,
                                    horizon=p.horizon)  # fmt: skip
            summary.append({
                "candidate": name, "loss": loss, "horizon_periods": p.horizon,
                "distance": result.distance, "probability": result.probability,
                "worst_return": result.worst, "stretches_lost": result.stretches_lost,
                "stretches": result.stretches, "window": label,
            })  # fmt: skip
            contributions = result.contributions.astype(float).to_dict()
            for block_id, move in result.moves.astype(float).to_dict().items():
                moves.append({
                    "candidate": name, "loss": loss, "block": str(block_id), "move": move,
                    "contribution": contributions[block_id],
                })  # fmt: skip
            distances[name] = result.distance  # the largest loss is last
    return summary, moves, distances


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    window, own_notes = _window(p, context) if p.history is not None else (None, ())
    label = "" if window is None else _label(window)
    priced = sw.price(context, p.swaps) if p.swaps else ()
    results, parts, coverage = [], [], []
    spread_rows: list[dict[str, object]] = []
    for shock in p.shocks:
        returns = shocked_returns(shock, p.facts, p.currency, funds=p.funds, hedged=p.ratios)
        if shock.name in p.propagated:
            assert window is not None  # checked by _parse
            returns, rows = _spread(shock, returns, window, label)
            spread_rows.extend(rows)
        shocked = {str(k): float(v) for k, v in returns["return"].astype(float).items()}
        for block_id, row in returns.iterrows():
            coverage.append({
                "shock": shock.name, "block": block_id, "rules": row["rules"],
                "shocked": bool(row["shocked"]), "note": row["note"],
            })  # fmt: skip
        moved = {}
        for swap in priced:
            rated = shock.rates_bp is not None
            moved[swap.spec.name] = sw.move(swap, shock.rates_bp) if rated else 0.0  # type: ignore[arg-type]
            coverage.append({
                "shock": shock.name, "block": swap.spec.name, "rules": "rates" if rated else "",
                "shocked": rated, "note": "" if rated else "a swap moves with rates_bp only",
            })  # fmt: skip
        for name, weights in p.candidates.items():
            nominal, real, contributions = shock_candidate(
                pd.Series(weights, dtype=float), returns, shock.inflation
            )
            held = [swap for swap in priced if name in swap.spec.candidates]
            if held:
                nominal += sum(moved[swap.spec.name] for swap in held)
                if shock.inflation is not None:
                    real = (1.0 + nominal) / (1.0 + shock.inflation) - 1.0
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
            for swap in held:
                change = moved[swap.spec.name]
                parts.append({
                    "candidate": name, "shock": shock.name, "block": swap.spec.name,
                    "weight": swap.spec.notional, "shocked_return": change / swap.spec.notional,
                    "contribution": change,
                })  # fmt: skip
    tag = "in_sample" if p.propagated else "descriptive"
    tables = {
        "shocks": Tagged(pd.DataFrame(results), tag),
        "contributions": Tagged(pd.DataFrame(parts), tag),
        "coverage": Tagged(pd.DataFrame(coverage), tag),
    }
    if p.propagated:
        tables["propagated"] = Tagged(pd.DataFrame(spread_rows), "in_sample")
    if priced:
        tables["swaps"] = Tagged(sw.swap_table(priced), "descriptive")
        check = sw.curve_check(context, priced)
        if check is not None:
            tables["curve_check"] = Tagged(check, "descriptive")
    unshocked = sum(1 for row in coverage if not row["shocked"])
    scalars = {
        "shocks": Tagged(float(len(p.shocks)), tag),
        "unshocked_block_cases": Tagged(float(unshocked), tag),
    }
    notice = [_NOTICE]
    if p.own:
        notice.append(_OWN_NOTICE)
    notice.extend(own_notes)
    if p.hedging is not None:
        notice.append(hd.SHOCK_NOTICE)
    if priced:
        notice.append(sw.NOTICE)
    if p.propagated:
        notice.append(_PROPAGATE_NOTICE.format(window=label))
    if p.losses:
        assert window is not None  # checked by _parse
        summary, moves, distances = _reverse(p, window, label)
        tables["reverse"] = Tagged(pd.DataFrame(summary), "in_sample")
        tables["reverse_moves"] = Tagged(pd.DataFrame(moves), "in_sample")
        for name, distance in distances.items():
            scalars[f"{name}_reverse_distance"] = Tagged(distance, "in_sample")
        notice.append(_REVERSE_NOTICE.format(window=label))
    notice.append(f"Values in {p.currency}. {ADVICE}")
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


SCHEMA = KindSchema(
    inputs=(*b.input_specs(), *sw.input_specs(set(b.INPUTS))),
    parameters=(
        b.BLOCKS_FIELD,
        b.CURRENCY_FIELD,
        b.EURO_BEFORE_1999_FIELD,
        b.CANDIDATES_FIELD,
        b.OWN_SERIES_EXPOSURE_FIELD,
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
                        "One parallel move of every nominal curve at once, in basis points.",
                        "Uno spostamento parallelo di tutte le curve nominali insieme, in punti "
                        "base.",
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
                    s.boolean(
                        "propagate",
                        "Spread the shock to the blocks it does not touch, through betas "
                        "estimated on the history window.",
                        "Propaga lo shock ai mattoni che non tocca, con i beta stimati sulla "
                        "finestra storica.",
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
        s.table(
            "history",
            "The window of the blocks' history the estimates come from (optional; needs the "
            "blocks' data files).",
            "La finestra della storia dei mattoni da cui vengono le stime (facoltativa; "
            "richiede i file dei dati dei mattoni).",
            (
                s.day("window_start", "First day of the window.", "Primo giorno della finestra."),
                s.day("window_end", "Last day of the window.", "Ultimo giorno della finestra."),
            ),
            required=False,
        ),
        s.table(
            "reverse",
            "Reverse stress tests: the most likely move behind each stated loss (optional).",
            "Stress test inversi: la mossa più probabile dietro ogni perdita dichiarata "
            "(facoltativa).",
            (
                s.listing(
                    "losses",
                    "The losses, each strictly between 0 and 1, e.g. 0.10 and 0.25.",
                    "Le perdite, ognuna strettamente tra 0 e 1, ad esempio 0,10 e 0,25.",
                    s.number("loss", "A loss.", "Una perdita.", unit="fraction"),
                ),
                s.integer(
                    "horizon_periods",
                    "Over how many periods of the blocks (months, or years for JST).",
                    "Su quanti periodi dei mattoni (mesi, o anni per JST).",
                    minimum=1,
                    unit="periods",
                ),
            ),
            required=False,
        ),
        hd.SHOCK_FIELD,
        sw.FIELD,
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "What-if shocks on candidate allocations of building blocks, block by block, and what "
        "it would take to lose a stated amount"
    ),
    inputs=(),
    needs_seed=False,
    parameters=("blocks", "currency", "candidates", "shocks", "value"),
    parse=_parse,
    run=_run,
    optional_inputs=(*b.INPUTS, *(n for n in sw.CURVE_INPUTS if n not in b.INPUTS), sw.EIOPA_INPUT),
    optional_parameters=("history", "reverse", "own_series", "euro_before_1999", hd.KEY, sw.KEY),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)

"""Experiment kind ``asset_history``: the monthly history of chosen building blocks (14.1).

The first piece of the Portfolio Lab (``docs/design/level-14-plan.md``). For the chosen
building blocks (:mod:`qrlab.blocks`) it writes their monthly returns over the months they
share, in one currency, nominal or real:

- ``returns``: monthly simple returns, one column per block;
- ``growth``: the growth of 1 over the window (no costs, no taxes);
- ``coverage``: each block's name, source datasets, construction and its own first and last
  month in the requested terms;
- ``summary``: per block, the annualised geometric return and volatility, the worst drawdown
  and the worst 12-month return, from :mod:`qrlab.metrics`.

Every table is tagged ``descriptive``: history, no estimation and no choice. The inputs are
the source files of the chosen blocks, downloaded with ``qrlab fetch`` or by hand: Ken French
markets (``kf_us``, ``kf_developed``, ``kf_europe``, ``kf_emerging``), the ECB's reference rates
(``ecb_fx``), EONIA and €STR (``eonia``, ``estr``), the euro-area HICP (``hicp``), the AAA
spot curve (``yc_<n>y``) and the Bundesbank's German curve (``bund_<n>y``, 14.1b). A block is an
index proxy or a model, never a fund: the notice says so with every run.

**Annual JST blocks** (14.1c): with ``jst`` (the JST workbook, release 6), the blocks
``jst_<equity|bonds|bills>_<iso>`` give annual returns since 1870 in each country's own currency,
real terms with the country's own CPI. The tables are then in years: ``summary`` counts
``years`` and its *worst 12 months* is the worst year; the scalars are ``years``,
``first_year`` and ``last_year``; ``coverage`` adds the years JST interpolated.

**The owner's own series** (14.1b): ``[inputs.own_series]`` and ``[inputs.own_series_mapping]``
give, per key, a price file downloaded by hand and its price mapping, and
``[parameters.own_series.<key>]`` its column, names, asset class and whether its prices are
total returns. Each becomes a block for this run only, after the catalogue blocks.

The inputs, own series, rules and notices are shared with ``history_lab``
(:mod:`qrlab.experiments.kinds._blocks`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import pandas as pd

from qrlab.blocks import BlockHistory, block_returns, needed_datasets
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, day, text
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import KindSchema
from qrlab.metrics import annualised_geometric_return, annualised_volatility, max_drawdown

__all__ = ["INPUTS", "KIND", "SCHEMA"]

INPUTS = b.INPUTS
"""Input name -> source dataset."""
_NAME = "asset_history"
_PERIODS = 12


@dataclass(frozen=True)
class _Parameters:
    blocks: tuple[str, ...]
    currency: str
    real: bool
    start: date | None
    end: date | None
    own: tuple[b.Own, ...] = ()


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "real"},
        optional={"start", "end", "own_series"},
        where="[parameters]",
    )
    own = b.parse_own(parameters)
    currency = text(parameters, "currency")
    real = boolean(parameters, "real")
    chosen = b.check_terms(parameters["blocks"], currency, real, own)
    start = day(parameters, "start") if "start" in parameters else None
    end = day(parameters, "end") if "end" in parameters else None
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    return _Parameters(tuple(c.id for c in chosen), currency, real, start, end, own)


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = needed_datasets(parameters.blocks, currency=parameters.currency, real=parameters.real)
    b.check_inputs(needed, given, parameters.own, _NAME)


def _summary(history: BlockHistory) -> pd.DataFrame:
    annual = history.frequency is Frequency.ANNUAL
    periods = 1 if annual else _PERIODS
    rows = {}
    for name in history.returns.columns:
        series = history.returns[name]
        if annual:  # 12 months are one year
            worst = float(series.min())
        else:
            growth = (1.0 + series).rolling(12).apply(lambda w: w.prod(), raw=True) - 1.0
            worst = float(growth.min()) if len(series) >= 12 else float("nan")
        rows[name] = {
            "years" if annual else "months": len(series),
            "annualised_return": annualised_geometric_return(series, periods_per_year=periods),
            "annualised_volatility": annualised_volatility(series, periods_per_year=periods),
            "max_drawdown": max_drawdown(series),
            "worst_12_months": worst,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "block"
    return frame


def _coverage(history: BlockHistory, interpolated: Mapping[str, list[int]]) -> pd.DataFrame:
    annual = history.frequency is Frequency.ANNUAL
    unit, label = ("year", "%Y") if annual else ("month", "%Y-%m")
    rows: dict[str, dict[str, object]] = {}
    for item in history.blocks:
        rows[item.id] = {
            "name_en": item.name_en,
            "name_it": item.name_it,
            "asset_class": item.asset_class,
            "published_currency": item.currency,
            "construction": item.construction,
            "method": item.method,
            "sources": ", ".join(item.datasets) or "the owner's file",
            f"first_{unit}": f"{history.first[item.id]:{label}}",
            f"last_{unit}": f"{history.last[item.id]:{label}}",
        }
        if annual:
            years = interpolated.get(item.id, [])
            rows[item.id]["interpolated_years"] = " ".join(str(y) for y in years) or "none"
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "block"
    return frame


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    own, cut_notes = b.own_blocks(context, p.own)
    needed = needed_datasets(p.blocks, currency=p.currency, real=p.real, own=own)
    if own:
        currencies = sorted({o.currency for o in own})
        b.missing_inputs(needed, set(context.inputs), f"the own series (in {currencies})", _NAME)
    datasets = {d: b.load(context.inputs[b.INPUT_OF[d]], d) for d in needed}
    history = block_returns(
        p.blocks, datasets, currency=p.currency, real=p.real, start=p.start, end=p.end, own=own
    )
    returns = history.returns
    growth = (1.0 + returns).cumprod()
    interpolated = b.interpolated_years(history, datasets)
    notice = b.block_notices(history, datasets, interpolated, own=bool(own), cut_notes=cut_notes)
    notice.append(ADVICE)
    tables = {
        "returns": Tagged(returns, "descriptive"),
        "growth": Tagged(growth, "descriptive"),
        "coverage": Tagged(_coverage(history, interpolated), "descriptive"),
        "summary": Tagged(_summary(history), "descriptive"),
    }
    unit, label = ("year", "%Y") if history.frequency is Frequency.ANNUAL else ("month", "%Y-%m")
    scalars = {
        f"{unit}s": Tagged(float(len(returns)), "descriptive"),
        f"first_{unit}": Tagged(f"{returns.index[0]:{label}}", "descriptive"),
        f"last_{unit}": Tagged(f"{returns.index[-1]:{label}}", "descriptive"),
    }
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


SCHEMA = KindSchema(
    inputs=b.input_specs(),
    parameters=(
        b.BLOCKS_FIELD,
        b.CURRENCY_FIELD,
        s.boolean(
            "real",
            "Deflate with the euro-area HICP (returns in euros only).",
            "Deflaziona con l'HICP dell'area euro (solo rendimenti in euro).",
        ),
        b.START_FIELD,
        b.END_FIELD,
        b.OWN_SERIES_FIELD,
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description="Monthly history of asset-class building blocks, in one currency, nominal or real",
    inputs=(),
    needs_seed=False,
    parameters=("blocks", "currency", "real"),
    parse=_parse,
    run=_run,
    optional_inputs=tuple(INPUTS),
    optional_parameters=("start", "end", "own_series"),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)

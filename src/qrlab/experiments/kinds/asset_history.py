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
markets (``kf_us``, ``kf_developed``, ``kf_europe``, ``kf_emerging`` and, from 22.1,
``kf_japan``, ``kf_asia_pacific``, ``kf_north_america``, ``kf_world_ex_us``), single countries
(``kf_countries``) and US portfolios (``kf_industries``, ``kf_size_value``, ``kf_size``), the
ECB's reference rates (``ecb_fx``), EONIA and €STR (``eonia``, ``estr``), the euro-area HICP
(``hicp``), the AAA spot curve (``yc_<n>y``) and the Bundesbank's German curve (``bund_<n>y``,
14.1b); from 22.2, the US, UK and Swiss government curves (``us_curve``, ``uk_curve``,
``swiss_curve``) and SONIA (``sonia``), and from 22.2b the TIPS curve (``us_real_curve``), the US
CPI-U by decade (``us_cpi_<first year>``) and the UK CPI (``uk_cpi``), which also deflate real terms
in dollars and pounds; from 22.3, for gold, the reserves of the Swiss National Bank
(``snb_reserves``) and of the Eurosystem (``eurosystem_gold_value``, ``eurosystem_gold_ounces``).
A block is an index proxy or a model, never a fund: the notice says so with every run.

**Annual JST blocks** (14.1c): with ``jst`` (the JST workbook, release 6), the blocks
``jst_<equity|bonds|bills>_<iso>`` give annual returns since 1870 in each country's own currency,
real terms with the country's own CPI. The tables are then in years: ``summary`` counts
``years`` and its *worst 12 months* is the worst year; the scalars are ``years``,
``first_year`` and ``last_year``; ``coverage`` adds the years JST interpolated.

**The owner's own series** (14.1b): ``[inputs.own_series]`` and ``[inputs.own_series_mapping]``
give, per key, a price file downloaded by hand and its price mapping, and
``[parameters.own_series.<key>]`` its column, names, asset class and whether its prices are
total returns. Each becomes a block for this run only, after the catalogue blocks.

**An own series against its blocks** (15.4a,
``docs/design/15.4-real-funds-against-their-blocks.md``): with ``against = { block = share }``
(the blocks the fund is mapped to, each among ``blocks``) and optionally its ``ter``, the run
compares the fund's monthly returns with the blocks' mix, rebalanced monthly to the shares, on
nominal returns in the run's currency over the months the fund and its blocks share (within
``start`` and ``end``):

- ``against_blocks``: per own series, the window, the annualised returns, the **block
  difference** and the **block tracking error**, the TER and the difference plus the TER;
- ``against_blocks_years``: the complete calendar years;
- ``against_blocks_fit``: beta and correlation, tagged ``in_sample`` (estimates).

They include the fund's tracking of its index and the index's difference from the blocks, so
they are never called a tracking difference. ``returns = "price"`` and ``hedged_to`` refuse
``against``.

**An own series continued by its blocks** (15.4b): with ``before = "blocks"`` as well, the
series is its blocks' mix before the fund's first month and the fund's own from it, with
nothing adjusted in the blocks' months, from 36 months of the fund's own. ``coverage`` then has
an ``own_from`` column, the series' row says where the blocks end, and the notice says so; the
comparison tables use the fund's own months only.

The inputs, own series, rules and notices are shared with ``history_lab``
(:mod:`qrlab.experiments.kinds._blocks`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import pandas as pd

from qrlab.blocks import (
    NO_EURO_HISTORY,
    BlockHistory,
    BuildingBlock,
    Splice,
    against_blocks,
    block_returns,
    fit_against_blocks,
    mix_returns,
    needed_datasets,
    years_against_blocks,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.provenance import Dataset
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
    euro_before_1999: str = NO_EURO_HISTORY


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "real"},
        optional={"start", "end", "own_series", "euro_before_1999"},
        where="[parameters]",
    )
    own = b.parse_own(parameters, compared=True, spliced=True)
    currency = text(parameters, "currency")
    real = boolean(parameters, "real")
    chosen = b.check_terms(parameters["blocks"], currency, real, own)
    ids = {c.id for c in chosen}
    for spec in own:
        absent = sorted(set(spec.against or {}) - ids)
        if absent:
            raise ValidationError(
                f"own series {spec.key}: against names {absent}, which are not in blocks"
            )
    start = day(parameters, "start") if "start" in parameters else None
    end = day(parameters, "end") if "end" in parameters else None
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    return _Parameters(
        tuple(c.id for c in chosen),
        currency,
        real,
        start,
        end,
        own,
        euro_before_1999=b.parse_euro_history(parameters),
    )


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = needed_datasets(
        parameters.blocks,
        currency=parameters.currency,
        real=parameters.real,
        euro_before_1999=parameters.euro_before_1999,
    )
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


def _coverage(
    history: BlockHistory, interpolated: Mapping[str, list[int]], splices: Mapping[str, Splice]
) -> pd.DataFrame:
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
        if splices:  # only then, so a run without a splice keeps its columns
            own_from = splices.get(item.id)
            rows[item.id]["own_from"] = "" if own_from is None else f"{own_from.own_from:%Y-%m}"
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "block"
    return frame


def _against(
    p: _Parameters,
    datasets: Mapping[str, Dataset],
    own: list[BuildingBlock],
) -> dict[str, Tagged]:
    """Compare each own series that has ``against`` with its blocks (15.4a)."""
    summary, years, fits = {}, [], {}
    for spec, fund in zip(p.own, own, strict=True):
        if not spec.against:
            continue
        blocks = [*spec.against]
        b.check_native(spec, fund, p.currency)
        history = block_returns(
            blocks, datasets, currency=p.currency, real=False, start=p.start, end=p.end,
            own=(fund,), euro_before_1999=p.euro_before_1999,
        )  # fmt: skip
        mix = mix_returns(history.returns, spec.against)
        returns = history.returns[spec.key]
        result = against_blocks(returns, mix, ter=spec.ter)
        summary[spec.key] = {
            "blocks": spec.against_text,
            "first_month": f"{result.first:%Y-%m}",
            "last_month": f"{result.last:%Y-%m}",
            "months": result.months,
            "fund_annualised": result.fund_annualised,
            "blocks_annualised": result.blocks_annualised,
            "block_difference": result.block_difference,
            "block_tracking_error": result.block_tracking_error,
            "ter": result.ter,
            "difference_plus_ter": result.difference_plus_ter,
        }
        fit = fit_against_blocks(returns, mix)
        fits[spec.key] = {"months": fit.months, "correlation": fit.correlation, "beta": fit.beta}
        by_year = years_against_blocks(returns, mix).reset_index()
        by_year.insert(0, "series", spec.key)
        years.append(by_year)
    if not summary:
        return {}
    table = pd.DataFrame.from_dict(summary, orient="index")
    table.index.name = "series"
    fit_table = pd.DataFrame.from_dict(fits, orient="index")
    fit_table.index.name = "series"
    year_table = pd.concat(years, ignore_index=True).set_index("series")
    return {
        "against_blocks": Tagged(table, "descriptive"),
        "against_blocks_years": Tagged(year_table, "descriptive"),
        "against_blocks_fit": Tagged(fit_table, "in_sample"),
    }


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    own, cut_notes = b.own_blocks(context, p.own)
    needed = needed_datasets(
        p.blocks, currency=p.currency, real=p.real, own=own, euro_before_1999=p.euro_before_1999
    )
    needed = sorted({*needed, *b.splice_datasets(p.own, own, euro_before_1999=p.euro_before_1999)})
    if own:
        currencies = sorted({o.currency for o in own})
        b.missing_inputs(needed, set(context.inputs), f"the own series (in {currencies})", _NAME)
    datasets = {d: b.load(context.inputs[b.INPUT_OF[d]], d) for d in needed}
    held, splices, splice_notes = b.splice_own(
        p.own, own, datasets, p.currency, euro_before_1999=p.euro_before_1999
    )
    history = block_returns(
        p.blocks,
        datasets,
        currency=p.currency,
        real=p.real,
        start=p.start,
        end=p.end,
        own=held,
        euro_before_1999=p.euro_before_1999,
    )
    returns = history.returns
    growth = (1.0 + returns).cumprod()
    interpolated = b.interpolated_years(history, datasets)
    compared = _against(p, datasets, own)
    notice = b.block_notices(
        history, datasets, interpolated, own=bool(own), cut_notes=cut_notes,
        compared=bool(compared), splice_notes=splice_notes,
    )  # fmt: skip
    notice.append(ADVICE)
    tables = {
        "returns": Tagged(returns, "descriptive"),
        "growth": Tagged(growth, "descriptive"),
        "coverage": Tagged(_coverage(history, interpolated, splices), "descriptive"),
        "summary": Tagged(_summary(history), "descriptive"),
        **compared,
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
        b.EURO_BEFORE_1999_FIELD,
        s.boolean(
            "real",
            "Deflate with the currency's price index: euro-area HICP, US CPI-U or UK CPI.",
            "Deflaziona con l'indice dei prezzi della valuta: HICP europeo, CPI-U USA o CPI "
            "britannico.",
        ),
        b.START_FIELD,
        b.END_FIELD,
        b.OWN_SERIES_COMPARED_FIELD,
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
    optional_parameters=("start", "end", "own_series", "euro_before_1999"),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)

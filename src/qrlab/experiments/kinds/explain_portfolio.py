"""Experiment kind ``explain_portfolio``: three questions on a real portfolio (design note 22.19b).

The portfolio is read as ``portfolio_report`` reads it, from its transactions, prices, exchange
rates and master data, and valued on every date with prices. Its monthly returns are the
time-weighted ones, from the last valuation of a month to the next one's; both must fall at most
:data:`~qrlab.experiments.kinds._portfolio_benchmark.MONTH_END_DAYS` days before the month's end.
The first and the last month may be incomplete, and are then left out.

Holes in the prices (design note 22.21): a month without prices in its last days is closed at the
latest ones, no older than ``max_price_age_days``; when they are older, only the months after it
are kept, and the run says so. With ``max_price_gap_days`` the days in a shorter hole of a fund's
prices are not valuation dates.

The questions are those of ``explain_lab``, each a table of settings; at least one is needed:

- ``factors``: what does it depend on? Two answers: the portfolio **as held**, on its real
  monthly returns, and **today's funds** at today's weights, brought back to them every month,
  over every month their prices share. Without ``blocks`` the kind adds ten-year bonds and gold
  when the portfolio has ever held them;
- ``attribution``: why did it do better or worse than ``reference``? The weights, choices and
  currency of ``explain_lab``, with each fund said in blocks by the ``blocks`` file, plus the
  **funds** against their blocks, the **moves** made during a month and the **costs** paid
  (:func:`qrlab.attribution.attribute_holdings`);
- ``difference``: is the difference real, or luck? Ledoit and Wolf's test.

``reference`` is a mix of blocks with its rebalancing rule and optional dated changes, as in the
report's benchmark. The source files of every block and factor go in the group ``market_data``.

The first question and the last need 36 months. A question that cannot be answered is left out
and the run says why, in ``questions`` and in the notice, while the others are answered; when none
can be, the run is refused.

Outputs, all tagged ``in_sample``: ``questions``, ``summary`` and ``growth``; ``exposures``,
``unexplained``, ``rolling`` (as held, with ``window``) and ``today``; ``attribution``;
``difference`` and ``other_block_lengths``; ``warnings`` when there are any. The scalars are the
whole months compared, the time-weighted return since the first transaction and the
money-weighted one, which never enters these comparisons.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import pandas as pd

from qrlab.attribution import attribute_holdings, said_in_blocks
from qrlab.blocks import (
    CATALOGUE,
    NATIVE,
    BlockHistory,
    BlockMapping,
    block,
    block_returns,
    needed_datasets,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency, Money
from qrlab.data.provenance import Dataset
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _explain_questions as q
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._months import calendar_ends, early_ends, last_run, monthly_returns
from qrlab.experiments.kinds._params import choice, table, text, whole
from qrlab.experiments.kinds._portfolio_benchmark import (
    BLOCKS,
    MONTH_END_DAYS,
    Composite,
    block_path,
    ends_after_holes,
    parse_composite,
)
from qrlab.experiments.kinds._portfolio_blocks import held_classes, read_block_mapping
from qrlab.experiments.kinds._portfolio_risk import unit_values
from qrlab.experiments.kinds._portfolio_schema import SCHEMA as REPORT
from qrlab.experiments.kinds._portfolio_values import (
    ValuedPortfolio,
    ValueSettings,
    check_value_inputs,
    group_keys,
    read_portfolio,
    read_total_returns,
)
from qrlab.experiments.kinds._return_sources import Payment, parse_distributions, return_levels
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.instruments.identifiers import Isin
from qrlab.instruments.master import Instrument
from qrlab.lab.explain import MIN_MONTHS
from qrlab.metrics import (
    annualised_arithmetic_return,
    annualised_geometric_return,
    annualised_volatility,
    max_drawdown,
)
from qrlab.metrics.errors import UndefinedMetricError
from qrlab.portfolio import (
    COSTS,
    Contributions,
    FlowTiming,
    holding_returns,
    monthly_contributions,
    period_contributions,
    weights_held,
)
from qrlab.portfolio.performance import money_weighted_return

__all__ = ["AS_HELD", "KIND", "SCHEMA", "TODAY", "market_inputs"]

_NAME = "explain_portfolio"
AS_HELD, TODAY = "as_held", "today"
"""The two views of the first question."""
_VIEWS = {AS_HELD: "As held", TODAY: "Today's funds"}
PORTFOLIO, REFERENCE = "portfolio", "reference"
_YEAR = 12
_ROUNDING = 1e-14  # a part this small in every month is a sum that should be zero
_SHOWN = 6  # the most months a sentence lists

_LOST = (
    "the portfolio's months up to {until} are left out: at the end of {hole} its latest prices are "
    "too old"
)
_NOTICE = (
    "Every number describes the past months it was computed on: a sensitivity is not a forecast "
    "and an unexplained return is not skill. The returns are time-weighted, after the costs and "
    "taxes in the transactions; the reference pays nothing. The money-weighted return, shown "
    "beside, never enters these comparisons."
)
_TODAY = (
    "Today's funds are those held on {day}, brought back to that day's weights every month, over "
    "every month their prices share, without trading costs; cash earns nothing but its exchange "
    "rate. They were chosen knowing how they had done: what the factors do not explain there is "
    "no sign of skill."
)
_ATTRIBUTION = (
    "The attribution uses the weights at each month's start and adds up exactly in every month; "
    "over the whole period the months are linked with Carino's method. The funds part is what "
    "each fund did against the blocks it is said in: its costs, its tracking, a currency hedge, "
    "and a wrong block if one was chosen. The moves are what was bought, sold or paid in during a "
    "month, until its end: what a move did in later months is in the weights. The currency part "
    "is the exchange rate's effect on the currency each block is published in: world shares "
    "published in dollars count as dollars, whatever their countries."
)


@dataclass(frozen=True)
class _Parameters:
    reading: ValueSettings
    distributions: Mapping[Isin, tuple[Payment, ...]]
    confidence: float
    risk_free: str | None
    reference: Composite | None
    factors: q.Factors | None
    classes: Mapping[str, str] | None  # the owner's groups; None: no attribution asked
    difference: q.Difference | None

    @property
    def base(self) -> str:
        return self.reading.base.code


# ------------------------------------------------------------------------------- parsing
_REQUIRED = (
    "transactions_format", "base_currency", "flow_timing", "max_price_age_days", "confidence",
)  # fmt: skip
_OPTIONAL = (
    "max_price_gap_days", "fx_max_age_days", "risk_free", "reference", *q.QUESTIONS,
    "distributions",
)  # fmt: skip


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(parameters, required=set(_REQUIRED), optional=set(_OPTIONAL), where="[parameters]")
    questions = q.asked(parameters)
    base = Currency(text(parameters, "base_currency"))
    reading = ValueSettings(
        native=choice(parameters, "transactions_format", {"mapped", "native"}) == "native",
        base=base,
        timing=FlowTiming.START_OF_DAY
        if choice(parameters, "flow_timing", {"start", "end"}) == "start"
        else FlowTiming.END_OF_DAY,
        max_price_age_days=whole(parameters, "max_price_age_days", minimum=0),
        fx_max_age_days=whole(parameters, "fx_max_age_days", minimum=0)
        if "fx_max_age_days" in parameters
        else None,
        max_price_gap_days=whole(parameters, "max_price_gap_days", minimum=1)
        if "max_price_gap_days" in parameters
        else None,
    )
    typed = parameters.get("factors")
    typed = typed.get("blocks") if isinstance(typed, dict) else None
    blocks = (
        tuple(q.parse_names(typed, "factors.blocks", list(CATALOGUE)))
        if typed is not None
        else None
    )
    factors = q.parse_factors(parameters, blocks)
    risk_free = q.parse_risk_free(parameters, base.code)
    if risk_free is None and {"factors", "difference"} & set(questions):
        raise ValidationError(
            "factors and difference work on returns above cash: set risk_free to a cash block"
        )
    reference = None
    if "reference" in parameters:
        spec = table(
            parameters, "reference", required={"weights", "rebalancing"}, optional={"changes"}
        )
        reference = parse_composite(spec, BLOCKS, "[parameters.reference]")
    elif without := sorted({"attribution", "difference"} & set(questions)):
        raise ValidationError(f"{' and '.join(without)}: set [parameters.reference]")
    confidence = q.parse_confidence(parameters)
    return _Parameters(
        reading=reading,
        distributions=parse_distributions(parameters),
        confidence=confidence,
        risk_free=risk_free,
        reference=reference,
        factors=factors,
        classes=q.parse_classes(parameters, list(CATALOGUE)),
        difference=q.parse_difference(parameters, confidence),
    )


def _share_files(factors: q.Factors | None) -> tuple[str, ...]:
    """Return the factor files' datasets."""
    if factors is None or factors.region is None:
        return ()
    files = ff.REGIONS[factors.region]
    return files if "momentum" in factors.shares else files[:1]


def _needed(p: _Parameters, blocks: Sequence[str]) -> list[str]:
    """Return the inputs of ``market_data`` that these blocks and the share factors need."""
    files = _share_files(p.factors)
    own = [ff.dollars(pd.DatetimeIndex([]))] if files else []
    datasets = needed_datasets(list(dict.fromkeys(blocks)), currency=p.base, real=False, own=own)
    return sorted({*(b.INPUT_OF[d] for d in datasets), *(ff.INPUT_OF[d] for d in files)})


def _known_blocks(p: _Parameters) -> list[str]:
    """Return the blocks the settings name; those of the funds are known only at the run."""
    cash = [] if p.risk_free is None else [p.risk_free]
    held = p.reference.components if p.reference is not None else ()
    chosen = (p.factors.blocks or ()) if p.factors is not None else ()
    return [*cash, *held, *chosen]


def market_inputs(parameters: Mapping[str, object], blocks: Sequence[str]) -> list[str]:
    """Return the names in ``market_data`` that a config needs, with its funds' ``blocks``.

    Annual blocks need nothing: the question that would read them is left out.
    """
    p = _parse(parameters)
    monthly = [n for n in blocks if block(n).frequency is Frequency.MONTHLY]
    return _needed(p, [*_known_blocks(p), *monthly])


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    p = parameters
    check_value_inputs(p.reading.native, p.reading.fx_max_age_days, given)
    if ("total_returns" in given) != ("total_returns_mapping" in given):
        raise ValidationError("total_returns and total_returns_mapping go together")
    if p.classes is not None and "blocks" not in given:
        raise ValidationError("attribution needs the blocks input, each fund said in blocks")
    data = group_keys(given, "market_data")
    if unknown := sorted(data - {*b.INPUTS, *ff.INPUTS}):
        raise ValidationError(f"[inputs.market_data] does not know {unknown}")
    if missing := sorted(set(_needed(p, _known_blocks(p))) - data):
        raise ValidationError(f"[inputs.market_data]: the blocks and the factors need {missing}")


# ------------------------------------------------------------------------------- running
@dataclass
class _Answers:
    """What the run collects: tables, notices, weaknesses and the fate of each question."""

    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    warnings: list[tuple[str, str]] = field(default_factory=list)
    questions: list[dict[str, object]] = field(default_factory=list)

    def answered(self, question: str, view: str, months: pd.DatetimeIndex) -> None:
        self.questions.append({
            "question": question, "view": view, "first": f"{months[0]:%Y-%m}",
            "last": f"{months[-1]:%Y-%m}", "months": len(months), "left_out": "",
        })  # fmt: skip

    def left_out(self, question: str, view: str, months: int, why: str) -> None:
        self.questions.append({
            "question": question, "view": view, "first": "", "last": "", "months": months,
            "left_out": why,
        })  # fmt: skip


@dataclass(frozen=True)
class _Market:
    """The blocks' returns by calendar month end, missing where a block has none."""

    data: Mapping[str, Dataset]
    base: str

    def returns(self, names: Sequence[str]) -> pd.DataFrame:
        return self._frame(names, self.base)

    def local(self, names: Sequence[str]) -> pd.DataFrame:
        return self._frame(names, NATIVE)

    def _frame(self, names: Sequence[str], currency: str) -> pd.DataFrame:
        # One by one: together, they would be cut to the months they share.
        return pd.concat(
            [
                block_returns([name], self.data, currency=currency, real=False).returns
                for name in dict.fromkeys(names)
            ],
            axis=1,
        )


@dataclass(frozen=True)
class _Held:
    """The real portfolio over its whole months, by calendar month end."""

    months: Contributions
    starts: pd.DataFrame  # the weights at each month's start
    ends: Mapping[pd.Period, date]

    @property
    def index(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.starts.index)

    @property
    def returns(self) -> pd.Series:
        return self.months.returns.set_axis(self.index).rename(PORTFOLIO)


def _whole_months(
    valued: ValuedPortfolio, timing: FlowTiming
) -> tuple[_Held | None, list[tuple[str, str]]]:
    """Return the portfolio's whole months, ``None`` when there is none, and what was left out.

    A portfolio emptied for good is read until then; one that starts again is refused, because
    nothing links the months before with those after.
    """
    totals = valued.valuation.totals
    worth = [day for day in valued.dates if totals[day] > 0]
    if not worth:
        raise ValidationError("the portfolio is worth nothing on every date with prices")
    used = [day for day in valued.dates if worth[0] <= day <= worth[-1]]
    if gone := [day for day in used if totals[day] <= 0]:
        raise ValidationError(
            f"the portfolio was emptied on {gone[0]} and started again later: the months before "
            "and after cannot be linked"
        )
    ends, hole = ends_after_holes(used)
    lost = [] if hole is None else [("", _LOST.format(until=hole + 1, hole=hole))]
    if len(ends) < 2:
        return None, lost
    found = period_contributions(
        valued.history, valued.valuation, valued.to_base, flow_timing=timing
    )
    months = monthly_contributions(found, list(ends.values()))
    index = calendar_ends(months.returns.index)
    assert months.opening is not None  # monthly_contributions sets it
    starts = pd.concat([months.opening.to_frame().T, months.weights.iloc[:-1]]).set_axis(index)
    return _Held(months, starts, ends), lost


def _common(index: pd.DatetimeIndex, *others: pd.Series | pd.DataFrame) -> pd.DatetimeIndex:
    for other in others:
        index = index.intersection(pd.DatetimeIndex(other.index))
    return index


def _named(months: pd.DatetimeIndex) -> str:
    if len(months) > _SHOWN:
        return f"{months[0]:%Y-%m} … {months[-1]:%Y-%m} ({len(months)})"
    return ", ".join(f"{m:%Y-%m}" for m in months)


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    valued = read_portfolio(context, p.reading, by_month=True)
    mapping = read_block_mapping(context.inputs["blocks"]) if "blocks" in context.inputs else None
    held, lost = _whole_months(valued, p.reading.timing)
    traded = {t.isin.code for t in valued.imported.transactions if t.isin is not None}
    known = {isin.code: instrument for isin, instrument in valued.instruments.items()}
    kinds = held_classes(traded, known, mapping)
    factors = p.factors
    if factors is not None and factors.blocks is None:
        blocks = ff.default_blocks(kinds, p.base)
        factors = replace(factors, blocks=blocks)
        if not factors.shares and not blocks:
            raise ValidationError(
                "factors: the portfolio holds neither bonds nor gold: choose a share factor or a "
                "block"
            )
    said = _mapped_blocks(p, held, mapping)
    names = [*_known_blocks(p), *((factors.blocks or ()) if factors is not None else ()), *said]
    data = _load(context, p, names)
    market = _Market(data, p.base)
    out = _Answers(warnings=lost)
    reference, starts = _reference(p, held, market)
    cash = None if p.risk_free is None else market.returns([p.risk_free])[p.risk_free].dropna()
    notice = [_span(valued, held), _NOTICE]

    if factors is not None:
        assert cash is not None  # the parser asks for a cash block
        frame = _factors(p, factors, data, market, cash)
        out.warnings += [("", w) for w in q.missing_factors(kinds, factors.blocks)]
        _as_held(p, factors, held, frame, cash, out)
        if _today(context, p, factors, valued, frame, cash, out):
            notice.append(_TODAY.format(day=valued.dates[-1]))
            notice += _early_closes(p, valued)
        if any(not row["left_out"] for row in out.questions):
            notice.append(q.FACTORS.format(lags=factors.hac_lags))
    if p.classes is not None:
        assert mapping is not None  # _check_inputs asks for the file
        if _attribution(p, p.classes, valued, held, mapping, market, reference, starts, out):
            notice.append(_ATTRIBUTION)
    if p.difference is not None:
        assert context.seed is not None  # the runner requires it (seed_needed)
        meaning = _difference(p, p.difference, held, reference, cash, out, context.seed)
        notice += [meaning] if meaning else []
    if all(row["left_out"] for row in out.questions):
        raise ValidationError(
            "no question can be answered: "
            + "; ".join(f"{r['question']} {r['view']}".strip() + f": {r['left_out']}"
                        for r in out.questions)
        )  # fmt: skip
    tables = {"questions": pd.DataFrame(out.questions), **_compared(held, reference, cash)}
    tables |= out.tables
    out.warnings += _months_lost(held, reference, p)
    if out.warnings:
        tables["warnings"] = pd.DataFrame(out.warnings, columns=["holding", "warning"])
        notice += [
            f"{_VIEWS.get(name, name)}: {w}." if name else f"{w[0].upper()}{w[1:]}."
            for name, w in out.warnings
        ]
    notice += [
        f"Left out, {r['question']}{' ' + str(r['view']) if r['view'] else ''}: {r['left_out']}."
        for r in out.questions
        if r["left_out"]
    ]
    notice.extend(valued.price_notes)
    notice.extend(_block_notices(names, market))
    notice.append(ADVICE)
    return ExperimentOutput(
        tables={name: Tagged(frame, "in_sample") for name, frame in tables.items()},
        scalars={k: Tagged(v, "in_sample") for k, v in _scalars(valued, held).items()},
        notice=" ".join(notice),
    )


def _span(valued: ValuedPortfolio, held: _Held | None) -> str:
    said = f"The portfolio is valued from {valued.dates[0]} to {valued.dates[-1]}"
    if held is None:
        return f"{said}; it has no whole month yet."
    closes = list(held.ends.values())
    return (
        f"{said}. Its whole months are {held.index[0]:%Y-%m} to {held.index[-1]:%Y-%m}, "
        f"{len(held.index)}, from the valuation of {closes[0]} to that of {closes[-1]}: what comes "
        "before and after is left out."
    )


def _names(instruments: Mapping[Isin, Instrument]) -> dict[str, str]:
    return {isin.code: instrument.name for isin, instrument in instruments.items()}


def _shares(mapping: BlockMapping) -> dict[str, Mapping[str, float]]:
    return {**mapping.funds, **mapping.cash}


def _at_a_start(held: _Held) -> list[str]:
    """Return the holdings held at the start of at least one month."""
    return [str(name) for name in held.starts.columns if (held.starts[name] != 0.0).any()]


def _mapped_blocks(p: _Parameters, held: _Held | None, mapping: BlockMapping | None) -> list[str]:
    """Return the monthly blocks the attribution needs besides the reference's."""
    if p.classes is None or held is None or mapping is None:
        return []
    shares = _shares(mapping)
    found = [name for holding in _at_a_start(held) for name in shares.get(holding, {})]
    return [n for n in dict.fromkeys(found) if block(n).frequency is Frequency.MONTHLY]


def _load(context: RunContext, p: _Parameters, names: Sequence[str]) -> dict[str, Dataset]:
    files = context.group("market_data")
    needed = _needed(p, names)
    if missing := sorted(set(needed) - set(files)):
        raise ValidationError(f"[inputs.market_data]: the portfolio's blocks need {missing}")
    of = {**b.INPUTS, **ff.INPUTS}
    return {of[name]: b.load(files[name], of[name]) for name in needed}


def _block_notices(names: Sequence[str], market: _Market) -> list[str]:
    chosen = list(dict.fromkeys(names))
    if not chosen:
        return []
    frame = market.returns(chosen)
    history = BlockHistory(
        returns=frame,
        blocks=tuple(block(name) for name in chosen),
        currency=market.base,
        real=False,
        first={n: pd.DatetimeIndex(frame[n].dropna().index)[0] for n in chosen},
        last={n: pd.DatetimeIndex(frame[n].dropna().index)[-1] for n in chosen},
    )
    return b.block_notices(history, market.data, {}, own=False, cut_notes=[])


# ------------------------------------------------------------------- the reference and the two
def _reference(
    p: _Parameters, held: _Held | None, market: _Market
) -> tuple[pd.Series | None, pd.DataFrame | None]:
    """Return the reference's monthly returns and its weights at each month's start."""
    if p.reference is None or held is None:
        return None, None
    found, _ = block_path(p.reference, market.returns(p.reference.components), held.ends)
    if found is None:
        return None, None
    returns = found.path.level.pct_change().iloc[1:]
    index = calendar_ends(returns.index)
    starts = weights_held(found.values, found.path).iloc[:-1].set_axis(index)
    return returns.set_axis(index).rename(REFERENCE), starts


def _compared(
    held: _Held | None, reference: pd.Series | None, cash: pd.Series | None
) -> dict[str, pd.DataFrame]:
    """Return the portfolio and the reference side by side, over the months of both."""
    if held is None:
        return {}
    columns = [held.returns] + ([] if reference is None else [reference])
    both = pd.concat(columns, axis=1, join="inner")
    rate = None if cash is None else cash.reindex(both.index)
    rows = []
    for name in both.columns:
        returns = both[name]
        year = len(returns) >= _YEAR
        row: dict[str, object] = {
            "portfolio": name,
            "total_return": float(np.prod(1.0 + returns.to_numpy())) - 1.0,
            # Less than a year is not turned into a yearly number.
            "annualised_return": annualised_geometric_return(returns, periods_per_year=_YEAR)
            if year
            else np.nan,
            "annualised_volatility": annualised_volatility(returns, periods_per_year=_YEAR)
            if year
            else np.nan,
        }
        if rate is not None:
            above = returns - rate
            row["sharpe"] = (
                annualised_arithmetic_return(above, periods_per_year=_YEAR)
                / annualised_volatility(above, periods_per_year=_YEAR)
                if year and bool(rate.notna().all())
                else np.nan
            )
        row["max_drawdown"] = max_drawdown(returns)
        row["months"] = len(returns)
        rows.append(row)
    return {"summary": pd.DataFrame(rows), "growth": (1.0 + both).cumprod()}


def _months_lost(
    held: _Held | None, reference: pd.Series | None, p: _Parameters
) -> list[tuple[str, str]]:
    if held is None or p.reference is None or reference is None:
        return []
    lost = held.index.difference(pd.DatetimeIndex(reference.index))
    if len(lost) == 0:
        return []
    return [("", f"the reference's blocks have no return in {_named(lost)}: left out")]


def _scalars(valued: ValuedPortfolio, held: _Held | None) -> dict[str, float]:
    out = {
        "months": float(0 if held is None else len(held.index)),
        "twr_total": float(valued.twr.total),
    }
    with suppress(UndefinedMetricError):  # too short to have one
        out["mwr"] = money_weighted_return(
            valued.history, valued.valuation, end=valued.dates[-1]
        ).rate
    return out


# ------------------------------------------------------------------- what does it depend on?
def _factors(
    p: _Parameters,
    spec: q.Factors,
    data: Mapping[str, Dataset],
    market: _Market,
    cash: pd.Series,
) -> pd.DataFrame:
    """Return the factors' returns over every month they and the cash all have."""
    published = None
    own = []
    if spec.region is not None:
        published = ff.share_factors(data, spec.region, spec.shares)
        own.append(ff.dollars(pd.DatetimeIndex(published.index)))
    assert p.risk_free is not None  # the parser asks for a cash block
    returns = block_returns(
        [p.risk_free, *(spec.blocks or ())], data, currency=market.base, real=False, own=own
    ).returns
    return q.factor_returns(
        spec,
        returns,
        published,
        exchange=None if published is None else returns[ff.DOLLARS],
        cash=cash.loc[returns.index],
    )


def _view(
    p: _Parameters,
    spec: q.Factors,
    view: str,
    returns: pd.Series,
    factors: pd.DataFrame,
    cash: pd.Series,
    out: _Answers,
) -> None:
    """Explain one view's returns, whose months the factors all have."""
    index = pd.DatetimeIndex(returns.index)
    excess = (returns - cash.loc[index]).to_frame(view)
    tables, weak = q.explain(excess, factors.loc[index], spec, confidence=p.confidence)
    for name, table_ in tables.items():
        shown = table_.rename(columns={"portfolio": "view"})
        shown = shown.drop(columns="adjusted_pvalue", errors="ignore")  # one portfolio, one test
        out.tables[name] = (
            pd.concat([out.tables[name], shown], ignore_index=name != "rolling")
            if name in out.tables
            else shown
        )
    out.warnings += [(view, w) for w in weak]
    out.answered("factors", view, index)


def _as_held(
    p: _Parameters,
    spec: q.Factors,
    held: _Held | None,
    factors: pd.DataFrame,
    cash: pd.Series,
    out: _Answers,
) -> None:
    index = pd.DatetimeIndex([]) if held is None else _common(held.index, factors)
    if held is None or len(index) < MIN_MONTHS:
        out.left_out(
            "factors", AS_HELD, len(index),
            f"whole months of transactions with the factors' data: {len(index)}, at least "
            f"{MIN_MONTHS} are needed",
        )  # fmt: skip
        return
    _view(p, spec, AS_HELD, held.returns.loc[index], factors, cash, out)


def _today(
    context: RunContext,
    p: _Parameters,
    spec: q.Factors,
    valued: ValuedPortfolio,
    factors: pd.DataFrame,
    cash: pd.Series,
    out: _Answers,
) -> bool:
    """Explain the funds held on the last date, at that day's weights; say if it could."""
    day = valued.dates[-1]
    total = valued.valuation.totals[day]
    funds: dict[Isin, float] = {}
    for (_, isin), value in valued.valuation.positions[day].items():
        if value:
            funds[isin] = funds.get(isin, 0.0) + float(value / total)
    if not funds:
        out.left_out("factors", TODAY, 0, f"no fund is held on {day}")
        return False
    money: dict[Currency, float] = {}
    for (_, currency), balance in valued.history.state_on(day).cash.items():
        amount = valued.to_base(Money(balance, currency), day).amount
        money[currency] = money.get(currency, 0.0) + float(amount / total)
    total_returns, _ = read_total_returns(context)
    isins = sorted(funds, key=lambda i: i.code)
    found = return_levels(
        isins, prices=valued.prices, instruments=valued.instruments,
        total_returns=total_returns, distributions=p.distributions,
    )  # fmt: skip
    currencies = {valued.prices[i].currency for i in isins} | set(money)
    units = unit_values(valued.fx, p.reading.base, currencies)
    months = pd.concat(
        [
            _monthly(found.levels[i], units, valued.prices[i].currency, p.reading).rename(i.code)
            for i in isins
        ],
        axis=1,
    )
    names = _names(valued.instruments)
    shared = last_run(months.notna().all(axis=1))
    index = _common(shared, factors)
    first = {i: f"{m[0]:%Y-%m}" if len(m := _known(months[i.code])) else "" for i in isins}
    rows = [
        {"holding": i.code, "name": names.get(i.code, ""), "weight": funds[i], "first": first[i]}
        for i in isins
    ]
    rows += [
        {"holding": c.code, "name": "", "weight": w, "first": ""} for c, w in money.items() if w
    ]
    out.tables["today"] = pd.DataFrame(rows)
    if len(index) < MIN_MONTHS:
        latest = max(isins, key=lambda i: first[i] or "none")  # a fund with no month comes last
        since = f"from {first[latest]}" if first[latest] else "without a whole month"
        out.left_out(
            "factors", TODAY, len(index),
            f"months of prices shared by today's funds and the factors: {len(index)}, at least "
            f"{MIN_MONTHS} are needed; the shortest history is "
            f"{names.get(latest.code, latest.code)}'s, {since}",
        )  # fmt: skip
        return False
    returns = sum(
        (funds[i] * months.loc[index, i.code] for i in isins), pd.Series(0.0, index=index)
    )
    for currency, weight in money.items():
        if weight and currency != p.reading.base:
            still = pd.Series(1.0, index=units.index)
            moved = _monthly(still, units, currency, p.reading).reindex(index)
            returns = returns + weight * moved
    once = replace(spec, window=None)  # today's weights never change
    _view(p, once, TODAY, returns, factors, cash, out)
    out.warnings += [
        (names.get(i.code, i.code),
         "its prices leave out the income it pays: its return among today's funds is too low")
        for i in isins if not found.sources[i].income_included
    ]  # fmt: skip
    return True


def _monthly(
    level: pd.Series, units: pd.DataFrame, currency: Currency, values: ValueSettings
) -> pd.Series:
    """Return a series' monthly returns in the base currency, by calendar month end.

    A month counts when its last level is close enough to its end (:func:`monthly_returns`), and
    has an exchange rate no older than the run accepts.
    """
    level = level.dropna().astype("float64")
    if currency != values.base:
        rate = units[currency.code].dropna()
        at = rate.index.searchsorted(level.index, side="right") - 1
        age = pd.Series(level.index, index=level.index) - pd.Series(
            rate.index[np.maximum(at, 0)], index=level.index
        )
        fresh = (at >= 0) & (age.dt.days.to_numpy() <= (values.fx_max_age_days or 0))
        level = (level * rate.to_numpy()[np.maximum(at, 0)])[fresh]
    return monthly_returns(level, max_age_days=values.max_price_age_days)


def _early_closes(p: _Parameters, valued: ValuedPortfolio) -> list[str]:
    """Name the months today's funds close with an older price (design note 22.21, B)."""
    held = {isin for _, isin in valued.valuation.positions[valued.dates[-1]]}
    age = p.reading.max_price_age_days
    out = []
    for isin in sorted(held, key=lambda i: i.code):
        level = valued.prices[isin].prices.dropna()
        if len(months := early_ends(level, max_age_days=age)):
            out.append(
                f"{isin.code} has no price in the last {MONTH_END_DAYS} days of {_named(months)}: "
                "among today's funds that month ends at its latest price."
            )
    return out


def _known(series: pd.Series) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(series.dropna().index)


# ------------------------------------------------------------------- better or worse, and luck
_NO_MONTH = "the portfolio has no whole month yet, from one month's end to the next one's"
_NO_REFERENCE = "the reference's blocks have no return in the portfolio's months"


def _attribution(
    p: _Parameters,
    groups: Mapping[str, str],
    valued: ValuedPortfolio,
    held: _Held | None,
    mapping: BlockMapping,
    market: _Market,
    reference: pd.Series | None,
    reference_starts: pd.DataFrame | None,
    out: _Answers,
) -> bool:
    """Split the difference from the reference into its parts; say if it could."""
    if held is None or reference is None or reference_starts is None:
        out.left_out("attribution", "", 0, _NO_MONTH if held is None else _NO_REFERENCE)
        return False
    names, shares = _names(valued.instruments), _shares(mapping)
    assert p.reference is not None  # the parser asks for it
    ever = _at_a_start(held)
    known = [holding for holding in ever if holding in shares]
    blocks = list(dict.fromkeys([*p.reference.components, *(n for h in known for n in shares[h])]))
    why = _cannot_be_said(ever, shares, names, blocks)
    if why:
        out.left_out("attribution", "", 0, why)
        return False
    mix = said_in_blocks(held.starts, shares, blocks)
    index = _common(held.index, reference)
    other = reference_starts.loc[index].reindex(columns=blocks, fill_value=0.0)
    base, local = market.returns(blocks).reindex(index), market.local(blocks).reindex(index)
    needed = (mix.loc[index] != 0.0) | (other != 0.0)
    index = last_run(~(needed & base[blocks].isna()).any(axis=1))
    if len(index) == 0:
        out.left_out("attribution", "", 0, "the funds' blocks have no return in its months")
        return False
    exchange = (1.0 + base) / (1.0 + local) - 1.0
    home = [name for name in blocks if block(name).currency == p.base]
    exchange[home] = exchange[home].where(exchange[home].isna(), 0.0)  # not a division's rounding
    local[home] = base[home]
    own = holding_returns(
        held.months, valued.history, valued.imported.transactions, valued.prices, valued.to_base,
        max_price_age_days=p.reading.max_price_age_days,
    ).set_axis(held.index)  # fmt: skip
    parts = held.months.parts.set_axis(held.index)
    found = attribute_holdings(
        parts.drop(columns=COSTS).loc[index], parts[COSTS].loc[index], held.starts.loc[index],
        own.loc[index], other.loc[index], local.loc[index], exchange.loc[index], shares=shares,
        classes={name: groups.get(name, block(name).asset_class) for name in blocks},
        currencies={name: block(name).currency for name in blocks},
    )  # fmt: skip
    rows = []
    for column, label in enumerate(found.by_period.columns.to_list()):
        part, segment = str(label[0]), str(label[1])
        there = bool((found.by_period.iloc[:, column].abs() > _ROUNDING).any())
        if there or part in ("moves", "costs"):
            name = names.get(segment, "") if part == "funds" else ""
            effect = float(found.totals.iloc[column])
            rows.append({"part": part, "segment": segment, "name": name, "effect": effect})
    rows.append({"part": "total", "segment": "", "name": "", "effect": found.active_return})
    out.tables["attribution"] = pd.DataFrame(rows)
    out.answered("attribution", "", index)
    if len(lost := pd.DatetimeIndex(reference.index).difference(index)):
        out.warnings.append(
            ("", f"better or worse: {_named(lost)} left out, the funds' blocks have no return")
        )
    out.warnings += _hedged(known, shares, valued.instruments)
    return True


def _cannot_be_said(
    ever: Sequence[str],
    shares: Mapping[str, Mapping[str, float]],
    names: Mapping[str, str],
    blocks: Sequence[str],
) -> str:
    """Say why the holdings cannot be said in monthly blocks; empty when they can."""
    if unknown := [h for h in ever if h not in shares]:
        listed = ", ".join(names.get(h, f"cash {h}" if len(h) == 3 else h) for h in unknown)
        return f"the blocks file does not say what these are: {listed}"
    if annual := [n for n in blocks if block(n).frequency is not Frequency.MONTHLY]:
        return f"annual blocks cannot explain months: {', '.join(annual)}"
    return ""


def _hedged(
    held: Sequence[str],
    shares: Mapping[str, Mapping[str, float]],
    instruments: Mapping[Isin, Instrument],
) -> list[tuple[str, str]]:
    """Say which hedged funds are said in blocks with a currency risk."""
    out = []
    by_code = {isin.code: instrument for isin, instrument in instruments.items()}
    for code in held:
        instrument = by_code.get(code)
        if instrument is None or instrument.hedged_to is None:
            continue
        hedge = instrument.hedged_to.code
        if any(block(name).currency != hedge for name in shares[code]):
            out.append((
                instrument.name,
                f"it is hedged to {hedge} and its blocks are not: the currency part shows a risk "
                "it does not have, and the funds part takes it back",
            ))  # fmt: skip
    return out


def _difference(
    p: _Parameters,
    spec: q.Difference,
    held: _Held | None,
    reference: pd.Series | None,
    cash: pd.Series | None,
    out: _Answers,
    seed: int,
) -> str:
    """Test the two Sharpe ratios; return what the test means, empty when it is left out."""
    if held is None or reference is None:
        out.left_out("difference", "", 0, _NO_MONTH if held is None else _NO_REFERENCE)
        return ""
    assert cash is not None  # the parser asks for a cash block
    index = _common(held.index, reference, cash)
    if len(index) < MIN_MONTHS:
        out.left_out(
            "difference", "", len(index),
            f"whole months: {len(index)}, at least {MIN_MONTHS} are needed",
        )  # fmt: skip
        return ""
    above = [r.loc[index] - cash.loc[index] for r in (held.returns, reference)]
    tables, meaning = q.sharpe_test(
        above[0].to_frame(PORTFOLIO), above[1], spec, confidence=p.confidence, seed=seed
    )
    out.tables["difference"] = tables["difference"].drop(columns=["portfolio", "adjusted_pvalue"])
    out.tables["other_block_lengths"] = tables["other_block_lengths"].drop(columns="portfolio")
    out.answered("difference", "", index)
    return meaning


# -------------------------------------------------------------------------------- schema
_FROM_REPORT = {spec.name: spec for spec in REPORT.inputs}
_FIELDS = {item.key: item for item in REPORT.parameters}
_INPUTS = ("transactions", "prices", "prices_mapping", "instruments")
_OPTIONAL_INPUTS = ("transactions_mapping", "fx", "blocks", "total_returns",
                    "total_returns_mapping")  # fmt: skip
_GROUPS = ("extra_prices", "extra_prices_mapping", "market_data")
_BENCHMARK = {item.key: item for item in _FIELDS["benchmark"].fields}

SCHEMA = KindSchema(
    inputs=(
        *(_FROM_REPORT[name] for name in (*_INPUTS, *_OPTIONAL_INPUTS, *_GROUPS[:2])),
        s.group(
            "market_data",
            "The source files of the blocks and of the factors, named as in the lab (e.g. "
            "kf_developed, factors_developed).",
            "I file sorgente dei mattoni e dei fattori, con i nomi del laboratorio (ad esempio "
            "kf_developed, factors_developed).",
        ),
    ),
    parameters=(
        *(
            _FIELDS[name]
            for name in ("transactions_format", "base_currency", "flow_timing",
                         "max_price_age_days", "max_price_gap_days", "fx_max_age_days")
        ),
        s.table(
            "reference",
            "What it is compared with: a mix of building blocks. Better or worse, and luck, need "
            "it.",
            "Con cosa si confronta: un insieme di mattoni. Serve per meglio o peggio e per la "
            "fortuna.",
            (
                s.mapping(
                    "weights",
                    "The weight of each block; they add up to 1.",
                    "Il peso di ogni mattone; la somma è 1.",
                    FieldKind.TEXT,
                    s.number("weight", "A block's weight.", "Il peso di un mattone.", minimum=0.0,
                             open_minimum=True, maximum=1.0, unit="fraction"),
                ),
                _BENCHMARK["rebalancing"],
                _BENCHMARK["changes"],
            ),
            required=False,
        ),
        q.CONFIDENCE_FIELD,
        q.RISK_FREE_FIELD,
        q.FACTORS_FIELD,
        s.table(
            "attribution",
            "Why did it do better or worse? The difference in return split into its parts. Needs "
            "the blocks file.",
            "Perché è andato meglio o peggio? La differenza di rendimento divisa in parti. Serve "
            "il file dei mattoni.",
            (
                s.mapping(
                    "classes",
                    "Optional: put blocks in groups of your own, block = group; the others keep "
                    "their asset class.",
                    "Facoltativo: metti i blocchi in gruppi tuoi, blocco = gruppo; gli altri "
                    "tengono la loro classe.",
                    FieldKind.TEXT,
                    s.text("group", "The group's name.", "Il nome del gruppo."),
                    allow_empty=True,
                    required=False,
                ),
            ),
            allow_empty=True,
            required=False,
        ),
        q.DIFFERENCE_FIELD,
        _FIELDS["distributions"],
    ),
)  # fmt: skip

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "What a real portfolio depends on, why it did better or worse than a reference, and "
        "whether the difference may be luck, from its transactions"
    ),
    inputs=_INPUTS,
    needs_seed=False,
    seed_needed=lambda parameters: getattr(parameters, "difference", None) is not None,
    seed_when="with difference",
    parameters=_REQUIRED,
    parse=_parse,
    run=_run,
    optional_inputs=_OPTIONAL_INPUTS,
    optional_parameters=_OPTIONAL,
    input_groups=_GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)

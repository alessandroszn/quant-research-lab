"""Experiment kind ``economy``: house prices, debts, commodities, stress (design note 22.22, D).

One indicator of the economy (:mod:`~qrlab.experiments.kinds._economy_files`) for one to eight
countries or parts, and, when a portfolio of building blocks is given, how it stood when that
portfolio had its worst falls. Outputs, all tagged ``descriptive``:

- ``levels`` for an index: every line is 100 on the first date they all have; ``shares`` for a
  share of something (debt over GDP, a yield spread, a stress index between 0 and 100 %);
- ``summary``: where each line stands, how much it changed, and its highest value;
- ``falls`` and ``around_falls``, with a portfolio: its deepest falls, and the indicator when
  each began, over the year before and until the lowest month.

It **describes**. No test is made and none would mean much: there are a handful of falls, the
indicators were chosen knowing how history went, and the values are those known today, published
months later than their date and revised since. None of them is something one could have held, so
none is a building block.

The portfolio goes back to its weights every month, in nominal terms, without costs or taxes; its
months are those from the indicator's first shown date on.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

import pandas as pd

from qrlab.blocks import NATIVE, NO_EURO_HISTORY, block_returns, mix_returns, needed_datasets
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _economy_files as ef
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE, between
from qrlab.experiments.kinds._params import choice, day, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab.economy import around_falls, changes, from_100, worst_falls

__all__ = ["KIND", "MAX_FALLS", "MAX_LINES", "SCHEMA"]

_NAME = "economy"
MAX_LINES = 8
"""The most lines of one run: a chart with more cannot be read."""
MAX_FALLS = 5
"""The most falls marked."""
_DEFAULT_FALLS = 3
_PORTFOLIO = ("blocks", "weights", "currency")

_NOTICE = (
    "This describes the past: nothing is tested, and nothing here says that one thing caused or "
    "announced another. The values are those known today: they came out later than their date and "
    "have been revised since. None of these series is something one could have held."
)
_FALLS = (
    "The falls are those of the portfolio brought back to its weights every month, in {currency}, "
    "in nominal terms, without costs or taxes. A fall's value of the indicator is the last one "
    "dated on or before the month the fall began."
)


@dataclass(frozen=True)
class _Parameters:
    indicator: str
    lines: tuple[str, ...]
    start: date | None
    end: date | None
    blocks: tuple[str, ...] = ()
    weights: Mapping[str, float] | None = None
    currency: str = ""
    falls: int = _DEFAULT_FALLS
    euro_before_1999: str = NO_EURO_HISTORY


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"series"},
        optional={"start", "end", *_PORTFOLIO, "falls", "euro_before_1999"},
        where="[parameters]",
    )
    spec = table(parameters, "series", required={"indicator", "lines"}, optional=set())
    indicator = choice(spec, "indicator", set(ef.INDICATORS))
    lines, known = spec["lines"], ef.INDICATORS[indicator].lines
    if not isinstance(lines, list) or not lines or not all(isinstance(x, str) for x in lines):
        raise ValidationError("series.lines must be a list of names, at least one")
    if unknown := sorted(set(lines) - set(known)):
        raise ValidationError(f"{indicator} has no {unknown}; choose from {sorted(known)}")
    if len(set(lines)) != len(lines):
        raise ValidationError("series.lines: a name is listed twice")
    if len(lines) > MAX_LINES:
        raise ValidationError(f"series.lines: at most {MAX_LINES} together, got {len(lines)}")
    start = day(parameters, "start") if "start" in parameters else None
    end = day(parameters, "end") if "end" in parameters else None
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    shown = _Parameters(indicator, tuple(lines), start, end)
    given = [key for key in _PORTFOLIO if key in parameters]
    if not given:
        if also := [key for key in ("falls", "euro_before_1999") if key in parameters]:
            raise ValidationError(f"{also} go with a portfolio: give {list(_PORTFOLIO)}")
        return shown
    if len(given) < len(_PORTFOLIO):
        lacking = [key for key in _PORTFOLIO if key not in given]
        raise ValidationError(f"a portfolio needs blocks, weights and currency: {lacking} missing")
    return _with_portfolio(shown, parameters)


def _with_portfolio(shown: _Parameters, parameters: Mapping[str, object]) -> _Parameters:
    currency = text(parameters, "currency")
    if currency == NATIVE:
        raise ValidationError("a portfolio has one currency: set currency to an ISO code")
    chosen = b.check_terms(parameters["blocks"], currency, False, ())
    if any(item.frequency is Frequency.ANNUAL for item in chosen):
        raise ValidationError("the portfolio's falls are found month by month: no annual blocks")
    names = [item.id for item in chosen]
    weights = b.parse_candidates({"weights": parameters["weights"]}, names)["weights"]
    count = _DEFAULT_FALLS
    if "falls" in parameters:
        count = whole(parameters, "falls", minimum=1)
        if count > MAX_FALLS:
            raise ValidationError(f"falls: at most {MAX_FALLS}, got {count}")
    return replace(
        shown,
        blocks=tuple(names),
        weights=weights,
        currency=currency,
        falls=count,
        euro_before_1999=b.parse_euro_history(parameters),
    )


def _needed(p: _Parameters) -> list[str]:
    """Return the datasets of the portfolio's blocks, none without one."""
    if not p.blocks:
        return []
    return sorted(
        needed_datasets(
            p.blocks, currency=p.currency, real=False, euro_before_1999=p.euro_before_1999
        )
    )


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    name = ef.INPUT_OF[ef.INDICATORS[parameters.indicator].dataset]
    if name not in given:
        raise ValidationError(f"[inputs] for {_NAME}: {parameters.indicator} needs ['{name}']")
    b.check_inputs(_needed(parameters), given, (), _NAME)


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    spec = ef.INDICATORS[p.indicator]
    data, dataset = ef.load(context.inputs[ef.INPUT_OF[spec.dataset]], p.indicator)
    if lacking := [x for x in p.lines if x not in data.columns or data[x].isna().all()]:
        raise ValidationError(f"the file of {p.indicator} has no value for {lacking}")
    whole_past = data[list(p.lines)]
    shown = between(whole_past, p.start, p.end).dropna(how="all").rename_axis("date")
    if lacking := [x for x in p.lines if shown[x].isna().all()]:
        raise ValidationError(f"no value of {lacking} between start and end")
    if spec.index:
        shown = from_100(shown)
        base = f"Every line is 100 at {shown.index[0]:%Y-%m}, the first date they all have."
    kind = "level" if spec.index else "share"
    tables = {f"{kind}s": shown, "summary": _summary(shown, kind, relative=spec.index)}
    scalars: dict[str, str] = {}
    notice = [*dataset.notes]
    if spec.index:
        notice.append(base)
    if spec.daily:
        notice.append("Each value is the average of the month's days.")
    notice += [dataset.availability, _NOTICE]
    if p.weights is not None:
        found, blocks_say = _falls(p, context, pd.Timestamp(shown.index[0]))
        tables["falls"] = _dated(found)
        tables["around_falls"] = _around(whole_past, found, kind, relative=spec.index)
        scalars |= {f"fall_{i}": f"{x:%Y-%m-%d}" for i, x in enumerate(found["began"], start=1)}
        notice += [_FALLS.format(currency=p.currency), *blocks_say]
    notice.append(ADVICE)
    return ExperimentOutput(
        tables={name: Tagged(frame, "descriptive") for name, frame in tables.items()},
        scalars={name: Tagged(value, "descriptive") for name, value in scalars.items()},
        notice=" ".join(notice),
    )


def _summary(shown: pd.DataFrame, kind: str, *, relative: bool) -> pd.DataFrame:
    found = changes(shown, relative=relative)
    way = "change" if relative else "difference"
    out = pd.DataFrame(
        {
            "line": found.index,
            "first_date": [f"{x:%Y-%m}" for x in found["first"]],
            "last_date": [f"{x:%Y-%m}" for x in found["last"]],
            f"latest_{kind}": found["latest"].to_numpy(),
            f"{way}_1y": found["year"].to_numpy(),
            f"{way}_5y": found["five_years"].to_numpy(),
            f"{way}_whole": found["whole"].to_numpy(),
            "highest_on": [f"{x:%Y-%m}" for x in found["highest_on"]],
            f"highest_{kind}": found["highest"].to_numpy(),
        }
    )
    if relative:
        out["below_highest"] = (found["latest"] / found["highest"] - 1.0).to_numpy()
    return out


def _falls(
    p: _Parameters, context: RunContext, first: pd.Timestamp
) -> tuple[pd.DataFrame, list[str]]:
    """Return the portfolio's worst falls from ``first`` on, and what its blocks must say."""
    assert p.weights is not None
    datasets = {d: b.load(context.inputs[b.INPUT_OF[d]], d) for d in _needed(p)}
    history = block_returns(
        p.blocks,
        datasets,
        currency=p.currency,
        real=False,
        euro_before_1999=p.euro_before_1999,
    )
    returns = mix_returns(between(history.returns, None, p.end), p.weights)
    returns = returns.loc[first + pd.DateOffset(days=1) :]
    if returns.empty:
        raise ValidationError("the portfolio and the indicator share no month")
    found = worst_falls(returns, p.falls)
    if found.empty:
        raise ValidationError("the portfolio never fell in these months: there is nothing to mark")
    months = f"The portfolio's months are {returns.index[0]:%Y-%m} to {returns.index[-1]:%Y-%m}."
    said = b.block_notices(history, datasets, {}, own=False, cut_notes=[])
    return found, [months, *said, *b.euro_history_notices(p.euro_before_1999, datasets)]


def _dated(found: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fall": range(1, len(found) + 1),
            "began": [f"{x:%Y-%m}" for x in found["began"]],
            "lowest_month": [f"{x:%Y-%m}" for x in found["lowest"]],
            "recovered": [
                "not yet" if pd.isna(x) else f"{x:%Y-%m}" for x in found["recovered"]
            ],
            "depth": found["depth"].to_numpy(),
        }
    )  # fmt: skip


def _around(past: pd.DataFrame, found: pd.DataFrame, kind: str, *, relative: bool) -> pd.DataFrame:
    """Return the indicator around each fall; an index's level depends on its base: left out."""
    out = around_falls(past, found, relative=relative)
    way = "change" if relative else "difference"
    out = out.rename(
        columns={"at_start": f"{kind}_at_start", "year_before": f"{way}_before",
                 "during": f"{way}_during"}
    )  # fmt: skip
    return out.drop(columns="level_at_start") if relative else out


SCHEMA = KindSchema(
    inputs=(*ef.input_specs(), *b.source_specs()),
    parameters=(
        s.variant(
            "series",
            "What to look at, and for which countries or parts.",
            "Cosa guardare, e per quali Paesi o parti.",
            "indicator",
            {
                name: (
                    s.listing(
                        "lines",
                        f"One to {MAX_LINES} countries or parts, a line each.",
                        f"Da uno a {MAX_LINES} Paesi o parti, una linea ciascuno.",
                        s.choice("line", "A country or a part.", "Un Paese o una parte.",
                                 spec.lines),
                    ),
                )
                for name, spec in ef.INDICATORS.items()
            },
        ),
        replace(b.START_FIELD, required=False),
        replace(b.END_FIELD, required=False),
        replace(b.BLOCKS_FIELD, required=False),
        s.mapping(
            "weights",
            "The portfolio whose worst falls are marked, block = weight adding up to 1.",
            "Il portafoglio di cui segnare le cadute peggiori, mattone = peso con somma 1.",
            FieldKind.TEXT,
            s.number("weight", "Weight of the block.", "Peso del mattone.", minimum=0.0,
                     maximum=1.0, unit="fraction"),
            required=False,
        ),
        replace(b.CURRENCY_FIELD, also=(), required=False),
        s.integer(
            "falls",
            f"How many of its worst falls to mark ({_DEFAULT_FALLS} when not given).",
            f"Quante delle sue cadute peggiori segnare ({_DEFAULT_FALLS} se non lo dici).",
            minimum=1,
            maximum=MAX_FALLS,
            required=False,
        ),
        b.EURO_BEFORE_1999_FIELD,
    ),
)  # fmt: skip

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "House prices, debts, currencies, commodities or financial stress by country, and how "
        "they stood at a portfolio's worst falls"
    ),
    inputs=(),
    needs_seed=False,
    parameters=("series",),
    parse=_parse,
    run=_run,
    optional_inputs=(*ef.INPUTS, *b.INPUTS),
    optional_parameters=("start", "end", *_PORTFOLIO, "falls", "euro_before_1999"),
    check_inputs=_check_inputs,
    schema=SCHEMA,
)

"""Experiment kind ``factor_premia``: what share factors paid, area by area (note 22.22, D).

The market and the 13 themes of Global Factor Data (Jensen, Kelly and Pedersen, 2023;
:mod:`qrlab.data.jkp`) for one to six countries or regions, in dollars. Outputs, tagged
``in_sample``:

- ``premia``: each factor's average return a year in each area, its volatility, Sharpe ratio, and
  the test that the average is zero, with robust errors (Newey and West), alone and corrected for
  how many factors and areas are looked at together;
- ``cumulative``: the growth of 1 in each, months compounded;
- ``periods``, with ``split``: the premium before and from that month on, and the test that they
  differ. Every factor was found by looking at old data, so what it paid later says more.

A factor is measured over its own months, after the last hole of its series. These are paper
portfolios: no trading costs, no fee to borrow shares, no taxes. The market is above the US
Treasury bill, each theme is a long side minus a short one, so none is what a fund returns.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.data import jkp
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE, between
from qrlab.experiments.kinds._params import choice, day, number, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import InputSpec, KindSchema
from qrlab.lab.premia import MIN_MONTHS, before_and_after, premia, unbroken
from qrlab.stats import Correction

__all__ = ["FACTORS", "INPUTS", "KIND", "MAX_AREAS", "SCHEMA", "datasets_of"]

_NAME = "factor_premia"
MAX_AREAS = 6
"""The most areas of one run: a chart with more bars cannot be read."""
MARKET = "market"
FACTORS = (MARKET, *jkp.JKP_THEMES)
"""The market, then the 13 themes."""
INPUTS: Mapping[str, str] = {name: name for name in jkp.JKP_DATASETS}
"""Input name -> source dataset (the same)."""
_CORRECTIONS = tuple(c.value for c in Correction)
_NOTICE = (
    "Returns in dollars on paper: no trading costs, no fee to borrow shares, no taxes. The market "
    "is above the US Treasury bill; a theme is a long side minus a short one. The factors were "
    "chosen by looking at the past, mostly the American one, so their past average is flattering: "
    "it is not what they will pay."
)
_TESTED = (
    "The corrected p-values allow for the {count} averages of this run ({method}); factors looked "
    "at before this run are not counted. Errors are robust to autocorrelation (Newey-West, "
    "{lags} lags)."
)


@dataclass(frozen=True)
class _Parameters:
    areas: tuple[str, ...]
    factors: tuple[str, ...]
    hac_lags: int
    correction: Correction
    alpha: float
    start: date | None
    end: date | None
    split: date | None


def _names(parameters: Mapping[str, object], key: str, known: tuple[str, ...]) -> tuple[str, ...]:
    value = parameters[key]
    if not isinstance(value, list) or not value or not all(isinstance(x, str) for x in value):
        raise ValidationError(f"{key} must be a list of names, at least one")
    if unknown := sorted(set(value) - set(known)):
        raise ValidationError(f"{key}: unknown {unknown}; choose from {list(known)}")
    if len(set(value)) != len(value):
        raise ValidationError(f"{key}: a name is listed twice")
    return tuple(value)


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"areas", "factors", "hac_lags", "correction", "alpha"},
        optional={"start", "end", "split"},
        where="[parameters]",
    )
    areas = _names(parameters, "areas", tuple(jkp.JKP_AREAS))
    if len(areas) > MAX_AREAS:
        raise ValidationError(f"areas: at most {MAX_AREAS} together, got {len(areas)}")
    factors = _names(parameters, "factors", FACTORS)
    alpha = number(parameters, "alpha")
    if not 0.0 < alpha < 1.0:
        raise ValidationError("alpha must be between 0 and 1")
    start, end, split = (
        day(parameters, key) if key in parameters else None for key in ("start", "end", "split")
    )
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    return _Parameters(
        areas=areas,
        factors=tuple(f for f in FACTORS if f in factors),
        hac_lags=whole(parameters, "hac_lags", minimum=0),
        correction=Correction(choice(parameters, "correction", set(_CORRECTIONS))),
        alpha=alpha,
        start=start,
        end=end,
        split=split,
    )


def datasets_of(areas: tuple[str, ...], factors: tuple[str, ...]) -> list[str]:
    """Return the files these factors of these areas come from."""
    kinds = ["market"] if MARKET in factors else []
    if any(name != MARKET for name in factors):
        kinds.append("themes")
    return [jkp.jkp_dataset(area, what) for area in areas for what in kinds]


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = datasets_of(parameters.areas, parameters.factors)
    if missing := [d for d in needed if d not in given]:
        raise ValidationError(f"[inputs] for {_NAME}: missing {missing}")


def _column(area: str, factor: str) -> str:
    return f"{area}, {factor}"


def _returns(p: _Parameters, inputs: Mapping[str, Path]) -> pd.DataFrame:
    """Return each area's chosen factors by month, a column ``area, factor`` each."""
    found: dict[str, pd.Series] = {}
    for area in p.areas:
        columns: dict[str, pd.Series] = {}
        for dataset in datasets_of((area,), p.factors):
            frame = b.load(inputs[dataset], dataset).data.rename(columns={jkp.JKP_MARKET: MARKET})
            columns |= {str(name): frame[name] for name in frame.columns}
        found |= {_column(area, name): columns[name] for name in p.factors}
    data = pd.DataFrame(found).sort_index()
    out = between(data, p.start, p.end)
    if out.empty:
        raise ValidationError("the files have no month between start and end")
    return out


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    returns = _returns(p, context.inputs)
    found = premia(returns, hac_lags=p.hac_lags, correction=p.correction, alpha=p.alpha)
    tables = {"premia": _named(found, p), "cumulative": _cumulative(p, returns)}
    notice = [
        _NOTICE,
        _TESTED.format(count=len(found), method=p.correction.value, lags=p.hac_lags),
    ]
    if p.split is not None:
        compared = before_and_after(returns, pd.Timestamp(p.split), hac_lags=p.hac_lags)
        tables["periods"] = _named(compared, p)
        notice.append(
            f"The second period starts in {p.split:%Y-%m}; its p-values are not corrected for "
            "how many are compared."
        )
    notice.append(
        "Source: Global Factor Data, Jensen, Kelly and Pedersen (2023), CC BY-NC 4.0: not for "
        "commercial use."
    )
    notice.append(ADVICE)
    return ExperimentOutput(
        tables={name: Tagged(frame, "in_sample") for name, frame in tables.items()},
        scalars={
            "averages": Tagged(float(len(found)), "in_sample"),
            "significant_averages": Tagged(float(found["significant"].sum()), "in_sample"),
        },
        notice=" ".join(notice),
    )


def _named(found: pd.DataFrame, p: _Parameters) -> pd.DataFrame:
    """Give a table of one row for each column of the returns its area and factor."""
    out = found.reset_index(drop=True)
    out.insert(0, "area", [area for area in p.areas for _ in p.factors])
    out.insert(1, "factor", [name for _ in p.areas for name in p.factors])
    return out


def _cumulative(p: _Parameters, returns: pd.DataFrame) -> pd.DataFrame:
    """Return the growth of 1 of each factor by month, the areas one after the other."""
    parts = []
    for area in p.areas:
        grown = pd.DataFrame(
            {k: (1.0 + unbroken(returns[_column(area, k)])).cumprod() for k in p.factors}
        )
        grown = grown.reindex(returns.index)
        grown.insert(0, "area", area)
        parts.append(grown.rename_axis("date"))
    return pd.concat(parts)


SCHEMA = KindSchema(
    inputs=tuple(
        InputSpec(
            name,
            s.file(
                name,
                f"Source file {name} of Global Factor Data, from the raw store (qrlab fetch).",
                f"File {name} di Global Factor Data, dall'archivio dei dati grezzi (qrlab fetch).",
            ).help,
            required=False,
        )
        for name in INPUTS
    ),
    parameters=(
        s.listing(
            "areas",
            f"One to {MAX_AREAS} countries or regions.",
            f"Da uno a {MAX_AREAS} Paesi o regioni.",
            s.choice("area", "A country or a region.", "Un Paese o una regione.",
                     tuple(jkp.JKP_AREAS)),
        ),
        s.listing(
            "factors",
            "The market, and what sets shares apart: value, momentum, quality and so on.",
            "Il mercato, e cosa distingue le azioni: valore, momentum, qualità e così via.",
            s.choice("factor", "A factor.", "Un fattore.", FACTORS),
        ),
        replace(b.START_FIELD, required=False),
        replace(b.END_FIELD, required=False),
        s.day(
            "split",
            "Optional: compare the months before this one with those from it on, at least "
            f"{MIN_MONTHS} each.",
            "Facoltativo: confronta i mesi prima di questo con quelli da questo in poi, almeno "
            f"{MIN_MONTHS} per parte.",
            required=False,
        ),
        s.integer(
            "hac_lags",
            "Months of autocorrelation the errors allow for (Newey-West).",
            "Mesi di autocorrelazione di cui tengono conto gli errori (Newey-West).",
            minimum=0,
            unit="months",
        ),
        s.choice(
            "correction",
            "How the p-values are corrected for how many averages are tested together.",
            "Come si correggono i p-value per quante medie si provano insieme.",
            _CORRECTIONS,
        ),
        s.number(
            "alpha",
            "Significance: how often luck alone may be taken for a premium.",
            "Significatività: quanto spesso la sola fortuna può passare per un premio.",
            minimum=0.0,
            maximum=1.0,
            open_minimum=True,
            open_maximum=True,
            unit="fraction",
        ),
    ),
)  # fmt: skip

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "What share factors paid by country and region, with tests corrected for how many are tried"
    ),
    inputs=(),
    needs_seed=False,
    parameters=("areas", "factors", "hac_lags", "correction", "alpha"),
    parse=_parse,
    run=_run,
    optional_inputs=tuple(INPUTS),
    optional_parameters=("start", "end", "split"),
    check_inputs=_check_inputs,
    schema=SCHEMA,
)

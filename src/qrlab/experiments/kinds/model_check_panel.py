"""Experiment kind ``model_check_panel``: two methods compared on several countries (22.14).

``model_check`` asks how well a method's bands held on one portfolio. This kind asks whether one
method's bands are **better than another's**, on the annual JST history of several countries, with
a single test fixed in the config.

At every yearly origin each country's portfolio (the same weights on its equities, bonds and
bills) is projected by every method from the window before the origin, exactly as in
``model_check``: the window ends one year before the origin. A country is used wherever its window,
its origin and its horizon have no missing year, so a country with a gap in the middle gives two
stretches.

**The test** (``compare``): at one horizon and for one band, the interval score of ``method`` minus
that of ``against``, averaged over the countries at each date. The dates are the ones whose
horizons do not overlap, counted back from the last year of the data. Countries share wars and
crises, so the date is the unit, not the country. The p-value is exact and one-sided
(:func:`qrlab.lab.sign_change_test`): small when ``method`` scores lower, that is better.
Everything else in the output is described, not tested.

Outputs:

- ``test``: the one test: dates, mean difference, p-value, and both methods' coverage;
- ``dates``: per horizon and non-overlapping date, the countries and the mean differences;
- ``coverage``: per method, horizon and band, over all yearly origins, by country and overall;
- ``origins``: every projection, with its outcome, PIT, bands, CRPS and interval scores.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.blocks import (
    JST_COUNTRIES,
    NATIVE,
    block,
    block_returns,
    needed_datasets,
    request_inflation,
)
from qrlab.core.errors import ValidationError
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import boolean, choice, number, table, whole
from qrlab.experiments.kinds.model_check import METHODS, Method, method_row, parse_methods
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import INFLATION, check_weights, portfolio_log_outcome, sign_change_test

__all__ = ["KIND", "SCHEMA"]

_NAME = "model_check_panel"
_ASSETS = ("equity", "bonds", "bills")
_COUNTRIES = tuple(code.lower() for code in JST_COUNTRIES)
_HISTORY_METHODS = ("estimated", "bootstrap")
_NOTICE = (
    "Each method was calibrated only on years before every origin and compared with what happened "
    "next. One test is made, on dates whose horizons do not overlap; countries share crises, so "
    "the date is the unit. Everything else is described, not tested. JST data were compiled long "
    "after the fact, about markets that survived."
)


@dataclass(frozen=True)
class _Compare:
    method: str
    against: str
    horizon: int
    band: float


@dataclass(frozen=True)
class _Parameters:
    countries: tuple[str, ...]
    weights: Mapping[str, float]
    real: bool
    methods: tuple[Method, ...]
    window: int
    horizons: tuple[int, ...]
    bands: tuple[float, ...]
    paths: int
    compare: _Compare

    def blocks(self, country: str) -> tuple[str, ...]:
        """Return the country's blocks, in the order of the weights."""
        return tuple(f"jst_{asset}_{country}" for asset in self.weights)


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"countries", "weights", "real", "methods", "window_years", "horizons_years",
                  "bands", "paths", "compare"},
        optional=set(),
        where="[parameters]",
    )  # fmt: skip
    countries = _distinct(parameters["countries"], "countries", str)
    if unknown := sorted(set(countries) - set(_COUNTRIES)):
        raise ValidationError(f"unknown countries {unknown}; known: {list(_COUNTRIES)}")
    raw = parameters["weights"]
    if not isinstance(raw, dict) or not raw:
        raise ValidationError("weights must be a table: equity, bonds or bills = weight")
    weights = {str(k): number(raw, k) for k in raw}
    if odd := sorted(set(weights) - set(_ASSETS)):
        raise ValidationError(f"unknown weights {odd}; known: {list(_ASSETS)}")
    check_weights(weights, list(weights))
    methods = parse_methods(parameters["methods"], list(weights), 1)
    if other := sorted(m.name for m in methods if m.kind not in _HISTORY_METHODS):
        raise ValidationError(f"methods {other}: a panel compares {list(_HISTORY_METHODS)}")
    horizons = tuple(sorted(_distinct(parameters["horizons_years"], "horizons_years", int)))
    if horizons[0] < 1:
        raise ValidationError("horizons_years must be whole years >= 1")
    bands = tuple(sorted(float(x) for x in _distinct(parameters["bands"], "bands", (int, float))))
    if bands[0] <= 0 or bands[-1] >= 100:
        raise ValidationError("bands must be percentages between 0 and 100")
    spec = table(parameters, "compare", required={"method", "against", "horizon_years", "band"},
                 optional=set())  # fmt: skip
    names = {m.name for m in methods}
    compare = _Compare(
        choice(spec, "method", names), choice(spec, "against", names),
        whole(spec, "horizon_years", minimum=1), number(spec, "band"),
    )  # fmt: skip
    if compare.method == compare.against:
        raise ValidationError("compare needs two different methods")
    if compare.horizon not in horizons or compare.band not in bands:
        raise ValidationError("compare needs a horizon and a band of the run")
    window = whole(parameters, "window_years", minimum=2)
    for method in methods:
        if method.block_length is not None and method.block_length > window:
            raise ValidationError(f"methods.{method.name}: blocks longer than the window")
    return _Parameters(
        countries=countries, weights=weights, real=boolean(parameters, "real"), methods=methods,
        window=window, horizons=horizons, bands=bands,
        paths=whole(parameters, "paths", minimum=100), compare=compare,
    )  # fmt: skip


def _distinct(value: object, key: str, kind: type | tuple[type, ...]) -> tuple:  # type: ignore[type-arg]
    allowed = kind if isinstance(kind, tuple) else (kind,)
    if (
        not isinstance(value, list)
        or not value
        or not all(type(x) in allowed for x in value)
        or len(set(value)) != len(value)
    ):
        raise ValidationError(f"{key} must be a list of distinct values")
    return tuple(value)


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    names = parameters.blocks(parameters.countries[0])
    needed = needed_datasets(names, currency=NATIVE, real=parameters.real)
    b.check_inputs(sorted(needed), given, (), _NAME)


def _stretches(
    p: _Parameters, country: str, context: RunContext
) -> list[tuple[pd.DataFrame, np.ndarray | None]]:
    """Return the country's returns over each run of complete years, with their inflation."""
    names = p.blocks(country)
    data = b.run_data(context, names, (), currency=NATIVE, real=p.real, kind=_NAME)
    chosen = [block(name) for name in names]
    parts = [item.returns(data.datasets) for item in chosen]
    prices = request_inflation(chosen, data.datasets, currency=NATIVE)
    if p.real:
        parts.append(prices)
    complete = pd.concat(parts, axis=1).dropna().index
    years = pd.DatetimeIndex(complete).year.to_numpy()
    out = []
    for run in np.split(np.arange(len(years)), np.flatnonzero(np.diff(years) > 1) + 1):
        if len(run) == 0:
            continue
        first, last = complete[run[0]].date(), complete[run[-1]].date()
        returns = block_returns(
            names, data.datasets, currency=NATIVE, real=False, start=first, end=last
        ).returns
        inflation = prices.reindex(returns.index).to_numpy(dtype=np.float64) if p.real else None
        out.append((returns, inflation))
    return out


def _rows(p: _Parameters, context: RunContext) -> pd.DataFrame:
    weights = np.array(list(p.weights.values()), dtype=np.float64)
    rows = []
    for position, country in enumerate(p.countries):
        for returns, inflation in _stretches(p, country, context):
            years = pd.DatetimeIndex(returns.index).year.to_numpy()
            history = returns.copy()
            if inflation is not None:
                history[INFLATION] = inflation
            for horizon in p.horizons:
                # The window is the years at-window..at-1, the horizon at+1..at+horizon.
                for at in range(p.window, len(years) - horizon):
                    ahead = slice(at + 1, at + 1 + horizon)
                    realised = float(
                        portfolio_log_outcome(
                            returns.to_numpy(dtype=np.float64)[ahead], weights,
                            None if inflation is None else inflation[ahead],
                        )
                    )  # fmt: skip
                    for method in p.methods:
                        # The same draws for every method at one country, date and horizon.
                        rng = np.random.default_rng(
                            [context.seed or 0, position, int(years[at]), horizon]
                        )
                        rows.append({
                            "country": country.upper(), "method": method.name,
                            "horizon_years": horizon, "origin": int(years[at]),
                            "window_first": int(years[at - p.window]),
                            "window_last": int(years[at - 1]), "realised": realised,
                            **method_row(
                                method, history.iloc[at - p.window : at], realised,
                                periods=horizon, paths=p.paths, rng=rng, ppy=1, real=p.real,
                                weights=weights, bands=p.bands,
                            ),
                        })  # fmt: skip
    if not rows:
        raise ValidationError("no country has a window and a horizon of complete years")
    table = pd.DataFrame(rows)
    last = (table["origin"] + table["horizon_years"]).max()
    table["independent"] = (last - table["origin"]) % table["horizon_years"] == 0
    return table


def _dates(origins: pd.DataFrame, p: _Parameters) -> pd.DataFrame:
    """Return the score differences at each non-overlapping date, averaged over the countries."""
    column = f"interval_score_{p.compare.band:g}"
    free = origins[origins["independent"]]
    wide = free.pivot_table(
        index=["horizon_years", "origin", "country"], columns="method", values=column
    )
    difference = wide[p.compare.method] - wide[p.compare.against]
    grouped = difference.groupby(level=["horizon_years", "origin"])
    frame = pd.DataFrame(
        {
            "countries": grouped.size(),
            "score_difference": grouped.mean(),
            "score_difference_median": grouped.median(),
        }
    )
    return frame.reset_index()


def _coverage(origins: pd.DataFrame, p: _Parameters) -> pd.DataFrame:
    rows = []
    for country in ("all", *(c.upper() for c in p.countries)):
        chosen = origins if country == "all" else origins[origins["country"] == country]
        for (method, horizon), part in chosen.groupby(["method", "horizon_years"], sort=False):
            for band in p.bands:
                rows.append({
                    "country": country, "method": method, "horizon_years": horizon, "band": band,
                    "nominal": band / 100, "observed": float(part[f"inside_{band:g}"].mean()),
                    "mean_interval_score": float(part[f"interval_score_{band:g}"].mean()),
                    "origins": len(part),
                })  # fmt: skip
    return pd.DataFrame(rows)


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    origins = _rows(p, context)
    dates = _dates(origins, p)
    coverage = _coverage(origins, p)
    c = p.compare
    tested = dates[dates["horizon_years"] == c.horizon]
    if len(tested) < 2:
        raise ValidationError("the test needs at least two dates that do not overlap")
    p_value = sign_change_test(tested["score_difference"].tolist())
    overall = coverage[(coverage["country"] == "all") & (coverage["horizon_years"] == c.horizon)
                       & (coverage["band"] == c.band)].set_index("method")["observed"]  # fmt: skip
    test = pd.DataFrame([{
        "method": c.method, "against": c.against, "horizon_years": c.horizon, "band": c.band,
        "independent_origins": len(tested),
        "score_difference": float(tested["score_difference"].mean()),
        "score_difference_median": float(tested["score_difference_median"].mean()),
        "p_value": p_value,
        "observed": float(overall[c.method]), "observed_against": float(overall[c.against]),
    }])  # fmt: skip
    tag = "out_of_sample"
    return ExperimentOutput(
        tables={
            "test": Tagged(test, tag),
            "dates": Tagged(dates, tag),
            "coverage": Tagged(coverage, tag),
            "origins": Tagged(origins, tag),
        },
        scalars={
            "p_value": Tagged(p_value, tag),
            "score_difference": Tagged(float(test["score_difference"].iloc[0]), tag),
            "independent_origins": Tagged(float(len(tested)), tag),
        },
        notice=f"{_NOTICE} {ADVICE}",
    )


SCHEMA = KindSchema(
    inputs=b.input_specs(),
    parameters=(
        s.listing(
            "countries",
            "The countries of the JST annual history.",
            "I paesi della storia annuale JST.",
            s.choice("country", "A country.", "Un paese.", _COUNTRIES),
        ),
        s.mapping(
            "weights",
            "The weights of each country's equity, bonds and bills, adding up to 1; long only.",
            "I pesi di azioni (equity), obbligazioni (bonds) e titoli a breve (bills) di ogni "
            "paese, con somma 1; solo posizioni lunghe.",
            FieldKind.TEXT,
            s.number("weight", "Weight of the asset.", "Peso dell'attività.", unit="fraction"),
        ),
        s.boolean(
            "real",
            "Check real outcomes, after each country's inflation, rather than nominal ones.",
            "Verifica esiti reali, al netto dell'inflazione di ogni paese, invece che nominali.",
        ),
        METHODS,
        s.integer(
            "window_years",
            "Years of history before each origin that a method learns from.",
            "Anni di storia prima di ogni origine da cui un metodo impara.",
            minimum=2,
            unit="years",
        ),
        s.listing(
            "horizons_years",
            "Horizons to check, in whole years.",
            "Orizzonti da verificare, in anni interi.",
            s.integer("years", "A horizon in years.", "Un orizzonte in anni.", minimum=1),
        ),
        s.listing(
            "bands",
            "Central bands to check, in percent, e.g. 50, 80, 90.",
            "Bande centrali da verificare, in percentuale, ad esempio 50, 80, 90.",
            s.number("band", "A band in percent.", "Una banda in percentuale."),
        ),
        s.integer(
            "paths",
            "Simulated paths at each origin.",
            "Percorsi simulati a ogni origine.",
            minimum=100,
        ),
        s.table(
            "compare",
            "The one test: is the first method's band better than the second's?",
            "L'unico test: la banda del primo metodo è migliore di quella del secondo?",
            (
                s.text("method", "The method tested.", "Il metodo messo alla prova."),
                s.text("against", "The method it is compared with.", "Il metodo di confronto."),
                s.integer(
                    "horizon_years",
                    "The horizon of the test, one of horizons_years.",
                    "L'orizzonte del test, uno di horizons_years.",
                    minimum=1,
                    unit="years",
                ),
                s.number(
                    "band",
                    "The band of the test, one of bands.",
                    "La banda del test, una di bands.",
                ),
            ),
        ),
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "Two projection methods compared on the annual history of several countries: interval "
        "scores at dates that do not overlap, one exact test"
    ),
    inputs=(),
    needs_seed=True,
    parameters=(
        "countries",
        "weights",
        "real",
        "methods",
        "window_years",
        "horizons_years",
        "bands",
        "paths",
        "compare",
    ),
    parse=_parse,
    run=_run,
    optional_inputs=tuple(b.INPUTS),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)

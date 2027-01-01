"""Experiment kind ``model_check``: the future lab's methods checked against history (14.4).

The fourth piece of the Portfolio Lab (``docs/design/14.4-model-check.md``). For one portfolio
of building blocks (a constant mix), each chosen method (``estimated``, ``bootstrap``,
``typed`` and, since 16.3b and 16.4b, ``copula`` and ``regimes``, as in ``future_lab``) is
calibrated at every origin on a window that ends before it and projects the portfolio's
cumulative log return over each horizon; the realised outcome is then compared with the
projection (:mod:`qrlab.lab.check`).

Outputs:

- ``origins``: per method, horizon and origin, the window, the realised outcome, its PIT, the
  bands it fell in, its CRPS, each band's interval score, and whether the origin belongs to the
  non-overlapping subset;
- ``coverage``: per method, horizon and band, nominal and observed coverage (all origins and
  the non-overlapping ones) and the exact binomial p-value on the non-overlapping origins,
  raw and Holm-adjusted over every test of the run;
- ``pit``: the PIT histogram (10 bins, all origins) and the Kolmogorov-Smirnov p-value on the
  non-overlapping origins, raw and adjusted;
- ``scores``: per method and horizon, the mean PIT, the shares beyond the 5th and 95th
  percentiles, the mean CRPS, the CRPS difference against the first method with its
  standard error on the non-overlapping origins, and each band's mean interval score.

Results of the history methods are ``out_of_sample``; a run with a ``typed`` method is tagged
``descriptive``, since the owner's numbers may already reflect the history checked.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from qrlab.blocks import NATIVE, NO_EURO_HISTORY, block_returns, needed_datasets, request_inflation
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.jst import DATASET as JST_DATASET
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import (
    boolean,
    choice,
    day,
    estimation_uncertainty,
    number,
    text,
    whole,
)
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import FieldKind, KindSchema
from qrlab.lab import (
    INFLATION,
    PERIODS_PER_YEAR,
    Origin,
    band_hits,
    check_weights,
    coverage_test,
    crps,
    independent,
    interval_score,
    label,
    origins,
    pit,
    pit_test,
    portfolio_log_outcome,
    simulate_bootstrap,
    simulate_copula,
    simulate_estimated,
    simulate_regimes,
    simulate_typed,
    typed_moments,
)
from qrlab.risk.copula import FAMILIES as COPULA_FAMILIES
from qrlab.risk.copula import MIN_OBSERVATIONS as COPULA_MIN_OBSERVATIONS
from qrlab.risk.regimes import MIN_PER_PARAMETER, parameter_count
from qrlab.risk.regimes import REGIMES as REGIME_COUNTS
from qrlab.simulation import MAX_CELLS, LogMoments
from qrlab.stats import Correction, adjust_pvalues

__all__ = ["KIND", "METHODS", "SCHEMA", "Method", "method_row", "parse_methods"]

_NAME = "model_check"
_BINS = 10
_NOTICE = (
    "Each method was calibrated only on data before every origin (the window ends one period "
    "before it) and compared with what happened next. Overlapping horizons are described, not "
    "tested; tests use the non-overlapping origins only and are Holm-adjusted over the run. "
    "Few independent origins give tests little power: not rejected does not mean well "
    "calibrated."
)
_TYPED_NOTICE = (
    "Typed assumptions are checked as they are; they may already reflect the history checked, "
    "so the run is descriptive, not out-of-sample."
)
_JST_NOTICE = (
    "JST data were compiled long after the fact: a research dataset, not what was known in "
    "real time."
)
_SURVIVORS = "The histories are those of markets and countries that survived and kept records."


@dataclass(frozen=True)
class Method:
    """One method to check, with its settings."""

    name: str
    kind: str
    engine: str | None = None
    dof: float | None = None
    block_length: float | None = None
    typed: LogMoments | None = None
    inflation: float = 0.0
    family: str | None = None
    regimes: int | None = None
    starts: int | None = None
    uncertain: bool = False


@dataclass(frozen=True)
class _Parameters:
    blocks: tuple[str, ...]
    currency: str
    real: bool
    weights: Mapping[str, float]
    methods: tuple[Method, ...]
    window_years: int
    expanding: bool
    horizons: tuple[int, ...]
    every: int
    bands: tuple[float, ...]
    paths: int
    own: tuple[b.Own, ...] = ()
    euro_before_1999: str = NO_EURO_HISTORY
    start: date | None = None
    end: date | None = None

    @property
    def columns(self) -> tuple[str, ...]:
        """The blocks, then the own series: the columns of the portfolio."""
        return (*self.blocks, *(o.key for o in self.own))


_SPLICED_ORIGINS = (
    "For an origin before a continued fund's first month, the fund in the window and ahead is "
    "partly or only its blocks: such origins check the blocks, not the fund."
)


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={"blocks", "currency", "real", "weights", "methods", "window_years",
                  "horizons_years", "origin_every", "bands", "paths"},
        optional={"expanding", "own_series", "euro_before_1999", "start", "end"},
        where="[parameters]",
    )  # fmt: skip
    currency = text(parameters, "currency")
    real = boolean(parameters, "real")
    own = b.parse_own(parameters, spliced=True)
    b.refuse_native_own(currency, own)
    chosen = b.check_terms(parameters["blocks"], currency, real, own)
    countries = {c.id.rsplit("_", 1)[1] for c in chosen if c.frequency is Frequency.ANNUAL}
    if len(countries) > 1:
        raise ValidationError(f"a JST run uses one country's blocks: got {sorted(countries)}")
    if currency == NATIVE and len({c.currency for c in chosen}) > 1:
        raise ValidationError("the portfolio has one currency: set currency")
    names = [c.id for c in chosen] + [o.key for o in own]
    raw = parameters["weights"]
    if not isinstance(raw, dict) or not raw:
        raise ValidationError("weights must be a table: block = weight")
    weights = {str(k): number(raw, k) for k in raw}
    check_weights(weights, names)
    ppy = PERIODS_PER_YEAR[chosen[0].frequency if chosen else Frequency.MONTHLY]
    methods = parse_methods(parameters["methods"], names, ppy)
    window_years = whole(parameters, "window_years", minimum=1)
    series = len(names) + (1 if real else 0)  # the blocks, and inflation in real terms
    for method in methods:
        if method.kind == "regimes":
            assert method.regimes is not None
            count = parameter_count(method.regimes, series)
            needed = MIN_PER_PARAMETER * count
            if window_years * ppy < needed:
                raise ValidationError(
                    f"methods.{method.name}: {method.regimes} regimes on {series} series have "
                    f"{count} parameters, which needs windows of at least {needed} periods; "
                    f"window_years = {window_years} gives {window_years * ppy}"
                )
        if method.kind == "copula" and window_years * ppy < COPULA_MIN_OBSERVATIONS:
            raise ValidationError(
                f"methods.{method.name}: the copula method needs windows of at least "
                f"{COPULA_MIN_OBSERVATIONS} periods; window_years = {window_years} gives "
                f"{window_years * ppy}"
            )
    horizons = parameters["horizons_years"]
    if (
        not isinstance(horizons, list)
        or not horizons
        or not all(type(h) is int and h >= 1 for h in horizons)
        or len(set(horizons)) != len(horizons)
    ):
        raise ValidationError("horizons_years must be a list of distinct whole years >= 1")
    start = day(parameters, "start") if "start" in parameters else None
    end = day(parameters, "end") if "end" in parameters else None
    if start is not None and end is not None and start > end:
        raise ValidationError("start must not be after end")
    bands = parameters["bands"]
    if (
        not isinstance(bands, list)
        or not bands
        or not all(type(x) in (int, float) and 0 < x < 100 for x in bands)
        or len(set(bands)) != len(bands)
    ):
        raise ValidationError("bands must be a list of distinct percentages between 0 and 100")
    return _Parameters(
        blocks=tuple(c.id for c in chosen),
        currency=currency,
        real=real,
        weights=weights,
        methods=methods,
        window_years=window_years,
        expanding=boolean(parameters, "expanding") if "expanding" in parameters else False,
        horizons=tuple(sorted(horizons)),
        every=whole(parameters, "origin_every", minimum=1),
        bands=tuple(sorted(float(x) for x in bands)),
        paths=whole(parameters, "paths", minimum=100),
        own=own,
        euro_before_1999=b.parse_euro_history(parameters),
        start=start,
        end=end,
    )


def parse_methods(value: object, names: list[str], ppy: int) -> tuple[Method, ...]:
    """Read the ``methods`` table for the blocks ``names`` and ``ppy`` periods a year."""
    if not isinstance(value, dict) or not value:
        raise ValidationError("methods must be a table: name = { method = ... }")
    out = []
    for name, spec in value.items():
        where = f"methods.{name}"
        if not isinstance(spec, dict):
            raise ValidationError(f"{where} must be a table")
        kind = choice(spec, "method", {"estimated", "bootstrap", "typed", "copula", "regimes"})
        uncertain = estimation_uncertainty(spec, kind, where)
        if kind == "regimes":
            require_keys(spec, required={"method", "regimes", "starts"}, optional=set(),
                         where=where)  # fmt: skip
            count = whole(spec, "regimes", minimum=2)
            if count not in REGIME_COUNTS:
                raise ValidationError(f"{where}.regimes must be 2 or 3, got {count}")
            out.append(Method(str(name), kind, regimes=count,
                               starts=whole(spec, "starts", minimum=0)))  # fmt: skip
            continue
        if kind == "copula":
            require_keys(spec, required={"method", "family"}, optional=set(), where=where)
            family = choice(spec, "family", set(COPULA_FAMILIES))
            out.append(Method(str(name), kind, family=family))
            continue
        if kind == "bootstrap":
            require_keys(spec, required={"method", "mean_block_length"},
                         optional={"estimation_uncertainty"}, where=where)  # fmt: skip
            length = number(spec, "mean_block_length")
            if length < 1:
                raise ValidationError(f"{where}: mean_block_length must be at least 1 period")
            out.append(Method(str(name), kind, block_length=length, uncertain=uncertain))
            continue
        required = {"method", "engine"}
        if kind == "typed":
            required |= {"means", "volatilities", "correlation", "inflation"}
        require_keys(spec, required=required, optional={"dof", "estimation_uncertainty"},
                     where=where)  # fmt: skip
        engine = choice(spec, "engine", {"normal", "student_t"})
        dof = number(spec, "dof") if "dof" in spec else None
        if (engine == "student_t") != (dof is not None) or (dof is not None and dof <= 2):
            raise ValidationError(f"{where}: student_t needs dof above 2, normal takes none")
        if kind == "estimated":
            out.append(Method(str(name), kind, engine, dof, uncertain=uncertain))
            continue
        means, vols = spec["means"], spec["volatilities"]
        if not isinstance(means, dict) or sorted(means) != sorted(names):
            raise ValidationError(f"{where}.means must give one number per block: {names}")
        if not isinstance(vols, dict) or sorted(vols) != sorted(names):
            raise ValidationError(f"{where}.volatilities must give one number per block: {names}")
        corr = spec["correlation"]
        matrix = np.array(corr, dtype=np.float64) if isinstance(corr, list) else None
        if matrix is None or matrix.shape != (len(names), len(names)):
            raise ValidationError(f"{where}.correlation must be a square matrix in blocks' order")
        moments = typed_moments(
            pd.Series([number(means, n) for n in names], index=names),
            pd.Series([number(vols, n) for n in names], index=names),
            pd.DataFrame(matrix, index=names, columns=names),
            periods_per_year=ppy,
        )
        inflation = number(spec, "inflation")
        if not -1.0 < inflation < 1.0:
            raise ValidationError(f"{where}.inflation must be between -100 % and 100 % a year")
        out.append(Method(str(name), kind, engine, dof, typed=moments, inflation=inflation))
    return tuple(out)


def _check_inputs(parameters: object, given: frozenset[str]) -> None:
    assert isinstance(parameters, _Parameters)
    needed = needed_datasets(
        parameters.blocks,
        currency=parameters.currency,
        real=parameters.real,
        euro_before_1999=parameters.euro_before_1999,
    )
    needed = sorted({*needed, *b.against_datasets(parameters.own)})
    # Every method, typed ones included, needs the realised history it is checked against.
    b.check_inputs(needed, given, parameters.own, _NAME)


def _simulate(
    method: Method,
    window: pd.DataFrame,
    *,
    periods: int,
    paths: int,
    rng: np.random.Generator,
    ppy: int,
    real: bool,
    weights: np.ndarray,
) -> np.ndarray:
    """Return the simulated cumulative log outcomes of the portfolio for one origin."""
    if method.kind == "typed":
        assert method.typed is not None
        assert method.engine is not None
        scenario = simulate_typed(
            method.typed, engine=method.engine, dof=method.dof, paths=paths, periods=periods,
            rng=rng, periods_per_year=ppy, max_cells=MAX_CELLS,
        )  # fmt: skip
        per_period = (1.0 + method.inflation) ** (1.0 / ppy) - 1.0
        return portfolio_log_outcome(
            scenario.returns.returns, weights, per_period if real else None
        )
    if method.kind == "regimes":
        assert method.regimes is not None
        assert method.starts is not None
        scenario = simulate_regimes(
            window, regimes=method.regimes, starts=method.starts, paths=paths, periods=periods,
            rng=rng, periods_per_year=ppy, max_cells=MAX_CELLS,
        )  # fmt: skip
    elif method.kind == "copula":
        assert method.family is not None
        scenario = simulate_copula(
            window, family=method.family, paths=paths, periods=periods, rng=rng,
            periods_per_year=ppy, max_cells=MAX_CELLS,
        )  # fmt: skip
    elif method.kind == "estimated":
        assert method.engine is not None
        scenario = simulate_estimated(
            window, engine=method.engine, dof=method.dof, paths=paths, periods=periods, rng=rng,
            periods_per_year=ppy, max_cells=MAX_CELLS, estimation_uncertainty=method.uncertain,
        )  # fmt: skip
    else:
        assert method.block_length is not None
        scenario = simulate_bootstrap(
            window, mean_block_length=method.block_length, paths=paths, periods=periods,
            rng=rng, periods_per_year=ppy, max_cells=MAX_CELLS,
            estimation_uncertainty=method.uncertain,
        )  # fmt: skip
    return portfolio_log_outcome(
        scenario.returns.returns, weights, scenario.inflation if real else None
    )


def method_row(
    method: Method,
    window: pd.DataFrame,
    realised: float,
    *,
    periods: int,
    paths: int,
    rng: np.random.Generator,
    ppy: int,
    real: bool,
    weights: np.ndarray,
    bands: tuple[float, ...],
) -> dict[str, object]:
    """Project the portfolio from ``window`` and measure the outcome that followed."""
    simulated = _simulate(
        method, window, periods=periods, paths=paths, rng=rng, ppy=ppy, real=real, weights=weights
    )
    low, high = np.quantile(simulated, [0.05, 0.95])
    row: dict[str, object] = {
        "pit": pit(simulated, realised),
        "crps": crps(simulated, realised),
        "below_p5": bool(realised < low),
        "above_p95": bool(realised > high),
    }
    for band, hit in band_hits(simulated, realised, bands).items():
        row[f"inside_{band:g}"] = hit
    for band in bands:
        row[f"interval_score_{band:g}"] = interval_score(simulated, realised, band)
    return row


def _origin_rows(
    p: _Parameters,
    returns: pd.DataFrame,
    inflation: pd.Series | None,
    seed: int,
    frequency: Frequency,
) -> pd.DataFrame:
    ppy = PERIODS_PER_YEAR[frequency]
    periods = pd.DatetimeIndex(returns.index)
    weights = np.array([p.weights[n] for n in p.columns], dtype=np.float64)
    history = returns.copy()
    if inflation is not None:
        history[INFLATION] = inflation.to_numpy(dtype=np.float64)
    rows = []
    for years in p.horizons:
        n = years * ppy
        found: list[Origin] = origins(
            periods, window=p.window_years * ppy, expanding=p.expanding, step=p.every, horizon=n
        )
        flags = independent(found)
        for item, flag in zip(found, flags, strict=True):
            window = history.iloc[item.window_first : item.window_last + 1]
            if inflation is None:
                window = window[list(p.columns)]
            ahead = returns.iloc[item.first : item.first + n].to_numpy(dtype=np.float64)
            price = (
                None
                if inflation is None
                else inflation.iloc[item.first : item.first + n].to_numpy(dtype=np.float64)
            )
            realised = float(portfolio_log_outcome(ahead, weights, price))
            for method in p.methods:
                rng = np.random.default_rng([seed, item.origin, n])  # same draws for every method
                measures = method_row(
                    method, window, realised, periods=n, paths=p.paths, rng=rng, ppy=ppy,
                    real=p.real, weights=weights, bands=p.bands,
                )  # fmt: skip
                row: dict[str, object] = {
                    "method": method.name,
                    "horizon_years": years,
                    "origin": label(periods[item.origin], frequency),
                    "window_first": label(periods[item.window_first], frequency),
                    "window_last": label(periods[item.window_last], frequency),
                    "realised": realised,
                    "pit": measures.pop("pit"),
                    "crps": measures.pop("crps"),
                    "below_p5": measures.pop("below_p5"),
                    "above_p95": measures.pop("above_p95"),
                    "independent": flag,
                    **measures,
                }
                rows.append(row)
    return pd.DataFrame(rows)


def _summaries(
    table: pd.DataFrame, p: _Parameters
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    coverage_rows, pit_rows, score_rows, pvalues = [], [], [], {}
    first = p.methods[0].name
    for method in p.methods:
        for years in p.horizons:
            part = table[(table["method"] == method.name) & (table["horizon_years"] == years)]
            free = part[part["independent"].astype(bool)]
            enough = len(free) >= 2
            for band in p.bands:
                column = f"inside_{band:g}"
                key = f"coverage {method.name} {years}y {band:g}%"
                p_value = (
                    coverage_test(free[column].astype(bool).tolist(), band / 100)
                    if enough
                    else math.nan
                )
                if enough:
                    pvalues[key] = p_value
                coverage_rows.append({
                    "method": method.name, "horizon_years": years, "band": band,
                    "nominal": band / 100,
                    "observed": float(part[column].mean()) if len(part) else math.nan,
                    "observed_independent": float(free[column].mean()) if len(free) else math.nan,
                    "origins": len(part), "independent_origins": len(free),
                    "p_value": p_value, "key": key,
                    "note": "" if enough else "not enough independent origins for a test",
                })  # fmt: skip
            counts, _ = np.histogram(part["pit"].to_numpy(dtype=np.float64), bins=_BINS,
                                     range=(0.0, 1.0))  # fmt: skip
            key = f"pit {method.name} {years}y"
            ks = pit_test(free["pit"].astype(float).tolist()) if enough else math.nan
            if enough:
                pvalues[key] = ks
            pit_rows.append({
                "method": method.name, "horizon_years": years,
                **{f"bin_{i + 1}": int(c) for i, c in enumerate(counts)},
                "origins": len(part), "independent_origins": len(free), "ks_p_value": ks,
                "key": key,
            })  # fmt: skip
            reference = table[(table["method"] == first) & (table["horizon_years"] == years)]
            difference = free["crps"].to_numpy(dtype=np.float64) - reference[
                reference["independent"].astype(bool)
            ]["crps"].to_numpy(np.float64)
            score_rows.append({
                "method": method.name, "horizon_years": years, "origins": len(part),
                "independent_origins": len(free),
                "mean_pit": float(part["pit"].mean()) if len(part) else math.nan,
                "share_below_p5": float(part["below_p5"].mean()) if len(part) else math.nan,
                "share_above_p95": float(part["above_p95"].mean()) if len(part) else math.nan,
                "mean_crps": float(part["crps"].mean()) if len(part) else math.nan,
                "crps_minus_first": float(difference.mean()) if len(difference) else math.nan,
                "crps_minus_first_se": float(difference.std(ddof=1) / math.sqrt(len(difference)))
                if len(difference) > 1 else math.nan,
                **{f"mean_interval_score_{band:g}": float(part[f"interval_score_{band:g}"].mean())
                   if len(part) else math.nan for band in p.bands},
            })  # fmt: skip
    adjusted: Mapping[str, float] = {}
    if pvalues:
        result = adjust_pvalues(pd.Series(pvalues), method=Correction.HOLM, alpha=0.05)
        adjusted = {str(k): float(v) for k, v in result.adjusted.items()}
    coverage = pd.DataFrame(coverage_rows)
    coverage["p_holm"] = [adjusted.get(k, math.nan) for k in coverage["key"]]
    coverage["tests_in_run"] = len(pvalues)
    pits = pd.DataFrame(pit_rows)
    pits["ks_p_holm"] = [adjusted.get(k, math.nan) for k in pits["key"]]
    pits["tests_in_run"] = len(pvalues)
    return (
        coverage.drop(columns="key"),
        pits.drop(columns="key"),
        pd.DataFrame(score_rows),
    )


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    assert context.seed is not None  # the kind needs a seed
    data = b.run_data(
        context,
        p.blocks,
        p.own,
        currency=p.currency,
        real=p.real,
        kind=_NAME,
        euro_before_1999=p.euro_before_1999,
    )
    datasets = data.datasets
    start, end = p.start, p.end
    if p.real:
        real = block_returns(
            p.blocks,
            datasets,
            currency=p.currency,
            real=True,
            start=start,
            end=end,
            own=data.own,
            euro_before_1999=p.euro_before_1999,
        )
        start, end = real.returns.index[0].date(), real.returns.index[-1].date()
    history = block_returns(
        p.blocks,
        datasets,
        currency=p.currency,
        real=False,
        start=start,
        end=end,
        own=data.own,
        euro_before_1999=p.euro_before_1999,
    )
    returns = history.returns
    inflation = (
        request_inflation(
            history.blocks, datasets, currency=history.currency, euro_before_1999=p.euro_before_1999
        ).reindex(returns.index)
        if p.real
        else None
    )
    table = _origin_rows(p, returns, inflation, context.seed, history.frequency)
    if table.empty:
        raise ValidationError("no origin fits the data with this window and these horizons")
    coverage, pits, scores = _summaries(table, p)
    typed = any(m.kind == "typed" for m in p.methods)
    tag = "descriptive" if typed else "out_of_sample"
    notice = [_NOTICE]
    if typed:
        notice.append(_TYPED_NOTICE)
    if JST_DATASET in datasets:
        notice.append(_JST_NOTICE)
    notice.extend(data.notes)
    if any(o.before for o in p.own):
        notice.append(_SPLICED_ORIGINS)
    notice.extend((_SURVIVORS, ADVICE))
    tables = {
        "origins": Tagged(table, tag),
        "coverage": Tagged(coverage, tag),
        "pit": Tagged(pits, tag),
        "scores": Tagged(scores, tag),
    }
    scalars = {
        "origins": Tagged(float(len(table) // len(p.methods)), tag),
        "tests_in_run": Tagged(float(coverage["tests_in_run"].iloc[0]), tag),
    }
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


_ENGINE = s.choice(
    "engine",
    "The distribution of the log returns: normal or Student t.",
    "La distribuzione dei rendimenti logaritmici: normale o t di Student.",
    ("normal", "student_t"),
)
_DOF = s.number(
    "dof",
    "Degrees of freedom of the Student t (above 2); only with student_t.",
    "Gradi di libertà della t di Student (sopra 2); solo con student_t.",
    minimum=2.0,
    open_minimum=True,
    required=False,
)

METHODS = s.mapping(
    "methods",
    "The methods to check, by name, each as in future_lab's assumptions.",
    "I metodi da verificare, per nome, ognuno come nelle ipotesi di future_lab.",
    FieldKind.TEXT,
    s.variant(
        "method",
        "One method.",
        "Un metodo.",
        "method",
        {
            "estimated": (_ENGINE, _DOF, s.ESTIMATION_UNCERTAINTY),
            "bootstrap": (
                s.number(
                    "mean_block_length",
                    "Mean length of the resampled blocks.",
                    "Lunghezza media dei blocchi ricampionati.",
                    minimum=1.0,
                    unit="periods",
                ),
                s.ESTIMATION_UNCERTAINTY,
            ),
            "regimes": (
                s.integer(
                    "regimes",
                    "The number of regimes: 2 or 3 (at least 10 window periods per parameter).",
                    "Il numero di regimi: 2 o 3 (almeno 10 periodi della finestra per parametro).",
                    minimum=2,
                    maximum=3,
                ),
                s.integer(
                    "starts",
                    "Random starts of each fit, on top of its two fixed ones.",
                    "Partenze casuali di ogni stima, oltre alle sue due fisse.",
                    minimum=0,
                ),
            ),
            "copula": (
                s.choice(
                    "family",
                    "The copula that ties the blocks together: gaussian, t or clayton "
                    "(windows of at least 60 periods).",
                    "La copula che lega i blocchi: gaussian, t o clayton (finestre di "
                    "almeno 60 periodi).",
                    COPULA_FAMILIES,
                ),
            ),
            "typed": (
                s.mapping(
                    "means",
                    "Per block: the annual mean log return.",
                    "Per blocco: il rendimento logaritmico medio annuo.",
                    FieldKind.TEXT,
                    s.number("mean", "Annual mean.", "Media annua.", unit="fraction"),
                ),
                s.mapping(
                    "volatilities",
                    "Per block: the annual volatility.",
                    "Per blocco: la volatilità annua.",
                    FieldKind.TEXT,
                    s.number(
                        "volatility",
                        "Annual volatility.",
                        "Volatilità annua.",
                        minimum=0.0,
                        unit="fraction",
                    ),
                ),
                s.matrix(
                    "correlation",
                    "Correlations, one row per block in blocks' order.",
                    "Correlazioni, una riga per blocco nell'ordine di blocks.",
                ),
                _ENGINE,
                _DOF,
                s.number(
                    "inflation",
                    "The constant yearly inflation.",
                    "L'inflazione annua costante.",
                    minimum=-1.0,
                    maximum=1.0,
                    open_minimum=True,
                    open_maximum=True,
                    unit="fraction",
                ),
            ),
        },
    ),
)
"""The ``methods`` table, shared with ``model_check_panel``."""

SCHEMA = KindSchema(
    inputs=b.input_specs(),
    parameters=(
        b.BLOCKS_FIELD,
        b.CURRENCY_FIELD,
        b.EURO_BEFORE_1999_FIELD,
        b.START_FIELD,
        b.END_FIELD,
        b.OWN_SERIES_SPLICED_FIELD,
        s.boolean(
            "real",
            "Check real outcomes (the currency's price index, or a JST country's CPI) rather "
            "than nominal ones.",
            "Verifica esiti reali (l'indice dei prezzi della valuta, o l'inflazione JST del "
            "paese) invece che nominali.",
        ),
        s.mapping(
            "weights",
            "The weight of each block in the portfolio checked, adding up to 1; long only.",
            "Il peso di ogni blocco nel portafoglio verificato, con somma 1; solo posizioni "
            "lunghe.",
            FieldKind.TEXT,
            s.number("weight", "Weight of the block.", "Peso del blocco.", unit="fraction"),
        ),
        METHODS,
        s.integer(
            "window_years",
            "Calibration window in years (rolling), or the shortest window (expanding).",
            "Finestra di calibrazione in anni (mobile), o la più corta (espansiva).",
            minimum=1,
            unit="years",
        ),
        s.boolean(
            "expanding",
            "Optional: an expanding window from the first period instead of a rolling one.",
            "Facoltativo: una finestra espansiva dal primo periodo invece che mobile.",
            required=False,
        ),
        s.listing(
            "horizons_years",
            "Horizons to check, in whole years.",
            "Orizzonti da verificare, in anni interi.",
            s.integer("years", "A horizon in years.", "Un orizzonte in anni.", minimum=1),
        ),
        s.integer(
            "origin_every",
            "Periods between two origins.",
            "Periodi tra due origini.",
            minimum=1,
            unit="periods",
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
    ),
)

KIND = ExperimentKind(
    name=_NAME,
    description=(
        "The future lab's methods checked against history: PIT, band coverage and CRPS at "
        "every origin, tests on non-overlapping origins"
    ),
    inputs=(),
    needs_seed=True,
    parameters=(
        "blocks",
        "currency",
        "real",
        "weights",
        "methods",
        "window_years",
        "horizons_years",
        "origin_every",
        "bands",
        "paths",
    ),
    parse=_parse,
    run=_run,
    optional_inputs=tuple(b.INPUTS),
    optional_parameters=("expanding", "own_series", "euro_before_1999", "start", "end"),
    input_groups=b.GROUPS,
    check_inputs=_check_inputs,
    schema=SCHEMA,
)

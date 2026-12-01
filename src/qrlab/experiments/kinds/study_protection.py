"""Experiment kind ``study_protection``: study 5, what protection would have cost.

Design note ``docs/design/17.7-study-5-protection.md`` (pre-registered, approved 2026-12-01).
Inputs: ``kf_europe`` (Ken French ``Europe_3_Factors`` zip), ``ecb_fx``, ``eonia``, ``estr`` and
``hicp``. The equities are the block ``europe_equity`` in euros; the options' rate is the euro
cash block's return in the month just ended. The sleeves are 17.7b's
(:mod:`qrlab.experiments.kinds._protection`, the same code as ``history_lab``'s): a put, and a
zero-cost collar, rolled on the equities, priced at a ratio times the trailing realised
volatility with a skew and a spread. Every series starts at the first roll, the first month end
with the volatility's window and a cash return before it, and the tests use whole roll periods
(:mod:`qrlab.studies.protection`). Everything is one history, tagged ``descriptive``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from qrlab.blocks import block_returns, needed_datasets
from qrlab.core.errors import ValidationError
from qrlab.derivatives.protection import Sleeve, Strategy
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds import _protection as pr
from qrlab.experiments.kinds._params import day, number, table, whole
from qrlab.experiments.kinds._studies import describe
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.runner import configurations_tried
from qrlab.experiments.schema import KindSchema
from qrlab.reporting.html import render_html
from qrlab.studies.protection import (
    MONTHS_PER_YEAR,
    SERIES,
    break_even,
    hypothesis_tests,
    max_drawdown,
    paired_quarters,
    sharpe_ratio,
)
from qrlab.studies.protection_report import build_protection_report

__all__ = ["BLOCK", "INPUTS", "KIND", "SCHEMA"]

BLOCK = "europe_equity"
INPUTS: Mapping[str, str] = {
    "kf_europe": "Europe_3_Factors",
    "ecb_fx": "eurofxref-hist",
    "eonia": "eonia",
    "estr": "estr",
    "hicp": "hicp_euro_area",
}
"""Input name -> dataset."""

_PARAMETERS = (
    "end",
    "put_strike",
    "roll_every",
    "window",
    "ratio",
    "skew",
    "spread_points",
    "grid",
    "break_even",
    "n_resamples",
    "mean_block_length",
    "alpha",
)
_GRID = ("ratios", "skews", "spreads", "put_strikes", "rolls", "call_strikes")
_STRATEGIES = ("put", "collar")  # the collar of the hypotheses is the zero-cost one


@dataclass(frozen=True)
class _Parameters:
    end: date
    put_strike: float
    roll_every: int
    window: int
    ratio: float
    skew: float
    spread_points: float
    grid: Mapping[str, tuple[float, ...]]
    low: float
    high: float
    tolerance: float
    n_resamples: int
    mean_block_length: float
    alpha: float


def _numbers(parent: Mapping[str, object], key: str) -> tuple[float, ...]:
    values = parent[key]
    if not isinstance(values, list) or not values:
        raise ValidationError(f"grid.{key} must be a non-empty list of numbers")
    return tuple(number({key: v}, key) for v in values)


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(parameters, required=set(_PARAMETERS), optional=set(), where="[parameters]")
    put_strike = number(parameters, "put_strike")
    ratio = number(parameters, "ratio")
    for name, value in (("put_strike", put_strike), ("ratio", ratio)):
        if value <= 0:
            raise ValidationError(f"{name} must be above 0")
    skew, spread = number(parameters, "skew"), number(parameters, "spread_points")
    if skew < 0 or spread < 0:
        raise ValidationError("skew and spread_points must be at least 0")
    grid = table(parameters, "grid", required=set(_GRID), optional=set())
    rolls = _numbers(grid, "rolls")
    if any(r != int(r) or r < 1 for r in rolls):
        raise ValidationError("grid.rolls must be whole months of at least 1")
    search = table(parameters, "break_even", required={"low", "high", "tolerance"}, optional=set())
    low, high = number(search, "low"), number(search, "high")
    if not 0 < low < high:
        raise ValidationError("break_even needs 0 < low < high")
    tolerance = number(search, "tolerance")
    if tolerance <= 0:
        raise ValidationError("break_even.tolerance must be above 0")
    alpha = number(parameters, "alpha")
    if not 0 < alpha < 1:
        raise ValidationError("alpha must be strictly between 0 and 1")
    block_length = number(parameters, "mean_block_length")
    if block_length < 1:
        raise ValidationError("mean_block_length must be at least 1 (roll periods)")
    return _Parameters(
        end=day(parameters, "end"),
        put_strike=put_strike,
        roll_every=whole(parameters, "roll_every", minimum=1),
        window=whole(parameters, "window", minimum=2),
        ratio=ratio,
        skew=skew,
        spread_points=spread,
        grid={key: _numbers(grid, key) for key in _GRID},
        low=low,
        high=high,
        tolerance=tolerance,
        n_resamples=whole(parameters, "n_resamples", minimum=99),
        mean_block_length=block_length,
        alpha=alpha,
    )


@dataclass(frozen=True)
class _History:
    """The equities, the cash and the dates from the first roll; the sleeves' inputs."""

    returns: np.ndarray  # the equities' monthly returns, all months
    real: np.ndarray  # the same in real terms (NaN where the HICP has no month)
    cash_dates: np.ndarray  # the cash return of the month ending at each date (n + 1)
    labels: tuple[str, ...]  # the n + 1 month ends
    first: int  # the first roll's date
    used: int  # the months from the first roll that the tests use (whole roll periods)


def _spec(p: _Parameters, *, strategy: Strategy, ratio: float) -> pr.SleeveSpec:
    return pr.SleeveSpec("sleeve", BLOCK, strategy, "realised", ratio, p.window, None)


def _strategy(p: _Parameters, kind: str, **changes: object) -> Strategy:
    base = Strategy(
        "put" if kind == "put" else "collar",
        p.put_strike,
        None if kind == "put" else "zero_cost",
        p.roll_every,
        p.skew,
        p.spread_points / 100.0,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def _sleeve(h: _History, spec: pr.SleeveSpec) -> Sleeve:
    rates, vol = pr.history_inputs(spec, h.returns, h.cash_dates)
    return pr.sleeve(spec, h.returns[h.first :], rates[h.first :], vol[h.first :])


def _history(context: RunContext, p: _Parameters) -> tuple[_History, list[str]]:
    needed = needed_datasets((BLOCK, pr.CASH), currency="EUR", real=True)
    datasets = {d: b.load(context.inputs[b.INPUT_OF[d]], d) for d in needed}
    facts = [describe(d.provenance) for d in datasets.values()]
    nominal = block_returns((BLOCK, pr.CASH), datasets, currency="EUR", real=False, end=p.end)
    frame = nominal.returns
    real = block_returns((BLOCK,), datasets, currency="EUR", real=True, end=p.end).returns
    months = pd.DatetimeIndex(frame.index)
    dates = pd.DatetimeIndex([months[0] - pd.offsets.MonthEnd(1), *months])
    cash = frame[pr.CASH].reindex(dates).to_numpy(dtype=np.float64)
    returns = frame[BLOCK].to_numpy(dtype=np.float64)
    spec = _spec(p, strategy=_strategy(p, "put"), ratio=p.ratio)
    rates, vol = pr.history_inputs(spec, returns, cash)
    first = pr.first_date([(rates, vol)], len(returns) + 1)
    used = (len(returns) - first) // p.roll_every * p.roll_every
    if used < 2 * p.roll_every:
        raise ValidationError(
            f"the data give {len(returns) - first} months after the first roll: the tests need "
            "at least two whole roll periods"
        )
    labels = tuple(f"{d:%Y-%m-%d}" for d in dates)
    real_values = real[BLOCK].reindex(months).to_numpy(dtype=np.float64)
    return _History(returns, real_values, cash, labels, first, used), facts


def _series(h: _History, put: Sleeve, collar: Sleeve) -> dict[str, np.ndarray]:
    stop = h.first + h.used
    return {
        "unprotected": h.returns[h.first : stop],
        "put": put.returns[: h.used],
        "collar": collar.returns[: h.used],
        "cash": h.cash_dates[h.first + 1 : stop + 1],
    }


def _annualised(monthly: np.ndarray) -> float:
    return float(np.prod(1.0 + monthly) ** (MONTHS_PER_YEAR / len(monthly)) - 1.0)


def _measures(h: _History, series: Mapping[str, np.ndarray]) -> pd.DataFrame:
    stop = h.first + h.used
    nominal = h.returns[h.first : stop]
    real = h.real[h.first : stop]
    rows = {}
    for name in SERIES[:3]:
        values = series[name]
        # real terms deflate a sleeve like its block: (1 + r) (1 + real block) / (1 + block)
        deflated = (1.0 + values) * (1.0 + real) / (1.0 + nominal) - 1.0
        known = np.isfinite(deflated)
        rows[name] = {
            "annualised_return": _annualised(values),
            "annualised_volatility": float(np.std(values, ddof=1) * math.sqrt(MONTHS_PER_YEAR)),
            "sharpe": float(sharpe_ratio(values, series["cash"])),
            "max_drawdown": float(max_drawdown(values)),
            "real_annualised_return": _annualised(deflated[known]) if known.any() else math.nan,
            "real_max_drawdown": float(max_drawdown(deflated[known])) if known.any() else math.nan,
            "real_months": int(known.sum()),
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "series"
    return frame


def _differences(base: Mapping[str, np.ndarray], values: np.ndarray) -> dict[str, float]:
    u, cash = base["unprotected"], base["cash"]
    return {
        "return_difference": _annualised(values) - _annualised(u),
        "volatility_ratio": float(np.std(values, ddof=1) / np.std(u, ddof=1)),
        "sharpe_difference": float(sharpe_ratio(values, cash) - sharpe_ratio(u, cash)),
        "drawdown_difference": float(max_drawdown(values) - max_drawdown(u)),
    }


def _sensitivity(h: _History, p: _Parameters, base: Mapping[str, np.ndarray]) -> pd.DataFrame:
    # (change, value, strategy, changes to the strategy, ratio): one choice changed at a time
    variants: list[tuple[str, float, str, dict[str, object], float]] = []
    for kind in _STRATEGIES:
        variants += [("ratio", r, kind, {}, r) for r in p.grid["ratios"]]
        variants += [("skew", k, kind, {"skew": k}, p.ratio) for k in p.grid["skews"]]
        variants += [
            ("spread_points", v, kind, {"spread": v / 100.0}, p.ratio) for v in p.grid["spreads"]
        ]
    variants += [
        ("put_strike", k, "put", {"put_strike": k}, p.ratio) for k in p.grid["put_strikes"]
    ]
    variants += [("roll_every", r, "put", {"roll_every": int(r)}, p.ratio) for r in p.grid["rolls"]]
    variants += [
        ("call_strike", k, "collar", {"call_strike": k}, p.ratio) for k in p.grid["call_strikes"]
    ]
    rows = []
    for change, value, kind, changes, ratio in variants:
        row: dict[str, object] = {"change": change, "value": value, "strategy": kind}
        try:  # a variant the library refuses (a call below the put, no zero-cost collar)
            strategy = _strategy(p, kind, **changes)
            sleeve = _sleeve(h, _spec(p, strategy=strategy, ratio=ratio))
        except ValidationError as exc:
            row.update({"applicable": False, "note": str(exc)})
        else:
            row.update({"applicable": True, "note": ""})
            row.update(_differences(base, sleeve.returns[: h.used]))
        rows.append(row)
    columns = [
        "change",
        "value",
        "strategy",
        "applicable",
        "return_difference",
        "volatility_ratio",
        "sharpe_difference",
        "drawdown_difference",
        "note",
    ]
    return pd.DataFrame(rows).reindex(columns=columns)


def _break_even(h: _History, p: _Parameters, base: Mapping[str, np.ndarray]) -> pd.DataFrame:
    quarters = p.roll_every

    def difference(ratio: float) -> float:
        sleeve = _sleeve(h, _spec(p, strategy=_strategy(p, "put"), ratio=ratio))
        put = sleeve.returns[: h.used].reshape(-1, quarters)
        unprotected = base["unprotected"].reshape(-1, quarters)
        gap = np.prod(1.0 + put, axis=1) - np.prod(1.0 + unprotected, axis=1)
        return float(gap.mean())

    try:
        found = break_even(difference, low=p.low, high=p.high, tolerance=p.tolerance)
        note = "above this ratio the put cost return on average; below it, it paid"
    except ValidationError as exc:
        found, note = math.nan, str(exc)
    frame = pd.DataFrame(
        [{"strategy": "put", "low": p.low, "high": p.high, "ratio": found, "note": note}]
    )
    return frame.set_index("strategy")


def _rolls(h: _History, put: Sleeve, collar: Sleeve) -> pd.DataFrame:
    labels = h.labels[h.first :]
    frame = pd.concat(
        [pr.rolls_frame("put", put, labels), pr.rolls_frame("collar", collar, labels)],
        ignore_index=True,
    )
    frame.index = pd.RangeIndex(1, len(frame) + 1, name="roll")
    return frame


def _path(h: _History, series: Mapping[str, np.ndarray]) -> pd.DataFrame:
    dates = h.labels[h.first : h.first + h.used + 1]
    values = {name: np.concatenate([[1.0], np.cumprod(1.0 + series[name])]) for name in SERIES}
    frame = pd.DataFrame(values, index=pd.Index(dates, name="date"))
    return frame


def _run(context: RunContext) -> ExperimentOutput:
    p: _Parameters = context.parameters  # type: ignore[assignment]
    h, facts = _history(context, p)
    put = _sleeve(h, _spec(p, strategy=_strategy(p, "put"), ratio=p.ratio))
    collar = _sleeve(h, _spec(p, strategy=_strategy(p, "collar"), ratio=p.ratio))
    series = _series(h, put, collar)
    sample = paired_quarters(series, months=p.roll_every)
    tests = hypothesis_tests(
        sample,
        mean_block_length=p.mean_block_length,
        n_resamples=p.n_resamples,
        rng=np.random.default_rng(context.seed),
        alpha=p.alpha,
    )
    per_year = MONTHS_PER_YEAR / p.roll_every
    estimates = tests["estimate"].to_numpy(dtype=np.float64)
    tests["per_year"] = [
        e * per_year if k in ("H1", "H5") else math.nan
        for k, e in zip(tests.index, estimates, strict=True)
    ]
    measures = _measures(h, series)
    sensitivity = _sensitivity(h, p, series)
    search = _break_even(h, p, series)
    config = context.config
    tried = configurations_tried(config.output_dir.parent, config.name, including=config.hash)
    first_roll, last = h.labels[h.first], h.labels[h.first + h.used]
    returns = measures["annualised_return"].to_numpy(dtype=np.float64)  # unprotected, put, collar
    falls = measures["max_drawdown"].to_numpy(dtype=np.float64)
    given_up, avoided = float(returns[0] - returns[1]), float(falls[1] - falls[0])
    report = build_protection_report(
        title=f"Study 5: what protection would have cost ({config.name})",
        hypothesis=config.hypothesis,
        facts=[
            (
                "Sample",
                f"first roll {first_roll}, last month {last} ({h.used} months, "
                f"{h.used // p.roll_every} roll periods)",
            ),
            (
                "Main specification",
                f"put at {p.put_strike:.0%} and a zero-cost collar, rolled every {p.roll_every} "
                f"months; {p.ratio:g} times the {p.window}-month realised volatility; skew "
                f"{p.skew:g}; spread {p.spread_points:g} volatility points; the euro cash rate",
            ),
            (
                "Tests",
                f"stationary bootstrap of roll periods, mean block "
                f"{p.mean_block_length:g}, {p.n_resamples} resamples, Holm at "
                f"{p.alpha:.0%}",
            ),
            ("Configurations tried", str(tried)),
            *(("Data", line) for line in facts),
        ],
        tests=tests,
        measures=measures,
        sensitivity=sensitivity,
        break_even=search,
    )
    scalars: dict[str, Tagged] = {
        "configurations_tried": Tagged(float(tried), "descriptive"),
        "months": Tagged(float(h.used), "descriptive"),
        "roll_periods": Tagged(float(h.used // p.roll_every), "descriptive"),
        "protection_first_roll": Tagged(first_roll, "descriptive"),
        "break_even_ratio": Tagged(float(search["ratio"].to_numpy()[0]), "descriptive"),
        "drawdown_avoided_per_return_given_up": Tagged(
            avoided / given_up if given_up != 0 else math.nan, "descriptive"
        ),
    }
    for key, supported in tests["supported"].items():
        scalars[f"{key}_main_supported"] = Tagged(float(bool(supported)), "descriptive")
    return ExperimentOutput(
        tables={
            "hypotheses": Tagged(tests, "descriptive"),
            "measures": Tagged(measures, "descriptive"),
            "path": Tagged(_path(h, series), "descriptive"),
            "rolls": Tagged(_rolls(h, put, collar), "descriptive"),
            "sensitivity": Tagged(sensitivity, "descriptive"),
            "break_even": Tagged(search, "descriptive"),
        },
        scalars=scalars,
        report_html=render_html(report),
        notice=pr.notice(history=True),
    )


SCHEMA = KindSchema(
    inputs=(
        s.file(
            "kf_europe",
            "Ken French Europe three-factor file, monthly, the zip as downloaded.",
            "Ken French file dei tre fattori europei, mensile, lo zip così come scaricato.",
        ),
        s.file(
            "ecb_fx",
            "ECB euro reference exchange rates (eurofxref-hist.zip), as downloaded.",
            "Tassi di cambio di riferimento dell'euro della BCE (eurofxref-hist.zip), così "
            "come scaricato.",
        ),
        s.file(
            "eonia",
            "ECB EONIA, daily (Data Portal CSV), as downloaded.",
            "EONIA della BCE, giornaliero (CSV del Data Portal), così come scaricato.",
        ),
        s.file(
            "estr",
            "ECB euro short-term rate (€STR), daily (Data Portal CSV), as downloaded.",
            "Tasso a breve termine dell'euro della BCE (€STR), giornaliero (CSV del Data "
            "Portal), così come scaricato.",
        ),
        s.file(
            "hicp",
            "Euro-area HICP, monthly index (Data Portal CSV), as downloaded.",
            "HICP dell'area euro, indice mensile (CSV del Data Portal), così come scaricato.",
        ),
    ),
    parameters=(
        s.day(
            "end",
            "Last day of the history; months after it are not used.",
            "Ultimo giorno della storia; i mesi successivi non sono usati.",
        ),
        s.number(
            "put_strike",
            "The put's strike, a share of the value at the roll.",
            "Lo strike della put, una quota del valore al rinnovo.",
            minimum=0.0,
            open_minimum=True,
            unit="fraction",
        ),
        s.integer(
            "roll_every",
            "Months between rolls, also the options' term and the tests' unit.",
            "Mesi tra i rinnovi, anche la scadenza delle opzioni e l'unità dei test.",
            minimum=1,
            unit="months",
        ),
        s.integer(
            "window",
            "Months of the trailing realised volatility.",
            "Mesi della volatilità realizzata passata.",
            minimum=2,
            unit="months",
        ),
        s.number(
            "ratio",
            "The at-the-money volatility over the realised one.",
            "La volatilità at-the-money sulla realizzata.",
            minimum=0.0,
            open_minimum=True,
        ),
        s.number(
            "skew",
            "The smile's slope: sigma(K) = sigma_atm - skew ln(K/F).",
            "La pendenza dello smile: sigma(K) = sigma_atm - skew ln(K/F).",
            minimum=0.0,
        ),
        s.number(
            "spread_points",
            "The bid-ask width in volatility points.",
            "L'ampiezza denaro-lettera in punti di volatilità.",
            minimum=0.0,
            unit="volatility points",
        ),
        s.table(
            "grid",
            "The descriptive grid: each list changes one choice of the main specification.",
            "La griglia descrittiva: ogni lista cambia una scelta della specifica principale.",
            tuple(
                s.listing(
                    key,
                    f"Values of {key}.",
                    f"Valori di {key}.",
                    s.number("value", "A value.", "Un valore."),
                )
                for key in _GRID
            ),
        ),
        s.table(
            "break_even",
            "The search for the ratio at which the put cost nothing on average.",
            "La ricerca del rapporto a cui la put non è costata nulla in media.",
            (
                s.number(
                    "low",
                    "Lowest ratio searched.",
                    "Rapporto minimo cercato.",
                    minimum=0.0,
                    open_minimum=True,
                ),
                s.number(
                    "high",
                    "Highest ratio searched.",
                    "Rapporto massimo cercato.",
                    minimum=0.0,
                    open_minimum=True,
                ),
                s.number(
                    "tolerance",
                    "How close to the root the search stops.",
                    "Quanto vicino alla radice si ferma la ricerca.",
                    minimum=0.0,
                    open_minimum=True,
                ),
            ),
        ),
        s.integer("n_resamples", "Bootstrap resamples.", "Ricampionamenti bootstrap.", minimum=99),
        s.number(
            "mean_block_length",
            "Mean block of the stationary bootstrap, in roll periods.",
            "Blocco medio del bootstrap stazionario, in periodi di rinnovo.",
            minimum=1.0,
        ),
        s.number(
            "alpha",
            "Family-wise level of the five tests (Holm).",
            "Livello complessivo dei cinque test (Holm).",
            minimum=0.0,
            maximum=1.0,
            open_minimum=True,
            open_maximum=True,
            unit="fraction",
        ),
    ),
)

KIND = ExperimentKind(
    name="study_protection",
    description="Study 5: what protective puts and collars on European equities would have cost",
    inputs=tuple(INPUTS),
    needs_seed=True,
    parameters=_PARAMETERS,
    parse=_parse,
    run=_run,
    schema=SCHEMA,
)

"""``vol_surface``'s stochastic local volatility: the contracts at stated mixing weights (21.6).

Private to :mod:`qrlab.experiments.kinds.vol_surface`, which describes the tables. The model is
:mod:`qrlab.derivatives.stochastic_local`'s; here are the settings, the guard and the rows. A
weight whose model misses the surface by more than the stated limit gives no value: its contracts
show the reason.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    MIN_PARTICLES,
    MIN_PATHS,
    HestonParameters,
    Leverage,
    LeverageOption,
    LeverageValue,
    LocalVolatility,
    RepricingError,
    calibrate_leverage,
    leverage_times,
    leverage_values,
    mixed_parameters,
    repricing_errors,
    repricing_options,
    within_limit,
)
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import number, table, whole
from qrlab.experiments.schema import Field

__all__ = ["FIELD", "NOTICE", "Mixing", "MixingContract", "Settings", "parse", "run"]

NOTICE = (
    "Stochastic local volatility is Heston, its volatility of variance times the mixing weight, "
    "multiplied by a leverage function found by particles so that the surface is repriced. Each "
    "weight's error on the surface's own options is measured on new paths, and above the stated "
    "limit it gives no value. The surface does not say which weight is right: read the range, not "
    "one number. The standard errors are the paths' alone, without the leverage's own noise."
)
_CALIBRATION, _PATHS = 4, 5  # the seeds' second number, after the other parts of the run


@dataclass(frozen=True)
class Settings:
    """The table ``[parameters.stochastic_local]``."""

    mixing: tuple[float, ...]
    particles: int
    paths: int
    steps_per_year: int
    steps_between_expiries: int
    largest_error: float  # volatility points


@dataclass(frozen=True)
class MixingContract:
    """One contract: what to value, or why it cannot be."""

    name: str
    option: LeverageOption | None
    reason: str


@dataclass(frozen=True)
class Mixing:
    """The part's tables and scalars."""

    tables: dict[str, pd.DataFrame]
    scalars: dict[str, float]


FIELD: Field = s.table(
    "stochastic_local",
    "Optional, with heston and contracts: the contracts under a model between local volatility and "
    "Heston that still reprices the surface.",
    "Facoltativo, con heston e contratti: i contratti sotto un modello tra volatilità locale e "
    "Heston che riprezza ancora la superficie.",
    (
        s.listing(
            "mixing",
            "How much of Heston's volatility of variance to keep, one model for each weight. 0 is "
            "local volatility, 1 keeps it all.",
            "Quanta volatilità della varianza di Heston tenere, un modello per ogni peso. 0 è la "
            "volatilità locale, 1 la tiene tutta.",
            s.number("weight", "A weight.", "Un peso.", minimum=0.0, maximum=1.0),
        ),
        s.integer(
            "particles",
            "Paths that move together to find the leverage, even.",
            "Percorsi che si muovono insieme per trovare la leva, pari.",
            minimum=MIN_PARTICLES,
            unit="paths",
        ),
        s.integer(
            "paths",
            "New paths for the values, even.",
            "Percorsi nuovi per i valori, pari.",
            minimum=MIN_PATHS,
            unit="paths",
        ),
        s.integer(
            "steps_per_year",
            "Time steps a year.",
            "Passi temporali all'anno.",
            minimum=1,
            unit="steps",
        ),
        s.integer(
            "steps_between_expiries",
            "The fewest time steps between one expiry and the next. The first month needs them.",
            "Il minimo di passi temporali tra una scadenza e la successiva. Servono al primo mese.",
            minimum=2,
            unit="steps",
        ),
        s.number(
            "largest_error",
            "The largest error allowed on the surface's own options, in volatility points. Above "
            "it, that weight gives no value.",
            "L'errore più grande ammesso sulle opzioni della superficie, in punti di volatilità. "
            "Oltre, quel peso non dà valori.",
            minimum=0.0,
            open_minimum=True,
        ),
    ),
    required=False,
)


def parse(parameters: Mapping[str, object]) -> Settings | None:
    """Return the settings, ``None`` without the table; refuse them without Heston or contracts."""
    if "stochastic_local" not in parameters:
        return None
    keys = {"mixing", "particles", "paths", "steps_per_year", "steps_between_expiries",
            "largest_error"}  # fmt: skip
    spec = table(parameters, "stochastic_local", required=keys, optional=set())
    if "heston" not in parameters:
        raise ValidationError(
            "stochastic_local needs [parameters.heston]: its best fit gives the variance"
        )
    if not parameters.get("contracts"):
        raise ValidationError("stochastic_local needs at least one contract to value")
    raw = spec["mixing"]
    if not isinstance(raw, list) or not raw or any(type(v) not in (int, float) for v in raw):
        raise ValidationError("stochastic_local: mixing must be a non-empty list of numbers")
    mixing = tuple(float(v) for v in raw)
    if not all(0.0 <= v <= 1.0 for v in mixing):
        raise ValidationError("stochastic_local: every mixing weight must be between 0 and 1")
    if len(set(mixing)) != len(mixing):
        raise ValidationError("stochastic_local: a mixing weight is given twice")
    limit = number(spec, "largest_error")
    if limit <= 0:
        raise ValidationError("stochastic_local: largest_error must be above zero")
    settings = Settings(tuple(sorted(mixing)), whole(spec, "particles", minimum=MIN_PARTICLES),
                        whole(spec, "paths", minimum=MIN_PATHS),
                        whole(spec, "steps_per_year", minimum=1),
                        whole(spec, "steps_between_expiries", minimum=2), limit)  # fmt: skip
    if settings.particles % 2 or settings.paths % 2:
        raise ValidationError("stochastic_local: particles and paths must be even")
    return settings


@dataclass(frozen=True)
class _Weight:
    """One weight's results, or why it has none."""

    values: tuple[LeverageValue, ...]
    errors: tuple[RepricingError, ...]
    leverage: list[dict[str, object]]
    reason: str


def _leverage_rows(model: LocalVolatility, found: Leverage, weight: float,
                   times: Sequence[tuple[float, str]],
                   grid: Sequence[float]) -> list[dict[str, object]]:  # fmt: skip
    """Return the leverage on the surface's grid, where the particles are and it is defined."""
    rows: list[dict[str, object]] = []
    for t, label in times:
        low, high = found.range_at(t)
        for k in grid:
            strike = model.forward(t) * math.exp(k)
            if not low <= strike <= high:
                continue
            try:
                found_there = float(found.at_time([strike], t)[0])
            except ValidationError:  # local volatility is not defined there: its table says why
                continue
            rows.append({"mixing": weight, "time": t, "expiry": label, "log_moneyness": k,
                         "strike": strike, "leverage": found_there})  # fmt: skip
    return rows


def _miss(errors: Sequence[RepricingError], limit: float, dates: Mapping[float, str]) -> str:
    """Return why the guard refuses, naming the worst option, or nothing when it does not."""
    if within_limit(errors, limit / 100):
        return ""
    unknown = [e for e in errors if math.isnan(e.error)]
    worst = (
        unknown[0] if unknown else max(errors, key=lambda e: abs(e.error) + 2 * e.standard_error)
    )
    where = f"the option at {worst.strike:.6g} expiring on {dates[worst.time]}"
    if unknown:
        return f"the model misses the surface: its value for {where} has no implied volatility"
    size, noise = 100 * abs(worst.error), 100 * worst.standard_error
    if size <= limit:
        return (f"the check cannot tell: the error on {where} is {size:.2f} volatility points, "
                f"within the limit of {limit:g}, but its standard error is {noise:.2f} and with "
                "two of them it is not. Use more paths")  # fmt: skip
    return (f"the model misses the surface by {size:.2f} volatility points on {where} (standard "
            f"error {noise:.2f}), above the limit of {limit:g}")  # fmt: skip


def run(
    settings: Settings,
    model: LocalVolatility,
    parameters: HestonParameters,
    contracts: Sequence[MixingContract],
    *,
    dates: Mapping[float, str],
    times: Sequence[tuple[float, str]],
    grid: Sequence[float],
    prices: pd.DataFrame,
    seed: int,
) -> Mixing:
    """Return the part's tables: each contract at each weight, the guard and the leverage.

    ``dates`` names each expiry's time, ``times`` and ``grid`` are the surface's, and ``prices``
    holds the contracts under the two pure models. Every weight uses the same random numbers, so
    that what differs between them is the model.
    """
    options = [c.option for c in contracts if c.option is not None]
    rows: list[dict[str, object]] = []
    repricing: list[dict[str, object]] = []
    leverage: list[dict[str, object]] = []
    refused, largest = 0, 0.0
    pure = prices.set_index("contract")
    until = max((o.time for o in options), default=0.0)
    for weight in settings.mixing:
        one = (_weight(settings, model, mixed_parameters(parameters, weight), weight, options,
                       [t for t in times if t[0] <= until + 1e-12], grid, dates, seed)
               if options else _Weight((), (), [], ""))  # fmt: skip
        refused += bool(one.reason)
        leverage += one.leverage
        for e in one.errors:
            repricing.append({"mixing": weight, "expiry": dates[e.time], "time": e.time,
                              "strike": e.strike, "deviations": e.deviations,
                              "surface_volatility": e.surface_volatility,
                              "model_volatility": e.model_volatility,
                              "error_points": 100 * e.error,
                              "standard_error_points": 100 * e.standard_error})  # fmt: skip
        known = [100 * abs(e.error) for e in one.errors if not math.isnan(e.error)]
        worst = max(known) if known else math.nan
        largest = max([largest, *known])
        values = iter(one.values)
        for c in contracts:
            found = next(values, None) if c.option is not None else None
            reason = c.reason or one.reason
            shown = found if found is not None and not reason else None
            rows.append({
                "mixing": weight, "contract": c.name,
                "value": math.nan if shown is None else shown.price.value,
                "standard_error": math.nan if shown is None else shown.price.standard_error,
                "bias": math.nan if shown is None else shown.bias.value,
                "local_volatility_value": float(pure["local_volatility_value"].loc[c.name]),
                "heston_value": float(pure["heston_value"].loc[c.name]),
                "largest_error_points": worst, "reason": reason,
            })  # fmt: skip
    tables = {"mixing_prices": pd.DataFrame(rows).set_index("mixing")}
    if repricing:
        tables["repricing"] = pd.DataFrame(repricing)
    if leverage:
        tables["leverage"] = pd.DataFrame(leverage)
    scalars = {"mixing_weights": float(len(settings.mixing)), "mixing_refused": float(refused)}
    if repricing:
        scalars["mixing_largest_error"] = largest
    return Mixing(tables, scalars)


def _weight(settings: Settings, model: LocalVolatility, parameters: HestonParameters,
            weight: float, options: Sequence[LeverageOption],
            times: Sequence[tuple[float, str]], grid: Sequence[float],
            dates: Mapping[float, str], seed: int) -> _Weight:  # fmt: skip
    """Calibrate one weight, value the contracts and the surface's options, and check them."""
    until = max(o.time for o in options)
    guard = repricing_options(model, until)
    try:
        nodes = leverage_times(model, [o.time for o in options],
                               steps_per_year=settings.steps_per_year,
                               steps_between_expiries=settings.steps_between_expiries)  # fmt: skip
        fine, coarse = (calibrate_leverage(model, parameters, times=nodes,
                                           particles=settings.particles,
                                           seed=np.random.SeedSequence([seed, _CALIBRATION]),
                                           halved=halved)
                        for halved in (False, True))  # fmt: skip
        values = leverage_values([*options, *guard], fine=fine, coarse=coarse,
                                 paths=settings.paths,
                                 seed=np.random.SeedSequence([seed, _PATHS]))  # fmt: skip
        rows = _leverage_rows(model, fine, weight, times, grid)
    except ValidationError as exc:
        return _Weight((), (), [], str(exc))
    errors = repricing_errors(model, guard, values[len(options) :])
    return _Weight(values[: len(options)], errors, rows,
                   _miss(errors, settings.largest_error, dates))  # fmt: skip

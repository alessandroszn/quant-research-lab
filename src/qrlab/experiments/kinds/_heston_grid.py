"""Heston on a grid in ``option_pricing`` (design notes 21.1 and 21.2).

With ``model = "heston"``, ``method = "adi"`` and ``[parameters.grid]`` stating
``spot_steps``, ``variance_steps``, ``time_steps`` and ``scheme``, European vanilla and barrier
contracts, and American ones without a barrier, are valued by
:func:`qrlab.derivatives.heston_pde_value`. The run writes:

- ``prices``: each value with its Greeks from the grid, the grid's own error and range;
- ``checks``: each vanilla against COS (17.6), within the measured error; a barrier has no
  second method here, and is marked so beside its measured error;
- ``convergence``: each value at a quarter, half, once and twice the steps, beside COS;
- ``profiles``: the value, the payoff at expiry, delta and gamma across the spot, all from the
  contract's one grid;
- ``exercise_boundary``, with American contracts: the spot at which each is exercised, over
  time, at today's variance and at half and twice it.

**American contracts** are exercised at any time. Each is checked twice: not below its European
value by COS, and, exercised on dates, against least squares on paths
(:mod:`qrlab.experiments.kinds._heston_american`). Those paths need the run's seed.

**The measured error** is 17.2's rule, three times the largest change of the value from a
quarter to twice the steps, plus the change on ranges 1.5 times wider: refining a grid does not
show that it is too short. On 300 random European cases it covered the true error in all.

:func:`second_route` gives the same value and error to a barrier valued on paths (17.6).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    ADI_SCHEMES,
    MIN_HESTON_SPACE_STEPS,
    MIN_HESTON_TIME_STEPS,
    AdiScheme,
    FlatRate,
    HestonLeastSquaresValue,
    HestonParameters,
    HestonPdeValue,
    Market,
    OptionContract,
    OptionType,
    check_heston_pde,
    heston,
    heston_grid,
    heston_pde_value,
    require_plain_barrier,
)
from qrlab.experiments.kinds import _heston_american as american
from qrlab.experiments.kinds._params import choice, table, whole

__all__ = [
    "SECOND_ROUTE",
    "Measured",
    "Settings",
    "check_contract",
    "measured",
    "notice",
    "parse_grid",
    "second_route",
    "tables",
]

_SCALES = (0.25, 0.5, 1.0, 2.0)
"""The convergence table: the chosen grid's steps times these."""
_MARGIN = 3.0
"""The error's multiple of the largest change between those grids (17.2)."""
_FLOOR = 1e-8  # absolute tolerance, times the larger of spot and strike
_NAMES: Mapping[AdiScheme, str] = {
    "douglas": "Douglas",
    "craig_sneyd": "Craig-Sneyd",
    "hundsdorfer_verwer": "Hundsdorfer-Verwer",
}


@dataclass(frozen=True)
class Settings:
    """What ``[parameters.grid]`` states under Heston: every choice explicit."""

    spot_steps: int
    variance_steps: int
    time_steps: int
    scheme: AdiScheme

    def scaled(self, factor: float) -> Settings:
        """Return the grid with its steps scaled, at least the method's fewest."""
        return Settings(max(round(self.spot_steps * factor), MIN_HESTON_SPACE_STEPS),
                        max(round(self.variance_steps * factor), MIN_HESTON_SPACE_STEPS),
                        max(round(self.time_steps * factor), MIN_HESTON_TIME_STEPS),
                        self.scheme)  # fmt: skip


SECOND_ROUTE = Settings(200, 100, 100, "hundsdorfer_verwer")
"""The grid that checks a barrier valued on paths."""


def parse_grid(parameters: Mapping[str, object]) -> Settings:
    """Return ``[parameters.grid]``'s settings for Heston, checked."""
    spec = table(parameters, "grid",
                 required={"spot_steps", "variance_steps", "time_steps", "scheme"},
                 optional=set())  # fmt: skip
    name = choice(spec, "scheme", set(ADI_SCHEMES))
    scheme = next(known for known in ADI_SCHEMES if known == name)
    return Settings(whole(spec, "spot_steps", minimum=MIN_HESTON_SPACE_STEPS),
                    whole(spec, "variance_steps", minimum=MIN_HESTON_SPACE_STEPS),
                    whole(spec, "time_steps", minimum=MIN_HESTON_TIME_STEPS), scheme)  # fmt: skip


def check_contract(name: str, contract: OptionContract, market: Market) -> None:
    """Refuse, naming the contract, what the grid does not value."""
    try:
        check_heston_pde(contract, market)
    except ValidationError as exc:
        raise ValidationError(f"contract {name}: {exc}") from None


@dataclass(frozen=True)
class Measured:
    """A value, the values on the other grids and the error they measure."""

    value: HestonPdeValue
    ladder: tuple[tuple[Settings, float], ...]

    @property
    def error(self) -> float:
        """Three times the largest change between grids, plus the change on wider ranges."""
        prices = [price for _, price in self.ladder]
        change = max(abs(b - a) for a, b in itertools.pairwise(prices))
        return _MARGIN * change + self.value.range_error


def measured(contract: OptionContract, market: Market, parameters: HestonParameters,
             settings: Settings) -> Measured:  # fmt: skip
    """Return a contract's value on ``settings``' grid, with its measured error."""
    value = heston_pde_value(contract, market, parameters, spot_steps=settings.spot_steps,
                             variance_steps=settings.variance_steps,
                             time_steps=settings.time_steps, scheme=settings.scheme)  # fmt: skip
    barrier = require_plain_barrier(contract, "the Heston grid")
    ladder = []
    for factor in _SCALES:
        rung = settings.scaled(factor)
        price = value.grid.price if factor == 1.0 else heston_grid(
            contract.option_type, spot=market.spot, strike=contract.strike, time=value.time,
            rate=value.rate, dividend_yield=value.dividend_yield, parameters=parameters,
            spot_steps=rung.spot_steps, variance_steps=rung.variance_steps,
            time_steps=rung.time_steps, scheme=rung.scheme,
            barrier=None if barrier is None else (barrier.kind, barrier.level),
            exercise=contract.style,
        ).price  # fmt: skip
        ladder.append((rung, price))
    return Measured(value, tuple(ladder))


def second_route(contract: OptionContract, market: Market,
                 parameters: HestonParameters) -> tuple[float, float] | None:  # fmt: skip
    """Return a barrier's value on :data:`SECOND_ROUTE` and its error, or None.

    None where the grid would value another contract: a barrier watched on dates, one with a
    rebate, or a rate that is not flat, which the grid would hold constant.
    """
    if not isinstance(market.rates, FlatRate):
        return None
    try:
        check_heston_pde(contract, market)
    except ValidationError:
        return None
    found = measured(contract, market, parameters, SECOND_ROUTE)
    return found.value.grid.price, found.error


@dataclass(frozen=True)
class _American:
    """What a run adds for an American contract: its European value and the two on dates."""

    european: float
    dated: american.Dated
    paths: HestonLeastSquaresValue


def _american(contracts: Sequence[tuple[str, OptionContract]], market: Market,
              parameters: HestonParameters, settings: Settings,
              seed: int | None) -> dict[str, _American]:  # fmt: skip
    out = {}
    for name, contract in contracts:
        if not american.is_american(contract):
            continue
        assert seed is not None  # the runner requires it (seed_needed)
        dated = american.on_dates(contract, market, parameters,
                                  dates=american.CHECK_PATHS.exercise_dates,
                                  spot_steps=settings.spot_steps,
                                  variance_steps=settings.variance_steps,
                                  time_steps=settings.time_steps,
                                  scheme=settings.scheme)  # fmt: skip
        out[name] = _American(
            american.european_price(contract, market, parameters), dated,
            american.on_paths(name, contract, market, parameters, american.CHECK_PATHS, seed),
        )  # fmt: skip
    return out


def _prices(contracts: Sequence[tuple[str, OptionContract]], found: Mapping[str, Measured],
            early: Mapping[str, _American]) -> pd.DataFrame:  # fmt: skip
    rows: dict[str, dict[str, object]] = {}
    for name, contract in contracts:
        grid, barrier = found[name].value.grid, require_plain_barrier(contract, "the Heston grid")
        rows[name] = {
            "type": contract.option_type.value,
            "barrier": "" if barrier is None else barrier.kind.value,
            "barrier_level": math.nan if barrier is None else barrier.level,
            "strike": contract.strike, "expiry": contract.expiry.isoformat(),
            "years": found[name].value.time, "price": grid.price, "delta": grid.delta,
            "gamma": grid.gamma, "theta": grid.theta, "d_v0": grid.d_v0,
            "grid_error": found[name].error, "wider_grid": found[name].value.range_error,
            "adi_scheme": grid.scheme, "spot_steps": grid.spot_steps,
            "variance_steps": grid.variance_steps, "time_steps": grid.time_steps,
            "low_spot": grid.low_spot, "high_spot": grid.high_spot,
            "highest_variance": grid.highest_variance, "one_sided_rows": grid.one_sided_rows,
        }  # fmt: skip
        if early:  # the columns of a run with American contracts (21.2)
            extra = early.get(name)
            rows[name] |= {
                "style": contract.style.value,
                "european": math.nan if extra is None else extra.european,
                "on_dates": math.nan if extra is None else extra.dated.value.grid.price,
                "low_estimate": math.nan if extra is None else extra.paths.low.value,
                "low_standard_error": math.nan if extra is None
                else extra.paths.low.standard_error,
                "high_estimate": math.nan if extra is None else extra.paths.high.value,
                "high_standard_error": math.nan if extra is None
                else extra.paths.high.standard_error,
            }  # fmt: skip
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame


def _checks(contracts: Sequence[tuple[str, OptionContract]], market: Market,
            found: Mapping[str, Measured], references: Mapping[str, float],
            early: Mapping[str, _American]) -> pd.DataFrame:  # fmt: skip
    rows: list[dict[str, object]] = []
    for name, contract in contracts:
        price = found[name].value.grid.price
        tolerance = found[name].error + _FLOOR * max(market.spot, contract.strike)
        if name in early:
            extra = early[name]
            gap = price - extra.european
            rows.append({"check": "not below the european", "contract": name, "value": price,
                         "second_route": extra.european, "difference": gap,
                         "tolerance": tolerance, "passed": bool(gap >= -tolerance),
                         "note": "the European option by COS: the right to exercise early is "
                                 "never worth less than nothing, so only a value below it by "
                                 "more than the tolerance fails"})  # fmt: skip
            rows.append(american.check_row("grid on dates against paths", name, extra.paths,
                                           extra.dated, grid_first=True))  # fmt: skip
        elif name in references:
            gap = price - references[name]
            rows.append({"check": "grid against cos", "contract": name, "value": price,
                         "second_route": references[name], "difference": gap,
                         "tolerance": tolerance, "passed": bool(abs(gap) <= tolerance),
                         "note": "COS, from the characteristic function"})  # fmt: skip
        else:
            rows.append({"check": "grid against cos", "contract": name, "value": price,
                         "second_route": math.nan, "difference": math.nan,
                         "tolerance": tolerance, "passed": None,
                         "note": "not checked by a second method: a barrier has no closed form "
                                 "under Heston; the tolerance is the grid's measured "
                                 "error"})  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.index = pd.Index([f"{r['check']}: {r['contract']}" for r in rows], name="id")
    return frame


def _convergence(contracts: Sequence[tuple[str, OptionContract]], found: Mapping[str, Measured],
                 references: Mapping[str, float]) -> pd.DataFrame:  # fmt: skip
    rows = []
    for name, _ in contracts:
        reference = references.get(name, math.nan)
        for rung, price in found[name].ladder:
            rows.append({"steps": rung.spot_steps, "contract": name,
                         "variance_steps": rung.variance_steps, "time_steps": rung.time_steps,
                         "value": price, "reference": reference,
                         "difference": price - reference})  # fmt: skip
    return pd.DataFrame(rows).set_index("steps")


def _profiles(contracts: Sequence[tuple[str, OptionContract]], market: Market,
              found: Mapping[str, Measured], points: int) -> pd.DataFrame:  # fmt: skip
    spots = np.linspace(0.5 * market.spot, 1.5 * market.spot, points)
    rows = []
    for name, contract in contracts:
        values, deltas, gammas = found[name].value.grid.at(spots)
        sign = 1.0 if contract.option_type is OptionType.CALL else -1.0
        for spot, value, delta, gamma in zip(spots, values, deltas, gammas, strict=True):
            rows.append({"spot": float(spot), "contract": name, "value": float(value),
                         "payoff_at_expiry": max(sign * (float(spot) - contract.strike), 0.0),
                         "delta": float(delta), "gamma": float(gamma)})  # fmt: skip
    return pd.DataFrame(rows).set_index("spot")


def tables(contracts: Sequence[tuple[str, OptionContract]], market: Market,
           parameters: HestonParameters, settings: Settings, points: int,
           seed: int | None) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Return ``prices``, ``checks``, ``convergence`` and ``profiles`` on the grid.

    American contracts add ``exercise_boundary`` and need ``seed``, for the paths that check them.
    """
    found = {name: measured(contract, market, parameters, settings)
             for name, contract in contracts}  # fmt: skip
    references = {name: heston(contract, market, parameters).price
                  for name, contract in contracts
                  if contract.barrier is None and not american.is_american(contract)}  # fmt: skip
    early = _american(contracts, market, parameters, settings, seed)
    out = {
        "prices": _prices(contracts, found, early),
        "checks": _checks(contracts, market, found, references, early),
        "convergence": _convergence(contracts, found, references),
        "profiles": _profiles(contracts, market, found, points),
    }
    boundary = american.boundary_table({name: found[name].value for name in early})
    if boundary is not None:
        out["exercise_boundary"] = boundary
    return out


def notice(settings: Settings, contracts: Sequence[tuple[str, OptionContract]],
           checked: int) -> str:  # fmt: skip
    """Return the run's sentences on the grid (the caller adds the model's and the general)."""
    count = f"{checked} check" if checked == 1 else f"{checked} checks"
    text = (f"Values on a grid of {settings.spot_steps} spot, {settings.variance_steps} variance "
            f"and {settings.time_steps} time steps by the {_NAMES[settings.scheme]} scheme; each "
            "has a measured error, three times the largest change of the value from a quarter to "
            "twice the steps plus the change on a wider grid.")  # fmt: skip
    if all(american.is_american(contract) for _, contract in contracts):
        text += f" {count} here."
    else:
        text += f" Each vanilla is checked against COS within that error; {count} here."
    if american.any_american(contracts):
        p = american.CHECK_PATHS
        text += (" American options are exercised at any time. Each is checked to be worth no "
                 f"less than the European one by COS; and, exercised on {p.exercise_dates} equal "
                 "dates, against the low and the high estimate of least squares on "
                 f"{p.paths:,} paths of {p.exercise_dates * p.steps_per_date} steps, "
                 f"{p.outer_paths} outer and {p.inner_paths} inner ones. That range is about "
                 "1 % of the value wide: it finds gross errors, not small ones.")  # fmt: skip
    if any(contract.barrier is not None for _, contract in contracts):
        text += (" Barriers are watched continuously, with no rebate and the rate held at its "
                 "value at expiry; no second method checks them in this run.")  # fmt: skip
    return text

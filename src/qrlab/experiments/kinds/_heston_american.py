"""American options under Heston in ``option_pricing``: the grid and the paths (note 21.2).

An American contract has two methods here that share nothing but the model: the grid
(:func:`qrlab.derivatives.heston_pde_value`) and least squares on paths
(:func:`qrlab.derivatives.heston_least_squares`), whose low and high estimates bound the value of
the option **exercised on equal dates**, none today. A comparison therefore takes the grid with
the same dates, not the value exercised at any time.

- With ``method = "adi"`` the paths are the check, on :data:`CHECK_PATHS`' fixed settings.
- With ``method = "monte_carlo"`` they are the value, on the run's own settings
  (``[parameters.monte_carlo.american]``), and the grid is the check.

The check passes when the grid's value lies between the low and the high estimate, each moved out
by its 99.99 % band and by the grid's error. That range is about 1 % of the value wide, so the
check finds gross errors, not small ones.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import pandas as pd

from qrlab.derivatives import (
    MIN_HESTON_SPACE_STEPS,
    AdiScheme,
    ExerciseStyle,
    HestonLeastSquaresValue,
    HestonParameters,
    HestonPdeValue,
    Market,
    OptionContract,
    Scheme,
    contract_seed,
    heston,
    heston_least_squares,
    heston_pde_value,
)

__all__ = [
    "CHECK_LEVEL",
    "CHECK_PATHS",
    "STEPS_PER_DATE",
    "Dated",
    "Paths",
    "any_american",
    "boundary_table",
    "check_row",
    "european_price",
    "is_american",
    "on_dates",
    "on_paths",
]

CHECK_LEVEL = 0.9999
"""The level of the band around the low and the high estimate."""
STEPS_PER_DATE = 8
"""The grid that is compared with paths takes at least this many time steps between dates."""
_MARGIN = 3.0  # the error's multiple of the change between grids, as in 17.2 and 21.1


@dataclass(frozen=True)
class Paths:
    """The settings of least squares on paths."""

    exercise_dates: int
    steps_per_date: int
    paths: int
    outer_paths: int
    inner_paths: int
    scheme: Scheme
    antithetic: bool
    control_variate: bool


CHECK_PATHS = Paths(25, 2, 2**16, 500, 200, "qe_m", True, True)
"""The paths that check a grid's American value (section D of the note)."""


@dataclass(frozen=True)
class Dated:
    """The grid's value exercised on dates, and its error."""

    value: HestonPdeValue
    error: float


def is_american(contract: OptionContract) -> bool:
    """Return whether the contract may be exercised before expiry."""
    return contract.style is ExerciseStyle.AMERICAN


def any_american(contracts: Sequence[tuple[str, OptionContract]]) -> bool:
    """Return whether any contract may be exercised before expiry."""
    return any(is_american(contract) for _, contract in contracts)


def european_price(contract: OptionContract, market: Market,
                   parameters: HestonParameters) -> float:  # fmt: skip
    """Return the same contract's value by COS when it is exercised at expiry only."""
    return heston(replace(contract, style=ExerciseStyle.EUROPEAN), market, parameters).price


def on_dates(contract: OptionContract, market: Market, parameters: HestonParameters, *,
             dates: int, spot_steps: int, variance_steps: int, time_steps: int,
             scheme: AdiScheme) -> Dated:  # fmt: skip
    """Return the grid's value exercised on ``dates`` equal dates.

    The time steps are raised to an even multiple of the dates, at least
    :data:`STEPS_PER_DATE` for each. The error is three times the change from half of all the
    steps, plus the change on a wider grid.
    """
    per_date = max(math.ceil(time_steps / dates), STEPS_PER_DATE)
    per_date += per_date % 2

    def value(spot: int, variance: int, each: int) -> HestonPdeValue:
        return heston_pde_value(contract, market, parameters, spot_steps=spot,
                                variance_steps=variance, time_steps=each * dates, scheme=scheme,
                                exercise_dates=dates)  # fmt: skip

    fine = value(spot_steps, variance_steps, per_date)
    half = value(max(spot_steps // 2, MIN_HESTON_SPACE_STEPS),
                 max(variance_steps // 2, MIN_HESTON_SPACE_STEPS), per_date // 2)  # fmt: skip
    change = abs(fine.grid.price - half.grid.price)
    return Dated(fine, _MARGIN * change + fine.range_error)


def on_paths(name: str, contract: OptionContract, market: Market, parameters: HestonParameters,
             settings: Paths, seed: int) -> HestonLeastSquaresValue:  # fmt: skip
    """Return the low and the high estimate, on the contract's own stream."""
    return heston_least_squares(
        contract, market, parameters, exercise_dates=settings.exercise_dates,
        steps_per_date=settings.steps_per_date, paths=settings.paths,
        outer_paths=settings.outer_paths, inner_paths=settings.inner_paths,
        scheme=settings.scheme, antithetic=settings.antithetic,
        control_variate=settings.control_variate, seed=contract_seed(seed, name),
    )  # fmt: skip


def check_row(check: str, name: str, paths: HestonLeastSquaresValue, grid: Dated,
              grid_first: bool) -> dict[str, object]:  # fmt: skip
    """Return the checks table's row: the grid's value against the paths' range.

    The range is written as its middle, and its half-width is in the tolerance.
    """
    low, high = paths.range_at(CHECK_LEVEL)
    middle, price = (low + high) / 2, grid.value.grid.price
    ours, other = (price, middle) if grid_first else (middle, price)
    tolerance = (high - low) / 2 + grid.error
    return {
        "check": check, "contract": name, "value": ours, "second_route": other,
        "difference": ours - other, "tolerance": tolerance,
        "passed": bool(abs(ours - other) <= tolerance),
        "note": f"exercised on {paths.exercise_dates} dates by both; the paths' value is the "
                f"middle of their range, {low:.6g} to {high:.6g} with its 99.99 % bands, and the "
                "tolerance half its width plus the grid's error",
    }  # fmt: skip


def boundary_table(values: Mapping[str, HestonPdeValue]) -> pd.DataFrame | None:
    """Return the critical spots over the time grid, one line per contract and variance."""
    lines: dict[tuple[str, float], dict[float, float]] = {}
    for name, value in values.items():
        for years, variance, spot in value.grid.boundary:
            lines.setdefault((name, variance), {})[years] = spot
    if not lines:
        return None
    times = sorted({t for points in lines.values() for t in points})
    rows = [{"years": t, "contract": f"{name} (variance {variance:.4g})", "variance": variance,
             "critical_spot": points.get(t, math.nan)}
            for (name, variance), points in lines.items() for t in times]  # fmt: skip
    return pd.DataFrame(rows).set_index("years")

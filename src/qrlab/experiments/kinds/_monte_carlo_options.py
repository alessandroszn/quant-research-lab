"""Monte Carlo in ``option_pricing`` (design note 17.3, step 17.3b).

With ``method = "monte_carlo"`` and ``[parameters.monte_carlo]``, European contracts are valued
by :func:`qrlab.derivatives.monte_carlo_value`, each on its own stream: the run's seed and the
contract's name (:func:`qrlab.derivatives.contract_seed`). Every table reuses that stream, so
the profiles, the convergence and the comparison of techniques are on common random numbers.
The run writes:

- ``prices``: each value and Greek with its standard error, the price's 95 % interval, and
  the settings;
- ``checks``: the price and every Greek, pathwise and likelihood ratio, against the closed
  form. A check passes when the closed form lies in the estimate's 99.99 % interval (normal
  with pseudo-random numbers, Student-t with R - 1 degrees of freedom for R scramblings of
  Sobol points), a band fixed before the run. Its false alarm is 1 in 10,000 a check, said in
  the notice for the run's count;
- ``greeks``: each Greek by each estimator, the closed form beside it, the distance in
  standard errors and the variance per path;
- ``variance_reduction``: six ways at the same count of numbers (the run's paths times its
  scramblings): pseudo-random plain, antithetic, with the control, both; Sobol plain and with
  the control, in R scramblings (the run's, or 16) of the largest power of two that fits;
- ``convergence``: the chosen settings at 1,024 paths and every doubling up to the chosen
  paths, with the 95 % band and the closed form;
- ``profiles``: the value with its standard error, delta and gamma over 41 spots.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    MIN_PATHS,
    Estimate,
    ExerciseStyle,
    Market,
    MonteCarloValue,
    OptionContract,
    OptionType,
    OptionValue,
    black_scholes,
    check_settings,
    contract_seed,
    monte_carlo_value,
)
from qrlab.derivatives.monte_carlo import Generator
from qrlab.experiments.kinds._params import boolean, choice, table, whole

__all__ = [
    "CHECK_LEVEL",
    "COMPARISON_REPLICATIONS",
    "Settings",
    "checks",
    "convergence_table",
    "greeks_table",
    "notice",
    "parse",
    "prices_table",
    "profiles_table",
    "values",
    "variance_table",
]

CHECK_LEVEL = 0.9999
"""A check passes when the closed form lies in the estimate's interval at this level."""
COMPARISON_REPLICATIONS = 16
"""The scramblings of the Sobol rows of ``variance_reduction`` when the run is pseudo-random."""
_GREEKS = ("delta", "gamma", "vega", "theta", "rho")
_LIKELIHOOD = ("delta", "gamma", "vega")
_ESTIMATORS = {"mean": "mean", "pathwise": "pathwise", "mixed": "mixed",
               "likelihood_ratio": "likelihood ratio"}  # fmt: skip


@dataclass(frozen=True)
class Settings:
    """What ``[parameters.monte_carlo]`` states: no technique is a silent default."""

    paths: int
    generator: Generator
    antithetic: bool
    control_variate: bool
    replications: int | None

    @property
    def numbers(self) -> int:
        """Return the normals one value draws: paths times scramblings."""
        return self.paths * (self.replications or 1)


def parse(parameters: Mapping[str, object]) -> Settings:
    """Return the settings of ``[parameters.monte_carlo]``, checked."""
    spec = table(parameters, "monte_carlo",
                 required={"paths", "generator", "antithetic", "control_variate"},
                 optional={"replications"})  # fmt: skip
    generator: Generator = "sobol" if choice(spec, "generator", {"pseudo", "sobol"}) == "sobol" \
        else "pseudo"  # fmt: skip
    replications = whole(spec, "replications", minimum=1) if "replications" in spec else None
    settings = Settings(whole(spec, "paths", minimum=1), generator, boolean(spec, "antithetic"),
                        boolean(spec, "control_variate"), replications)  # fmt: skip
    check_settings(settings.paths, generator, settings.antithetic, replications)
    return settings


def check_contract(name: str, contract: OptionContract, market: Market) -> None:
    """Refuse a contract Monte Carlo does not value here; check its dates by the closed form."""
    if contract.style is ExerciseStyle.AMERICAN:
        raise ValidationError(
            f"contract {name}: American exercise needs a tree or a grid; Monte Carlo values "
            "European options"
        )
    if contract.barrier is not None:
        raise ValidationError(f'contract {name}: a barrier needs method = "crank_nicolson"')
    black_scholes(contract, market)


def _value(settings: Settings, contract: OptionContract, market: Market, seed: int, name: str,
           **changes: object) -> MonteCarloValue:  # fmt: skip
    chosen = replace(settings, **changes)  # type: ignore[arg-type]
    return monte_carlo_value(contract, market, paths=chosen.paths, generator=chosen.generator,
                             antithetic=chosen.antithetic,
                             control_variate=chosen.control_variate,
                             replications=chosen.replications,
                             seed=contract_seed(seed, name))  # fmt: skip


def values(settings: Settings, contracts: Sequence[tuple[str, OptionContract]], market: Market,
           seed: int) -> dict[str, MonteCarloValue]:  # fmt: skip
    """Return each contract's Monte Carlo value, on its own stream."""
    return {name: _value(settings, contract, market, seed, name) for name, contract in contracts}


def prices_table(settings: Settings, contracts: Sequence[tuple[str, OptionContract]],
                 found: Mapping[str, MonteCarloValue]) -> pd.DataFrame:  # fmt: skip
    """Return each value and Greek with its standard error, and the settings."""
    rows = {}
    for name, contract in contracts:
        value = found[name]
        low, high = value.price.interval(0.95)
        row: dict[str, object] = {
            "type": contract.option_type.value, "strike": contract.strike,
            "expiry": contract.expiry.isoformat(), "years": value.time,
            "price": value.price.value, "price_standard_error": value.price.standard_error,
            "price_lower": low, "price_upper": high,
        }  # fmt: skip
        for greek in _GREEKS:
            estimate: Estimate = getattr(value, greek)
            row[greek] = estimate.value
            row[f"{greek}_standard_error"] = estimate.standard_error
            if greek == "vega":
                row["vega_per_point"] = estimate.value / 100.0
            if greek == "theta":
                row["theta_per_day"] = estimate.value / value.days_per_year
        row |= {"method": "monte_carlo", "generator": settings.generator, "paths": settings.paths,
                "replications": math.nan if settings.replications is None
                else settings.replications,
                "antithetic": settings.antithetic,
                "control_variate": settings.control_variate}  # fmt: skip
        rows[name] = row
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame


def _estimates(value: MonteCarloValue) -> list[tuple[str, Estimate]]:
    """Return (quantity, estimate): the price, the pathwise Greeks, the likelihood ratios."""
    out = [("price", value.price)] + [(g, getattr(value, g)) for g in _GREEKS]
    return out + [(g, value.likelihood_ratio[g]) for g in _LIKELIHOOD]


def _label(quantity: str, estimate: Estimate) -> str:
    if quantity == "price":
        return "price"
    return f"{quantity} ({_ESTIMATORS[estimate.estimator]})"


def checks(contracts: Sequence[tuple[str, OptionContract]], market: Market,
           found: Mapping[str, MonteCarloValue]) -> pd.DataFrame:  # fmt: skip
    """Return the price and every Greek against the closed form, on the 99.99 % band."""
    rows = []
    for name, contract in contracts:
        exact = black_scholes(contract, market)
        for quantity, estimate in _estimates(found[name]):
            other = float(getattr(exact, quantity))
            tolerance = estimate.quantile(CHECK_LEVEL) * estimate.standard_error
            difference = estimate.value - other
            dof = estimate.degrees_of_freedom
            band = "normal" if dof is None else f"Student-t, {dof} degrees of freedom"
            rows.append({
                "check": _label(quantity, estimate), "contract": name, "value": estimate.value,
                "second_route": other, "difference": difference, "tolerance": tolerance,
                "passed": bool(abs(difference) <= tolerance),
                "note": f"Black-Scholes, within the 99.99 % interval ({band})",
            })  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.index = pd.Index([f"{r['check']}: {r['contract']}" for r in rows], name="id")
    return frame


def greeks_table(
    contracts: Sequence[tuple[str, OptionContract]],
    market: Market,
    found: Mapping[str, MonteCarloValue],
    settings: Settings,
) -> pd.DataFrame:
    """Return each Greek by each estimator, beside the closed form."""
    rows = []
    for name, contract in contracts:
        exact: OptionValue = black_scholes(contract, market)
        for quantity, estimate in _estimates(found[name])[1:]:
            other = float(getattr(exact, quantity))
            error = estimate.standard_error
            rows.append({
                "id": f"{_label(quantity, estimate)}: {name}", "contract": name,
                "greek": quantity, "estimator": _ESTIMATORS[estimate.estimator],
                "estimate": estimate.value, "standard_error": error, "closed_form": other,
                "distance": math.nan if error == 0 else (estimate.value - other) / error,
                "variance_per_path": error**2 * settings.numbers,
            })  # fmt: skip
    return pd.DataFrame(rows).set_index("id")


def _ways(settings: Settings) -> list[tuple[str, dict[str, object]]]:
    """Return the six ways of ``variance_reduction``, each at the run's count of numbers."""
    total = settings.numbers
    pseudo = {"generator": "pseudo", "replications": None}
    even = total - total % 2
    scramblings = settings.replications or COMPARISON_REPLICATIONS
    points = 2 ** math.floor(math.log2(total / scramblings)) if total >= scramblings else 0
    sobol = {"generator": "sobol", "replications": scramblings, "paths": points}
    return [
        ("pseudo-random", {**pseudo, "paths": total, "antithetic": False,
                           "control_variate": False}),
        ("pseudo-random, antithetic", {**pseudo, "paths": even, "antithetic": True,
                                       "control_variate": False}),
        ("pseudo-random, control", {**pseudo, "paths": total, "antithetic": False,
                                    "control_variate": True}),
        ("pseudo-random, antithetic and control", {**pseudo, "paths": even, "antithetic": True,
                                                   "control_variate": True}),
        ("Sobol", {**sobol, "antithetic": False, "control_variate": False}),
        ("Sobol, control", {**sobol, "antithetic": False, "control_variate": True}),
    ]  # fmt: skip


def variance_table(settings: Settings, contracts: Sequence[tuple[str, OptionContract]],
                   market: Market, seed: int) -> pd.DataFrame:  # fmt: skip
    """Return each contract's price six ways, with the variance each saves."""
    rows = []
    for name, contract in contracts:
        exact = black_scholes(contract, market).price
        for label, changes in _ways(settings):
            paths = int(changes["paths"])  # type: ignore[call-overload]
            row: dict[str, object] = {
                "technique": label, "contract": name, "generator": changes["generator"],
                "antithetic": changes["antithetic"], "control_variate": changes["control_variate"],
                "paths": paths,
                "replications": math.nan if changes["replications"] is None
                else changes["replications"],
            }  # fmt: skip
            if paths < MIN_PATHS:
                rows.append(row | {"value": math.nan, "standard_error": math.nan,
                                   "variance_ratio": math.nan, "closed_form": exact,
                                   "note": f"not run: fewer than {MIN_PATHS} points a "
                                   "scrambling"})  # fmt: skip
                continue
            price = _value(settings, contract, market, seed, name, **changes).price
            rows.append(row | {"value": price.value, "standard_error": price.standard_error,
                               "variance_ratio": price.variance_ratio, "closed_form": exact,
                               "note": ""})  # fmt: skip
    return pd.DataFrame(rows).set_index("technique")


def _ladder(settings: Settings) -> list[int]:
    rungs = [MIN_PATHS * 2**k for k in range(32) if MIN_PATHS * 2**k < settings.paths]
    return [*rungs, settings.paths]


def convergence_table(settings: Settings, contracts: Sequence[tuple[str, OptionContract]],
                      market: Market, seed: int) -> pd.DataFrame:  # fmt: skip
    """Return each contract's estimate and its 95 % band as the paths double."""
    rows = []
    for name, contract in contracts:
        exact = black_scholes(contract, market).price
        for paths in _ladder(settings):
            price = _value(settings, contract, market, seed, name, paths=paths).price
            low, high = price.interval(0.95)
            rows.append({"paths": paths, "contract": name, "value": price.value,
                         "standard_error": price.standard_error, "lower": low, "upper": high,
                         "reference": exact, "difference": price.value - exact})  # fmt: skip
    return pd.DataFrame(rows).set_index("paths")


def profiles_table(settings: Settings, contracts: Sequence[tuple[str, OptionContract]],
                   market: Market, seed: int, grid: int) -> pd.DataFrame:  # fmt: skip
    """Return value, its standard error, payoff, delta and gamma across the spot."""
    spots = np.linspace(0.5 * market.spot, 1.5 * market.spot, grid)
    rows = []
    for name, contract in contracts:
        for spot in spots:
            value = _value(settings, contract, replace(market, spot=float(spot)), seed, name)
            intrinsic = (spot - contract.strike if contract.option_type is OptionType.CALL
                         else contract.strike - spot)  # fmt: skip
            rows.append({"spot": float(spot), "contract": name, "value": value.price.value,
                         "standard_error": value.price.standard_error,
                         "payoff_at_expiry": max(float(intrinsic), 0.0),
                         "delta": value.delta.value, "gamma": value.gamma.value})  # fmt: skip
    return pd.DataFrame(rows).set_index("spot")


def notice(settings: Settings, count: int) -> str:
    """Return the run's notice on Monte Carlo, for ``count`` checks."""
    if settings.generator == "pseudo":
        numbers = f"{settings.paths:,} pseudo-random paths"
    else:
        numbers = (f"{settings.replications} scramblings of {settings.paths:,} Sobol points "
                   "(randomised quasi-Monte Carlo)")  # fmt: skip
    chosen = (("antithetic pairs", settings.antithetic),
              ("a control variate", settings.control_variate))  # fmt: skip
    techniques = [name for name, on in chosen if on]
    reduced = f", with {' and '.join(techniques)}" if techniques else ""
    alarm = 1 - CHECK_LEVEL**count
    return (
        f"Monte Carlo estimates on {numbers}{reduced}: the underlying follows a lognormal "
        "process with a constant volatility, simulated exactly to expiry, and the rate is the "
        "zero rate at expiry. Every value is an estimate with its standard error, not an exact "
        "number. Each is checked against the closed form: it passes when the closed form lies "
        f"in its 99.99 % interval, a band fixed before the run; by chance alone one of the "
        f"{count} checks fails with a probability of {alarm:.1%}. The seed makes the run "
        "reproducible."
    )

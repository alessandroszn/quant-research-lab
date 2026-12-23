"""Heston's model in ``option_pricing`` (design note 17.6, step 17.6c).

With ``model = "heston"`` and ``[parameters.heston]`` (``v0``, ``kappa``, ``theta``, ``sigma``
and ``rho``), European contracts are valued under Heston's stochastic volatility
(:mod:`qrlab.derivatives.heston`). The market's rates and dividend yield give each expiry's
forward and discount factor; there is no Black-Scholes volatility, and none is given.

**By the characteristic function** (``method = "closed_form"``, the default) the run writes:

- ``prices``: each value by COS with its Greeks in the spot, its Black-76 implied volatility,
  COS's terms and its two numerical errors, Lewis's value and its quadrature error, and the
  derivatives in each of the five parameters and in the rates, by central differences;
- ``checks``: COS against Lewis's integral, put-call parity, and delta and gamma against
  central differences of Lewis's value in the spot;
- ``profiles``: the value, the payoff at expiry, delta and gamma over 41 spots;
- ``smile``: the model's Black-76 implied volatility across strikes at each expiry, over
  the log-moneyness divided by the square root of the time to expiry, a grid every expiry
  shares.

**On paths** (``method = "monte_carlo"``, with ``[parameters.monte_carlo]`` stating ``paths``,
``generator = "pseudo"``, ``antithetic``, ``control_variate``, ``scheme`` and ``steps``) each
contract is valued by :func:`qrlab.derivatives.heston_monte_carlo` on its own stream (the
run's seed and the contract's name), and barriers are allowed. The run writes:

- ``prices``: the estimate with and without the control, its standard error, the bias by
  halving the step, and the vanilla's value by COS;
- ``checks``: each vanilla against COS on the 99.99 % band; a barrier watched continuously
  against the grid of 21.1 (:mod:`qrlab.experiments.kinds._heston_grid`), within that band, the
  paths' measured bias and the grid's error; a barrier on dates, or under a rate that is not
  flat, has no second method and is marked not checked;
- ``step_bias``: each contract without the control at an eighth, a quarter, half and all of
  the steps, by the chosen scheme and by full-truncation Euler, on the same stream: the
  schemes' bias shown, not quoted;
- ``profiles``: the value with its standard error over 41 spots, on an eighth of the paths
  (at least :data:`PROFILE_PATHS`) and the contract's own stream, with COS beside each
  vanilla.

**On a grid** (``method = "adi"``) the run is :mod:`qrlab.experiments.kinds._heston_grid`'s.

American exercise, exotic payoffs, cash dividends and ``market_price`` are refused.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    SCHEMES,
    HestonMonteCarloValue,
    HestonParameters,
    HestonValue,
    Market,
    OptionContract,
    OptionType,
    Scheme,
    black76_implied_volatility,
    check_heston_contract,
    check_settings,
    contract_seed,
    heston,
    heston_cos,
    heston_lewis,
    heston_monte_carlo,
    heston_sensitivities,
    heston_smile,
)
from qrlab.experiments.kinds import _heston_grid as heston_grid_options
from qrlab.experiments.kinds._params import boolean, choice, number, table, whole

__all__ = [
    "CHECK_LEVEL",
    "GRID_CHECK",
    "PROFILE_PATHS",
    "PROFILE_SHARE",
    "SMILE_MONEYNESS",
    "TOLERANCE",
    "Settings",
    "check_contract",
    "closed_form_tables",
    "model_notice",
    "monte_carlo_tables",
    "notice",
    "parse_monte_carlo",
    "parse_parameters",
]

CHECK_LEVEL = 0.9999
"""A path value passes when COS's value lies in its interval at this level."""
GRID_CHECK = "paths against the grid"
"""The check of a barrier on paths against the grid of 21.1."""
PROFILE_PATHS = 1024
"""The fewest paths at each spot of a profile on paths."""
PROFILE_SHARE = 8
"""A profile on paths takes the run's paths divided by this at each spot."""
SMILE_MONEYNESS = np.round(np.linspace(-0.6, 0.6, 25), 10)
"""The ``smile`` table's log-moneyness over the square root of the time to expiry."""
TOLERANCE = {"cos against lewis": 1e-8, "parity": 1e-10, "delta": 1e-6, "gamma": 1e-3}
"""Each check's tolerance: COS against Lewis times the spot, parity times the larger of the
spot and the strike, delta as it is, and gamma over the spot (gamma is per unit of spot squared)."""
_SPOT_STEP = 1e-4  # delta's central difference, times the spot
_GAMMA_STEP = 1e-3  # gamma's second difference, times the spot
_SENSITIVITIES = ("v0", "kappa", "theta", "sigma", "rho", "rate")
_COMPARISON: Scheme = "euler"


@dataclass(frozen=True)
class Settings:
    """What ``[parameters.monte_carlo]`` states under Heston: every choice explicit."""

    paths: int
    antithetic: bool
    control_variate: bool
    scheme: Scheme
    steps: int


def parse_parameters(parameters: Mapping[str, object]) -> HestonParameters:
    """Return ``[parameters.heston]``'s five parameters, checked against the model."""
    spec = table(parameters, "heston", required={"v0", "kappa", "theta", "sigma", "rho"},
                 optional=set())  # fmt: skip
    try:
        return HestonParameters(v0=number(spec, "v0"), kappa=number(spec, "kappa"),
                                theta=number(spec, "theta"), sigma=number(spec, "sigma"),
                                rho=number(spec, "rho"))  # fmt: skip
    except ValidationError as exc:
        raise ValidationError(f"heston: {exc}") from None


def parse_monte_carlo(parameters: Mapping[str, object]) -> Settings:
    """Return ``[parameters.monte_carlo]``'s settings for Heston's paths, checked."""
    spec = table(parameters, "monte_carlo",
                 required={"paths", "generator", "antithetic", "control_variate", "scheme",
                           "steps"}, optional=set())  # fmt: skip
    if choice(spec, "generator", {"pseudo", "sobol"}) == "sobol":
        raise ValidationError(
            'monte_carlo: Heston\'s paths are pseudo-random, generator = "pseudo"; Sobol points '
            "for QE are an idea in docs/IDEAS.md"
        )
    scheme = choice(spec, "scheme", set(SCHEMES))
    steps = whole(spec, "steps", minimum=2)
    if steps % 2:
        raise ValidationError(
            f"monte_carlo: steps must be even (the bias is measured on half as many), got {steps}"
        )
    settings = Settings(whole(spec, "paths", minimum=1), boolean(spec, "antithetic"),
                        boolean(spec, "control_variate"),
                        "qe_m" if scheme == "qe_m" else "qe" if scheme == "qe" else "euler",
                        steps)  # fmt: skip
    check_settings(settings.paths, "pseudo", settings.antithetic, None)
    return settings


def check_contract(name: str, contract: OptionContract, market: Market,
                   parameters: HestonParameters, settings: Settings | None) -> None:  # fmt: skip
    """Refuse, naming the contract, what Heston's closed form or its paths do not value."""
    try:
        if settings is None:
            heston(contract, market, parameters)
        else:
            check_heston_contract(contract, market, settings.steps)
    except ValidationError as exc:
        raise ValidationError(f"contract {name}: {exc}") from None


# --- by the characteristic function -----------------------------------------------------------


def _implied(value: HestonValue, contract: OptionContract) -> float:
    try:
        return black76_implied_volatility(value.price, contract.option_type, forward=value.forward,
                                          strike=contract.strike, time=value.time,
                                          discount=value.discount)  # fmt: skip
    except ValidationError:
        return math.nan


def _row(check: str, contract: str, ours: float, other: float, tolerance: float,
         note: str) -> dict[str, object]:  # fmt: skip
    difference = ours - other
    return {"check": check, "contract": contract, "value": ours, "second_route": other,
            "difference": difference, "tolerance": tolerance,
            "passed": bool(abs(difference) <= tolerance), "note": note}  # fmt: skip


def _lewis_in_spot(contract: OptionContract, value: HestonValue, market: Market,
                   parameters: HestonParameters, spot: float) -> float:  # fmt: skip
    return heston_lewis(contract.option_type, forward=value.forward * spot / market.spot,
                        strike=contract.strike, time=value.time, discount=value.discount,
                        parameters=parameters).price  # fmt: skip


_LEWIS_NOTE = "Lewis's integral, a second route from the characteristic function"
Values = Mapping[str, HestonValue]


def _checks(contracts: Sequence[tuple[str, OptionContract]], market: Market,
            parameters: HestonParameters, values: Values) -> pd.DataFrame:  # fmt: skip
    rows = []
    spot = market.spot
    for name, _ in contracts:
        value = values[name]
        rows.append(_row("cos against lewis", name, value.price, value.lewis,
                         TOLERANCE["cos against lewis"] * spot, _LEWIS_NOTE))  # fmt: skip
    calls = {(c.strike, c.expiry): name for name, c in contracts
             if c.option_type is OptionType.CALL}  # fmt: skip
    for name, contract in contracts:
        key = (contract.strike, contract.expiry)
        if contract.option_type is OptionType.PUT and key in calls:
            call = values[calls[key]]
            gap = call.price - values[name].price
            rows.append(_row("parity", f"{calls[key]} - {name}", gap,
                             call.discount * (call.forward - contract.strike),
                             TOLERANCE["parity"] * max(spot, contract.strike),
                             "c - p = D (F - K)"))  # fmt: skip
    for name, contract in contracts:
        value = values[name]

        def lewis(
            x: float, contract: OptionContract = contract, value: HestonValue = value
        ) -> float:
            return _lewis_in_spot(contract, value, market, parameters, x)

        h, g = _SPOT_STEP * spot, _GAMMA_STEP * spot
        delta = (lewis(spot + h) - lewis(spot - h)) / (2 * h)
        gamma = (lewis(spot + g) - 2 * value.lewis + lewis(spot - g)) / g**2
        rows.append(_row("delta", name, value.delta, delta, TOLERANCE["delta"],
                         "central difference of Lewis's value in the spot"))  # fmt: skip
        rows.append(_row("gamma", name, value.gamma, gamma, TOLERANCE["gamma"] / spot,
                         "second difference of Lewis's value in the spot"))  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.index = pd.Index([f"{r['check']}: {r['contract']}" for r in rows], name="id")
    return frame


def _prices(contracts: Sequence[tuple[str, OptionContract]], market: Market,
            parameters: HestonParameters, values: Values) -> pd.DataFrame:  # fmt: skip
    rows = {}
    for name, contract in contracts:
        value = values[name]
        sensitivities = heston_sensitivities(contract, market, parameters)
        rows[name] = {
            "type": contract.option_type.value, "strike": contract.strike,
            "expiry": contract.expiry.isoformat(), "years": value.time, "price": value.price,
            "delta": value.delta, "gamma": value.gamma,
            "implied_volatility": _implied(value, contract), "forward": value.forward,
            "discount": value.discount, "cos_terms": value.terms,
            "series_error": value.series_error, "range_error": value.range_error,
            "lewis": value.lewis, "lewis_error": value.lewis_error,
            **{f"d_{key}": sensitivities[key] for key in _SENSITIVITIES},
        }  # fmt: skip
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame


def _profiles(contracts: Sequence[tuple[str, OptionContract]], market: Market,
              parameters: HestonParameters, values: Mapping[str, HestonValue],
              points: int) -> pd.DataFrame:  # fmt: skip
    spots = np.linspace(0.5 * market.spot, 1.5 * market.spot, points)
    rows = []
    for name, contract in contracts:
        value = values[name]
        ratio = value.forward / market.spot  # dF/dS
        for spot in spots:
            cos = heston_cos(contract.option_type, forward=value.forward * spot / market.spot,
                             strikes=[contract.strike], time=value.time, discount=value.discount,
                             parameters=parameters)  # fmt: skip
            intrinsic = spot - contract.strike if contract.option_type is OptionType.CALL \
                else contract.strike - spot  # fmt: skip
            rows.append({"spot": float(spot), "contract": name, "value": float(cos.price[0]),
                         "payoff_at_expiry": max(float(intrinsic), 0.0),
                         "delta": float(cos.delta[0]) * ratio,
                         "gamma": float(cos.gamma[0]) * ratio**2})  # fmt: skip
    return pd.DataFrame(rows).set_index("spot")


def _smile(contracts: Sequence[tuple[str, OptionContract]], parameters: HestonParameters,
           values: Mapping[str, HestonValue]) -> pd.DataFrame:  # fmt: skip
    rows = []
    seen: dict[str, HestonValue] = {}
    for name, contract in contracts:
        seen.setdefault(contract.expiry.isoformat(), values[name])
    for expiry, value in sorted(seen.items()):
        k = SMILE_MONEYNESS * math.sqrt(value.time)
        strikes = value.forward * np.exp(k)
        vols = heston_smile(forward=value.forward, strikes=strikes, time=value.time,
                            discount=value.discount, parameters=parameters)  # fmt: skip
        for m, log_moneyness, strike, vol in zip(SMILE_MONEYNESS, k, strikes, vols, strict=True):
            rows.append({"moneyness": float(m), "log_moneyness": float(log_moneyness),
                         "expiry": expiry,
                         "time": value.time, "forward": value.forward, "strike": float(strike),
                         "implied_volatility": float(vol)})  # fmt: skip
    return pd.DataFrame(rows).set_index("moneyness")


def closed_form_tables(contracts: Sequence[tuple[str, OptionContract]], market: Market,
                       parameters: HestonParameters,
                       points: int) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Return ``prices``, ``checks``, ``profiles`` and ``smile`` by the characteristic function."""
    values = {name: heston(contract, market, parameters) for name, contract in contracts}
    return {
        "prices": _prices(contracts, market, parameters, values),
        "checks": _checks(contracts, market, parameters, values),
        "profiles": _profiles(contracts, market, parameters, values, points),
        "smile": _smile(contracts, parameters, values),
    }


# --- on paths ---------------------------------------------------------------------------------


def _value(contract: OptionContract, market: Market, parameters: HestonParameters,
           settings: Settings, seed: int, name: str,
           **changes: object) -> HestonMonteCarloValue:  # fmt: skip
    chosen = replace(settings, **changes)  # type: ignore[arg-type]
    return heston_monte_carlo(contract, market, parameters, scheme=chosen.scheme,
                              steps=chosen.steps, paths=chosen.paths,
                              antithetic=chosen.antithetic,
                              control_variate=chosen.control_variate,
                              seed=contract_seed(seed, name))  # fmt: skip


def _path_prices(contracts: Sequence[tuple[str, OptionContract]],
                 found: Mapping[str, HestonMonteCarloValue]) -> pd.DataFrame:  # fmt: skip
    rows = {}
    for name, contract in contracts:
        value = found[name]
        barrier = contract.barrier
        rows[name] = {
            "type": contract.option_type.value,
            "barrier": "" if barrier is None else barrier.kind.value,
            "barrier_level": math.nan if barrier is None else barrier.level,
            "strike": contract.strike, "expiry": contract.expiry.isoformat(),
            "years": value.time, "price": value.price.value,
            "standard_error": value.price.standard_error, "plain": value.plain.value,
            "plain_standard_error": value.plain.standard_error, "bias": value.bias.value,
            "bias_standard_error": value.bias.standard_error, "cos_vanilla": value.vanilla,
            "control": value.control or "",
            "control_correlation": math.nan if value.control_correlation is None
            else value.control_correlation,
            "variance_ratio": value.price.variance_ratio, "scheme": value.scheme,
            "steps": value.steps, "paths": value.paths,
        }  # fmt: skip
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame


def _path_checks(contracts: Sequence[tuple[str, OptionContract]], market: Market,
                 parameters: HestonParameters,
                 found: Mapping[str, HestonMonteCarloValue]) -> pd.DataFrame:  # fmt: skip
    rows = []
    for name, contract in contracts:
        value = found[name]
        estimate = value.price
        if contract.barrier is not None:
            grid = heston_grid_options.second_route(contract, market, parameters)
            if grid is not None:
                other, error = grid
                band = estimate.quantile(CHECK_LEVEL) * estimate.standard_error
                rows.append(_row(GRID_CHECK, name, estimate.value, other,
                                 band + abs(value.bias.value) + error,
                                 "a grid in the spot and the variance (21.1), within the 99.99 % "
                                 "interval, the paths' bias and the grid's error"))  # fmt: skip
                continue
            rows.append({"check": "paths against cos", "contract": name,
                         "value": estimate.value, "second_route": math.nan,
                         "difference": math.nan, "tolerance": math.nan, "passed": None,
                         "note": "not checked: a barrier has no closed form under Heston; the "
                                 "vanilla by COS is its control"})  # fmt: skip
            continue
        tolerance = estimate.quantile(CHECK_LEVEL) * estimate.standard_error
        rows.append(_row("paths against cos", name, estimate.value, value.vanilla, tolerance,
                         "COS, within the 99.99 % interval (normal)"))  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.index = pd.Index([f"{r['check']}: {r['contract']}" for r in rows], name="id")
    return frame


def _ladder(settings: Settings) -> list[int]:
    steps = [settings.steps // d for d in (8, 4, 2, 1)]
    return sorted({s for s in steps if s >= 2 and s % 2 == 0})


def _step_bias(contracts: Sequence[tuple[str, OptionContract]], market: Market,
               parameters: HestonParameters, settings: Settings, seed: int,
               found: Mapping[str, HestonMonteCarloValue]) -> pd.DataFrame:  # fmt: skip
    schemes = [settings.scheme] + ([_COMPARISON] if settings.scheme != _COMPARISON else [])
    rows = []
    for name, contract in contracts:
        reference = found[name].vanilla if contract.barrier is None else math.nan
        for scheme in schemes:
            for steps in _ladder(settings):
                try:
                    check_heston_contract(contract, market, steps)
                except ValidationError:
                    continue  # a barrier's dates are not nodes of this grid
                value = _value(contract, market, parameters, settings, seed, name,
                               scheme=scheme, steps=steps, control_variate=False)  # fmt: skip
                rows.append({"steps": steps, "series": f"{name} ({scheme})", "contract": name,
                             "scheme": scheme, "value": value.plain.value,
                             "standard_error": value.plain.standard_error,
                             "bias": value.bias.value,
                             "bias_standard_error": value.bias.standard_error,
                             "reference": reference,
                             "difference": value.plain.value - reference})  # fmt: skip
    return pd.DataFrame(rows).set_index("steps")


def _path_profiles(contracts: Sequence[tuple[str, OptionContract]], market: Market,
                   parameters: HestonParameters, settings: Settings, seed: int,
                   points: int) -> pd.DataFrame:  # fmt: skip
    """Return each value over the spots, on the contract's stream and fewer paths.

    Every spot reuses the contract's numbers, so the curve is smooth; a spot at or beyond a
    barrier is left out, since the contract is knocked there.
    """
    paths = max(PROFILE_PATHS, settings.paths // PROFILE_SHARE)
    paths += paths % 2
    rows = []
    for name, contract in contracts:
        for spot in np.linspace(0.5 * market.spot, 1.5 * market.spot, points):
            moved = replace(market, spot=float(spot))
            try:
                check_heston_contract(contract, moved, settings.steps)
            except ValidationError:
                continue
            value = _value(contract, moved, parameters, settings, seed, name, paths=paths)
            intrinsic = spot - contract.strike if contract.option_type is OptionType.CALL \
                else contract.strike - spot  # fmt: skip
            rows.append({"spot": float(spot), "contract": name, "value": value.price.value,
                         "standard_error": value.price.standard_error,
                         "payoff_at_expiry": max(float(intrinsic), 0.0),
                         "closed_form": value.vanilla if contract.barrier is None
                         else math.nan})  # fmt: skip
    return pd.DataFrame(rows).set_index("spot")


def monte_carlo_tables(contracts: Sequence[tuple[str, OptionContract]], market: Market,
                       parameters: HestonParameters, settings: Settings, seed: int,
                       points: int) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Return ``prices``, ``checks``, ``step_bias`` and ``profiles`` on paths."""
    found = {name: _value(contract, market, parameters, settings, seed, name)
             for name, contract in contracts}  # fmt: skip
    return {
        "prices": _path_prices(contracts, found),
        "checks": _path_checks(contracts, market, parameters, found),
        "step_bias": _step_bias(contracts, market, parameters, settings, seed, found),
        "profiles": _path_profiles(contracts, market, parameters, settings, seed, points),
    }


_SCHEME_NAMES = {"qe_m": "Andersen's QE scheme with the martingale correction",
                 "qe": "Andersen's QE scheme without the martingale correction",
                 "euler": "full-truncation Euler"}  # fmt: skip


def model_notice(parameters: HestonParameters) -> str:
    """Return the notice's sentence on the model and its parameters."""
    p = parameters
    return (f"Heston's stochastic volatility with v0 = {p.v0:g}, kappa = {p.kappa:g}, theta = "
            f"{p.theta:g}, sigma = {p.sigma:g} and rho = {p.rho:g}, stated, not estimated; the "
            f"Feller gap 2 kappa theta - sigma^2 is {p.feller_gap:.4g}, reported, not "
            "required.")  # fmt: skip


def notice(parameters: HestonParameters, settings: Settings | None, checked: int,
           on_grid: bool = False) -> str:  # fmt: skip
    """Return the run's notice: the model, its parameters, the method and its errors.

    ``on_grid`` says that a barrier was checked against the grid of 21.1.
    """
    lead = model_notice(parameters)
    if settings is None:
        return (f"{lead} Values by the COS method, each with its series and range errors, and "
                "checked by Lewis's integral; delta and gamma are COS's, the parameters' "
                "derivatives central differences.")  # fmt: skip
    count = f"{checked} check" if checked == 1 else f"{checked} checks"
    barriers = (", and each barrier watched continuously against a grid in the spot and the "
                "variance") if on_grid else ""  # fmt: skip
    return (f"{lead} Values on {settings.paths:,} pseudo-random paths of {settings.steps} steps "
            f"by {_SCHEME_NAMES[settings.scheme]}; every value has its standard error and its "
            "bias by halving the step. Each vanilla is checked against COS on a 99.99 % band, a "
            f"false alarm of 1 in 10,000 a check{barriers}; {count} here.")  # fmt: skip

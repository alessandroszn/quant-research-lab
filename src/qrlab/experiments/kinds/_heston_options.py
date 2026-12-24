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

**American contracts on paths** (21.2, :mod:`qrlab.experiments.kinds._heston_american`) need
``[parameters.monte_carlo.american]`` with ``exercise_dates``, ``outer_paths`` and
``inner_paths``, and ``steps`` a multiple of the dates. They are exercised on those dates.
``prices`` gives the low estimate as the price, and the high one beside it. ``checks`` compares
their range with the grid on the same dates, and the same paths held to expiry with COS. They are
left out of ``step_bias``, and their profile comes from the grid.

**Jumps in the price** (21.3, ``docs/design/21.3-bates.md``): ``[parameters.jumps]`` with
``intensity`` (jumps a year), ``average`` (the average jump, a fraction of the price) and
``volatility`` (of the jump's logarithm) makes the model Bates's, by the characteristic function
or on paths. The run then writes also:

- ``jumps``: for each expiry the parameters, the mean of the jump's logarithm, the variance they
  add in a year, how many are expected and the chance of none;
- in ``prices``, ``without_jumps``: the same contract with the same other parameters. By COS it is
  exact; for a barrier on paths it comes from the same diffusion's numbers, with its standard
  error. By the characteristic function, also the derivatives in the jumps' three parameters;
- in ``smile``, the implied volatility without the jumps.

A barrier with jumps has no second method, and is marked not checked.

**On a grid** (``method = "adi"``) the run is :mod:`qrlab.experiments.kinds._heston_grid`'s.

Exotic payoffs, cash dividends and ``market_price`` are refused, and so are American exercise by
the characteristic function, with a barrier, with jumps or under a rate that is not flat, and jumps
on the grid.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    MIN_NESTED_PATHS,
    SCHEMES,
    HestonLeastSquaresValue,
    HestonMonteCarloValue,
    HestonParameters,
    HestonValue,
    Market,
    OptionContract,
    OptionType,
    PriceJumps,
    Scheme,
    black76_implied_volatility,
    check_heston_contract,
    check_heston_least_squares,
    check_settings,
    contract_seed,
    heston,
    heston_cos,
    heston_lewis,
    heston_monte_carlo,
    heston_sensitivities,
    heston_smile,
    require_plain_barrier,
)
from qrlab.experiments.kinds import _heston_american as heston_american
from qrlab.experiments.kinds import _heston_grid as heston_grid_options
from qrlab.experiments.kinds._params import boolean, choice, number, table, whole

__all__ = [
    "AMERICAN_CHECK",
    "CHECK_LEVEL",
    "GRID_CHECK",
    "PROFILE_PATHS",
    "PROFILE_SHARE",
    "SMILE_MONEYNESS",
    "TOLERANCE",
    "AmericanSettings",
    "Settings",
    "check_contract",
    "closed_form_tables",
    "model_notice",
    "monte_carlo_tables",
    "notice",
    "parse_jumps",
    "parse_monte_carlo",
    "parse_parameters",
]

CHECK_LEVEL = 0.9999
"""A path value passes when COS's value lies in its interval at this level."""
AMERICAN_CHECK = "range against the grid"
"""The check of an American contract's range on paths against the grid on the same dates (21.2)."""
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
_COMPARISON: Scheme = "euler"


@dataclass(frozen=True)
class AmericanSettings:
    """What ``[parameters.monte_carlo.american]`` states."""

    exercise_dates: int
    outer_paths: int
    inner_paths: int


@dataclass(frozen=True)
class Settings:
    """What ``[parameters.monte_carlo]`` states under Heston: every choice explicit."""

    paths: int
    antithetic: bool
    control_variate: bool
    scheme: Scheme
    steps: int
    american: AmericanSettings | None = None  # only with American contracts (21.2)

    def least_squares(self) -> heston_american.Paths:
        """Return the settings of an American contract's paths."""
        assert self.american is not None  # check_contract asks for the table
        early = self.american
        return heston_american.Paths(early.exercise_dates, self.steps // early.exercise_dates,
                              self.paths, early.outer_paths, early.inner_paths, self.scheme,
                              self.antithetic, self.control_variate)  # fmt: skip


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


def parse_jumps(parameters: Mapping[str, object]) -> PriceJumps | None:
    """Return ``[parameters.jumps]``, checked against the model, or ``None`` without the table."""
    if "jumps" not in parameters:
        return None
    spec = table(parameters, "jumps", required={"intensity", "average", "volatility"},
                 optional=set())  # fmt: skip
    return PriceJumps(intensity=number(spec, "intensity"), average=number(spec, "average"),
                      volatility=number(spec, "volatility"))  # fmt: skip


def parse_monte_carlo(parameters: Mapping[str, object]) -> Settings:
    """Return ``[parameters.monte_carlo]``'s settings for Heston's paths, checked."""
    spec = table(parameters, "monte_carlo",
                 required={"paths", "generator", "antithetic", "control_variate", "scheme",
                           "steps"}, optional={"american"})  # fmt: skip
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
                        steps, _parse_american(spec, steps))  # fmt: skip
    check_settings(settings.paths, "pseudo", settings.antithetic, None)
    return settings


def _parse_american(spec: Mapping[str, object], steps: int) -> AmericanSettings | None:
    if "american" not in spec:
        return None
    early = table(spec, "american", required={"exercise_dates", "outer_paths", "inner_paths"},
                  optional=set())  # fmt: skip
    dates = whole(early, "exercise_dates", minimum=2)
    if steps % dates:
        raise ValidationError(
            f"monte_carlo: steps must be a multiple of american.exercise_dates, got {steps} steps "
            f"and {dates} dates"
        )
    return AmericanSettings(dates, whole(early, "outer_paths", minimum=MIN_NESTED_PATHS),
                            whole(early, "inner_paths", minimum=MIN_NESTED_PATHS))  # fmt: skip


def _check_american(contract: OptionContract, market: Market, settings: Settings | None) -> None:
    if settings is None:
        raise ValidationError(
            "the characteristic function values European options; American exercise under Heston "
            'takes method = "adi" (a grid) or "monte_carlo" (paths)'
        )
    if settings.american is None:
        raise ValidationError(
            "American exercise on paths needs [parameters.monte_carlo.american] with "
            "exercise_dates, outer_paths and inner_paths"
        )
    p = settings.least_squares()
    check_heston_least_squares(contract, market, exercise_dates=p.exercise_dates,
                               steps_per_date=p.steps_per_date, paths=p.paths,
                               outer_paths=p.outer_paths, inner_paths=p.inner_paths,
                               scheme=p.scheme, antithetic=p.antithetic)  # fmt: skip


def check_contract(name: str, contract: OptionContract, market: Market,
                   parameters: HestonParameters, settings: Settings | None,
                   jumps: PriceJumps | None = None) -> None:  # fmt: skip
    """Refuse, naming the contract, what Heston's closed form or its paths do not value."""
    try:
        if heston_american.is_american(contract):
            if jumps is not None:
                raise ValidationError(
                    "American exercise with jumps in the price is not valued: the grid that would "
                    "check it has no jumps"
                )
            _check_american(contract, market, settings)
        elif settings is None:
            heston(contract, market, parameters, jumps)
        else:
            check_heston_contract(contract, market, settings.steps, jumps)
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
                   parameters: HestonParameters, spot: float,
                   jumps: PriceJumps | None = None) -> float:  # fmt: skip
    return heston_lewis(contract.option_type, forward=value.forward * spot / market.spot,
                        strike=contract.strike, time=value.time, discount=value.discount,
                        parameters=parameters, jumps=jumps).price  # fmt: skip


_LEWIS_NOTE = "Lewis's integral, a second route from the characteristic function"
Values = Mapping[str, HestonValue]


def _checks(contracts: Sequence[tuple[str, OptionContract]], market: Market,
            parameters: HestonParameters, values: Values,
            jumps: PriceJumps | None) -> pd.DataFrame:  # fmt: skip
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
            return _lewis_in_spot(contract, value, market, parameters, x, jumps)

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
            parameters: HestonParameters, values: Values,
            jumps: PriceJumps | None) -> pd.DataFrame:  # fmt: skip
    rows = {}
    for name, contract in contracts:
        value = values[name]
        sensitivities = heston_sensitivities(contract, market, parameters, jumps)
        rows[name] = {
            "type": contract.option_type.value, "strike": contract.strike,
            "expiry": contract.expiry.isoformat(), "years": value.time, "price": value.price,
            "delta": value.delta, "gamma": value.gamma,
            "implied_volatility": _implied(value, contract), "forward": value.forward,
            "discount": value.discount, "cos_terms": value.terms,
            "series_error": value.series_error, "range_error": value.range_error,
            "lewis": value.lewis, "lewis_error": value.lewis_error,
            **{f"d_{key}": found for key, found in sensitivities.items()},
        }  # fmt: skip
        if jumps is not None:
            rows[name]["without_jumps"] = heston(contract, market, parameters).price
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame


def _profiles(contracts: Sequence[tuple[str, OptionContract]], market: Market,
              parameters: HestonParameters, values: Mapping[str, HestonValue],
              points: int, jumps: PriceJumps | None) -> pd.DataFrame:  # fmt: skip
    spots = np.linspace(0.5 * market.spot, 1.5 * market.spot, points)
    rows = []
    for name, contract in contracts:
        value = values[name]
        ratio = value.forward / market.spot  # dF/dS
        for spot in spots:
            cos = heston_cos(contract.option_type, forward=value.forward * spot / market.spot,
                             strikes=[contract.strike], time=value.time, discount=value.discount,
                             parameters=parameters, jumps=jumps)  # fmt: skip
            intrinsic = spot - contract.strike if contract.option_type is OptionType.CALL \
                else contract.strike - spot  # fmt: skip
            rows.append({"spot": float(spot), "contract": name, "value": float(cos.price[0]),
                         "payoff_at_expiry": max(float(intrinsic), 0.0),
                         "delta": float(cos.delta[0]) * ratio,
                         "gamma": float(cos.gamma[0]) * ratio**2})  # fmt: skip
    return pd.DataFrame(rows).set_index("spot")


def _smile(contracts: Sequence[tuple[str, OptionContract]], parameters: HestonParameters,
           values: Mapping[str, HestonValue],
           jumps: PriceJumps | None) -> pd.DataFrame:  # fmt: skip
    blocks = []
    seen: dict[str, HestonValue] = {}
    for name, contract in contracts:
        seen.setdefault(contract.expiry.isoformat(), values[name])
    for expiry, value in sorted(seen.items()):
        k = SMILE_MONEYNESS * math.sqrt(value.time)
        strikes = value.forward * np.exp(k)
        vols = heston_smile(forward=value.forward, strikes=strikes, time=value.time,
                            discount=value.discount, parameters=parameters,
                            jumps=jumps)  # fmt: skip
        block = pd.DataFrame({"moneyness": SMILE_MONEYNESS, "log_moneyness": k, "expiry": expiry,
                              "time": value.time, "forward": value.forward, "strike": strikes,
                              "implied_volatility": vols})  # fmt: skip
        if jumps is not None:
            block["without_jumps"] = heston_smile(
                forward=value.forward, strikes=strikes, time=value.time,
                discount=value.discount, parameters=parameters)  # fmt: skip
        blocks.append(block)
    return pd.concat(blocks).set_index("moneyness")


def _jumps_table(contracts: Sequence[tuple[str, OptionContract]], market: Market,
                 jumps: PriceJumps) -> pd.DataFrame:  # fmt: skip
    """Return the jumps' parameters and what they do by each expiry.

    Its index is the years, not the dates: a dated table is drawn, and these are not one scale.
    """
    rows = []
    for expiry in sorted({contract.expiry for _, contract in contracts}):
        years = market.time_to(expiry)
        rows.append({"years": years, "expiry": expiry.isoformat(), "intensity": jumps.intensity,
                     "average": jumps.average, "volatility": jumps.volatility,
                     "log_mean": jumps.log_mean, "yearly_variance": jumps.yearly_variance,
                     "expected_jumps": jumps.intensity * years,
                     "no_jump": jumps.no_jump(years)})  # fmt: skip
    return pd.DataFrame(rows).set_index("years")


def closed_form_tables(contracts: Sequence[tuple[str, OptionContract]], market: Market,
                       parameters: HestonParameters, points: int,
                       jumps: PriceJumps | None = None) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Return ``prices``, ``checks``, ``profiles`` and ``smile`` by the characteristic function.

    With ``jumps``, also the table ``jumps``.
    """
    values = {name: heston(contract, market, parameters, jumps) for name, contract in contracts}
    out = {
        "prices": _prices(contracts, market, parameters, values, jumps),
        "checks": _checks(contracts, market, parameters, values, jumps),
        "profiles": _profiles(contracts, market, parameters, values, points, jumps),
        "smile": _smile(contracts, parameters, values, jumps),
    }
    if jumps is not None:
        out["jumps"] = _jumps_table(contracts, market, jumps)
    return out


# --- on paths ---------------------------------------------------------------------------------


def _value(contract: OptionContract, market: Market, parameters: HestonParameters,
           settings: Settings, seed: int, name: str, jumps: PriceJumps | None,
           **changes: object) -> HestonMonteCarloValue:  # fmt: skip
    chosen = replace(settings, **changes)  # type: ignore[arg-type]
    return heston_monte_carlo(contract, market, parameters, scheme=chosen.scheme,
                              steps=chosen.steps, paths=chosen.paths,
                              antithetic=chosen.antithetic,
                              control_variate=chosen.control_variate,
                              seed=contract_seed(seed, name), jumps=jumps)  # fmt: skip


def _without_jumps(contract: OptionContract, market: Market, parameters: HestonParameters,
                   settings: Settings, seed: int, name: str) -> tuple[float, float]:  # fmt: skip
    """Return the contract without the jumps and its standard error: none by COS, for a vanilla."""
    if contract.barrier is None:
        return heston(contract, market, parameters).price, math.nan
    found = _value(contract, market, parameters, settings, seed, name, None).price
    return found.value, found.standard_error


@dataclass(frozen=True)
class _American:
    """An American contract on paths, and on the grid with the same dates."""

    paths: HestonLeastSquaresValue
    grid: heston_american.Dated


def _american(name: str, contract: OptionContract, market: Market, parameters: HestonParameters,
              settings: Settings, seed: int) -> _American:  # fmt: skip
    chosen, grid = settings.least_squares(), heston_grid_options.SECOND_ROUTE
    return _American(
        heston_american.on_paths(name, contract, market, parameters, chosen, seed),
        heston_american.on_dates(contract, market, parameters, dates=chosen.exercise_dates,
                                 spot_steps=grid.spot_steps, variance_steps=grid.variance_steps,
                                 time_steps=grid.time_steps, scheme=grid.scheme),
    )  # fmt: skip


def _american_price(contract: OptionContract, value: HestonLeastSquaresValue) -> dict[str, object]:
    """Return an American row: the low estimate is the price, a value its rule does earn."""
    return {
        "type": contract.option_type.value, "barrier": "", "barrier_level": math.nan,
        "strike": contract.strike, "expiry": contract.expiry.isoformat(), "years": value.time,
        "price": value.low.value, "standard_error": value.low.standard_error,
        "plain": value.plain.value, "plain_standard_error": value.plain.standard_error,
        "bias": math.nan, "bias_standard_error": math.nan, "cos_vanilla": value.vanilla,
        "control": "martingale" if value.control_variate else "",
        "control_correlation": math.nan, "variance_ratio": value.low.variance_ratio,
        "scheme": value.scheme, "steps": value.steps, "paths": value.paths,
        "style": contract.style.value, "high_estimate": value.high.value,
        "high_standard_error": value.high.standard_error, "exercised_early": value.early,
        "exercise_dates": value.exercise_dates, "dates_without_rule": value.dates_without_rule,
        "outer_paths": value.outer_paths, "inner_paths": value.inner_paths,
    }  # fmt: skip


def _path_prices(contracts: Sequence[tuple[str, OptionContract]],
                 found: Mapping[str, HestonMonteCarloValue],
                 early: Mapping[str, _American],
                 bare: Mapping[str, tuple[float, float]]) -> pd.DataFrame:  # fmt: skip
    rows: dict[str, dict[str, object]] = {}
    for name, contract in contracts:
        if name in early:
            rows[name] = _american_price(contract, early[name].paths)
            continue
        value = found[name]
        barrier = require_plain_barrier(contract, "Heston's paths")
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
        if early:
            rows[name]["style"] = contract.style.value
        if bare:
            rows[name]["without_jumps"], rows[name]["without_jumps_error"] = bare[name]
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame


def _path_checks(contracts: Sequence[tuple[str, OptionContract]], market: Market,
                 parameters: HestonParameters,
                 found: Mapping[str, HestonMonteCarloValue],
                 early: Mapping[str, _American],
                 jumps: PriceJumps | None) -> pd.DataFrame:  # fmt: skip
    rows = []
    for name, contract in contracts:
        if name in early:
            paths = early[name].paths
            rows.append(heston_american.check_row(AMERICAN_CHECK, name, paths, early[name].grid,
                                                  grid_first=False))  # fmt: skip
            held = paths.european
            rows.append(_row("paths against cos", name, held.value, paths.vanilla,
                             held.quantile(CHECK_LEVEL) * held.standard_error,
                             "the same paths held to expiry, against the European option by COS: "
                             "it shows the scheme's bias"))  # fmt: skip
            continue
        value = found[name]
        estimate = value.price
        if contract.barrier is not None:
            grid = None if jumps is not None else heston_grid_options.second_route(
                contract, market, parameters)  # fmt: skip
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
                                 "vanilla by COS is its control" if jumps is None else
                                 "not checked: with jumps a barrier has neither a closed form nor "
                                 "a grid here; the vanilla by COS is its control"})  # fmt: skip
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
               found: Mapping[str, HestonMonteCarloValue],
               jumps: PriceJumps | None) -> pd.DataFrame:  # fmt: skip
    """Return the schemes' bias for the contracts in ``found``, the European ones."""
    schemes = [settings.scheme] + ([_COMPARISON] if settings.scheme != _COMPARISON else [])
    rows = []
    for name, contract in contracts:
        if name not in found:
            continue
        reference = found[name].vanilla if contract.barrier is None else math.nan
        for scheme in schemes:
            for steps in _ladder(settings):
                try:
                    check_heston_contract(contract, market, steps, jumps)
                except ValidationError:
                    continue  # a barrier's dates are not nodes of this grid
                value = _value(contract, market, parameters, settings, seed, name, jumps,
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
                   parameters: HestonParameters, settings: Settings, seed: int, points: int,
                   early: Mapping[str, _American],
                   jumps: PriceJumps | None) -> pd.DataFrame:  # fmt: skip
    """Return each value over the spots, on the contract's stream and fewer paths.

    Every spot reuses the contract's numbers, so the curve is smooth; a spot at or beyond a
    barrier is left out, since the contract is knocked there. An American contract's values are
    the grid's on the same dates, with no standard error.
    """
    paths = max(PROFILE_PATHS, settings.paths // PROFILE_SHARE)
    paths += paths % 2
    spots = np.linspace(0.5 * market.spot, 1.5 * market.spot, points)
    rows = []
    for name, contract in contracts:
        if name in early:
            sign = 1.0 if contract.option_type is OptionType.CALL else -1.0
            values = early[name].grid.value.grid.at(spots)[0]
            rows += [{"spot": float(spot), "contract": name, "value": float(found),
                      "standard_error": math.nan,
                      "payoff_at_expiry": max(sign * (float(spot) - contract.strike), 0.0),
                      "closed_form": math.nan}
                     for spot, found in zip(spots, values, strict=True)]  # fmt: skip
            continue
        for spot in spots:
            moved = replace(market, spot=float(spot))
            try:
                check_heston_contract(contract, moved, settings.steps, jumps)
            except ValidationError:
                continue
            value = _value(contract, moved, parameters, settings, seed, name, jumps, paths=paths)
            intrinsic = spot - contract.strike if contract.option_type is OptionType.CALL \
                else contract.strike - spot  # fmt: skip
            rows.append({"spot": float(spot), "contract": name, "value": value.price.value,
                         "standard_error": value.price.standard_error,
                         "payoff_at_expiry": max(float(intrinsic), 0.0),
                         "closed_form": value.vanilla if contract.barrier is None
                         else math.nan})  # fmt: skip
    return pd.DataFrame(rows).set_index("spot")


def monte_carlo_tables(contracts: Sequence[tuple[str, OptionContract]], market: Market,
                       parameters: HestonParameters, settings: Settings, seed: int, points: int,
                       jumps: PriceJumps | None = None) -> dict[str, pd.DataFrame]:  # fmt: skip
    """Return ``prices``, ``checks``, ``step_bias`` and ``profiles`` on paths.

    A run of American contracts only has no ``step_bias``; one with ``jumps`` adds the table
    ``jumps``.
    """
    early = {name: _american(name, contract, market, parameters, settings, seed)
             for name, contract in contracts if heston_american.is_american(contract)}  # fmt: skip
    found = {name: _value(contract, market, parameters, settings, seed, name, jumps)
             for name, contract in contracts if name not in early}  # fmt: skip
    bare = {} if jumps is None else {
        name: _without_jumps(contract, market, parameters, settings, seed, name)
        for name, contract in contracts}  # fmt: skip
    out = {
        "prices": _path_prices(contracts, found, early, bare),
        "checks": _path_checks(contracts, market, parameters, found, early, jumps),
    }
    if found:
        out["step_bias"] = _step_bias(contracts, market, parameters, settings, seed, found,
                                      jumps)  # fmt: skip
    out["profiles"] = _path_profiles(contracts, market, parameters, settings, seed, points, early,
                                     jumps)  # fmt: skip
    if jumps is not None:
        out["jumps"] = _jumps_table(contracts, market, jumps)
    return out


_SCHEME_NAMES = {"qe_m": "Andersen's QE scheme with the martingale correction",
                 "qe": "Andersen's QE scheme without the martingale correction",
                 "euler": "full-truncation Euler"}  # fmt: skip


def model_notice(parameters: HestonParameters, jumps: PriceJumps | None = None) -> str:
    """Return the notice's sentence on the model and its parameters."""
    p = parameters
    text = (f"Heston's stochastic volatility with v0 = {p.v0:g}, kappa = {p.kappa:g}, theta = "
            f"{p.theta:g}, sigma = {p.sigma:g} and rho = {p.rho:g}, stated, not estimated; the "
            f"Feller gap 2 kappa theta - sigma^2 is {p.feller_gap:.4g}, reported, not "
            "required.")  # fmt: skip
    if jumps is None:
        return text
    return (f"{text} The price also jumps (the model of Bates): {jumps.intensity:g} times a year "
            f"on average, by {100 * jumps.average:+g} % on average, with a standard deviation of "
            f"{100 * jumps.volatility:g} % in the logarithm, stated, not estimated. The value "
            "without jumps keeps every other parameter, so its difference mixes the jumps' shape "
            "with the variance they add.")  # fmt: skip


def notice(parameters: HestonParameters, settings: Settings | None, checked: int,
           on_grid: bool = False, early: bool = False,
           jumps: PriceJumps | None = None) -> str:  # fmt: skip
    """Return the run's notice: the model, its parameters, the method and its errors.

    ``on_grid`` says that a barrier was checked against the grid of 21.1, and ``early`` that the
    run has American contracts.
    """
    lead = model_notice(parameters, jumps)
    if settings is None:
        return (f"{lead} Values by the COS method, each with its series and range errors, and "
                "checked by Lewis's integral; delta and gamma are COS's, the parameters' "
                "derivatives central differences.")  # fmt: skip
    count = f"{checked} check" if checked == 1 else f"{checked} checks"
    barriers = (", and each barrier watched continuously against a grid in the spot and the "
                "variance") if on_grid else ""  # fmt: skip
    text = (f"{lead} Values on {settings.paths:,} pseudo-random paths of {settings.steps} steps "
            f"by {_SCHEME_NAMES[settings.scheme]}; every value has its standard error and its "
            "bias by halving the step. Each vanilla is checked against COS on a 99.99 % band, a "
            f"false alarm of 1 in 10,000 a check{barriers}; {count} here.")  # fmt: skip
    if early and settings.american is not None:
        a = settings.american
        text += (f" American options are exercised on {a.exercise_dates} equal dates, the last at "
                 "expiry and none today, which is worth a little less than at any time. Their "
                 "price is the low estimate, what a rule fitted on other paths earns; the high "
                 f"estimate takes {a.outer_paths} outer and {a.inner_paths} inner paths, and the "
                 "value lies between the two, within their errors. Their bias by halving the step "
                 "is not measured: the same paths held to expiry are checked against COS. The "
                 "range is checked against the grid on the same dates, and their profiles come "
                 "from that grid.")  # fmt: skip
    return text

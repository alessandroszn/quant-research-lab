"""Experiment kind ``option_pricing``: European options, their Greeks and their checks (17.1b).

The first kind of Level 17 (``docs/design/17.1-foundations-and-black-scholes.md``). A market (a
valuation date, a spot or futures price, a volatility, rates, dividends and a day count) and a
list of European contracts are valued by :mod:`qrlab.derivatives`, with Black-Scholes-Merton
(``model = "black_scholes"``) or Black-76 on a futures price (``model = "black76"``). It writes:

- ``prices``: per contract, the value and its Greeks in stated units (vega per 1.00 and per
  point, theta per year and per day, rho per 1.00 of a parallel shift of the rates);
- ``checks``: each value recomputed by a second route inside the run, with the difference and
  the tolerance: put-call parity for every call and put with the same strike and expiry, each
  Greek against a central finite difference, and the implied volatility's round trip;
- ``profiles``: per contract, the value today, the payoff at expiry, delta, gamma and vega
  over 41 spots from half to one and a half times the spot;
- ``implied``: when contracts give a ``market_price``, the volatility that reproduces it, or
  the reason none does.

**Numerical methods** (17.2c, ``docs/design/17.2-trees-and-finite-differences.md``): with
``method = "binomial"`` or ``"trinomial"`` and ``steps``, or ``method = "crank_nicolson"`` and
``[parameters.grid]``, contracts may be American (``style = "american"``) and, on the grid,
carry a barrier. The run then writes ``prices`` with the method and its steps, ``checks``
against the closed form or a second method within the method's measured error, ``profiles``
(value, payoff, delta, gamma), ``convergence`` (the value as the steps grow) and, for
American contracts, ``exercise_boundary`` (:mod:`qrlab.experiments.kinds._numerical_options`).
Without ``method`` the run is the closed forms', as before.

**Monte Carlo** (17.3b, ``docs/design/17.3-monte-carlo.md``): with ``method = "monte_carlo"``
and ``[parameters.monte_carlo]`` (paths, generator, antithetic, control_variate and, with
Sobol, replications), European contracts are estimated with a standard error on every number,
and the run needs ``[experiment] seed``. It writes ``prices``, ``checks`` (against the closed
form, on a 99.99 % band), ``greeks``, ``variance_reduction``, ``convergence`` and ``profiles``
(:mod:`qrlab.experiments.kinds._monte_carlo_options`).

**Exotic options** (17.4c, ``docs/design/17.4-exotic-options.md``): a contract may carry a
``payoff`` (digital, Asian, lookback, compound) and a barrier its ``rebate`` and
``monitoring``, the part of the life it is watched in, or two levels (21.4). The closed forms
and Monte Carlo value them in :mod:`qrlab.experiments.kinds._exotic_options`, with
the payoffs' own checks; the grid values continuous barriers and digitals. A run values exotic
contracts or vanilla ones, not both.

**Heston** (17.6c, ``docs/design/17.6-heston.md``): with ``model = "heston"`` and
``[parameters.heston]``, European contracts are valued under Heston's stochastic volatility,
by the characteristic function (COS, checked by Lewis's integral) or, with ``method =
"monte_carlo"``, on paths, where barriers are allowed. The model has no Black-Scholes
volatility, so ``volatility`` is left out (:mod:`qrlab.experiments.kinds._heston_options`).
With ``method = "adi"`` and ``[parameters.grid]`` they are valued on a grid in the spot and the
variance, barriers included (21.1, :mod:`qrlab.experiments.kinds._heston_grid`). American
contracts without a barrier are valued on that grid, or on paths between a low and a high estimate
(21.2, :mod:`qrlab.experiments.kinds._heston_american`); either method checks the other, so both
need the seed. ``[parameters.jumps]`` adds jumps in the price, the model of Bates (21.3), by the
characteristic function or on paths.

Every table is tagged ``descriptive``: a model evaluated on stated inputs, nothing estimated
(an implied volatility is an inversion). A model value is not a quote: the notice says which
model and which assumptions, and that this is not investment advice.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date
from functools import partial

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    ADI_SCHEMES,
    MIN_HESTON_SPACE_STEPS,
    MIN_NESTED_PATHS,
    SCHEMES,
    BarrierKind,
    CashDividends,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    OptionValue,
    PriceJumps,
    black76,
    black_scholes,
    bsm_implied_volatility,
    implied_volatility,
)
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _exotic_options as exotic
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds import _heston_american as heston_american
from qrlab.experiments.kinds import _heston_grid as heston_grid_options
from qrlab.experiments.kinds import _heston_options as heston_options
from qrlab.experiments.kinds import _monte_carlo_options as monte_carlo
from qrlab.experiments.kinds import _numerical_options as numerical
from qrlab.experiments.kinds import _option_market as option_market
from qrlab.experiments.kinds import _positions as positions
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._params import choice, day, number, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import KindSchema

__all__ = ["KIND", "SCHEMA"]

_NAME = "option_pricing"
_MODELS = {"black_scholes", "black76", "heston"}
_METHODS = {"closed_form", "binomial", "trinomial", "crank_nicolson", "monte_carlo", "adi"}
_KEY = re.compile(r"[a-z][a-z0-9_]*")
_GRID = 41  # spots in a profile, from half to one and a half times the spot
_TOLERANCE = {
    "parity": 1e-10,
    "delta": 1e-6,
    "gamma": 1e-4,
    "vega": 1e-6,
    "rho": 1e-6,
    "theta": 1e-3,
    "implied volatility": 1e-6,
    "position": positions.TOLERANCE,  # 17.7c: the same numbers summed by two routes
    "forward": positions.TOLERANCE,
}
"""Relative tolerance of each check; parity is relative to the strike."""
_FLOOR = 1e-9  # absolute tolerance, times the spot, for Greeks near zero
_STEP = {"spot": 1e-4, "gamma": 1e-3, "volatility": 1e-4, "rate": 1e-4}

_NOTICE = {
    "black_scholes": (
        "Black-Scholes-Merton values of European options: the underlying follows a lognormal "
        "process with a constant volatility, rates are the stated zero rates held fixed, and "
        "there are no costs."
    ),
    "black76": (
        "Black-76 values of European options on a futures price: the futures price follows a "
        "lognormal process with a constant volatility, discounted at the stated zero rate."
    ),
}
_ESCROWED_NOTICE = (
    "Cash dividends follow the escrowed model: the spot minus their present value is lognormal, "
    "an approximation (Hull)."
)
_CHECKS_NOTICE = (
    "Each value is checked inside the run by a second route (put-call parity, finite-difference "
    "Greeks, the implied volatility's round trip); the checks table shows every difference."
)
_QUOTE_NOTICE = "A model value is not a market quote."


@dataclass(frozen=True)
class _Contract:
    name: str
    contract: OptionContract
    market_price: float | None


@dataclass(frozen=True)
class _Parameters:
    model: str
    market: Market
    contracts: tuple[_Contract, ...]
    method: numerical.Method | None = None  # None: the closed forms (17.1) or Monte Carlo
    # with method = "monte_carlo": Black-Scholes's (17.3b) or Heston's paths (17.6c)
    monte_carlo: monte_carlo.Settings | heston_options.Settings | None = None
    heston: HestonParameters | None = None  # with model = "heston" (17.6c)
    heston_grid: heston_grid_options.Settings | None = None  # and method = "adi" (21.1)
    jumps: PriceJumps | None = None  # with model = "heston", but not on the grid (21.3)
    position: positions.Position | None = None  # legs combined, closed forms only (17.7c)


def _contracts(value: object, underlying: str, currency: str) -> tuple[_Contract, ...]:
    if not isinstance(value, list) or not value:
        raise ValidationError("contracts must be a non-empty list of tables")
    out, names = [], set()
    for item in value:
        if not isinstance(item, dict):
            raise ValidationError("each contract must be a table")
        require_keys(
            item,
            required={"name", "type", "expiry"},
            optional={"strike", "market_price", "style", "barrier", "payoff"},
            where="a contract",
        )
        name = text(item, "name")
        if not _KEY.fullmatch(name):
            raise ValidationError(
                f"contract name {name!r}: lower-case letters, digits and underscores, starting "
                "with a letter"
            )
        if name in names:
            raise ValidationError(f"contract name {name!r} is given twice")
        names.add(name)
        option_type = OptionType(choice(item, "type", {"call", "put"}))
        style = ExerciseStyle.EUROPEAN
        if "style" in item:
            style = ExerciseStyle(choice(item, "style", {"european", "american"}))
        payoff, implied = exotic.payoff(item)
        if implied is not None:  # a floating lookback: its running extreme is the strike
            if "strike" in item:
                raise ValidationError(
                    f"contract {name}: a floating-strike lookback has no strike; its running "
                    "extreme is payoff.extreme"
                )
            strike = implied
        elif "strike" not in item:
            raise ValidationError(f"contract {name}: strike is required")
        else:
            strike = number(item, "strike")
        try:
            contract = OptionContract(
                option_type,
                style,
                strike,
                day(item, "expiry"),
                underlying,
                currency,
                exotic.barrier(item),
                payoff,
            )
        except ValidationError as exc:
            raise ValidationError(f"contract {name}: {exc}") from None
        price = number(item, "market_price") if "market_price" in item else None
        if price is not None and price <= 0:
            raise ValidationError(f"contract {name}: market_price must be above zero")
        out.append(_Contract(name, contract, price))
    return tuple(out)


def _method(parameters: Mapping[str, object]) -> numerical.Method | None:
    name = choice(parameters, "method", _METHODS) if "method" in parameters else "closed_form"
    if name == "adi":
        raise ValidationError(
            'method = "adi" is a grid in the spot and the variance: it needs model = "heston"'
        )
    has_steps, has_grid = "steps" in parameters, "grid" in parameters
    if name in ("binomial", "trinomial"):
        if not has_steps or has_grid:
            raise ValidationError(f'method = "{name}" needs steps, and no grid')
        return numerical.Method(name, whole(parameters, "steps", minimum=2))
    if name == "crank_nicolson":
        if not has_grid or has_steps:
            raise ValidationError(
                'method = "crank_nicolson" needs [parameters.grid] with spot_steps and '
                "time_steps, and no steps"
            )
        grid = table(parameters, "grid", required={"spot_steps", "time_steps"}, optional=set())
        return numerical.Method(name, whole(grid, "spot_steps", minimum=4),
                                whole(grid, "time_steps", minimum=2))  # fmt: skip
    if has_steps or has_grid:
        if name == "monte_carlo":
            raise ValidationError("steps and grid belong to a tree or a grid, not to monte_carlo")
        raise ValidationError("steps and grid belong to a numerical method: set method")
    return None


def _monte_carlo(parameters: Mapping[str, object]) -> monte_carlo.Settings | None:
    wanted = parameters.get("method") == "monte_carlo"
    if wanted != ("monte_carlo" in parameters):
        raise ValidationError(
            'method = "monte_carlo" needs [parameters.monte_carlo], and the table needs that method'
        )
    return monte_carlo.parse(parameters) if wanted else None


def _market(parameters: Mapping[str, object], volatility: float,
            dividends: DividendYield | CashDividends | None) -> Market:  # fmt: skip
    return Market(
        valuation_date=day(parameters, "valuation_date"),
        spot=number(parameters, "spot"),
        volatility=volatility,
        rates=option_market.parse_rates(parameters["rates"]),
        dividends=dividends,
        day_count=option_market.DAY_COUNTS[
            choice(parameters, "day_count", set(option_market.DAY_COUNTS))
        ],
    )


def _has_american(contracts: tuple[_Contract, ...]) -> bool:
    return any(heston_american.is_american(item.contract) for item in contracts)


def _parse_heston(parameters: Mapping[str, object]) -> _Parameters:
    """Parse ``model = "heston"`` (17.6c): its parameters, and paths if the method says so."""
    if "volatility" in parameters:
        raise ValidationError(
            'model = "heston" has no Black-Scholes volatility: its variance is v0 and moves; '
            "leave volatility out"
        )
    if "heston" not in parameters:
        raise ValidationError('model = "heston" needs [parameters.heston] with v0, kappa, '
                              "theta, sigma and rho")  # fmt: skip
    model = heston_options.parse_parameters(parameters)
    jumps = heston_options.parse_jumps(parameters)
    name = choice(parameters, "method", _METHODS) if "method" in parameters else "closed_form"
    if name not in ("closed_form", "monte_carlo", "adi") or "steps" in parameters:
        raise ValidationError(
            'under Heston, method is "closed_form" (COS, checked by Lewis\'s integral), '
            '"monte_carlo" (paths) or "adi" (a grid in the spot and the variance); the trees and '
            "the grid of crank_nicolson value Black-Scholes"
        )
    if name == "adi" and jumps is not None:
        raise ValidationError(
            'method = "adi" has no jumps: a grid would need an integral over every price at each '
            'step. With [parameters.jumps], method is "closed_form" or "monte_carlo"'
        )
    if (name == "adi") != ("grid" in parameters):
        raise ValidationError(
            'under Heston, method = "adi" needs [parameters.grid] with spot_steps, '
            "variance_steps, time_steps and scheme, and the table needs that method"
        )
    if (name == "monte_carlo") != ("monte_carlo" in parameters):
        raise ValidationError(
            'method = "monte_carlo" needs [parameters.monte_carlo], and the table needs that method'
        )
    settings = heston_options.parse_monte_carlo(parameters) if name == "monte_carlo" else None
    grid = heston_grid_options.parse_grid(parameters) if name == "adi" else None
    positions.parse_position(parameters, {}, closed_form=False, futures=False)  # refused
    # The market's volatility is not used under Heston; it holds today's, the square root of v0
    market = _market(parameters, math.sqrt(model.v0 if model.v0 > 0 else model.theta),
                     option_market.parse_dividends(parameters))  # fmt: skip
    contracts = _contracts(
        parameters["contracts"], text(parameters, "underlying"), text(parameters, "currency")
    )
    for item in contracts:
        if item.market_price is not None:
            raise ValidationError(
                f"contract {item.name}: market_price is inverted with black_scholes and black76 "
                "only"
            )
        if grid is not None:
            heston_grid_options.check_contract(item.name, item.contract, market)
        else:
            heston_options.check_contract(item.name, item.contract, market, model, settings, jumps)
    if settings is not None and settings.american is not None and not _has_american(contracts):
        raise ValidationError(
            '[parameters.monte_carlo.american] belongs to contracts with style = "american", and '
            "there are none"
        )
    return _Parameters("heston", market, contracts, monte_carlo=settings, heston=model,
                       heston_grid=grid, jumps=jumps)  # fmt: skip


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={
            "model",
            "underlying",
            "currency",
            "valuation_date",
            "spot",
            "day_count",
            "rates",
            "contracts",
        },
        optional={
            "volatility",
            "dividends",
            "method",
            "steps",
            "grid",
            "monte_carlo",
            "heston",
            "jumps",
            "position",
        },
        where="[parameters]",
    )
    model = choice(parameters, "model", _MODELS)
    if model == "heston":
        return _parse_heston(parameters)
    if "heston" in parameters:
        raise ValidationError('[parameters.heston] belongs to model = "heston"')
    if "jumps" in parameters:
        raise ValidationError('[parameters.jumps] adds jumps to model = "heston"')
    if "volatility" not in parameters:
        raise ValidationError(f'volatility is required with model = "{model}"')
    method = _method(parameters)
    simulated = _monte_carlo(parameters)
    if (method is not None or simulated is not None) and model != "black_scholes":
        raise ValidationError("the numerical methods value options on a spot: model = "
                              '"black_scholes"')  # fmt: skip
    dividends = option_market.parse_dividends(parameters)
    if model == "black76" and dividends is not None:
        raise ValidationError("a futures price carries no dividends: leave them out with black76")
    market = _market(parameters, number(parameters, "volatility"), dividends)
    contracts = _contracts(
        parameters["contracts"], text(parameters, "underlying"), text(parameters, "currency")
    )
    position = positions.parse_position(
        parameters,
        {c.name: c.contract for c in contracts},
        closed_form=method is None and simulated is None,
        futures=model == "black76",
    )
    if method is None and any(exotic.is_exotic(c.contract) for c in contracts):
        _check_exotic(model, market, contracts, simulated)
        return _Parameters(model, market, contracts, method, simulated)
    for item in contracts:  # dates and dividends checked now, not at the run
        if simulated is not None:
            if item.market_price is not None:
                raise ValidationError(
                    f"contract {item.name}: market_price is inverted with the closed forms only"
                )
            monte_carlo.check_contract(item.name, item.contract, market)
            continue
        if method is None:
            if item.contract.style is ExerciseStyle.AMERICAN:
                raise ValidationError(
                    f"contract {item.name}: American exercise needs a tree or a grid: set method"
                )
            _value(model, item.contract, market)
            continue
        if item.market_price is not None:
            raise ValidationError(
                f"contract {item.name}: market_price is inverted with the closed forms only"
            )
        try:
            numerical.check_method(method, item.contract)
            numerical.value(method, item.contract, market)
        except ValidationError as exc:
            raise ValidationError(f"contract {item.name}: {exc}") from None
    return _Parameters(model, market, contracts, method, simulated, position=position)


def _check_exotic(model: str, market: Market, contracts: tuple[_Contract, ...],
                  simulated: monte_carlo.Settings | None) -> None:  # fmt: skip
    """Refuse what the closed forms or Monte Carlo cannot value among exotic contracts."""
    if model != "black_scholes":
        raise ValidationError('exotic options are valued on a spot: model = "black_scholes"')
    for item in contracts:
        if not exotic.is_exotic(item.contract):
            raise ValidationError(
                f"contract {item.name} is a vanilla option: a run values exotic contracts or "
                "vanilla ones, not both; give it a run of its own"
            )
        if item.market_price is not None:
            raise ValidationError(
                f"contract {item.name}: market_price is inverted for vanilla options only"
            )
        if simulated is None:
            exotic.check_closed_form(item.name, item.contract, market)
        else:
            exotic.check_monte_carlo(item.name, item.contract, market, simulated)


def _value(model: str, contract: OptionContract, market: Market) -> OptionValue:
    if model == "black_scholes":
        return black_scholes(contract, market)
    return black76(
        contract,
        futures_price=market.spot,
        volatility=market.volatility,
        rates=market.rates,
        valuation_date=market.valuation_date,
        day_count=market.day_count,
    )


def _prices(p: _Parameters) -> tuple[pd.DataFrame, dict[str, OptionValue]]:
    values, rows = {}, {}
    for item in p.contracts:
        value = _value(p.model, item.contract, p.market)
        values[item.name] = value
        rows[item.name] = {
            "type": item.contract.option_type.value,
            "strike": item.contract.strike,
            "expiry": item.contract.expiry.isoformat(),
            "years": value.time,
            "price": value.price,
            "delta": value.delta,
            "gamma": value.gamma,
            "vega": value.vega,
            "vega_per_point": value.vega_per_point,
            "theta": value.theta,
            "theta_per_day": value.theta_per_day,
            "rho": value.rho,
            "d1": value.d1,
            "d2": value.d2,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame, values


def _row(
    check: str, contract: str, ours: float, other: float, scale: float, floor: float = 0.0
) -> dict[str, object]:
    """One check: relative tolerance times ``scale``, plus an absolute ``floor``."""
    tolerance = _TOLERANCE[check] * scale + floor
    difference = ours - other
    return {
        "check": check,
        "contract": contract,
        "value": ours,
        "second_route": other,
        "difference": difference,
        "tolerance": tolerance,
        "passed": bool(abs(difference) <= tolerance),
        "note": "",
    }


def _escrowed_forward_gap(p: _Parameters, contract: OptionContract) -> float:
    """Return c - p by parity: S* e^{-qT} - K e^{-rT}, or e^{-rT}(F - K) for Black-76."""
    market = p.market
    t = market.time_to(contract.expiry)
    discount = market.rates.discount(t)
    if p.model == "black76":
        return discount * (market.spot - contract.strike)
    present = sum(a * market.rates.discount(ti) for ti, a in market.cash_flows(contract.expiry))
    q = market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0
    return (market.spot - present) * math.exp(-q * t) - contract.strike * discount


def _parity(p: _Parameters, values: Mapping[str, OptionValue]) -> list[dict[str, object]]:
    rows = []
    calls = {
        (c.contract.strike, c.contract.expiry): c
        for c in p.contracts
        if c.contract.option_type is OptionType.CALL
    }
    for put in p.contracts:
        key = (put.contract.strike, put.contract.expiry)
        if put.contract.option_type is OptionType.PUT and key in calls:
            call = calls[key]
            gap = values[call.name].price - values[put.name].price
            rows.append(
                _row(
                    "parity",
                    f"{call.name} - {put.name}",
                    gap,
                    _escrowed_forward_gap(p, call.contract),
                    max(p.market.spot, put.contract.strike),
                )
            )
    return rows


def _central(price: Callable[[float], float], at: float, step: float) -> float:
    return (price(at + step) - price(at - step)) / (2.0 * step)


def _greeks(p: _Parameters, values: Mapping[str, OptionValue]) -> list[dict[str, object]]:
    rows = []
    market = p.market
    spot = market.spot
    floor = _FLOOR * spot
    for item in p.contracts:
        value = values[item.name]

        def price(m: Market, c: OptionContract = item.contract) -> float:
            return _value(p.model, c, m).price

        def at(**changes: object) -> Market:
            return replace(market, **changes)  # type: ignore[arg-type]

        h, g = spot * _STEP["spot"], spot * _STEP["gamma"]
        delta = _central(lambda x: price(at(spot=x)), spot, h)
        gamma = (price(at(spot=spot + g)) - 2 * value.price + price(at(spot=spot - g))) / g**2
        vega = _central(lambda v: price(at(volatility=v)), market.volatility, _STEP["volatility"])
        rho = _central(lambda d: price(at(rates=market.rates.shifted(d))), 0.0, _STEP["rate"])
        for name, ours, other in (
            ("delta", value.delta, delta),
            ("gamma", value.gamma, gamma),
            ("vega", value.vega, vega),
            ("rho", value.rho, rho),
        ):
            rows.append(_row(name, item.name, ours, other, abs(other), floor))
        rows.append(_theta(p, item, value, price, at, floor))
    return rows


def _unchecked(check: str, contract: str, value: float, reason: str) -> dict[str, object]:
    return {
        "check": check,
        "contract": contract,
        "value": value,
        "second_route": math.nan,
        "difference": math.nan,
        "tolerance": math.nan,
        "passed": None,
        "note": f"not checked: {reason}",
    }


def _theta(
    p: _Parameters,
    item: _Contract,
    value: OptionValue,
    price: Callable[[Market], float],
    at: Callable[..., Market],
    floor: float,
) -> dict[str, object]:
    """Theta against the valuation date moved one day either side, every rate held."""
    market = p.market
    if not isinstance(market.rates, FlatRate):
        return _unchecked(
            "theta",
            item.name,
            value.theta,
            "on a curve the zero rate moves with the time to expiry, while theta holds it",
        )
    try:
        later = price(at(valuation_date=_shift(market.valuation_date, 1)))
        earlier = price(at(valuation_date=_shift(market.valuation_date, -1)))
    except ValidationError as exc:  # a dividend or the expiry one day away
        return _unchecked("theta", item.name, value.theta, str(exc))
    theta = (later - earlier) / (2 * market.day_count.day)
    return _row("theta", item.name, value.theta, theta, abs(theta), floor)


def _shift(day_: date, days: int) -> date:
    return date.fromordinal(day_.toordinal() + days)


def _implied_round_trip(
    p: _Parameters, values: Mapping[str, OptionValue]
) -> list[dict[str, object]]:
    rows = []
    for item in p.contracts:
        price = values[item.name].price
        try:
            sigma = _implied(p, item.contract, price)
        except ValidationError as exc:
            rows.append(_unchecked("implied volatility", item.name, math.nan, str(exc)))
            continue
        rows.append(
            _row("implied volatility", item.name, sigma, p.market.volatility, p.market.volatility)
        )
    return rows


def _implied(p: _Parameters, contract: OptionContract, price: float) -> float:
    if p.model == "black_scholes":
        return implied_volatility(price, contract, p.market)
    # Black-76 is Black-Scholes-Merton with S = F and q = r: a second route by that identity
    market = p.market
    t = market.time_to(contract.expiry)
    r = market.rates.zero_rate(t)
    return bsm_implied_volatility(
        price,
        contract.option_type,
        spot=market.spot,
        strike=contract.strike,
        time=t,
        rate=r,
        dividend_yield=r,
    )


def _checks(
    p: _Parameters, values: Mapping[str, OptionValue], extra: list[dict[str, object]]
) -> pd.DataFrame:
    rows = [*_parity(p, values), *_greeks(p, values), *_implied_round_trip(p, values), *extra]
    frame = pd.DataFrame(rows)
    frame.index = pd.Index([f"{r['check']}: {r['contract']}" for r in rows], name="id")
    return frame


def _profiles(p: _Parameters) -> pd.DataFrame:
    spots = np.linspace(0.5 * p.market.spot, 1.5 * p.market.spot, _GRID)
    rows = []
    for item in p.contracts:
        strike = item.contract.strike
        for spot in spots:
            value = _value(p.model, item.contract, replace(p.market, spot=float(spot)))
            intrinsic = (
                spot - strike if item.contract.option_type is OptionType.CALL else strike - spot
            )
            rows.append(
                {
                    "spot": float(spot),
                    "contract": item.name,
                    "value": value.price,
                    "payoff_at_expiry": max(float(intrinsic), 0.0),
                    "delta": value.delta,
                    "gamma": value.gamma,
                    "vega": value.vega,
                }
            )
    return pd.DataFrame(rows).set_index("spot")


def _implied_table(p: _Parameters) -> pd.DataFrame | None:
    given = [c for c in p.contracts if c.market_price is not None]
    if not given:
        return None
    rows = {}
    for item in given:
        assert item.market_price is not None
        try:
            sigma, note = _implied(p, item.contract, item.market_price), ""
        except ValidationError as exc:
            sigma, note = math.nan, str(exc)
        rows[item.name] = {
            "market_price": item.market_price,
            "implied_volatility": sigma,
            "model_price": _value(p.model, item.contract, p.market).price,
            "note": note,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame


def _heston_run(p: _Parameters, parameters: HestonParameters,
                seed: int | None) -> ExperimentOutput:  # fmt: skip
    """Run under Heston: by the characteristic function, on paths (17.6c) or a grid (21.1)."""
    contracts = [(c.name, c.contract) for c in p.contracts]
    settings, grid = p.monte_carlo, p.heston_grid
    if grid is not None:
        frames = heston_grid_options.tables(contracts, p.market, parameters, grid, _GRID, seed)
    elif settings is None:
        frames = heston_options.closed_form_tables(contracts, p.market, parameters, _GRID, p.jumps)
    else:
        assert isinstance(settings, heston_options.Settings)
        assert seed is not None  # the runner requires it (seed_needed)
        frames = heston_options.monte_carlo_tables(contracts, p.market, parameters, settings,
                                                   seed, _GRID, p.jumps)  # fmt: skip
    tag = "descriptive"
    tables = {name: Tagged(frame, tag) for name, frame in frames.items()}
    checks = frames["checks"]
    scalars, failed = _summary(checks, len(contracts))
    checked = int(checks["passed"].notna().sum())
    if grid is None:
        assert not isinstance(settings, monte_carlo.Settings)
        on_grid = bool((checks["check"] == heston_options.GRID_CHECK).any())
        notice = [heston_options.notice(parameters, settings, checked, on_grid,
                                        _has_american(p.contracts), p.jumps)]  # fmt: skip
    else:
        notice = [heston_options.model_notice(parameters),
                  heston_grid_options.notice(grid, contracts, checked)]  # fmt: skip
    if failed:
        notice.append(f"{failed} checks failed: see the checks table before using these values.")
    notice.extend((_QUOTE_NOTICE, ADVICE))
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _numerical_run(p: _Parameters, method: numerical.Method) -> ExperimentOutput:
    """Run with a tree or a grid (17.2c)."""
    contracts = [(c.name, c.contract) for c in p.contracts]
    values = {name: numerical.value(method, contract, p.market) for name, contract in contracts}
    rows, barriers = {}, exotic.barrier_columns(contracts)
    for name, contract in contracts:
        value = values[name]
        rows[name] = {
            "type": contract.option_type.value,
            "style": contract.style.value,
            **barriers[name],
            "strike": contract.strike,
            "expiry": contract.expiry.isoformat(),
            "years": value.time,
            "price": value.price,
            "delta": value.delta,
            "gamma": value.gamma,
            "vega": value.vega,
            "vega_per_point": value.vega_per_point,
            "theta": value.theta,
            "theta_per_day": value.theta_per_day,
            "rho": value.rho,
            "method": value.method,
            "steps": value.steps,
        }
        if method.time_steps is not None:
            rows[name]["time_steps"] = method.time_steps
    prices = pd.DataFrame.from_dict(rows, orient="index")
    prices.index.name = "contract"
    checks = numerical.checks(method, contracts, p.market, values)
    tag = "descriptive"
    tables = {
        "prices": Tagged(prices, tag),
        "checks": Tagged(checks, tag),
        "profiles": Tagged(numerical.profiles_table(method, contracts, p.market, _GRID), tag),
        "convergence": Tagged(numerical.convergence_table(method, contracts, p.market), tag),
    }
    boundary = numerical.boundary_table(values)
    if boundary is not None:
        tables["exercise_boundary"] = Tagged(boundary, tag)
    done = checks["passed"].dropna()
    failed = int((~done.astype(bool)).sum())
    scalars = {
        "contracts": Tagged(float(len(contracts)), tag),
        "checks_passed": Tagged(float(done.astype(bool).sum()), tag),
        "checks_failed": Tagged(float(failed), tag),
    }
    notice = [numerical.notice(method, contracts)]
    if isinstance(p.market.dividends, CashDividends):
        notice.append(_ESCROWED_NOTICE)
    if failed:
        notice.append(f"{failed} checks failed: see the checks table before using these values.")
    notice.extend((_QUOTE_NOTICE, ADVICE))
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _monte_carlo_run(p: _Parameters, settings: monte_carlo.Settings,
                     seed: int) -> ExperimentOutput:  # fmt: skip
    """Run by Monte Carlo (17.3b)."""
    contracts = [(c.name, c.contract) for c in p.contracts]
    found = monte_carlo.values(settings, contracts, p.market, seed)
    checks = monte_carlo.checks(contracts, p.market, found)
    tag = "descriptive"
    tables = {
        "prices": Tagged(monte_carlo.prices_table(settings, contracts, found), tag),
        "checks": Tagged(checks, tag),
        "greeks": Tagged(monte_carlo.greeks_table(contracts, p.market, found, settings), tag),
        "variance_reduction": Tagged(
            monte_carlo.variance_table(settings, contracts, p.market, seed), tag
        ),
        "convergence": Tagged(
            monte_carlo.convergence_table(settings, contracts, p.market, seed), tag
        ),
        "profiles": Tagged(
            monte_carlo.profiles_table(settings, contracts, p.market, seed, _GRID), tag
        ),
    }
    done = checks["passed"]
    failed = int((~done.astype(bool)).sum())
    scalars = {
        "contracts": Tagged(float(len(contracts)), tag),
        "checks_passed": Tagged(float(done.astype(bool).sum()), tag),
        "checks_failed": Tagged(float(failed), tag),
    }
    notice = [monte_carlo.notice(settings, len(checks))]
    if isinstance(p.market.dividends, CashDividends):
        notice.append(_ESCROWED_NOTICE)
    if failed:
        notice.append(f"{failed} checks failed: see the checks table before using these values.")
    notice.extend((_QUOTE_NOTICE, ADVICE))
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _summary(checks: pd.DataFrame, count: int) -> tuple[dict[str, Tagged], int]:
    done = checks["passed"].dropna()
    failed = int((~done.astype(bool)).sum())
    tag = "descriptive"
    return {
        "contracts": Tagged(float(count), tag),
        "checks_passed": Tagged(float(done.astype(bool).sum()), tag),
        "checks_failed": Tagged(float(failed), tag),
    }, failed


def _exotic_run(p: _Parameters, seed: int | None) -> ExperimentOutput:
    """Run exotic contracts by the closed forms or by Monte Carlo (17.4c)."""
    contracts = [(c.name, c.contract) for c in p.contracts]
    tag = "descriptive"
    settings = p.monte_carlo
    assert not isinstance(settings, heston_options.Settings)
    if settings is None:
        values = exotic.closed_form_values(contracts, p.market)
        checks = exotic.closed_form_checks(contracts, p.market, values)
        tables = {
            "prices": Tagged(exotic.closed_form_prices(contracts, values), tag),
            "checks": Tagged(checks, tag),
            "profiles": Tagged(exotic.closed_form_profiles(contracts, p.market, _GRID), tag),
        }
    else:
        assert seed is not None  # the runner requires it (seed_needed)
        found = exotic.monte_carlo_values(settings, contracts, p.market, seed)
        checks = exotic.monte_carlo_checks(contracts, p.market, found)
        tables = {
            "prices": Tagged(exotic.monte_carlo_prices(settings, contracts, p.market, found), tag),
            "checks": Tagged(checks, tag),
            "variance_reduction": Tagged(
                exotic.monte_carlo_variance(settings, contracts, p.market, seed), tag
            ),
            "convergence": Tagged(
                exotic.monte_carlo_convergence(settings, contracts, p.market, seed), tag
            ),
            "profiles": Tagged(
                exotic.monte_carlo_profiles(settings, contracts, p.market, seed), tag
            ),
        }
    scalars, failed = _summary(checks, len(contracts))
    notice = [exotic.notice(contracts, settings, int(checks["passed"].notna().sum()))]
    if isinstance(p.market.dividends, CashDividends):
        notice.append(_ESCROWED_NOTICE)
    if failed:
        notice.append(f"{failed} checks failed: see the checks table before using these values.")
    notice.extend((_QUOTE_NOTICE, ADVICE))
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    if p.heston is not None:
        return _heston_run(p, p.heston, context.seed)
    if p.method is None and any(exotic.is_exotic(c.contract) for c in p.contracts):
        return _exotic_run(p, context.seed)
    if p.monte_carlo is not None:
        assert context.seed is not None  # the runner requires it (seed_needed)
        assert isinstance(p.monte_carlo, monte_carlo.Settings)
        return _monte_carlo_run(p, p.monte_carlo, context.seed)
    if p.method is not None:
        return _numerical_run(p, p.method)
    prices, values = _prices(p)
    profiles = _profiles(p)
    tag = "descriptive"
    extra: list[dict[str, object]] = []
    held: dict[str, pd.DataFrame] = {}
    if p.position is not None:
        contracts = {c.name: c.contract for c in p.contracts}
        position, summary = positions.position_tables(
            p.position, contracts, p.market, lambda c, m: _value(p.model, c, m),
            np.linspace(0.5 * p.market.spot, 1.5 * p.market.spot, _GRID),
        )  # fmt: skip
        gap = partial(_escrowed_forward_gap, p)
        extra = positions.check_rows(p.position, contracts, position, profiles, gap, values, _row)
        held = {"position": position, "position_summary": summary}
    checks = _checks(p, values, extra)
    tables = {
        "prices": Tagged(prices, tag),
        "checks": Tagged(checks, tag),
        "profiles": Tagged(profiles, tag),
        **{name: Tagged(frame, tag) for name, frame in held.items()},
    }
    implied = _implied_table(p)
    if implied is not None:
        tables["implied"] = Tagged(implied, tag)
    done = checks["passed"].dropna()
    failed = int((~done.astype(bool)).sum())
    scalars = {
        "contracts": Tagged(float(len(p.contracts)), tag),
        "checks_passed": Tagged(float(done.astype(bool).sum()), tag),
        "checks_failed": Tagged(float(failed), tag),
    }
    notice = [_NOTICE[p.model]]
    if isinstance(p.market.dividends, CashDividends):
        notice.append(_ESCROWED_NOTICE)
    notice.append(_CHECKS_NOTICE)
    if p.position is not None:
        notice.append(positions.NOTICE)
    if failed:
        notice.append(f"{failed} checks failed: see the checks table before using these values.")
    notice.extend((_QUOTE_NOTICE, ADVICE))
    return ExperimentOutput(tables=tables, scalars=scalars, notice=" ".join(notice))


_MONITORING = s.number(
    "monitoring",
    'Optional: "continuous" (the default) or the number of equally spaced dates up to expiry.',
    'Facoltativo: "continuous" (predefinito) o il numero di date equispaziate fino alla scadenza.',
    minimum=1,
    unit="dates",
    required=False,
    also=("continuous",),
)
_PAYOFFS = {
    "digital": (
        s.choice("pays", "cash or the asset.", "contanti o il titolo.", ("asset", "cash")),
        s.number(
            "amount",
            "With cash: the amount paid.",
            "Con cash: l'importo pagato.",
            minimum=0.0,
            open_minimum=True,
            unit="currency units",
            required=False,
        ),
    ),
    "asian": (
        s.choice(
            "average",
            "The average paid on.",
            "La media su cui paga.",
            ("arithmetic", "geometric"),
        ),
        s.integer(
            "fixings",
            "Equally spaced fixings, the last at expiry.",
            "Fixing equispaziati, l'ultimo a scadenza.",
            minimum=1,
            unit="fixings",
        ),
    ),
    "lookback": (
        s.choice(
            "strike",
            "fixed (paid on the extreme) or floating (the extreme is the strike).",
            "fixed (paga sull'estremo) o floating (l'estremo è lo strike).",
            ("fixed", "floating"),
        ),
        s.number(
            "extreme",
            "The running maximum (fixed call, floating put) or minimum seen so far.",
            "Il massimo (call fisso, put variabile) o minimo osservato finora.",
            minimum=0.0,
            open_minimum=True,
            unit="currency units",
        ),
        _MONITORING,
    ),
    "compound": (
        s.choice(
            "underlying_type",
            "The underlying option: call or put.",
            "L'opzione sottostante: call o put.",
            ("call", "put"),
        ),
        s.number(
            "underlying_strike",
            "The underlying option's strike.",
            "Lo strike dell'opzione sottostante.",
            minimum=0.0,
            open_minimum=True,
            unit="currency units",
        ),
        s.day(
            "underlying_expiry",
            "The underlying option's expiry, after the contract's.",
            "La scadenza dell'opzione sottostante, dopo quella del contratto.",
        ),
    ),
}

SCHEMA = KindSchema(
    inputs=(),
    parameters=(
        s.choice(
            "model",
            "black_scholes on a spot, black76 on a futures price, or heston (stochastic "
            "volatility, with [parameters.heston]).",
            "black_scholes su uno spot, black76 su un prezzo futures, o heston (volatilità "
            "stocastica, con [parameters.heston]).",
            tuple(sorted(_MODELS)),
        ),
        s.text("underlying", "The underlying's name.", "Il nome del sottostante."),
        s.currency(
            "currency",
            "The currency of the strikes and the values.",
            "La valuta degli strike e dei valori.",
        ),
        s.day("valuation_date", "The date of the values.", "La data dei valori."),
        s.number(
            "spot",
            "The spot price (the futures price with black76).",
            "Il prezzo spot (il prezzo futures con black76).",
            minimum=0.0,
            open_minimum=True,
            unit="currency units",
        ),
        s.number(
            "volatility",
            "The volatility a year; none with heston, whose variance is its own.",
            "La volatilità annua; nessuna con heston, che ha la sua varianza.",
            minimum=0.0,
            open_minimum=True,
            unit="fraction",
            required=False,
        ),
        s.table(
            "heston",
            "With heston: the model's five parameters, a year.",
            "Con heston: i cinque parametri del modello, all'anno.",
            (
                s.number(
                    "v0",
                    "Today's variance, at least 0.",
                    "La varianza di oggi, almeno 0.",
                    minimum=0.0,
                    unit="fraction",
                ),
                s.number(
                    "kappa",
                    "The speed of mean reversion, above 0.",
                    "La velocità di ritorno alla media, sopra 0.",
                    minimum=0.0,
                    open_minimum=True,
                ),
                s.number(
                    "theta",
                    "The long-run variance, above 0.",
                    "La varianza di lungo periodo, sopra 0.",
                    minimum=0.0,
                    open_minimum=True,
                    unit="fraction",
                ),
                s.number(
                    "sigma",
                    "The volatility of variance, at least 0.",
                    "La volatilità della varianza, almeno 0.",
                    minimum=0.0,
                ),
                s.number(
                    "rho",
                    "The correlation of the spot and the variance, between -1 and 1.",
                    "La correlazione tra spot e varianza, tra -1 e 1.",
                    minimum=-1.0,
                    maximum=1.0,
                    open_minimum=True,
                    open_maximum=True,
                ),
            ),
            required=False,
        ),
        s.table(
            "jumps",
            "With heston: sudden jumps in the price (the model of Bates); by closed_form or "
            "monte_carlo, not on the grid, and not with American options.",
            "Con heston: salti improvvisi del prezzo (il modello di Bates); con closed_form o "
            "monte_carlo, non sulla griglia, e non con opzioni americane.",
            (
                s.number(
                    "intensity",
                    "How many jumps a year, on average; at least 0.",
                    "Quanti salti all'anno, in media; almeno 0.",
                    minimum=0.0,
                ),
                s.number(
                    "average",
                    "The average jump, as a share of the price: below zero, a fall.",
                    "Il salto medio, come quota del prezzo: sotto zero, un calo.",
                    minimum=-1.0,
                    open_minimum=True,
                    unit="fraction",
                ),
                s.number(
                    "volatility",
                    "How much the jumps differ from each other: the standard deviation of their "
                    "logarithm, at least 0.",
                    "Quanto i salti differiscono tra loro: la deviazione standard del loro "
                    "logaritmo, almeno 0.",
                    minimum=0.0,
                    unit="fraction",
                ),
            ),
            required=False,
        ),
        s.choice(
            "day_count",
            "How dates become years.",
            "Come le date diventano anni.",
            tuple(sorted(option_market.DAY_COUNTS)),
        ),
        option_market.RATES,
        option_market.DIVIDENDS,
        s.records(
            "contracts",
            "The options to value, vanilla or exotic.",
            "Le opzioni da valutare, vanilla o esotiche.",
            (
                s.text(
                    "name",
                    "A short key: lower-case letters, digits, underscores.",
                    "Una chiave breve: minuscole, cifre, trattini bassi.",
                ),
                s.choice("type", "Call or put.", "Call o put.", ("call", "put")),
                s.number(
                    "strike",
                    "The strike (a compound option's own); none for a floating-strike lookback.",
                    "Lo strike (quello della composta); nessuno per un lookback a strike "
                    "variabile.",
                    minimum=0.0,
                    open_minimum=True,
                    unit="currency units",
                    required=False,
                ),
                s.day("expiry", "The expiry date.", "La data di scadenza."),
                s.choice(
                    "style",
                    "Optional: european (the default) or american; american needs a method.",
                    "Facoltativo: european (predefinito) o american; american richiede un metodo.",
                    ("american", "european"),
                    required=False,
                ),
                s.table(
                    "barrier",
                    "Optional: one barrier, with its rebate and monitoring or the part of the "
                    "life it is watched in, or two (the grid: continuous, no rebate; trees: "
                    "none).",
                    "Facoltativo: una barriera, con rebate e monitoraggio o la parte della vita "
                    "in cui conta, oppure due (la griglia: continuo, senza rebate; gli alberi: "
                    "nessuna).",
                    (
                        s.choice(
                            "type",
                            "One level, down or up, or two (double); in or out.",
                            "Un livello, sotto o sopra, oppure due (double); in o out.",
                            (
                                *sorted(exotic.DOUBLE_TYPES),
                                *sorted(k.value for k in BarrierKind),
                            ),
                        ),
                        s.number(
                            "level",
                            "The barrier, when it is one.",
                            "La barriera, quando è una sola.",
                            minimum=0.0,
                            open_minimum=True,
                            unit="currency units",
                            required=False,
                        ),
                        s.number(
                            "lower",
                            "The lower of two barriers, below the spot.",
                            "La barriera più bassa delle due, sotto il prezzo.",
                            minimum=0.0,
                            open_minimum=True,
                            unit="currency units",
                            required=False,
                        ),
                        s.number(
                            "upper",
                            "The upper of two barriers, above the spot.",
                            "La barriera più alta delle due, sopra il prezzo.",
                            minimum=0.0,
                            open_minimum=True,
                            unit="currency units",
                            required=False,
                        ),
                        s.day(
                            "watched_until",
                            "Optional: the barrier counts only until this date, then no more.",
                            "Facoltativo: la barriera conta solo fino a questa data, poi non più.",
                            required=False,
                        ),
                        s.day(
                            "watched_from",
                            "Optional: the barrier counts only from this date to expiry; say then "
                            "what happens at the start.",
                            "Facoltativo: la barriera conta solo da questa data alla scadenza; di' "
                            "allora che cosa succede all'inizio.",
                            required=False,
                        ),
                        s.choice(
                            "at_start",
                            "With a start date: whether a price already beyond the barrier that "
                            "day knocks at once, or only a later crossing counts.",
                            "Con una data d'inizio: se un prezzo già oltre la barriera quel giorno "
                            "conta subito, o se conta solo un attraversamento successivo.",
                            tuple(sorted(exotic.AT_START)),
                            required=False,
                        ),
                        s.number(
                            "rebate",
                            "Optional: paid at the hit (knock-out) or at expiry if never hit "
                            "(knock-in); 0 by default.",
                            "Facoltativo: pagato al tocco (knock-out) o a scadenza se mai "
                            "toccata (knock-in); 0 se assente.",
                            minimum=0.0,
                            unit="currency units",
                            required=False,
                        ),
                        _MONITORING,
                    ),
                    required=False,
                ),
                s.variant(
                    "payoff",
                    "Optional: an exotic payoff; none is the vanilla option.",
                    "Facoltativo: un payoff esotico; nessuno è l'opzione vanilla.",
                    "kind",
                    _PAYOFFS,
                    required=False,
                ),
                s.number(
                    "market_price",
                    "Optional: a price to invert into a volatility.",
                    "Facoltativo: un prezzo da cui ricavare la volatilità.",
                    minimum=0.0,
                    open_minimum=True,
                    unit="currency units",
                    required=False,
                ),
            ),
        ),
        s.choice(
            "method",
            "Optional: closed_form (the default), binomial, trinomial, crank_nicolson, "
            "monte_carlo or, with heston, adi (a grid in the price and the variance).",
            "Facoltativo: closed_form (predefinito), binomial, trinomial, crank_nicolson, "
            "monte_carlo o, con heston, adi (una griglia nel prezzo e nella varianza).",
            tuple(sorted(_METHODS)),
            required=False,
        ),
        s.integer(
            "steps",
            "With a tree: its steps.",
            "Con un albero: i suoi passi.",
            minimum=2,
            unit="steps",
            required=False,
        ),
        s.table(
            "grid",
            "With a grid (crank_nicolson or adi): its steps in the spot and in time, and with adi "
            "also in the variance and the scheme. With adi, 200 steps in the spot, 100 in time, "
            "100 in the variance and hundsdorfer_verwer are a good start.",
            "Con una griglia (crank_nicolson o adi): i suoi passi nello spot e nel tempo, e con "
            "adi anche nella varianza e lo schema. Con adi, 200 passi nello spot, 100 nel tempo, "
            "100 nella varianza e hundsdorfer_verwer sono un buon inizio.",
            (
                s.integer(
                    "spot_steps", "Steps in the spot.", "Passi nello spot.", minimum=4, unit="steps"
                ),
                s.integer(
                    "time_steps", "Steps in time.", "Passi nel tempo.", minimum=2, unit="steps"
                ),
                s.integer(
                    "variance_steps",
                    "With adi: steps in the variance; half the steps in the spot is a good start. "
                    "Doubling every step takes about ten times longer.",
                    "Con adi: passi nella varianza; la metà di quelli nello spot è un buon inizio. "
                    "Raddoppiare tutti i passi richiede circa dieci volte più tempo.",
                    minimum=MIN_HESTON_SPACE_STEPS,
                    unit="steps",
                    required=False,
                ),
                s.choice(
                    "scheme",
                    "With adi: hundsdorfer_verwer or craig_sneyd (second order in time), or "
                    "douglas (first order).",
                    "Con adi: hundsdorfer_verwer o craig_sneyd (secondo ordine nel tempo), o "
                    "douglas (primo ordine).",
                    tuple(sorted(ADI_SCHEMES)),
                    required=False,
                ),
            ),
            required=False,
        ),
        s.table(
            "monte_carlo",
            "With monte_carlo: the paths, the numbers and the variance reduction, all stated.",
            "Con monte_carlo: i percorsi, i numeri e la riduzione della varianza, tutti indicati.",
            (
                s.integer(
                    "paths",
                    "Paths per value (per scrambling with Sobol, a power of two).",
                    "Percorsi per valore (per ripetizione con Sobol, una potenza di due).",
                    minimum=1024,
                    unit="paths",
                ),
                s.choice(
                    "generator",
                    "pseudo (random numbers) or sobol (scrambled Sobol points).",
                    "pseudo (numeri casuali) o sobol (punti di Sobol rimescolati).",
                    ("pseudo", "sobol"),
                ),
                s.boolean(
                    "antithetic", "Antithetic pairs (Z and -Z).", "Coppie antitetiche (Z e -Z)."
                ),
                s.boolean(
                    "control_variate",
                    "The discounted terminal price as a control variate.",
                    "Il prezzo finale scontato come variabile di controllo.",
                ),
                s.integer(
                    "replications",
                    "With sobol: independent scramblings, at least 8; their spread is the error.",
                    "Con sobol: ripetizioni indipendenti, almeno 8; la loro dispersione è "
                    "l'errore.",
                    minimum=8,
                    unit="scramblings",
                    required=False,
                ),
                s.choice(
                    "scheme",
                    "With heston: qe_m (QE with the martingale correction), qe or euler (full "
                    "truncation).",
                    "Con heston: qe_m (QE con la correzione di martingala), qe o euler "
                    "(troncamento completo).",
                    tuple(sorted(SCHEMES)),
                    required=False,
                ),
                s.integer(
                    "steps",
                    "With heston: equal time steps to expiry, even; the bias is measured on half.",
                    "Con heston: passi temporali uguali fino alla scadenza, pari; il bias si "
                    "misura sulla metà.",
                    minimum=2,
                    unit="steps",
                    required=False,
                ),
                s.table(
                    "american",
                    "With heston and American options: when they may be exercised, and the paths "
                    "of the high estimate. 25 dates, 500 outer and 200 inner paths are a good "
                    "start.",
                    "Con heston e opzioni americane: quando si possono esercitare, e i percorsi "
                    "della stima alta. 25 date, 500 percorsi esterni e 200 interni sono un buon "
                    "inizio.",
                    (
                        s.integer(
                            "exercise_dates",
                            "Equal dates of exercise, the last at expiry; the steps must be a "
                            "multiple of them.",
                            "Date di esercizio a distanza uguale, l'ultima alla scadenza; i passi "
                            "devono esserne un multiplo.",
                            minimum=2,
                        ),
                        s.integer(
                            "outer_paths",
                            "Paths of the high estimate; more of them make its error smaller.",
                            "Percorsi della stima alta; averne di più riduce il suo errore.",
                            minimum=MIN_NESTED_PATHS,
                            unit="paths",
                        ),
                        s.integer(
                            "inner_paths",
                            "Paths started from each state of an outer one; more of them bring "
                            "the high estimate closer to the value.",
                            "Percorsi che partono da ogni stato di uno esterno; averne di più "
                            "avvicina la stima alta al valore.",
                            minimum=MIN_NESTED_PATHS,
                            unit="paths",
                        ),
                    ),
                    required=False,
                ),
            ),
            required=False,
        ),
        positions.FIELD,
    ),
)


def _seed_needed(parameters: object) -> bool:
    """Return whether a run draws paths: Monte Carlo, or the check of an American grid (21.2)."""
    if not isinstance(parameters, _Parameters):
        return False
    return parameters.monte_carlo is not None or (
        parameters.heston_grid is not None and _has_american(parameters.contracts)
    )


KIND = ExperimentKind(
    name=_NAME,
    description=(
        "Options: Black-Scholes, Black-76 or Heston, trees, Crank-Nicolson and Monte Carlo; "
        "values, Greeks and their checks"
    ),
    inputs=(),
    needs_seed=False,
    parameters=(
        "model",
        "underlying",
        "currency",
        "valuation_date",
        "spot",
        "day_count",
        "rates",
        "contracts",
    ),
    parse=_parse,
    run=_run,
    optional_parameters=(
        "volatility",
        "heston",
        "jumps",
        "dividends",
        "method",
        "steps",
        "grid",
        "monte_carlo",
        "position",
    ),
    schema=SCHEMA,
    seed_needed=_seed_needed,
    seed_when="with method = monte_carlo, or method = adi and an American option",
)

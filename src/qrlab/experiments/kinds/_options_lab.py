"""The options lab's strategy: read from a config, and its tables (design note 22.10c).

The run (:mod:`qrlab.experiments.kinds.options_lab`) and the app's live panel
(:mod:`qrlab.experiments.option_builder`) both come here, so they cannot disagree. The
checks and the simulation are the run's own.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, timedelta
from functools import cached_property

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    ClosedForm,
    ExerciseStyle,
    FlatRate,
    HestonForm,
    HestonParameters,
    HorizonProfile,
    Market,
    Measures,
    OptionContract,
    OptionStrategy,
    OptionType,
    Pricing,
    StrategyLeg,
    bsm_implied_volatility,
    call_line,
    horizon_profile,
    implied_volatility,
    leg_market,
    strategy_measures,
    strategy_value,
    strike_for_delta,
)
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _numerical_options as numerical
from qrlab.experiments.kinds import _option_market as option_market
from qrlab.experiments.kinds._options_schema import MAX_LEGS
from qrlab.experiments.kinds._params import boolean, choice, day, number, table, text, whole

__all__ = [
    "CHART_POINTS",
    "Lab",
    "LabLeg",
    "NumericalForm",
    "Simulation",
    "WhatIf",
    "break_evens_table",
    "horizon_days",
    "legs_table",
    "parse",
    "profile_table",
    "summary_table",
    "what_if_time",
    "what_if_volatility",
]

CHART_POINTS = 81
"""Spots of the profile, besides today's and the strikes."""
_PER_POINT = 0.01


# ------------------------------------------------------------------------------ the strategy
@dataclass(frozen=True)
class NumericalForm:
    """A tree or a grid as a strategy's pricing; without ``bumps``, no vega, theta and rho."""

    method: numerical.Method
    bumps: bool = True

    def price(self, contract: OptionContract, market: Market) -> float:
        """Return the method's value."""
        return numerical.plain(self.method, contract, market, market.spot)[0]

    def measures(self, contract: OptionContract, market: Market) -> Measures:
        """Return the method's value and Greeks."""
        if self.bumps:
            v = numerical.value(self.method, contract, market)
            return Measures(v.price, v.delta, v.gamma, v.vega, v.theta, v.rho)
        price, delta, gamma = numerical.plain(self.method, contract, market, market.spot)
        return Measures(price, delta, gamma, math.nan, math.nan, math.nan)

    def shifted(self, move: float) -> NumericalForm:
        """Return the same method: the volatility is the legs'."""
        return self

    def far(self, contract: OptionContract, market: Market) -> tuple[float, float]:
        """Return the line a call tends to."""
        return call_line(contract, market)


@dataclass(frozen=True)
class LabLeg:
    """A leg as the config gives it, with what was worked out: strike, expiry, volatility."""

    name: str
    buy: bool
    options: float
    contract: OptionContract
    volatility: float
    delta: float | None = None  # the delta the strike was asked by
    price: float | None = None  # the price the volatility comes from


@dataclass(frozen=True)
class WhatIf:
    """The moves to try, sorted, how many dates and how far the charts go."""

    spot_moves: tuple[float, ...]
    volatility_moves: tuple[float, ...]
    dates: int
    chart_range: float


@dataclass(frozen=True)
class Simulation:
    """The optional simulation's settings."""

    paths: int
    antithetic: bool


@dataclass(frozen=True)
class Lab:
    """A strategy, its market and how it is valued."""

    model: str
    market: Market
    pricing: Pricing
    legs: tuple[LabLeg, ...]
    contract_size: float
    units_held: float
    fee: float
    what_if: WhatIf
    simulation: Simulation | None

    @cached_property
    def strategy(self) -> OptionStrategy:
        """Return the legs in units of the underlying, with the units held."""
        return OptionStrategy(
            tuple(
                StrategyLeg(
                    leg.contract,
                    (1.0 if leg.buy else -1.0) * leg.options * self.contract_size,
                    leg.volatility,
                )
                for leg in self.legs
            ),
            self.units_held,
        )

    @property
    def futures(self) -> bool:
        """Return whether the spot is a futures price."""
        return self.model == "black76"

    @property
    def fees(self) -> float:
        """Return the fees paid at the start: one fee per option."""
        return self.fee * sum(leg.options for leg in self.legs)

    @cached_property
    def cost(self) -> float:
        """Return what the strategy is worth today, its cost before fees."""
        return strategy_value(self.strategy, self.market, self.pricing)

    @cached_property
    def profile(self) -> HorizonProfile:
        """Return the gain, the loss and the break-evens at the horizon, before fees."""
        return horizon_profile(self.strategy, self.market, self.pricing, self.cost)

    @cached_property
    def net_profile(self) -> HorizonProfile:
        """Return the same after fees."""
        if self.fees == 0.0:
            return self.profile
        return horizon_profile(self.strategy, self.market, self.pricing, self.cost + self.fees)

    @property
    def quick(self) -> Pricing:
        """Return the pricing of the charts: a tree or a grid without its bumps."""
        if isinstance(self.pricing, NumericalForm):
            return replace(self.pricing, bumps=False)
        return self.pricing


# ------------------------------------------------------------------------------ reading
_REQUIRED = {
    "underlying", "currency", "valuation_date", "spot", "model", "rates", "day_count", "legs",
    "contract_size", "units_held", "method", "what_if",
}  # fmt: skip
_LEG = {"side", "quantity", "type", "strike", "expiry"}


def parse(parameters: Mapping[str, object]) -> Lab:
    """Read ``[parameters]``, with every strike, expiry and volatility worked out."""
    require_keys(
        parameters,
        required=_REQUIRED,
        optional={"dividends", "fee", "simulation"},
        where="[parameters]",
    )
    model, volatility, heston = _model(parameters)
    dividends = option_market.parse_dividends(parameters)
    if model == "black76" and dividends is not None:
        raise ValidationError("a futures price carries no dividends: leave them out with black76")
    market = Market(
        valuation_date=day(parameters, "valuation_date"),
        spot=number(parameters, "spot"),
        volatility=volatility,
        rates=option_market.parse_rates(parameters["rates"]),
        dividends=dividends,
        day_count=option_market.day_count(parameters),
    )
    pricing = _pricing(parameters, model, heston)
    size = number(parameters, "contract_size")
    if size <= 0.0:
        raise ValidationError("contract_size must be above zero")
    fee = number(parameters, "fee") if "fee" in parameters else 0.0
    if fee < 0.0:
        raise ValidationError("fee must be zero or more")
    lab = Lab(
        model=model,
        market=market,
        pricing=pricing,
        legs=_legs(parameters, market, model, pricing),
        contract_size=size,
        units_held=number(parameters, "units_held"),
        fee=fee,
        what_if=_what_if(parameters),
        simulation=_simulation(parameters),
    )
    _check(lab)
    return lab


def _model(parameters: Mapping[str, object]) -> tuple[str, float, HestonParameters | None]:
    spec = parameters["model"]
    if not isinstance(spec, dict) or "name" not in spec:
        raise ValidationError("model must be a table with a name")
    name = choice(spec, "name", {"black_scholes", "black76", "heston"})
    if name != "heston":
        require_keys(spec, required={"name", "volatility"}, optional=set(), where="model")
        return name, number(spec, "volatility"), None
    keys = ("v0", "kappa", "theta", "sigma", "rho")
    require_keys(spec, required={"name", *keys}, optional=set(), where="model")
    found = HestonParameters(**{key: number(spec, key) for key in keys})
    if found.v0 <= 0.0:
        raise ValidationError("model.v0 must be above zero: it is today's variance")
    return name, math.sqrt(found.v0), found


def _pricing(
    parameters: Mapping[str, object], model: str, heston: HestonParameters | None
) -> Pricing:
    spec = parameters["method"]
    if not isinstance(spec, dict) or "name" not in spec:
        raise ValidationError("method must be a table with a name")
    name = choice(spec, "name", {"closed_form", "binomial", "trinomial", "crank_nicolson"})
    steps = {"closed_form": (), "crank_nicolson": ("spot_steps", "time_steps")}.get(
        name, ("steps",)
    )
    require_keys(spec, required={"name", *steps}, optional=set(), where="method")
    if name == "closed_form":
        return ClosedForm(futures=model == "black76") if heston is None else HestonForm(heston)
    if model != "black_scholes":
        raise ValidationError("a tree or a grid values options with black_scholes only")
    if name == "crank_nicolson":
        return NumericalForm(
            numerical.Method(
                name,
                whole(spec, "spot_steps", minimum=4),
                whole(spec, "time_steps", minimum=2),
            )
        )
    return NumericalForm(numerical.Method(name, whole(spec, "steps", minimum=2)))


def _legs(
    parameters: Mapping[str, object], market: Market, model: str, pricing: Pricing
) -> tuple[LabLeg, ...]:
    value = parameters["legs"]
    if not isinstance(value, list) or not value:
        raise ValidationError("legs must hold at least one option")
    if len(value) > MAX_LEGS:
        raise ValidationError(f"legs: {len(value)} options, at most {MAX_LEGS}")
    names = text(parameters, "underlying"), text(parameters, "currency")
    out = []
    for place, item in enumerate(value, start=1):
        name = f"leg_{place}"
        if not isinstance(item, dict):
            raise ValidationError(f"{name} must be a table")
        try:
            out.append(_leg(name, item, names, market, model, pricing))
        except ValidationError as exc:
            raise ValidationError(f"{name}: {exc}") from None
    return tuple(out)


def _leg(
    name: str, item: Mapping[str, object], names: tuple[str, str], market: Market, model: str,
    pricing: Pricing,
) -> LabLeg:  # fmt: skip
    require_keys(item, required=_LEG, optional={"volatility", "style"}, where=name)
    buy = choice(item, "side", {"buy", "sell"}) == "buy"
    options = number(item, "quantity")
    if options <= 0.0:
        raise ValidationError("quantity must be above zero: side says bought or sold")
    kind = OptionType(choice(item, "type", {"call", "put"}))
    style = ExerciseStyle.EUROPEAN
    if "style" in item:
        style = ExerciseStyle(choice(item, "style", {"european", "american"}))
    if style is ExerciseStyle.AMERICAN and not isinstance(pricing, NumericalForm):
        raise ValidationError("American exercise needs a tree or the grid: choose it in method")
    expiry = _expiry(item, market.valuation_date)
    how, given = _given(item, "strike", {"price", "percent", "delta"})
    typed, level = (None, 0.0)
    if "volatility" in item:
        if model == "heston":
            raise ValidationError("under heston a leg has no volatility of its own")
        typed, level = _given(item, "volatility", {"typed", "price"})
        if level <= 0.0:
            raise ValidationError("volatility must be above zero")
    volatility = level if typed == "typed" else market.volatility
    if how == "delta":
        if model == "heston":
            raise ValidationError("a strike by delta uses a volatility, which heston has not")
        if typed == "price":
            raise ValidationError(
                "a volatility from a price needs a strike given as a price or a percentage"
            )
        strike = strike_for_delta(
            kind, given, market, expiry, volatility, futures=model == "black76"
        )
    else:
        strike = given if how == "price" else given * market.spot
    contract = OptionContract(kind, style, strike, expiry, *names)
    if typed == "price":
        if style is ExerciseStyle.AMERICAN:
            raise ValidationError("a volatility is taken from the price of a european option only")
        volatility = _implied(contract, level, market, futures=model == "black76")
    return LabLeg(
        name, buy, options, contract, volatility,
        delta=given if how == "delta" else None, price=level if typed == "price" else None,
    )  # fmt: skip


def _given(item: Mapping[str, object], key: str, options: set[str]) -> tuple[str, float]:
    spec = item[key]
    if not isinstance(spec, dict) or "as" not in spec:
        raise ValidationError(f"{key} must be a table with as and value")
    how = choice(spec, "as", options)
    require_keys(spec, required={"as", "value"}, optional=set(), where=key)
    return how, number(spec, "value")


def _expiry(item: Mapping[str, object], today: date) -> date:
    spec = item["expiry"]
    if not isinstance(spec, dict) or "as" not in spec:
        raise ValidationError("expiry must be a table with as and a date or days")
    how = choice(spec, "as", {"date", "days"})
    require_keys(spec, required={"as", how}, optional=set(), where="expiry")
    if how == "days":
        return today + timedelta(days=whole(spec, "days", minimum=1))
    found = day(spec, "date")
    if found <= today:
        raise ValidationError(f"the expiry {found} must be after the valuation date {today}")
    return found


def _implied(contract: OptionContract, price: float, market: Market, *, futures: bool) -> float:
    if not futures:
        here = leg_market(
            StrategyLeg(contract, 1.0, market.volatility), market, market.valuation_date,
            market.spot,
        )  # fmt: skip
        return implied_volatility(price, contract, here)
    t = market.time_to(contract.expiry)
    rate = market.rates.zero_rate(t)  # Black-76 is Black-Scholes with the rate as the yield
    return bsm_implied_volatility(
        price, contract.option_type, spot=market.spot, strike=contract.strike, time=t, rate=rate,
        dividend_yield=rate,
    )  # fmt: skip


def _what_if(parameters: Mapping[str, object]) -> WhatIf:
    spec = table(parameters, "what_if", optional=set(),
                 required={"spot_moves", "volatility_moves", "dates", "chart_range"})  # fmt: skip
    spots, volatilities = _moves(spec, "spot_moves"), _moves(spec, "volatility_moves")
    if spots[0] <= -1.0:
        raise ValidationError("what_if.spot_moves: a price cannot lose 100 % or more")
    reach = number(spec, "chart_range")
    if not 0.0 < reach < 1.0:
        raise ValidationError("what_if.chart_range must be between 0 and 1")
    dates = whole(spec, "dates", minimum=2)
    return WhatIf(spots, volatilities, dates, reach)


def _moves(spec: Mapping[str, object], key: str) -> tuple[float, ...]:
    value = spec[key]
    if (
        not isinstance(value, list)
        or not value
        or not all(type(v) in (int, float) and math.isfinite(v) for v in value)
        or len(set(value)) != len(value)
    ):
        raise ValidationError(f"what_if.{key} must be a list of different numbers")
    return tuple(sorted(float(v) for v in value))


def _simulation(parameters: Mapping[str, object]) -> Simulation | None:
    if "simulation" not in parameters:
        return None
    spec = table(parameters, "simulation", required={"paths", "antithetic"}, optional=set())
    found = Simulation(whole(spec, "paths", minimum=1024), boolean(spec, "antithetic"))
    if found.antithetic and found.paths % 2:
        raise ValidationError("simulation: mirrored paths need an even number of paths")
    return found


def _check(lab: Lab) -> None:
    """Refuse now what the run could not value: it must not fail halfway."""
    strategy, market = lab.strategy, lab.market
    if lab.futures and lab.units_held != 0.0:
        raise ValidationError(
            "with black76 the underlying is a futures price, which a strategy cannot hold: "
            "units_held must be 0"
        )
    if lab.simulation is not None:
        if lab.model == "heston":
            raise ValidationError("the simulation moves prices with a fixed volatility: not heston")
        if any(leg.contract.style is ExerciseStyle.AMERICAN for leg in lab.legs):
            raise ValidationError("the simulation values european options only")
    low = lab.what_if.volatility_moves[0]
    if low <= -min(leg.volatility for leg in lab.legs):
        raise ValidationError(
            f"what_if.volatility_moves: {low:+g} leaves an option with no volatility"
        )
    lab.pricing.shifted(low)
    if not isinstance(market.rates, FlatRate):  # a later leg's short time left may be refused
        for days in horizon_days(lab):
            on = market.valuation_date + timedelta(days=days)
            for leg in strategy.legs:
                if on < leg.contract.expiry:
                    then = replace(market, valuation_date=on, dividends=None)
                    market.rates.discount(then.time_to(leg.contract.expiry))
    _ = lab.cost  # the dates, the dividends and the steps: kept for the run


# ------------------------------------------------------------------------------ the tables
def horizon_days(lab: Lab) -> tuple[int, ...]:
    """Return the days looked at: equally spaced from today to the horizon, each once."""
    last = (lab.strategy.horizon - lab.market.valuation_date).days
    steps = lab.what_if.dates - 1
    return tuple(sorted({round(i * last / steps) for i in range(steps + 1)}))


def legs_table(lab: Lab) -> pd.DataFrame:
    """Return each leg and what it adds to the total: cost and Greeks, then the total."""
    today, spot = lab.market.valuation_date, lab.market.spot
    per_year = lab.market.day_count.days_per_year
    rows: dict[str, dict[str, object]] = {}
    for leg, held in zip(lab.legs, lab.strategy.legs, strict=True):
        m = lab.pricing.measures(held.contract, leg_market(held, lab.market, today, spot))
        rows[leg.name] = {
            "side": "buy" if leg.buy else "sell",
            "quantity": leg.options,
            "type": held.contract.option_type.value,
            "style": held.contract.style.value,
            "strike": held.contract.strike,
            "strike_share": held.contract.strike / spot,
            "expiry": held.contract.expiry.isoformat(),
            "days": (held.contract.expiry - today).days,
            "volatility": math.nan if lab.model == "heston" else held.volatility,
            "price": m.price,
            **_greeks(m, held.quantity, per_year),
        }
    if lab.units_held != 0.0:
        m = Measures(spot, 1.0, 0.0, 0.0, 0.0, 0.0)
        rows["underlying"] = {
            "side": "hold" if lab.units_held > 0 else "owe",
            "quantity": abs(lab.units_held),
            "type": "underlying",
            "price": spot,
            **_greeks(m, lab.units_held, per_year),
        }
    parts = pd.DataFrame.from_dict(rows, orient="index")
    totals = {key: float(parts[key].sum(skipna=False)) for key in _TOTALLED}
    frame = pd.concat([parts, pd.DataFrame([{"type": "total", **totals}], index=["total"])])
    for column in ("side", "style", "expiry"):
        frame[column] = frame[column].fillna("")
    frame.index.name = "leg"
    return frame


_TOTALLED = ("cost", "delta", "gamma", "vega_per_point", "theta_per_day", "rho_per_point")


def _greeks(m: Measures, quantity: float, per_year: float) -> dict[str, object]:
    return {
        "cost": quantity * m.price,
        "delta": quantity * m.delta,
        "gamma": quantity * m.gamma,
        "vega_per_point": quantity * m.vega * _PER_POINT,
        "theta_per_day": quantity * m.theta / per_year,
        "rho_per_point": quantity * m.rho * _PER_POINT,
    }


def summary_table(lab: Lab) -> pd.DataFrame:
    """Return the cost, the largest gain and loss and where they are, before and after fees.

    A side without a limit is infinite; a spot is missing where the bound is only approached.
    """
    last = lab.strategy.horizon
    rows = {}
    for basis, fees, found in (
        ("before_fees", 0.0, lab.profile),
        ("after_fees", lab.fees, lab.net_profile),
    ):
        rows[basis] = {
            "cost": lab.cost + fees,
            "fees": fees,
            "max_gain": math.inf if found.max_gain is None else found.max_gain,
            "max_gain_spot": math.nan if found.gain_at is None else found.gain_at,
            "max_loss": -math.inf if found.max_loss is None else found.max_loss,
            "max_loss_spot": math.nan if found.loss_at is None else found.loss_at,
            "horizon": last.isoformat(),
            "days": (last - lab.market.valuation_date).days,
            "exact": found.exact,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "basis"
    return frame


def break_evens_table(lab: Lab) -> pd.DataFrame:
    """Return the spots where the profit is zero at the horizon, before and after fees.

    Where the profit is zero along a stretch, ``until`` is its other end.
    """
    rows: list[dict[str, object]] = []
    for basis, found in (("before_fees", lab.profile), ("after_fees", lab.net_profile)):
        ends = dict(found.zero_pieces)
        inside = {b for _, b in found.zero_pieces}
        for spot in found.break_evens:
            if spot in inside and spot not in ends:
                continue  # the end of a stretch already told
            rows.append({
                "break_even": f"{basis}_{sum(r['basis'] == basis for r in rows) + 1}",
                "basis": basis, "spot": spot, "move": spot / lab.market.spot - 1.0,
                "until": ends.get(spot, math.nan),
            })  # fmt: skip
    columns = ["break_even", "basis", "spot", "move", "until"]
    return pd.DataFrame(rows, columns=columns).set_index("break_even")


def profile_table(lab: Lab) -> pd.DataFrame:
    """Return the profit today and at the horizon, and today's Greeks, across the spot."""
    spot, reach = lab.market.spot, lab.what_if.chart_range
    low, high = spot * (1.0 - reach), spot * (1.0 + reach)
    marks = [spot, *(leg.contract.strike for leg in lab.legs)]
    inside = [m for m in marks if low <= m <= high]
    grid = np.unique(np.concatenate([np.linspace(low, high, CHART_POINTS), inside]))
    per_year = lab.market.day_count.days_per_year
    rows = []
    for x in (float(x) for x in grid):
        m = strategy_measures(lab.strategy, lab.market, lab.quick, spot=x)
        then = strategy_value(
            lab.strategy, lab.market, lab.pricing, on=lab.strategy.horizon, spot=x
        )
        row = {
            "spot": x, "profit_at_horizon": then - lab.cost, "profit_today": m.price - lab.cost,
            "value_today": m.price, "value_at_horizon": then, "delta": m.delta, "gamma": m.gamma,
            "vega_per_point": m.vega * _PER_POINT, "theta_per_day": m.theta / per_year,
        }  # fmt: skip
        if lab.fees:
            row["net_profit_at_horizon"] = then - lab.cost - lab.fees
        rows.append(row)
    return pd.DataFrame(rows).set_index("spot").dropna(axis="columns", how="all")


def what_if_volatility(lab: Lab) -> pd.DataFrame:
    """Return today's profit for each move of the spot (rows) and the volatility (columns)."""
    columns = {}
    for move in lab.what_if.volatility_moves:
        strategy, pricing = lab.strategy.shifted(move), lab.pricing.shifted(move)
        columns[_points(move)] = [
            strategy_value(strategy, lab.market, pricing, spot=x) - lab.cost for x in _spots(lab)
        ]
    return _grid(lab, columns)


def what_if_time(lab: Lab) -> pd.DataFrame:
    """Return the profit for each move of the spot (rows) and each day (columns)."""
    today = lab.market.valuation_date
    columns = {}
    for days in horizon_days(lab):
        on = today + timedelta(days=days)
        columns[f"after_{days}_days"] = [
            strategy_value(lab.strategy, lab.market, lab.pricing, on=on, spot=x) - lab.cost
            for x in _spots(lab)
        ]
    return _grid(lab, columns)


def _spots(lab: Lab) -> list[float]:
    return [lab.market.spot * (1.0 + move) for move in lab.what_if.spot_moves]


def _grid(lab: Lab, columns: Mapping[str, list[float]]) -> pd.DataFrame:
    frame = pd.DataFrame({"spot_move": lab.what_if.spot_moves, "spot": _spots(lab), **columns})
    return frame.set_index("spot_move")


def _points(move: float) -> str:
    """Return a column's name: ``volatility_plus_5`` is five points more."""
    if move == 0.0:
        return "volatility_unchanged"
    size = f"{round(abs(move) * 100, 6):g}"
    return f"volatility_{'plus' if move > 0 else 'minus'}_{size}"

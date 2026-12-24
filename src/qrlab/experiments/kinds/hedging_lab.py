"""Experiment kind ``hedging_lab``: delta hedging simulated, with costs (17.7a).

Design note ``docs/design/17.7-hedging-and-protection.md``, Proposal B. One European vanilla
option is sold (or bought) at a stated implied volatility and hedged with the underlying at
Black-Scholes deltas, at each of the stated hedge volatilities and every k days for each
stated k, on the same simulated paths (:mod:`qrlab.derivatives.hedging`). The spot moves in a
world the hedger does not know: geometric Brownian motion or Heston's model, at a stated
real-world drift. It writes:

- ``frontier``: a row per hedge volatility and frequency, indexed by the number of
  rebalancing dates: the P&L's mean (with its standard error), standard deviation,
  percentiles and expected shortfall at 5 %, the mean cost (with its standard error) and the
  mean turnover; in a GBM world with the hedge volatility equal to the world's, the
  leading-order width and cost beside them;
- ``distribution``: each hedge's P&L as a density on shared bins;
- ``checks``: the identity (with the drift equal to the rate and no costs, the mean P&L is
  the premium less the world's value, within 4 standard errors), the costs (the P&L without
  costs less the P&L with them is each path's costs), and, in a Heston world, COS against
  Lewis's integral for the world's value.

With ``[parameters.compare]`` (design note 21.5, :mod:`qrlab.experiments.kinds._hedgers`) it also
hedges with a band around the delta, at Leland's volatility, with Heston's deltas or with a
second option, on the same paths, and writes:

- ``hedgers``: a row per hedger, the fixed dates at the first hedge volatility included,
  indexed by the mean cost: the P&L's mean, width and tails, the trades, and the width that
  fixed dates have at the same cost, interpolated in the logarithm of the cost between the
  run's frequencies and empty outside them.

The checks then cover every hedger. A run without that table writes what it always did.

Every table is tagged ``descriptive``: a model simulated on stated inputs, nothing estimated
from data. A simulated P&L is not a trading result; the notice says which world and which
assumptions, and that this is not investment advice.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    MAX_CELLS,
    MIN_PATHS,
    POSITIONS,
    SCHEMES,
    DayCount,
    DividendYield,
    ExerciseStyle,
    FlatRate,
    GbmWorld,
    Hedge,
    HedgeOutcome,
    HestonWorld,
    Market,
    OptionContract,
    OptionType,
    Position,
    World,
    bsm_value,
    contract_seed,
    delta_hedge,
    hedge_times,
    heston,
    heston_surface,
    leading_cost,
    leading_width,
    simulate_world,
)
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds import _heston_options as heston_options
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._hedgers import (
    COMPARE_FIELD,
    FIXED_DATES,
    Compare,
    Hedger,
    HedgerSetting,
    compare_hedgers,
    parse_compare,
    positive_numbers,
)
from qrlab.experiments.kinds._params import choice, day, number, table, text, whole
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged
from qrlab.experiments.schema import KindSchema

__all__ = ["KIND", "SCHEMA"]

_NAME = "hedging_lab"
_DAY_COUNTS = {d.value: d for d in DayCount}
_BINS = 100  # the distribution's bins, between the 0.5th and 99.5th percentiles of every hedge
_IDENTITY_BAND = 4.0  # standard errors
_COST_TOLERANCE = 1e-9  # times the premium
_LEWIS_TOLERANCE = heston_options.TOLERANCE["cos against lewis"]  # times the spot
_SECOND_TOLERANCE = 1e-5  # times the spot: the grid's value of the second option
_WEEK = 5  # the days between dates whose cost the narrowest hedge may not exceed, or the nearest
_STREAM = "world"  # the paths' stream: contract_seed(seed, "world")


@dataclass(frozen=True)
class _Parameters:
    market: Market
    contract: OptionContract
    position: Position
    implied_volatility: float
    hedge_volatilities: tuple[float, ...]
    days_per_year: int
    rebalance_every: tuple[int, ...]
    paths: int
    cost: float
    world: World
    compare: Compare | None

    @property
    def rate(self) -> float:
        rates = self.market.rates
        assert isinstance(rates, FlatRate)
        return rates.rate

    @property
    def dividend_yield(self) -> float:
        dividends = self.market.dividends
        return dividends.rate if isinstance(dividends, DividendYield) else 0.0

    @property
    def time(self) -> float:
        return self.market.time_to(self.contract.expiry)


def _days(parent: Mapping[str, object], key: str) -> tuple[int, ...]:
    value = parent[key]
    if (not isinstance(value, list) or not value
            or not all(type(v) is int and v >= 1 for v in value)):  # fmt: skip
        raise ValidationError(f"{key} must be a non-empty list of whole numbers of days from 1")
    return tuple(int(v) for v in value)


def _contract(parameters: Mapping[str, object]) -> OptionContract:
    item = table(parameters, "contract", required={"type", "strike", "expiry"}, optional=set())
    try:
        return OptionContract(
            OptionType(choice(item, "type", {"call", "put"})),
            ExerciseStyle.EUROPEAN,
            number(item, "strike"),
            day(item, "expiry"),
            text(parameters, "underlying"),
            text(parameters, "currency"),
        )
    except ValidationError as exc:
        raise ValidationError(f"contract: {exc}") from None


def _world(parameters: Mapping[str, object]) -> World:
    value = parameters["world"]
    if not isinstance(value, dict):
        raise ValidationError("world must be a table with a model")
    model = choice(value, "model", {"gbm", "heston"})
    if model == "gbm":
        require_keys(value, required={"model", "drift", "volatility"}, optional=set(),
                     where="world")  # fmt: skip
        return GbmWorld(drift=number(value, "drift"), volatility=number(value, "volatility"))
    require_keys(value, required={"model", "drift", "scheme", "heston"}, optional=set(),
                 where="world")  # fmt: skip
    model_parameters = heston_options.parse_parameters(value)
    scheme = choice(value, "scheme", set(SCHEMES))
    return HestonWorld(drift=number(value, "drift"), parameters=model_parameters,
                       scheme=scheme)  # type: ignore[arg-type]  # fmt: skip


def _parse(parameters: Mapping[str, object]) -> _Parameters:
    require_keys(
        parameters,
        required={
            "valuation_date", "spot", "underlying", "currency", "rate", "dividend_yield",
            "day_count", "position", "implied_volatility", "hedge_volatilities",
            "days_per_year", "rebalance_every", "paths", "proportional_cost", "contract",
            "world",
        },
        optional={"compare"},
        where="[parameters]",
    )  # fmt: skip
    q = number(parameters, "dividend_yield")
    implied = number(parameters, "implied_volatility")
    if implied <= 0:
        raise ValidationError("implied_volatility must be above zero")
    market = Market(
        valuation_date=day(parameters, "valuation_date"),
        spot=number(parameters, "spot"),
        volatility=implied,
        rates=FlatRate(number(parameters, "rate")),
        dividends=DividendYield(q) if q != 0 else None,
        day_count=_DAY_COUNTS[choice(parameters, "day_count", set(_DAY_COUNTS))],
    )
    contract = _contract(parameters)
    time = market.time_to(contract.expiry)
    if time <= 0:
        raise ValidationError(
            f"the expiry {contract.expiry} must be after the valuation date {market.valuation_date}"
        )
    cost = number(parameters, "proportional_cost")
    if not 0 <= cost < 1:
        raise ValidationError(f"proportional_cost must be at least 0 and below 1, got {cost}")
    days_per_year = whole(parameters, "days_per_year", minimum=1)
    every = _days(parameters, "rebalance_every")
    days = hedge_times(time, days_per_year).size - 1
    for k in every:
        if k > days:
            raise ValidationError(f"rebalance_every {k} is above the {days} days to expiry")
    dates = [-(-days // k) for k in every]
    if len(set(dates)) != len(dates):
        raise ValidationError(
            "two values of rebalance_every give the same number of rebalancing dates: keep one"
        )
    paths = whole(parameters, "paths", minimum=MIN_PATHS)
    if paths * days > MAX_CELLS:
        raise ValidationError(
            f"{paths} paths x {days} days is {paths * days} numbers, above the limit of {MAX_CELLS}"
        )
    position = choice(parameters, "position", set(POSITIONS))
    world = _world(parameters)
    volatilities = positive_numbers(parameters, "hedge_volatilities")
    compare = parse_compare(parameters, contract=contract, world=world,
                            position=position,  # type: ignore[arg-type]
                            volatility=volatilities[0], cost=cost, step=time / days,
                            every=every)  # fmt: skip
    return _Parameters(
        market=market,
        contract=contract,
        position=position,  # type: ignore[arg-type]
        implied_volatility=implied,
        hedge_volatilities=volatilities,
        days_per_year=days_per_year,
        rebalance_every=every,
        paths=paths,
        cost=cost,
        world=world,
        compare=compare,
    )


# The run ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Value:
    """The world's value of the option, and Lewis's check of it under Heston."""

    price: float
    lewis: float | None


def _premium(p: _Parameters) -> float:
    return bsm_value(p.contract.option_type, spot=p.market.spot, strike=p.contract.strike,
                     time=p.time, rate=p.rate, dividend_yield=p.dividend_yield,
                     volatility=p.implied_volatility).price  # fmt: skip


def _world_value(p: _Parameters) -> _Value:
    if isinstance(p.world, GbmWorld):
        price = bsm_value(p.contract.option_type, spot=p.market.spot, strike=p.contract.strike,
                          time=p.time, rate=p.rate, dividend_yield=p.dividend_yield,
                          volatility=p.world.volatility).price  # fmt: skip
        return _Value(price, None)
    value = heston(p.contract, p.market, p.world.parameters)
    return _Value(value.price, value.lewis)


def _hedge(p: _Parameters, premium: float, volatility: float, every: int, cost: float) -> Hedge:
    return Hedge(p.contract.option_type, p.contract.strike, rate=p.rate,
                 dividend_yield=p.dividend_yield, premium=premium, volatility=volatility,
                 every=every, cost=cost, position=p.position)  # fmt: skip


def _percent(value: float) -> str:
    return f"{100 * value:.6g} %"


def _series(volatility: float, every: int) -> str:
    return f"hedged at {_percent(volatility)}, every {every} day{'' if every == 1 else 's'}"


def _mean_and_error(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(values.size))


def _shortfall(values: np.ndarray, share: float = 0.05) -> float:
    """Return the mean of the worst ``share`` of the values (the P&L's expected shortfall)."""
    count = max(1, math.ceil(share * values.size))
    return float(np.sort(values)[:count].mean())


def _theory(p: _Parameters, volatility: float, step: float) -> tuple[float, float]:
    world = p.world
    if not isinstance(world, GbmWorld) or volatility != world.volatility:
        return math.nan, math.nan
    common = {"spot": p.market.spot, "strike": p.contract.strike, "time": p.time,
              "rate": p.rate, "dividend_yield": p.dividend_yield, "volatility": volatility,
              "drift": world.drift, "step": step}  # fmt: skip
    width = leading_width(p.contract.option_type, **common)
    cost = leading_cost(p.contract.option_type, cost=p.cost, **common) if p.cost > 0 else 0.0
    return width, cost


@dataclass(frozen=True)
class _Run:
    volatility: float
    every: int
    paid: HedgeOutcome
    free: HedgeOutcome


def _tails(pnl: np.ndarray) -> dict[str, float]:
    return {
        "p1": float(np.percentile(pnl, 1)),
        "p5": float(np.percentile(pnl, 5)),
        "p50": float(np.percentile(pnl, 50)),
        "p95": float(np.percentile(pnl, 95)),
        "expected_shortfall_5": _shortfall(pnl),
    }


def _frontier(p: _Parameters, runs: Sequence[_Run], step: float) -> pd.DataFrame:
    rows = []
    for run in runs:
        pnl, costs = run.paid.pnl, run.paid.costs
        mean, error = _mean_and_error(pnl)
        cost, cost_error = _mean_and_error(costs)
        width, expected = _theory(p, run.volatility, run.every * step)
        rows.append({
            "rebalances": run.paid.rebalances,
            "hedge": f"hedged at {_percent(run.volatility)}",
            "hedge_volatility": run.volatility,
            "every_days": run.every,
            "mean_pnl": mean,
            "mean_pnl_standard_error": error,
            "sd_pnl": float(pnl.std(ddof=1)),
            **_tails(pnl),
            "mean_cost": cost,
            "mean_cost_standard_error": cost_error,
            "mean_turnover": float(run.paid.turnover.mean()),
            "leading_sd": width,
            "leading_cost": expected,
        })  # fmt: skip
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(["hedge_volatility", "rebalances"], kind="stable")
    return frame.set_index("rebalances")


def _distribution(runs: Sequence[_Run]) -> pd.DataFrame:
    low = min(float(np.percentile(r.paid.pnl, 0.5)) for r in runs)
    high = max(float(np.percentile(r.paid.pnl, 99.5)) for r in runs)
    if not high > low:  # every path the same P&L
        low, high = low - 0.5, high + 0.5
    edges = np.linspace(low, high, _BINS + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    width = float(edges[1] - edges[0])
    rows = []
    for run in runs:
        counts, _ = np.histogram(run.paid.pnl, bins=edges)
        density = counts / (run.paid.pnl.size * width)
        for centre, value in zip(centres, density, strict=True):
            rows.append({"pnl": float(centre), "series": _series(run.volatility, run.every),
                         "hedge_volatility": run.volatility, "every_days": run.every,
                         "density": float(value)})  # fmt: skip
    return pd.DataFrame(rows).set_index("pnl")


def _width_error(pnl: np.ndarray, width: float) -> float:
    """Return the standard error of a standard deviation, from the sample's fourth moment."""
    if width == 0:
        return 0.0
    fourth = float(np.mean((pnl - pnl.mean()) ** 4))
    return math.sqrt(max(fourth - width**4, 0.0) / pnl.size) / (2.0 * width)


def _hedgers(fixed: Sequence[Hedger], others: Sequence[Hedger]) -> pd.DataFrame:
    """Return a row per hedger, each beside the fixed dates at the same cost."""
    points = sorted((float(h.paid.costs.mean()), float(h.paid.pnl.std(ddof=1))) for h in fixed)
    logs = [math.log(cost) for cost, _ in points if cost > 0]
    rows = []
    for number_, hedger in enumerate((*fixed, *others)):
        setting, pnl = hedger.setting, hedger.paid.pnl
        mean, error = _mean_and_error(pnl)
        cost, cost_error = _mean_and_error(hedger.paid.costs)
        width = float(pnl.std(ddof=1))
        same = math.nan
        if number_ >= len(fixed) and len(logs) > 1 and logs[0] <= math.log(cost) <= logs[-1]:
            same = float(np.interp(math.log(cost), logs, [w for _, w in points]))
        rows.append({
            "mean_cost": cost,
            "hedger": setting.name,
            "detail": setting.detail,
            "every_days": setting.every,
            "risk_aversion": setting.risk_aversion,
            "half_width": setting.half_width,
            "sd_pnl": width,
            "sd_pnl_standard_error": _width_error(pnl, width),
            "fixed_dates_sd": same,
            "ratio": width / same,
            "mean_pnl": mean,
            "mean_pnl_standard_error": error,
            **_tails(pnl),
            "mean_cost_standard_error": cost_error,
            "mean_trades": float(hedger.paid.trades.mean()),
            "units_limited": hedger.limited,
        })  # fmt: skip
    frame = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(dict.fromkeys(frame["hedger"]))}
    frame["order"] = frame["hedger"].map(order)
    frame = frame.sort_values(["order", "mean_cost"], kind="stable").drop(columns="order")
    return frame.set_index("mean_cost")


def _narrowest(hedgers: pd.DataFrame, every: Sequence[int]) -> dict[str, float | str]:
    """Return the narrowest hedge that costs no more than weekly dates (or the nearest to them)."""
    week = min(every, key=lambda k: (abs(k - _WEEK), k))
    table_ = hedgers.reset_index()
    fixed = table_[(table_["hedger"] == FIXED_DATES) & (table_["every_days"] == week)].iloc[0]
    within = table_[table_["mean_cost"] <= float(fixed["mean_cost"])]
    best = within.iloc[int(np.argmin(within["sd_pnl"].to_numpy(dtype=float)))]
    return {
        "reference_every_days": float(week),
        "reference_mean_cost": float(fixed["mean_cost"]),
        "reference_sd_pnl": float(fixed["sd_pnl"]),
        "narrowest_hedger": str(best["hedger"]),
        "narrowest_detail": str(best["detail"]),
        "narrowest_mean_cost": float(best["mean_cost"]),
        "narrowest_sd_pnl": float(best["sd_pnl"]),
    }


def _second_check(p: _Parameters) -> dict[str, object] | None:
    """Return the second option's value today on the grid against Lewis's integral."""
    if p.compare is None or p.compare.second is None:
        return None
    contract, world = p.compare.second.contract, p.world
    assert isinstance(world, HestonWorld)  # the configuration refuses it elsewhere
    grid = heston_surface(contract.option_type, [p.market.spot], [world.parameters.v0],
                          strike=contract.strike, time=p.market.time_to(contract.expiry),
                          rate=p.rate, dividend_yield=p.dividend_yield,
                          parameters=world.parameters)  # fmt: skip
    value, lewis = float(grid.value[0]), heston(contract, p.market, world.parameters).lewis
    tolerance = _SECOND_TOLERANCE * p.market.spot
    return {
        "check": "the second option's value today on the grid against Lewis's integral",
        "series": "",
        "value": value,
        "second_route": lewis,
        "difference": value - lewis,
        "tolerance": tolerance,
        "passed": bool(abs(value - lewis) <= tolerance),
        "note": "",
    }


def _checks(p: _Parameters, runs: Sequence[tuple[str, HedgeOutcome, HedgeOutcome]],
            premium: float, world: _Value) -> pd.DataFrame:  # fmt: skip
    """Return the checks of every hedge: its name, its outcome with the costs and without."""
    sign = 1.0 if p.position == "short" else -1.0
    expected = sign * (premium - world.price)
    identity = p.world.drift == p.rate
    rows: list[dict[str, object]] = []
    for series, paid, free in runs:
        mean, error = _mean_and_error(free.pnl)
        band = _IDENTITY_BAND * error
        rows.append({
            "check": "mean P&L without costs against the premium less the world's value",
            "series": series,
            "value": mean,
            "second_route": expected,
            "difference": mean - expected,
            "tolerance": band if identity else math.nan,
            "passed": bool(abs(mean - expected) <= band) if identity else None,
            "note": "" if identity else (
                "not checked: the drift differs from the rate, and the identity needs them "
                "equal"
            ),
        })  # fmt: skip
        gap = float(np.max(np.abs(free.pnl - paid.pnl - paid.costs)))
        tolerance = _COST_TOLERANCE * max(abs(premium), 1.0)
        rows.append({
            "check": "P&L without costs less P&L with costs against each path's costs",
            "series": series,
            "value": float(np.mean(free.pnl - paid.pnl)),
            "second_route": float(np.mean(paid.costs)),
            "difference": gap,
            "tolerance": tolerance,
            "passed": bool(gap <= tolerance),
            "note": "the largest gap over the paths",
        })  # fmt: skip
    if world.lewis is not None:
        tolerance = _LEWIS_TOLERANCE * p.market.spot
        rows.append({
            "check": "the world's value by COS against Lewis's integral",
            "series": "",
            "value": world.price,
            "second_route": world.lewis,
            "difference": world.price - world.lewis,
            "tolerance": tolerance,
            "passed": bool(abs(world.price - world.lewis) <= tolerance),
            "note": "",
        })  # fmt: skip
    second = _second_check(p)
    if second is not None:
        rows.append(second)
    frame = pd.DataFrame(rows)
    frame.index = pd.Index(range(1, len(frame) + 1), name="id")
    frame["passed"] = frame["passed"].astype(object)
    return frame


def _compare_notice(compare: Compare) -> str:
    text_ = "Other hedges are compared on the same paths: see the hedgers table."
    if compare.heston_deltas or compare.second or compare.bands_around == "minimum_variance":
        text_ += (" Heston's hedgers know the world's true parameters and each day's variance: a "
                  "best case, since a real one estimates both.")  # fmt: skip
    if compare.second is not None:
        text_ += (" The second option trades at the model's value, with no premium for the risk "
                  "of the volatility.")  # fmt: skip
    return text_


def _notice(p: _Parameters, failed: int, checks: int) -> str:
    if isinstance(p.world, GbmWorld):
        world = (f"geometric Brownian motion at a drift of {_percent(p.world.drift)} and a "
                 f"volatility of {_percent(p.world.volatility)}")  # fmt: skip
    else:
        world = (f"Heston's model at a drift of {_percent(p.world.drift)}, on paths by "
                 f"{p.world.scheme}")  # fmt: skip
    side = "sold" if p.position == "short" else "bought"
    parts = [
        f"Delta hedging simulated: the option is {side} at an implied volatility of "
        f"{_percent(p.implied_volatility)} and hedged with Black-Scholes deltas on a grid of "
        f"{p.days_per_year} days a year, with costs of {_percent(p.cost)} of the traded value each "
        f"way; the spot follows {world}, which the hedger does not know.",
        f"{checks - failed} of {checks} checks pass."
        if failed == 0 or checks == 0
        else f"{failed} checks failed: see the checks table before using these values.",
        "A simulated P&L is not a trading result.",
        ADVICE,
    ]
    if p.compare is not None:
        parts.insert(1, _compare_notice(p.compare))
    return " ".join(parts)


def _run(context: RunContext) -> ExperimentOutput:
    p = context.parameters
    assert isinstance(p, _Parameters)
    assert context.seed is not None  # the runner requires it (needs_seed)
    times = hedge_times(p.time, p.days_per_year)
    rng = np.random.default_rng(contract_seed(context.seed, _STREAM))
    paths = simulate_world(p.world, spot=p.market.spot, times=times,
                           dividend_yield=p.dividend_yield, paths=p.paths, rng=rng)  # fmt: skip
    spots = paths.spot
    premium = _premium(p)
    world = _world_value(p)
    runs = []
    for volatility in p.hedge_volatilities:
        for every in p.rebalance_every:
            free = delta_hedge(spots, times, _hedge(p, premium, volatility, every, 0.0))
            paid = free
            if p.cost > 0:
                paid = delta_hedge(spots, times, _hedge(p, premium, volatility, every, p.cost))
            runs.append(_Run(volatility, every, paid, free))
    step = float(times[1] - times[0])
    frontier = _frontier(p, runs, step)
    checked = [(_series(r.volatility, r.every), r.paid, r.free) for r in runs]
    hedgers: pd.DataFrame | None = None
    if p.compare is not None:
        fixed = [Hedger(HedgerSetting(FIXED_DATES, r.every), r.paid, r.free)
                 for r in runs if r.volatility == p.hedge_volatilities[0]]  # fmt: skip
        others = compare_hedgers(
            p.compare, market=p.market, contract=p.contract, world=p.world, paths=paths,
            times=times, hedge=_hedge(p, premium, p.hedge_volatilities[0], 1, p.cost),
            every=p.rebalance_every,
        )  # fmt: skip
        hedgers = _hedgers(fixed, others)
        checked += [(f"{h.setting.name}, {h.setting.detail}", h.paid, h.free) for h in others]
    checks = _checks(p, checked, premium, world)
    done = checks["passed"].dropna()
    failed = int((~done.astype(bool)).sum())
    finest = frontier[frontier["hedge_volatility"] == p.hedge_volatilities[0]].iloc[-1]
    tag = "descriptive"
    scalars = {
        "premium": Tagged(premium, tag),
        "world_value": Tagged(world.price, tag),
        "vega": Tagged(
            bsm_value(
                p.contract.option_type,
                spot=p.market.spot,
                strike=p.contract.strike,
                time=p.time,
                rate=p.rate,
                dividend_yield=p.dividend_yield,
                volatility=p.implied_volatility,
            ).vega,
            tag,
        ),
        "finest_every_days": Tagged(float(finest["every_days"]), tag),
        "finest_sd_pnl": Tagged(float(finest["sd_pnl"]), tag),
        "finest_mean_cost": Tagged(float(finest["mean_cost"]), tag),
        "checks_passed": Tagged(float(done.astype(bool).sum()), tag),
        "checks_failed": Tagged(float(failed), tag),
    }
    tables = {
        "frontier": Tagged(frontier, tag),
        "distribution": Tagged(_distribution(runs), tag),
        "checks": Tagged(checks, tag),
    }
    if hedgers is not None:
        tables["hedgers"] = Tagged(hedgers, tag)
        found = _narrowest(hedgers, p.rebalance_every)
        scalars |= {name: Tagged(value, tag) for name, value in found.items()}
    return ExperimentOutput(tables=tables, scalars=scalars,
                            notice=_notice(p, failed, len(done)))  # fmt: skip


# The schema ---------------------------------------------------------------------------------

_HESTON = s.table(
    "heston",
    "With heston: the world's five parameters, a year.",
    "Con heston: i cinque parametri del mondo, all'anno.",
    (
        s.number("v0", "Today's variance, at least 0.", "La varianza di oggi, almeno 0.",
                 minimum=0.0, unit="fraction"),
        s.number("kappa", "The speed of mean reversion, above 0.",
                 "La velocità di ritorno alla media, sopra 0.", minimum=0.0, open_minimum=True),
        s.number("theta", "The long-run variance, above 0.",
                 "La varianza di lungo periodo, sopra 0.", minimum=0.0, open_minimum=True,
                 unit="fraction"),
        s.number("sigma", "The volatility of variance, at least 0.",
                 "La volatilità della varianza, almeno 0.", minimum=0.0),
        s.number("rho", "The correlation of the spot and the variance, between -1 and 1.",
                 "La correlazione tra spot e varianza, tra -1 e 1.", minimum=-1.0, maximum=1.0,
                 open_minimum=True, open_maximum=True),
    ),
)  # fmt: skip
_DRIFT = s.number(
    "drift",
    "The real-world drift a year, total return, continuously compounded; the identity needs it "
    "equal to the rate.",
    "La deriva reale annua, rendimento totale, a capitalizzazione continua; l'identità la "
    "richiede uguale al tasso.",
    unit="fraction",
)

SCHEMA = KindSchema(
    inputs=(),
    parameters=(
        s.day("valuation_date", "Today: the start of the hedge.",
              "Oggi: l'inizio della copertura."),
        s.number("spot", "The underlying's price today.", "Il prezzo di oggi del sottostante.",
                 minimum=0.0, open_minimum=True, unit="currency units"),
        s.text("underlying", "The underlying's name.", "Il nome del sottostante."),
        s.currency("currency", "The currency of the strike and the P&L.",
                   "La valuta dello strike e del P&L."),
        s.number("rate", "The rate the cash earns, a year, continuously compounded.",
                 "Il tasso della liquidità, annuo, a capitalizzazione continua.", unit="fraction"),
        s.number("dividend_yield", "The underlying's dividend yield, a year, paid into cash.",
                 "Il rendimento da dividendi del sottostante, annuo, versato in liquidità.",
                 unit="fraction"),
        s.choice("day_count", "How dates become years.", "Come le date diventano anni.",
                 tuple(sorted(_DAY_COUNTS))),
        s.choice("position", "short (sell the option and hedge) or long (buy it and hedge).",
                 "short (vendi l'opzione e copri) o long (comprala e copri).",
                 tuple(sorted(POSITIONS))),
        s.number("implied_volatility", "The volatility the premium is priced at.",
                 "La volatilità a cui è prezzato il premio.", minimum=0.0, open_minimum=True,
                 unit="fraction"),
        s.listing("hedge_volatilities",
                  "The volatilities of the hedge's deltas, each with its rows.",
                  "Le volatilità dei delta della copertura, ognuna con le sue righe.",
                  s.number("volatility", "A hedge volatility.", "Una volatilità di copertura.",
                           minimum=0.0, open_minimum=True, unit="fraction")),
        s.integer("days_per_year", "Days a year in the grid the paths and the hedge run on.",
                  "Giorni all'anno nella griglia di percorsi e copertura.", minimum=1,
                  unit="days"),
        s.listing("rebalance_every", "Days between rebalancing dates, one frequency each.",
                  "Giorni tra un ribilanciamento e l'altro, una frequenza ciascuno.",
                  s.integer("days", "Days.", "Giorni.", minimum=1, unit="days")),
        s.integer("paths", "Simulated paths, the same for every hedge.",
                  "Percorsi simulati, gli stessi per ogni copertura.", minimum=MIN_PATHS,
                  unit="paths"),
        s.table("contract", "The European option hedged.", "L'opzione europea coperta.", (
            s.choice("type", "Call or put.", "Call o put.", ("call", "put")),
            s.number("strike", "The strike.", "Lo strike.", minimum=0.0, open_minimum=True,
                     unit="currency units"),
            s.day("expiry", "The expiry date.", "La data di scadenza."),
        )),
        s.number("proportional_cost",
                 "The hedge's trading cost: a share of the traded value, each way.",
                 "Il costo di negoziazione della copertura: una quota del valore scambiato, a "
                 "ogni passaggio.", minimum=0.0, maximum=1.0, open_maximum=True,
                 unit="fraction"),
        s.variant("world", "How the spot moves, which the hedger does not know.",
                  "Come si muove lo spot, che chi copre non conosce.", "model", {
            "gbm": (
                _DRIFT,
                s.number("volatility", "The world's volatility, a year.",
                         "La volatilità del mondo, annua.", minimum=0.0, open_minimum=True,
                         unit="fraction"),
            ),
            "heston": (
                _DRIFT,
                s.choice("scheme", "qe_m (QE with the martingale correction), qe or euler.",
                         "qe_m (QE con la correzione di martingala), qe o euler.",
                         tuple(sorted(SCHEMES))),
                _HESTON,
            ),
        }),
        COMPARE_FIELD,
    ),
)  # fmt: skip

KIND = ExperimentKind(
    name=_NAME,
    description="Delta hedging simulated: discrete dates, costs, a GBM or a Heston world",
    inputs=(),
    needs_seed=True,
    parameters=(
        "valuation_date", "spot", "underlying", "currency", "rate", "dividend_yield",
        "day_count", "position", "implied_volatility", "hedge_volatilities", "days_per_year",
        "rebalance_every", "paths", "proportional_cost", "contract", "world",
    ),
    optional_parameters=("compare",),
    parse=_parse,
    run=_run,
    schema=SCHEMA,
)  # fmt: skip

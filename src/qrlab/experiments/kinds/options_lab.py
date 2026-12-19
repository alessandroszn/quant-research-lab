"""Experiment kind ``options_lab``: an options strategy, valued and tried (design note 22.10c).

Options bought and sold together, with any strikes and expiries, and units of the underlying.
A strike is a price, a share of the spot or a delta; an expiry a date or a number of days; a
volatility the model's, the leg's own or the one behind a price. The strategy is valued with
Black-Scholes, Black-76 or Heston, in closed form, on a tree or on a grid. It writes:

- ``legs``: each leg with its strike, expiry and volatility worked out, what it costs and the
  Greeks it adds, and their total;
- ``summary``: the cost, the largest gain and loss and where they are, before and after fees;
- ``break_evens``: the spots where the profit is zero;
- ``profile``: across the spot, the profit at the horizon and today, and today's Greeks;
- ``what_if_volatility`` and ``what_if_time``: the profit if the spot moves and the volatility
  moves with it, or some days go by;
- ``checks``: each result by a second route (below);
- ``simulation``, when asked: the strategy's value on random paths, with its error.

**The horizon is the first expiry.** Legs that end then are worth their payoff, later ones
their model value with the time they have left. Profit is at face value: the value then less
the cost today, not carried at the rate, without the underlying's dividends
(:mod:`qrlab.derivatives.strategies`).

**Checks.** The total value by put-call parity (every European leg rewritten as the other
type); the Greeks against central differences, and theta against the Black-Scholes equation;
the delta of a strike asked by delta; the price behind an implied volatility; the value at
every break-even; with one expiry, the extremes found by search. Heston's values are checked
by Lewis's integral; a tree's or a grid's as in ``option_pricing``.

Every table is tagged ``descriptive``: a model evaluated on stated inputs, nothing estimated.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace

import pandas as pd

from qrlab.derivatives import (
    CashDividends,
    ClosedForm,
    DividendYield,
    Estimate,
    ExerciseStyle,
    HestonForm,
    Market,
    OptionStrategy,
    OptionType,
    StrategyLeg,
    heston,
    horizon_profile,
    leg_market,
    strategy_measures,
    strategy_simulation,
    strategy_value,
)
from qrlab.experiments.kinds import _numerical_options as numerical
from qrlab.experiments.kinds import _options_lab as lab_module
from qrlab.experiments.kinds._frames import ADVICE
from qrlab.experiments.kinds._options_lab import Lab, NumericalForm
from qrlab.experiments.kinds._options_schema import SCHEMA
from qrlab.experiments.registry import ExperimentKind, ExperimentOutput, RunContext, Tagged

__all__ = ["CHECK_LEVEL", "KIND", "check_rows", "simulation_table"]

CHECK_LEVEL = 0.9999
"""The simulation passes when the closed form lies in its interval at this level."""
_TOLERANCE = {
    "parity": 1e-10, "delta": 1e-6, "gamma": 1e-4, "vega": 1e-6, "rho": 1e-6, "theta": 1e-9,
    "strike by delta": 1e-9, "implied volatility": 1e-8, "break-even": 1e-8,
    "largest gain": 1e-9, "largest loss": 1e-9, "heston": 1e-8,
}  # fmt: skip
"""Each check's tolerance, relative to the size of what is held (see ``_size``)."""
_FLOOR = 1e-9  # absolute, times the money held: Greeks near zero
_WHOLE = "strategy"

_MODELS = {
    "black_scholes": "Black-Scholes-Merton: the price is lognormal with a constant volatility",
    "black76": "Black-76: the futures price is lognormal with a constant volatility",
    "heston": "Heston: the variance is a process of its own, with the stated parameters",
}


# ------------------------------------------------------------------------------ checks
def _row(
    check: str, what: str, ours: float, other: float, tolerance: float, note: str
) -> dict[str, object]:
    return {
        "check": check, "contract": what, "value": ours, "second_route": other,
        "difference": ours - other, "tolerance": tolerance,
        "passed": bool(abs(ours - other) <= tolerance), "note": note,
    }  # fmt: skip


def check_rows(lab: Lab) -> list[dict[str, object]]:
    """Return every check of a strategy, in order (the simulation's is the run's)."""
    rows: list[dict[str, object]] = []
    if isinstance(lab.pricing, NumericalForm):
        rows += _method_rows(lab, lab.pricing.method)
    else:
        rows.append(_parity(lab))
        rows += _greek_rows(lab)
    if isinstance(lab.pricing, HestonForm):
        rows.append(_lewis(lab, lab.pricing))
    rows += _input_rows(lab)
    rows += _horizon_rows(lab)
    return rows


def _size(lab: Lab) -> float:
    """Return the units of the underlying behind everything held, whatever its sign."""
    return abs(lab.units_held) + sum(abs(leg.quantity) for leg in lab.strategy.legs)


def _money(lab: Lab) -> float:
    strikes = [leg.contract.strike for leg in lab.legs]
    return _size(lab) * max(lab.market.spot, *strikes)


def _parity(lab: Lab) -> dict[str, object]:
    """Rewrite every leg as the other type: a put is a call less the forward's line."""
    legs, line = [], 0.0
    today, spot = lab.market.valuation_date, lab.market.spot
    for leg in lab.strategy.legs:
        call = leg.contract.option_type is OptionType.CALL
        as_call = replace(leg.contract, option_type=OptionType.CALL)
        slope, level = lab.pricing.far(as_call, leg_market(leg, lab.market, today, spot))
        line += (1.0 if call else -1.0) * leg.quantity * (slope * spot + level)
        other = replace(leg.contract, option_type=OptionType.PUT if call else OptionType.CALL)
        legs.append(StrategyLeg(other, leg.quantity, leg.volatility))
    swapped = OptionStrategy(tuple(legs), lab.units_held)
    other_value = strategy_value(swapped, lab.market, lab.pricing) + line
    return _row("parity", _WHOLE, lab.cost, other_value, _TOLERANCE["parity"] * _money(lab),
                "every leg rewritten as the other type by put-call parity")  # fmt: skip


def _central(value: Callable[[float], float], step: float) -> float:
    return (value(step) - value(-step)) / (2.0 * step)


def _greek_rows(lab: Lab) -> list[dict[str, object]]:
    """Check the Greeks by central differences of the value, and theta by its equation.

    The steps shrink with the shortest leg's volatility to expiry: near an expiry the value
    bends over a few cents.
    """
    market, strategy, spot = lab.market, lab.strategy, lab.market.spot
    found = strategy_measures(strategy, market, lab.pricing)
    spread = min(
        leg.volatility * math.sqrt(market.time_to(leg.contract.expiry)) for leg in strategy.legs
    )

    def at(*, move: float = 0.0, rate: float = 0.0) -> float:
        moved = replace(market, rates=market.rates.shifted(rate))
        return strategy_value(strategy, moved, lab.pricing, spot=spot + move)

    def volatility(move: float) -> float:
        return strategy_value(strategy.shifted(move), market, lab.pricing.shifted(move))

    h, g = spot * min(1e-4, 1e-3 * spread), spot * min(1e-3, 1e-2 * spread)
    closed = isinstance(lab.pricing, ClosedForm)
    if not closed:  # Heston's own rounding, 1e-11 of the spot, needs wider steps
        h, g = spot * min(1e-3, 1e-2 * spread), spot * min(5e-3, 3e-2 * spread)
    gross = _gross(lab)
    floor = _FLOOR * _money(lab)
    slack = 1.0 if closed else 100.0
    pairs = [
        ("delta", found.delta, _central(lambda x: at(move=x), h), floor / spot),
        ("gamma", found.gamma, (at(move=g) - 2 * at() + at(move=-g)) / g**2, floor / spot**2),
    ]
    if closed:  # Heston has no vega, and its theta and rho are differences already
        step = min(1e-4, 5e-4 * min(leg.volatility for leg in strategy.legs))
        pairs.append(("vega", found.vega, _central(volatility, step), floor))
        bend = min(
            leg.volatility / math.sqrt(market.time_to(leg.contract.expiry)) for leg in strategy.legs
        )
        by_rate = _central(lambda x: at(rate=x), min(1e-4, 5e-4 * bend))
        pairs.append(("rho", found.rho, by_rate, floor))
    rows = [
        _row(name, _WHOLE, ours, other,
             slack * (_TOLERANCE[name] * gross[name] + smallest), "central differences")
        for name, ours, other, smallest in pairs
    ]  # fmt: skip
    if closed:
        rows.append(_row("theta", _WHOLE, found.theta, _theta(lab),
                         _TOLERANCE["theta"] * gross["theta"] + floor,
                         "the Black-Scholes equation, leg by leg"))  # fmt: skip
    return rows


def _gross(lab: Lab) -> dict[str, float]:
    """Return each Greek summed without signs: what a tolerance is relative to."""
    today, spot = lab.market.valuation_date, lab.market.spot
    out = {"delta": abs(lab.units_held), "gamma": 0.0, "vega": 0.0, "rho": 0.0, "theta": 0.0}
    for leg in lab.strategy.legs:
        m = lab.pricing.measures(leg.contract, leg_market(leg, lab.market, today, spot))
        for name in out:
            size = abs(leg.quantity * getattr(m, name))
            out[name] += 0.0 if math.isnan(size) else size
    return out


def _theta(lab: Lab) -> float:
    """Return theta from the equation ``theta = r V - (r - q) S delta - s^2 S^2 gamma / 2``.

    With cash dividends ``S`` is the escrowed spot, which also grows as they come nearer; a
    futures price has no drift.
    """
    total = 0.0
    for leg in lab.strategy.legs:
        here: Market = leg_market(leg, lab.market, lab.market.valuation_date, lab.market.spot)
        m = lab.pricing.measures(leg.contract, here)
        r = here.rates.zero_rate(here.time_to(leg.contract.expiry))
        spot, accrual = here.spot, 0.0
        if isinstance(here.dividends, CashDividends):
            for t, amount in here.cash_flows(leg.contract.expiry):
                present = amount * here.rates.discount(t)
                spot -= present
                accrual += present * here.rates.zero_rate(t)
        q = here.dividends.rate if isinstance(here.dividends, DividendYield) else 0.0
        drift = 0.0 if lab.futures else (r - q) * spot * m.delta
        bend = 0.5 * (leg.volatility * spot) ** 2 * m.gamma
        total += leg.quantity * (r * m.price - drift - bend - accrual * m.delta)
    return total


def _lewis(lab: Lab, form: HestonForm) -> dict[str, object]:
    today, spot = lab.market.valuation_date, lab.market.spot
    other = lab.units_held * spot + sum(
        leg.quantity
        * heston(leg.contract, leg_market(leg, lab.market, today, spot), form.parameters).lewis
        for leg in lab.strategy.legs
    )
    return _row("heston", _WHOLE, lab.cost, other, _TOLERANCE["heston"] * _money(lab),
                "Lewis's integral of the characteristic function")  # fmt: skip


def _method_rows(lab: Lab, method: numerical.Method) -> list[dict[str, object]]:
    """Check every leg on a tree or a grid as ``option_pricing`` does."""
    rows = []
    for leg, held in zip(lab.legs, lab.strategy.legs, strict=True):
        market = leg_market(held, lab.market, lab.market.valuation_date, lab.market.spot)
        value = numerical.value(method, held.contract, market)
        frame = numerical.checks(method, [(leg.name, held.contract)], market, {leg.name: value})
        rows += [{str(k): v for k, v in row.items()} for row in frame.to_dict("records")]
    return rows


def _input_rows(lab: Lab) -> list[dict[str, object]]:
    """Check what was worked out of a leg: the strike of a delta, the volatility of a price."""
    rows = []
    closed = ClosedForm(futures=lab.futures)
    for leg, held in zip(lab.legs, lab.strategy.legs, strict=True):
        contract = replace(held.contract, style=ExerciseStyle.EUROPEAN)
        here = leg_market(held, lab.market, lab.market.valuation_date, lab.market.spot)
        if leg.delta is not None:
            rows.append(_row("strike by delta", leg.name,
                             abs(closed.measures(contract, here).delta), leg.delta,
                             _TOLERANCE["strike by delta"],
                             "the Black-Scholes delta at the strike found"))  # fmt: skip
        if leg.price is not None:
            rows.append(_row("implied volatility", leg.name, closed.price(contract, here),
                             leg.price, _TOLERANCE["implied volatility"] * lab.market.spot,
                             "the price at the volatility found"))  # fmt: skip
    return rows


def _horizon_rows(lab: Lab) -> list[dict[str, object]]:
    """Check the break-evens by value, and the exact extremes by a search."""
    rows = []
    scale = _money(lab)
    for place, root in enumerate(lab.profile.break_evens, start=1):
        worth = strategy_value(
            lab.strategy, lab.market, lab.pricing, on=lab.strategy.horizon, spot=root
        )
        rows.append(_row("break-even", f"{_WHOLE}, {place}", worth, lab.cost,
                         _TOLERANCE["break-even"] * scale,
                         "the value at the horizon, at that spot, is the cost"))  # fmt: skip
    if not lab.profile.exact:
        return rows
    searched = horizon_profile(lab.strategy, lab.market, lab.pricing, lab.cost, search=True)
    for check, ours, other in (
        ("largest gain", lab.profile.max_gain, searched.max_gain),
        ("largest loss", lab.profile.max_loss, searched.max_loss),
    ):
        if ours is None or other is None:
            agree = ours is None and other is None
            rows.append({**_row(check, _WHOLE, math.nan, math.nan, math.nan,
                                "without a limit, by both routes" if agree
                                else "one route finds a limit and the other does not"),
                         "passed": agree})  # fmt: skip
        else:
            rows.append(_row(check, _WHOLE, ours, other, _TOLERANCE[check] * scale,
                             "searched over the spot"))  # fmt: skip
    return rows


# ------------------------------------------------------------------------------ simulation
def _simulated(lab: Lab, seed: int) -> tuple[Estimate, float]:
    assert lab.simulation is not None
    found = strategy_simulation(
        lab.strategy, lab.market, futures=lab.futures, paths=lab.simulation.paths,
        antithetic=lab.simulation.antithetic, seed=seed,
    )  # fmt: skip
    return found, strategy_value(lab.strategy, lab.market, ClosedForm(futures=lab.futures))


def simulation_table(lab: Lab, found: Estimate, exact: float) -> pd.DataFrame:
    """Return the simulated value with its 95 % interval, beside the closed form."""
    assert lab.simulation is not None
    low, high = found.interval(0.95)
    row = {
        "paths": lab.simulation.paths, "antithetic": lab.simulation.antithetic,
        "value": found.value, "standard_error": found.standard_error, "lower": low, "upper": high,
        "reference": exact, "difference": found.value - exact,
        "variance_ratio": found.variance_ratio,
    }  # fmt: skip
    frame = pd.DataFrame([row], index=[_WHOLE])
    frame.index.name = "what"
    return frame


def _simulation_row(found: Estimate, exact: float) -> dict[str, object]:
    half = found.quantile(CHECK_LEVEL) * found.standard_error
    return _row("simulation", _WHOLE, found.value, exact, half,
                "the closed form lies in the 99.99 % interval")  # fmt: skip


# ------------------------------------------------------------------------------ the run
def _notice(lab: Lab, failed: int) -> str:
    parts = [f"Model values, {_MODELS[lab.model]}; the rates are held fixed."]
    if isinstance(lab.pricing, NumericalForm):
        method = lab.pricing.method
        size = (f"{method.steps} steps" if method.time_steps is None
                else f"{method.steps} price and {method.time_steps} time steps")  # fmt: skip
        parts.append(f"Valued by {method.name.replace('_', '-')} with {size}.")
    if isinstance(lab.market.dividends, CashDividends):
        parts.append("Cash dividends follow the escrowed model, an approximation.")
    parts.append(
        f"The profit is read on {lab.strategy.horizon}, the first expiry, at face value: the "
        "value then less the cost today, not carried at the rate and without the underlying's "
        "dividends."
    )
    if not lab.profile.exact:
        parts.append(
            "The options end on different days, so the largest gain and loss and the "
            "break-evens are searched, not exact."
        )
    if lab.fees == 0.0:
        parts.append("No fees are counted.")
    parts.append("Bid-ask spreads, margins, taxes and early assignment are left out.")
    if failed:
        parts.append(f"{failed} checks failed: see the checks table before using these values.")
    parts.extend(("A model value is not a market quote.", ADVICE))
    return " ".join(parts)


def _run(context: RunContext) -> ExperimentOutput:
    lab = context.parameters
    assert isinstance(lab, Lab)
    tables = {
        "legs": lab_module.legs_table(lab),
        "summary": lab_module.summary_table(lab),
        "break_evens": lab_module.break_evens_table(lab),
        "profile": lab_module.profile_table(lab),
        "what_if_volatility": lab_module.what_if_volatility(lab),
        "what_if_time": lab_module.what_if_time(lab),
    }
    rows = check_rows(lab)
    if lab.simulation is not None:
        assert context.seed is not None  # the runner requires it (seed_needed)
        found, exact = _simulated(lab, context.seed)
        tables["simulation"] = simulation_table(lab, found, exact)
        rows.append(_simulation_row(found, exact))
    checks = pd.DataFrame(rows)
    checks.index = pd.Index([f"{r['check']}: {r['contract']}" for r in rows], name="id")
    tables["checks"] = checks
    done = checks["passed"].dropna().astype(bool)
    failed = int((~done).sum())
    tag = "descriptive"
    scalars = {
        "options": float(sum(leg.options for leg in lab.legs)),
        "cost": lab.cost,
        "fees": lab.fees,
        "days_to_horizon": float((lab.strategy.horizon - lab.market.valuation_date).days),
        "checks_passed": float(done.sum()),
        "checks_failed": float(failed),
    }
    return ExperimentOutput(
        tables={name: Tagged(frame, tag) for name, frame in tables.items()},
        scalars={name: Tagged(value, tag) for name, value in scalars.items()},
        notice=_notice(lab, failed),
    )


KIND = ExperimentKind(
    name="options_lab",
    description=(
        "Options strategies: any legs, strikes by price, percentage or delta, what-ifs, fees and "
        "checks"
    ),
    inputs=(),
    needs_seed=False,
    parameters=tuple(f.key for f in SCHEMA.parameters if f.required),
    parse=lab_module.parse,
    run=_run,
    optional_parameters=tuple(f.key for f in SCHEMA.parameters if not f.required),
    schema=SCHEMA,
    seed_needed=lambda parameters: getattr(parameters, "simulation", None) is not None,
    seed_when="with a simulation",
)

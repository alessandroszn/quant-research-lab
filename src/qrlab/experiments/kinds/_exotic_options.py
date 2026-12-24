"""Exotic options in ``option_pricing`` (design note 17.4, step 17.4c).

A contract with a ``payoff`` (digital, Asian, lookback, compound) or a barrier is exotic. Which
method values which payoff (the note's matrix):

====================  ===========  =====  ==============  ===========
payoff                closed form  trees  Crank-Nicolson  Monte Carlo
====================  ===========  =====  ==============  ===========
barrier, continuous   yes          --     yes, no rebate  yes (bridge)
barrier, on dates     BGK, approx  --     --              yes, exact
barrier, for a part   yes          --     yes             yes (bridge)
double, continuous    yes          --     yes             yes (bridge)
double, on dates      --           --     --              yes, exact
digital               yes          --     yes             yes
Asian, geometric      yes          --     --              yes
Asian, arithmetic     --           --     --              yes
lookback, continuous  yes          --     --              yes (bridge)
lookback, on dates    --           --     --              yes, exact
compound              yes          --     --              yes
====================  ===========  =====  ==============  ===========

A cell with -- is refused when the run is parsed, naming the methods that can value it. The
grid's exotics (a continuous barrier, a digital) stay in
:mod:`qrlab.experiments.kinds._numerical_options`; this module runs the closed forms
(:func:`qrlab.derivatives.exotic_value`) and Monte Carlo
(:func:`qrlab.derivatives.exotic_monte_carlo_value`). A run values exotic contracts or vanilla
ones, not both.

**The checks, a second route for every value:**

- **with the closed forms**, the payoffs' identities: in + out = vanilla for a barrier pair
  without a rebate; for a double barrier the images against the sines, and for one watched for
  part of the life the bivariate normal against an integral (21.4), left unchecked where
  rounding would cost either more than the tolerance; the digital parities (cash call + cash
  put, asset call + asset put, and asset - K x cash = the vanilla call); a geometric Asian
  pair's call - put = :math:`D(T)(E[G] - K)`; a lookback at least the vanilla option struck at
  its strike (or at its running extreme, floating); a compound pair's call - put =
  :math:`X - K e^{-rT_1}`, a compound call at most its underlying and a compound put at most its
  discounted strike. The
  Greeks are bumps of the formula, not checked again;
- **with Monte Carlo**, every estimate against the exact closed form where there is one,
  within the 99.99 % interval; watched on dates, a knock-out at least the continuous one, a
  knock-in and a lookback at most, and BGK's approximation beside, shown but not passed or
  failed; an arithmetic Asian's simulated geometric control and average against their exact
  means, and its call at least the geometric call (its put at most).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    MIN_PATHS,
    Asian,
    Average,
    Barrier,
    BarrierKind,
    BarrierWindow,
    Compound,
    Digital,
    DigitalKind,
    DividendYield,
    DoubleBarrier,
    Estimate,
    ExerciseStyle,
    ExoticMonteCarloValue,
    ExoticValue,
    Lookback,
    LookbackStrike,
    Market,
    OptionContract,
    OptionType,
    Watched,
    black_scholes,
    bsm_value,
    check_settings,
    contract_seed,
    double_barrier_images,
    double_barrier_sines,
    exotic_monte_carlo_value,
    exotic_value,
    geometric_asian_value,
    partial_barrier_formula,
    partial_barrier_integral,
    path_dimensions,
)
from qrlab.experiments.kinds._monte_carlo_options import CHECK_LEVEL, Settings, _ways
from qrlab.experiments.kinds._params import choice, day, number, table, whole

__all__ = [
    "AT_START",
    "DOUBLE_TYPES",
    "MONTE_CARLO_SPOTS",
    "barrier",
    "barrier_columns",
    "check_closed_form",
    "check_monte_carlo",
    "closed_form_checks",
    "closed_form_prices",
    "closed_form_profiles",
    "closed_form_values",
    "describe",
    "is_exotic",
    "monte_carlo_checks",
    "monte_carlo_convergence",
    "monte_carlo_prices",
    "monte_carlo_profiles",
    "monte_carlo_values",
    "monte_carlo_variance",
    "notice",
    "payoff",
]

MONTE_CARLO_SPOTS = 11
"""Spots in a Monte Carlo profile, from half to one and a half times the spot."""
_IDENTITY = 1e-8  # an identity's tolerance, relative to the larger of spot and strike
_CALL, _PUT = OptionType.CALL, OptionType.PUT
Contracts = Sequence[tuple[str, OptionContract]]


# Parsing ------------------------------------------------------------------------------------


def _monitoring(spec: Mapping[str, object]) -> int | str:
    if "monitoring" not in spec or spec["monitoring"] == "continuous":
        return "continuous"
    return whole(spec, "monitoring", minimum=1)


DOUBLE_TYPES = {"double_knock_out": True, "double_knock_in": False}
"""A double barrier's types, and whether a touch ends the option (21.4)."""
AT_START = {
    "beyond_knocks": Watched.FROM_BEYOND_KNOCKS,
    "crossing_only": Watched.FROM_CROSSING_ONLY,
}
"""What a price already beyond the barrier does on the day its watch starts (21.4)."""


def _window(spec: Mapping[str, object]) -> BarrierWindow | None:
    if "watched_until" in spec:
        if "watched_from" in spec or "at_start" in spec:
            raise ValidationError(
                "a barrier is watched_until a date or watched_from one, not both; at_start goes "
                "with watched_from"
            )
        return BarrierWindow(Watched.UNTIL, day(spec, "watched_until"))
    if "watched_from" not in spec:
        if "at_start" in spec:
            raise ValidationError("at_start goes with watched_from")
        return None
    if "at_start" not in spec:
        raise ValidationError(
            "a barrier watched_from a date needs at_start: what happens if the price is already "
            'beyond it that day. "beyond_knocks" knocks at once; with "crossing_only" only a '
            "later crossing counts, from either side"
        )
    return BarrierWindow(AT_START[choice(spec, "at_start", set(AT_START))],
                         day(spec, "watched_from"))  # fmt: skip


def barrier(item: Mapping[str, object]) -> Barrier | DoubleBarrier | None:
    """Return a contract's barrier, by its type.

    A single one has a level, an optional rebate and monitoring, or the part of the life it is
    watched in; a double one a lower and an upper level, and an optional monitoring.
    """
    if "barrier" not in item:
        return None
    raw = item["barrier"]
    kinds = {k.value: k for k in BarrierKind}
    if isinstance(raw, dict) and "type" in raw:
        name = choice(raw, "type", {*kinds, *DOUBLE_TYPES})
        if name in DOUBLE_TYPES:
            if "rebate" in raw:
                raise ValidationError("a double barrier takes no rebate here")
            spec = table(item, "barrier", required={"type", "lower", "upper"},
                         optional={"monitoring"})  # fmt: skip
            return DoubleBarrier(DOUBLE_TYPES[name], number(spec, "lower"), number(spec, "upper"),
                                 _monitoring(spec))  # type: ignore[arg-type]  # fmt: skip
    spec = table(item, "barrier", required={"type", "level"},
                 optional={"rebate", "monitoring", "watched_until", "watched_from",
                           "at_start"})  # fmt: skip
    rebate = number(spec, "rebate") if "rebate" in spec else 0.0
    return Barrier(kinds[choice(spec, "type", set(kinds))], number(spec, "level"), rebate,
                   _monitoring(spec), _window(spec))  # type: ignore[arg-type]  # fmt: skip


_WATCHED_WORDS = {
    Watched.UNTIL: "until {}",
    Watched.FROM_BEYOND_KNOCKS: "from {}, beyond knocks",
    Watched.FROM_CROSSING_ONLY: "from {}, crossing only",
}


def _window_words(b: Barrier | DoubleBarrier | None) -> str:
    """Return when a barrier is watched, or nothing for the whole life."""
    if not isinstance(b, Barrier) or b.window is None:
        return ""
    return _WATCHED_WORDS[b.window.watched].format(b.window.date.isoformat())


def barrier_columns(contracts: Contracts) -> dict[str, dict[str, object]]:
    """Return the barrier's columns of each contract's row, for the grid's prices.

    ``barrier_upper`` and ``barrier_watched`` are there only when a contract of the run needs
    them (21.4).
    """
    kinds = [c.barrier for _, c in contracts]
    double = any(isinstance(b, DoubleBarrier) for b in kinds)
    window = any(_window_words(b) for b in kinds)
    out: dict[str, dict[str, object]] = {}
    for (name, _), b in zip(contracts, kinds, strict=True):
        if isinstance(b, DoubleBarrier):
            words = next(word for word, knocks in DOUBLE_TYPES.items() if knocks is b.knock_out)
            row: dict[str, object] = {"barrier": words, "barrier_level": b.lower}
        else:
            row = {
                "barrier": "" if b is None else b.kind.value,
                "barrier_level": math.nan if b is None else b.level,
            }
        if double:
            row["barrier_upper"] = b.upper if isinstance(b, DoubleBarrier) else math.nan
        if window:
            row["barrier_watched"] = _window_words(b)
        out[name] = row
    return out


_PAYOFF_KEYS = {
    "digital": ({"kind", "pays"}, {"amount"}),
    "asian": ({"kind", "average", "fixings"}, set()),
    "lookback": ({"kind", "strike"}, {"extreme", "monitoring"}),
    "compound": ({"kind", "underlying_type", "underlying_strike", "underlying_expiry"}, set()),
}


def payoff(item: Mapping[str, object]) -> tuple[Digital | Asian | Lookback | Compound | None,
                                                float | None]:  # fmt: skip
    """Return a contract's payoff and, for a floating lookback, the strike it implies.

    A floating-strike lookback has no ``strike`` key: its running extreme is the strike.
    """
    if "payoff" not in item:
        return None, None
    raw = item["payoff"]
    if not isinstance(raw, dict):
        raise ValidationError("payoff must be a table with a kind")
    kind = choice(raw, "kind", set(_PAYOFF_KEYS))
    required, optional = _PAYOFF_KEYS[kind]
    spec = table(item, "payoff", required=required, optional=optional)
    if kind == "digital":
        pays = DigitalKind(choice(spec, "pays", {"cash", "asset"}))
        return Digital(pays, number(spec, "amount") if "amount" in spec else None), None
    if kind == "asian":
        average = Average(choice(spec, "average", {"geometric", "arithmetic"}))
        return Asian(average, whole(spec, "fixings", minimum=1)), None
    if kind == "lookback":
        strike = LookbackStrike(choice(spec, "strike", {"fixed", "floating"}))
        if "extreme" not in spec:
            raise ValidationError("a lookback needs its running extreme: extreme")
        extreme = number(spec, "extreme")
        if strike is LookbackStrike.FLOATING:
            return Lookback(strike, monitoring=_monitoring(spec)), extreme  # type: ignore[arg-type]
        return Lookback(strike, extreme, _monitoring(spec)), None  # type: ignore[arg-type]
    underlying = OptionType(choice(spec, "underlying_type", {"call", "put"}))
    return Compound(underlying, number(spec, "underlying_strike"),
                    day(spec, "underlying_expiry")), None  # fmt: skip


def is_exotic(contract: OptionContract) -> bool:
    """Return whether the contract has an exotic payoff or a barrier."""
    return contract.payoff is not None or contract.barrier is not None


def describe(contract: OptionContract) -> str:
    """Return the payoff in words, for the tables."""
    p, b = contract.payoff, contract.barrier
    if isinstance(p, Digital):
        return "digital, asset" if p.amount is None else f"digital, cash {p.amount:g}"
    if isinstance(p, Asian):
        return f"Asian, {p.average.value}, {p.fixings} fixings"
    if isinstance(p, Lookback):
        watched = "continuous" if p.monitoring == "continuous" else f"{p.monitoring} dates"
        return f"lookback, {p.strike.value} strike, {watched}"
    if isinstance(p, Compound):
        return (f"compound, on a {p.underlying_type.value} struck at {p.underlying_strike:g} "
                f"to {p.underlying_expiry.isoformat()}")  # fmt: skip
    assert b is not None
    watched = "continuous" if b.monitoring == "continuous" else f"{b.monitoring} dates"
    if isinstance(b, DoubleBarrier):
        end = "out" if b.knock_out else "in"
        return f"double barrier, knock-{end} at {b.lower:g} and {b.upper:g}, {watched}"
    watched = _window_words(b) or watched
    rebate = f", rebate {b.rebate:g}" if b.rebate else ""
    return f"barrier, {b.kind.value} at {b.level:g}, {watched}{rebate}"


def _named(name: str, error: ValidationError) -> ValidationError:
    return ValidationError(f"contract {name}: {error}")


def check_closed_form(name: str, contract: OptionContract, market: Market) -> None:
    """Refuse a contract the closed forms cannot value (the matrix), naming the methods."""
    if contract.style is ExerciseStyle.AMERICAN:
        raise ValidationError(f"contract {name}: American exercise needs a tree or a grid: "
                              "set method")  # fmt: skip
    try:
        exotic_value(contract, market)
    except ValidationError as exc:
        raise _named(name, exc) from None


def check_monte_carlo(name: str, contract: OptionContract, market: Market,
                      settings: Settings) -> None:  # fmt: skip
    """Refuse a contract Monte Carlo cannot value, or one above the limit on numbers."""
    try:
        dimensions = path_dimensions(contract, market)
        check_settings(settings.paths, settings.generator, settings.antithetic,
                       settings.replications, dimensions)  # fmt: skip
    except ValidationError as exc:
        raise _named(name, exc) from None


# Helpers ------------------------------------------------------------------------------------


def _q(market: Market) -> float:
    return market.dividends.rate if isinstance(market.dividends, DividendYield) else 0.0


def _row(check: str, contract: str, ours: float, other: float, tolerance: float, note: str,
         passed: bool | None = None) -> dict[str, object]:  # fmt: skip
    difference = ours - other
    return {"check": check, "contract": contract, "value": ours, "second_route": other,
            "difference": difference, "tolerance": tolerance,
            "passed": bool(abs(difference) <= tolerance) if passed is None else passed,
            "note": note}  # fmt: skip


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    columns = ["check", "contract", "value", "second_route", "difference", "tolerance",
               "passed", "note"]  # fmt: skip
    frame = pd.DataFrame(rows, columns=columns)
    frame.index = pd.Index([f"{r['check']}: {r['contract']}" for r in rows], name="id")
    return frame


def _scale(market: Market, contract: OptionContract) -> float:
    return _IDENTITY * max(market.spot, contract.strike)


def _vanilla(contract: OptionContract, market: Market, strike: float | None = None,
             option_type: OptionType | None = None) -> float:  # fmt: skip
    plain = OptionContract(option_type or contract.option_type, ExerciseStyle.EUROPEAN,
                           contract.strike if strike is None else strike, contract.expiry,
                           contract.underlying, contract.currency)  # fmt: skip
    return black_scholes(plain, market).price


def _exact(contract: OptionContract) -> bool:
    """Return whether the closed form is exact (not BGK, not missing)."""
    p, b = contract.payoff, contract.barrier
    if isinstance(p, Asian):
        return p.average is Average.GEOMETRIC
    if isinstance(p, Lookback):
        return p.monitoring == "continuous"
    if b is not None:
        return b.monitoring == "continuous"
    return True


def _has_closed_form(contract: OptionContract) -> bool:
    p = contract.payoff
    if isinstance(p, Asian):
        return p.average is Average.GEOMETRIC
    if isinstance(p, Lookback):
        return p.monitoring == "continuous"
    b = contract.barrier  # a single barrier on dates has BGK, a double one nothing
    return not (isinstance(b, DoubleBarrier) and b.monitoring != "continuous")


def _continuous(contract: OptionContract) -> OptionContract | None:
    """Return the contract watched continuously, when it is watched on dates."""
    p, b = contract.payoff, contract.barrier
    if isinstance(p, Lookback) and p.monitoring != "continuous":
        return replace(contract, payoff=replace(p, monitoring="continuous"))
    if b is not None and b.monitoring != "continuous":
        return replace(contract, barrier=replace(b, monitoring="continuous"))
    return None


def _at_spot(contract: OptionContract, spot: float) -> OptionContract:
    """Return the contract seen at another spot: a lookback's running extreme includes it."""
    p = contract.payoff
    if not isinstance(p, Lookback):
        return contract
    on_max = (contract.option_type is _CALL) == (p.strike is LookbackStrike.FIXED)
    pick = max if on_max else min
    if p.strike is LookbackStrike.FIXED:
        assert p.extreme is not None
        return replace(contract, payoff=replace(p, extreme=pick(p.extreme, spot)))
    return replace(contract, strike=pick(contract.strike, spot))


def _knocked(contract: OptionContract, market: Market, spot: float) -> float | None:
    """Return the value at a spot at or beyond the barrier, or None when it is live."""
    b = contract.barrier
    if b is None or not b.touched(spot):
        return None
    if b.knock_out:
        return b.rebate if isinstance(b, Barrier) else 0.0  # paid now
    return _vanilla(contract, replace(market, spot=spot))


def _payoff_at_expiry(contract: OptionContract, spot: float) -> float:
    """Return a digital's payoff at a terminal price; NaN for a payoff of the path."""
    p = contract.payoff
    if not isinstance(p, Digital):
        return math.nan
    itm = spot > contract.strike if contract.option_type is _CALL else spot < contract.strike
    if not itm:
        return 0.0
    return spot if p.amount is None else p.amount


# The closed forms ---------------------------------------------------------------------------


def closed_form_values(contracts: Contracts, market: Market) -> dict[str, ExoticValue]:
    """Return each contract's closed form."""
    return {name: exotic_value(contract, market) for name, contract in contracts}


def closed_form_prices(contracts: Contracts, values: Mapping[str, ExoticValue]) -> pd.DataFrame:
    """Return each contract's value and Greeks (bumps of the formula)."""
    rows = {}
    for name, contract in contracts:
        v = values[name]
        rows[name] = {
            "payoff": describe(contract), "type": contract.option_type.value,
            "strike": contract.strike, "expiry": contract.expiry.isoformat(), "years": v.time,
            "price": v.price, "delta": v.delta, "gamma": v.gamma, "vega": v.vega,
            "vega_per_point": v.vega_per_point, "theta": v.theta,
            "theta_per_day": v.theta_per_day, "rho": v.rho, "approximation": v.approximation,
            "method": "closed_form",
        }  # fmt: skip
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame


def _pairs(contracts: Contracts) -> list[tuple[tuple[str, OptionContract],
                                               tuple[str, OptionContract]]]:  # fmt: skip
    """Return each (first, second) pair of contracts in input order."""
    items = list(contracts)
    return [(a, b) for i, a in enumerate(items) for b in items[i + 1 :]]


def _watch(b: Barrier | DoubleBarrier) -> tuple[object, ...]:
    """Return what a knock-in and a knock-out share when they add up to the vanilla option."""
    if isinstance(b, DoubleBarrier):
        return ("double", b.lower, b.upper, b.monitoring)
    crossing = b.window is not None and b.window.watched is Watched.FROM_CROSSING_ONLY
    return ("single", b.level, b.monitoring, b.window, None if crossing else b.kind.down)


def _barrier_parity(market: Market, a: tuple[str, OptionContract], b: tuple[str, OptionContract],
                    values: Mapping[str, float]) -> dict[str, object] | None:  # fmt: skip
    (na, ca), (nb, cb) = a, b
    ba, bb = ca.barrier, cb.barrier
    if ba is None or bb is None or ca.payoff is not None or cb.payoff is not None:
        return None
    same = (ca.option_type, ca.strike, ca.expiry, _watch(ba)) == (
        cb.option_type,
        cb.strike,
        cb.expiry,
        _watch(bb),
    )
    if not same or ba.knock_out == bb.knock_out:
        return None
    knock_in, out = ((na, ca), (nb, cb)) if not ba.knock_out else ((nb, cb), (na, ca))
    total = values[knock_in[0]] + values[out[0]]
    vanilla = _vanilla(ca, market)
    pair = f"{knock_in[0]} + {out[0]}"
    if any(isinstance(b, Barrier) and b.rebate for b in (ba, bb)):
        return {**_row("in + out", pair, total, vanilla, math.nan, ""), "passed": None,
                "note": "not checked: a rebate breaks in + out = vanilla"}  # fmt: skip
    return _row(
        "in + out", pair, total, vanilla, _scale(market, ca), "the vanilla option (Black-Scholes)"
    )


def _second_formula(name: str, contract: OptionContract, market: Market,
                    value: float) -> dict[str, object] | None:  # fmt: skip
    """Return a double or a partial-time barrier against its second formula (21.4)."""
    b = contract.barrier
    window = b.window if isinstance(b, Barrier) else None
    if b is None or (window is None and not isinstance(b, DoubleBarrier)):
        return None
    t, tolerance = market.time_to(contract.expiry), _scale(market, contract)
    inputs: dict[str, Any] = {"spot": market.spot, "strike": contract.strike, "time": t,
              "rate": market.rates.zero_rate(t), "dividend_yield": _q(market),
              "volatility": market.volatility}  # fmt: skip
    if isinstance(b, DoubleBarrier):
        check, what = "images and sines", "the farther of the two series"
        both = [series(contract.option_type, lower=b.lower, upper=b.upper, **inputs)
                for series in (double_barrier_images, double_barrier_sines)]  # fmt: skip
        rounding = max(series.rounding for series in both)
        outs = [series.price for series in both]
    else:
        assert window is not None
        check, what = "formula and integral", "one integral over the price on the window's date"
        inputs |= {"barrier": b.level, "window_time": market.time_to_window(window)}
        kind = BarrierKind.DOWN_AND_OUT if b.kind.down else BarrierKind.UP_AND_OUT
        rounding = partial_barrier_formula(contract.option_type, kind, window.watched,
                                           **inputs).rounding  # fmt: skip
        outs = [partial_barrier_integral(contract.option_type, kind, window.watched, **inputs)]
    if not rounding <= tolerance:
        return {**_row(check, name, value, math.nan, math.nan, ""), "passed": None,
                "note": "not checked: the volatility is so low for the drift that one of the two "
                "loses its digits; the value is the other's"}  # fmt: skip
    if not b.knock_out:
        vanilla = _vanilla(contract, market)
        outs = [vanilla - out for out in outs]
    other = max(outs, key=lambda out: abs(out - value))
    return _row(check, name, value, other, tolerance, what)


def _digital_parities(market: Market, a: tuple[str, OptionContract],
                      b: tuple[str, OptionContract],
                      values: Mapping[str, float]) -> list[dict[str, object]]:  # fmt: skip
    (na, ca), (nb, cb) = a, b
    pa, pb = ca.payoff, cb.payoff
    if not (isinstance(pa, Digital) and isinstance(pb, Digital)):
        return []
    if (ca.strike, ca.expiry) != (cb.strike, cb.expiry):
        return []
    t = market.time_to(ca.expiry)
    rows = []
    tolerance = _scale(market, ca)
    if pa.kind is pb.kind and pa.amount == pb.amount and ca.option_type is not cb.option_type:
        if pa.amount is not None:
            other = pa.amount * market.rates.discount(t)
            note = "the cash, discounted"
        else:
            flows = market.cash_flows(ca.expiry)
            escrowed = market.spot - sum(x * market.rates.discount(ti) for ti, x in flows)
            other = escrowed * math.exp(-_q(market) * t)
            note = "the asset, paid at expiry, today"
        rows.append(_row("digital parity", f"{na} + {nb}", values[na] + values[nb], other,
                         tolerance, note))  # fmt: skip
    if pa.kind is not pb.kind and ca.option_type is cb.option_type is _CALL:
        asset, cash = ((na, pa), (nb, pb)) if pa.amount is None else ((nb, pb), (na, pa))
        amount = cash[1].amount
        assert amount is not None
        gap = values[asset[0]] - ca.strike * values[cash[0]] / amount
        rows.append(
            _row(
                "asset - strike x cash",
                f"{asset[0]} - {cash[0]}",
                gap,
                _vanilla(ca, market),
                tolerance,
                "the vanilla call (Black-Scholes)",
            )
        )
    return rows


def _expected_geometric(contract: OptionContract, payoff: Asian, market: Market) -> float:
    """Return E[G] of the geometric average, from its lognormal law on the curve."""
    t = market.time_to(contract.expiry)
    times = np.arange(1, payoff.fixings + 1) * t / payoff.fixings
    sigma, q = market.volatility, _q(market)
    drift = np.array([-math.log(market.rates.discount(float(s))) for s in times]) - q * times
    mean = math.log(market.spot) + float(np.mean(drift)) - 0.5 * sigma**2 * float(np.mean(times))
    variance = sigma**2 * float(np.minimum.outer(times, times).sum()) / payoff.fixings**2
    return math.exp(mean + 0.5 * variance)


def _asian_parity(market: Market, a: tuple[str, OptionContract], b: tuple[str, OptionContract],
                  values: Mapping[str, float]) -> dict[str, object] | None:  # fmt: skip
    (na, ca), (nb, cb) = a, b
    pa, pb = ca.payoff, cb.payoff
    if not (isinstance(pa, Asian) and pa == pb and pa.average is Average.GEOMETRIC):
        return None
    if (ca.strike, ca.expiry) != (cb.strike, cb.expiry) or ca.option_type is cb.option_type:
        return None
    call, put = (na, nb) if ca.option_type is _CALL else (nb, na)
    expected = _expected_geometric(ca, pa, market)
    discount = market.rates.discount(market.time_to(ca.expiry))
    return _row("Asian parity", f"{call} - {put}", values[call] - values[put],
                discount * (expected - ca.strike), _scale(market, ca),
                f"D(T)(E[G] - K), E[G] = {expected:.6f} exactly")  # fmt: skip


def _compound_rows(market: Market, contracts: Contracts,
                   values: Mapping[str, float]) -> list[dict[str, object]]:  # fmt: skip
    rows = []
    for name, contract in contracts:
        p = contract.payoff
        if not isinstance(p, Compound):
            continue
        t1, t2 = market.time_to(contract.expiry), market.time_to(p.underlying_expiry)
        z = market.rates.zero_rate(t2)
        underlying = bsm_value(p.underlying_type, spot=market.spot, strike=p.underlying_strike,
                               time=t2, rate=z, dividend_yield=_q(market),
                               volatility=market.volatility).price  # fmt: skip
        bound = underlying if contract.option_type is _CALL else contract.strike * math.exp(-z * t1)
        what = "its underlying" if contract.option_type is _CALL else "its discounted strike"
        rows.append({**_row("compound bound", name, values[name], bound, _scale(market, contract),
                            f"a compound {contract.option_type.value} is at most {what}"),
                     "passed": bool(values[name] <= bound + _scale(market, contract))})  # fmt: skip
        for other_name, other in contracts:
            if (other_name > name and other.payoff == p and other.strike == contract.strike
                    and other.expiry == contract.expiry
                    and other.option_type is not contract.option_type):  # fmt: skip
                call, put = ((name, other_name) if contract.option_type is _CALL
                             else (other_name, name))  # fmt: skip
                rows.append(
                    _row(
                        "compound parity",
                        f"{call} - {put}",
                        values[call] - values[put],
                        underlying - contract.strike * math.exp(-z * t1),
                        _scale(market, contract),
                        "X - K e^(-r T1), Geske's rate",
                    )
                )
    return rows


def _lookback_rows(market: Market, contracts: Contracts,
                   values: Mapping[str, float]) -> list[dict[str, object]]:  # fmt: skip
    rows = []
    for name, contract in contracts:
        p = contract.payoff
        if not isinstance(p, Lookback):
            continue
        if p.strike is LookbackStrike.FIXED:
            bound, what = _vanilla(contract, market), "struck at its strike"
        else:
            bound, what = _vanilla(contract, market), "struck at its running extreme"
        tolerance = _scale(market, contract)
        rows.append({**_row("lookback bound", name, values[name], bound, tolerance,
                            f"at least the vanilla {contract.option_type.value} {what}"),
                     "passed": bool(values[name] >= bound - tolerance)})  # fmt: skip
    return rows


def closed_form_checks(contracts: Contracts, market: Market,
                       values: Mapping[str, ExoticValue]) -> pd.DataFrame:  # fmt: skip
    """Return the payoffs' identities (see the module note)."""
    prices = {name: v.price for name, v in values.items()}
    rows: list[dict[str, object]] = []
    for a, b in _pairs(contracts):
        for row in (_barrier_parity(market, a, b, prices), _asian_parity(market, a, b, prices)):
            if row is not None:
                rows.append(row)
        rows.extend(_digital_parities(market, a, b, prices))
    for name, contract in contracts:
        row = _second_formula(name, contract, market, prices[name])
        if row is not None:
            rows.append(row)
    rows.extend(_lookback_rows(market, contracts, prices))
    rows.extend(_compound_rows(market, contracts, prices))
    for name, contract in contracts:
        if contract.barrier is not None and contract.barrier.monitoring != "continuous":
            rows.append({**_row("approximation", name, prices[name], math.nan, math.nan, ""),
                         "passed": None,
                         "note": "BGK's shift for a barrier watched on dates: an approximation; "
                         "Monte Carlo values it exactly"})  # fmt: skip
    return _frame(rows)


def closed_form_profiles(contracts: Contracts, market: Market, grid: int) -> pd.DataFrame:
    """Return value, payoff, delta, gamma and vega across the spot, by the closed forms."""
    spots = np.linspace(0.5 * market.spot, 1.5 * market.spot, grid)
    rows = []
    for name, contract in contracts:
        for spot in spots:
            s = float(spot)
            knocked = _knocked(contract, market, s)
            row: dict[str, object] = {
                "spot": s,
                "contract": name,
                "payoff_at_expiry": _payoff_at_expiry(contract, s),
            }
            if knocked is not None:
                row |= {"value": knocked, "delta": math.nan, "gamma": math.nan,
                        "vega": math.nan}  # fmt: skip
            else:
                v = exotic_value(_at_spot(contract, s), replace(market, spot=s))
                row |= {"value": v.price, "delta": v.delta, "gamma": v.gamma, "vega": v.vega}
            rows.append(row)
    return pd.DataFrame(rows).set_index("spot")


# Monte Carlo --------------------------------------------------------------------------------


def _simulate(settings: Settings, contract: OptionContract, market: Market, seed: int,
              name: str, **changes: object) -> ExoticMonteCarloValue:  # fmt: skip
    terminal = bool(changes.pop("terminal_control", False))
    chosen = replace(settings, **changes)  # type: ignore[arg-type]
    return exotic_monte_carlo_value(contract, market, paths=chosen.paths,
                                    generator=chosen.generator, antithetic=chosen.antithetic,
                                    control_variate=chosen.control_variate,
                                    replications=chosen.replications,
                                    seed=contract_seed(seed, name),
                                    terminal_control=terminal)  # fmt: skip


def monte_carlo_values(settings: Settings, contracts: Contracts, market: Market,
                       seed: int) -> dict[str, ExoticMonteCarloValue]:  # fmt: skip
    """Return each contract's Monte Carlo value, on its own stream."""
    return {name: _simulate(settings, c, market, seed, name) for name, c in contracts}


def _dates(contract: OptionContract) -> float:
    p, b = contract.payoff, contract.barrier
    watched = p.monitoring if isinstance(p, Lookback) else None if b is None else b.monitoring
    return math.nan if watched in (None, "continuous") else float(watched)


def monte_carlo_prices(settings: Settings, contracts: Contracts, market: Market,
                       found: Mapping[str, ExoticMonteCarloValue]) -> pd.DataFrame:  # fmt: skip
    """Return each estimate with its error, the closed form (or BGK) and the continuous value."""
    rows = {}
    for name, contract in contracts:
        v = found[name]
        low, high = v.price.interval(0.95)
        closed = exotic_value(contract, market).price if _has_closed_form(contract) else math.nan
        continuous = _continuous(contract)
        rows[name] = {
            "payoff": describe(contract), "type": contract.option_type.value,
            "strike": contract.strike, "expiry": contract.expiry.isoformat(), "years": v.time,
            "dates": _dates(contract), "price": v.price.value,
            "price_standard_error": v.price.standard_error, "price_lower": low,
            "price_upper": high, "delta": v.delta.value,
            "delta_standard_error": v.delta.standard_error, "vega": v.vega.value,
            "vega_standard_error": v.vega.standard_error, "greeks": v.delta.estimator,
            "closed_form": closed,
            "closed_form_kind": ("exact" if _exact(contract) else
                                 "BGK approximation" if _has_closed_form(contract) else "none"),
            "continuous": (math.nan if continuous is None or not _has_closed_form(continuous)
                           else exotic_value(continuous, market).price),
            "control": v.control, "method": "monte_carlo", "generator": settings.generator,
            "paths": settings.paths,
            "replications": math.nan if settings.replications is None else settings.replications,
            "antithetic": settings.antithetic, "control_variate": settings.control_variate,
        }  # fmt: skip
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "contract"
    return frame


def _band(estimate: Estimate) -> tuple[float, str]:
    dof = estimate.degrees_of_freedom
    band = "normal" if dof is None else f"Student-t, {dof} degrees of freedom"
    return estimate.quantile(CHECK_LEVEL) * estimate.standard_error, band


def _covers(check: str, name: str, estimate: Estimate, other: float,
            what: str) -> dict[str, object]:  # fmt: skip
    tolerance, band = _band(estimate)
    return _row(
        check,
        name,
        estimate.value,
        other,
        tolerance,
        f"{what}, within the 99.99 % interval ({band})",
    )


def _bounded(check: str, name: str, estimate: Estimate, other: float, *, above: bool,
             what: str) -> dict[str, object]:  # fmt: skip
    tolerance, band = _band(estimate)
    passed = estimate.value + tolerance >= other if above else estimate.value - tolerance <= other
    word = "at least" if above else "at most"
    return _row(
        check,
        name,
        estimate.value,
        other,
        tolerance,
        f"{word} {what}, within the 99.99 % interval ({band})",
        bool(passed),
    )


def monte_carlo_checks(contracts: Contracts, market: Market,
                       found: Mapping[str, ExoticMonteCarloValue]) -> pd.DataFrame:  # fmt: skip
    """Return each estimate against its second route (see the module note)."""
    rows = []
    for name, contract in contracts:
        v = found[name]
        p, b = contract.payoff, contract.barrier
        if _exact(contract):
            exact = exotic_value(contract, market)
            rows.append(_covers("price", name, v.price, exact.price, "the closed form"))
            for greek in ("delta", "vega"):
                estimate: Estimate = getattr(v, greek)
                label = f"{greek} ({estimate.estimator.replace('_', ' ')})"
                rows.append(_covers(label, name, estimate, getattr(exact, greek),
                                    "the closed form's bump"))  # fmt: skip
            continue
        continuous = _continuous(contract)
        if continuous is not None and _has_closed_form(continuous):
            value = exotic_value(continuous, market).price
            if isinstance(p, Lookback):
                rows.append(_bounded("watched on dates", name, v.price, value, above=False,
                                     what="the continuous lookback"))  # fmt: skip
            elif b is not None and (isinstance(b, DoubleBarrier) or not b.rebate):
                side = "out" if b.knock_out else "in"
                rows.append(_bounded("watched on dates", name, v.price, value,
                                     above=b.knock_out,
                                     what=f"the continuous knock-{side}"))  # fmt: skip
        if isinstance(b, Barrier):
            bgk = exotic_value(contract, market).price
            tolerance, _ = _band(v.price)
            gap = (bgk - v.price.value) / v.price.standard_error
            rows.append({**_row("BGK", name, v.price.value, bgk, tolerance, ""), "passed": None,
                         "note": f"BGK's approximation, shown, not passed or failed: "
                         f"{gap:+.1f} standard errors from the estimate"})  # fmt: skip
        if isinstance(p, Asian):
            rows.extend(_asian_checks(name, contract, p, market, v))
    return _frame(rows)


def _asian_checks(name: str, contract: OptionContract, payoff: Asian, market: Market,
                  v: ExoticMonteCarloValue) -> list[dict[str, object]]:  # fmt: skip
    t = market.time_to(contract.expiry)
    times = np.arange(1, payoff.fixings + 1) * t / payoff.fixings
    q = _q(market)
    forwards = [market.spot * math.exp(-q * s) / market.rates.discount(float(s)) for s in times]
    geometric = geometric_asian_value(contract.option_type, spot=market.spot,
                                      strike=contract.strike, times=times, expiry=t,
                                      discount=market.rates.discount, dividend_yield=q,
                                      volatility=market.volatility)  # fmt: skip
    return [
        _covers("control", name, v.diagnostics["control"], v.control_mean,
                f"the simulated control ({v.control}) against its exact mean"),
        _covers("average", name, v.diagnostics["average"], float(np.mean(forwards)),
                "the simulated average against its exact mean"),
        _bounded("against the geometric", name, v.price, geometric,
                 above=contract.option_type is _CALL,
                 what=f"the geometric Asian {contract.option_type.value}"),
    ]  # fmt: skip


def monte_carlo_variance(settings: Settings, contracts: Contracts, market: Market,
                         seed: int) -> pd.DataFrame:  # fmt: skip
    """Return each contract's price six ways (and an Asian's control two ways)."""
    rows = []
    for name, contract in contracts:
        ways = list(_ways(settings))
        if isinstance(contract.payoff, Asian) and contract.payoff.average is Average.ARITHMETIC:
            ways.insert(3, ("pseudo-random, control (terminal price)",
                            {"generator": "pseudo", "replications": None,
                             "paths": settings.numbers, "antithetic": False,
                             "control_variate": True, "terminal_control": True}))  # fmt: skip
        for label, changes in ways:
            paths = int(changes["paths"])  # type: ignore[call-overload]
            scramblings = changes["replications"]
            row: dict[str, object] = {
                "technique": label, "contract": name, "generator": changes["generator"],
                "antithetic": changes["antithetic"], "control_variate": changes["control_variate"],
                "paths": paths, "replications": math.nan if scramblings is None else scramblings,
            }  # fmt: skip
            # Every way draws at most the run's numbers, which the parse checked against the
            # limit; Sobol's points may be too few.
            if paths < MIN_PATHS:
                rows.append(row | {"value": math.nan, "standard_error": math.nan,
                                   "variance_ratio": math.nan, "control": "",
                                   "note": f"not run: fewer than {MIN_PATHS} points a "
                                   "scrambling"})  # fmt: skip
                continue
            value = _simulate(settings, contract, market, seed, name, **changes)
            rows.append(row | {"value": value.price.value,
                               "standard_error": value.price.standard_error,
                               "variance_ratio": value.price.variance_ratio,
                               "control": value.control if changes["control_variate"] else "",
                               "note": ""})  # fmt: skip
    return pd.DataFrame(rows).set_index("technique")


def monte_carlo_convergence(settings: Settings, contracts: Contracts, market: Market,
                            seed: int) -> pd.DataFrame:  # fmt: skip
    """Return each estimate and its 95 % band as the paths double, beside the exact value."""
    rungs = [MIN_PATHS * 2**k for k in range(32) if MIN_PATHS * 2**k < settings.paths]
    rows = []
    for name, contract in contracts:
        exact = exotic_value(contract, market).price if _exact(contract) else math.nan
        for paths in [*rungs, settings.paths]:
            price = _simulate(settings, contract, market, seed, name, paths=paths).price
            low, high = price.interval(0.95)
            rows.append({"paths": paths, "contract": name, "value": price.value,
                         "standard_error": price.standard_error, "lower": low, "upper": high,
                         "reference": exact, "difference": price.value - exact})  # fmt: skip
    return pd.DataFrame(rows).set_index("paths")


def monte_carlo_profiles(settings: Settings, contracts: Contracts, market: Market,
                         seed: int) -> pd.DataFrame:  # fmt: skip
    """Return the estimate and delta with their errors across the spot, the closed form beside."""
    spots = np.linspace(0.5 * market.spot, 1.5 * market.spot, MONTE_CARLO_SPOTS)
    rows = []
    for name, contract in contracts:
        for spot in spots:
            s = float(spot)
            row: dict[str, object] = {
                "spot": s,
                "contract": name,
                "payoff_at_expiry": _payoff_at_expiry(contract, s),
            }
            knocked = _knocked(contract, market, s)
            if knocked is not None:
                rows.append(row | {"value": knocked, "standard_error": 0.0, "delta": math.nan,
                                   "delta_standard_error": math.nan, "closed_form": knocked,
                                   "closed_form_delta": math.nan})  # fmt: skip
                continue
            moved, there = _at_spot(contract, s), replace(market, spot=s)
            v = _simulate(settings, moved, there, seed, name)
            exact = exotic_value(moved, there) if _exact(contract) else None
            rows.append(row | {
                "value": v.price.value, "standard_error": v.price.standard_error,
                "delta": v.delta.value, "delta_standard_error": v.delta.standard_error,
                "closed_form": math.nan if exact is None else exact.price,
                "closed_form_delta": math.nan if exact is None else exact.delta,
            })  # fmt: skip
    return pd.DataFrame(rows).set_index("spot")


def notice(contracts: Contracts, settings: Settings | None, count: int) -> str:
    """Return the run's notice on its exotic contracts, with ``count`` pass-or-fail checks.

    ``settings`` is ``None`` for the closed forms. The caller adds the general notices.
    """
    parts = []
    if settings is not None:
        if settings.generator == "pseudo":
            numbers = f"{settings.paths:,} pseudo-random paths"
        else:
            numbers = (f"{settings.replications} scramblings of {settings.paths:,} Sobol "
                       "points (randomised quasi-Monte Carlo)")  # fmt: skip
        chosen = [name for name, on in (("antithetic pairs", settings.antithetic),
                                        ("each payoff's control", settings.control_variate))
                  if on]  # fmt: skip
        reduced = f", with {' and '.join(chosen)}" if chosen else ""
        alarm = 1 - CHECK_LEVEL**count
        parts.append(
            f"Exotic options by Monte Carlo on {numbers}{reduced}: the underlying follows a "
            "lognormal process with a constant volatility, simulated exactly on each payoff's "
            "dates. Barriers and lookbacks watched continuously take the Brownian bridge "
            "between dates, without bias; an arithmetic Asian takes the geometric average as "
            "its control; a compound is valued in two stages. Every value is an estimate with "
            "its standard error. Delta and vega are bumps on common random numbers, or the "
            "likelihood ratio for a payoff that jumps; gamma, theta and rho are not estimated. "
            "Each estimate is checked against its second route (the exact closed form, a bound "
            "or an exact mean): it passes when that lies in its 99.99 % interval, a band fixed "
            f"before the run; by chance alone one of the {count} checks fails with a "
            f"probability of {alarm:.1%}. The seed makes the run reproducible."
        )
    else:
        parts.append(
            "Exotic options in closed form (Reiner-Rubinstein, Kemna-Vorst and the discrete "
            "geometric average, Goldman-Sosin-Gatto and Conze-Viswanathan, Geske); the Greeks "
            "are central bumps of the formula. Each value is checked by the payoff's "
            "identities in the checks table."
        )
    parts.append(
        "Barriers, lookbacks and compounds hold the zero rate at expiry constant; digitals and "
        "Asian options follow the curve."
    )
    if any(isinstance(c.barrier, DoubleBarrier) for _, c in contracts):
        parts.append(
            "A double barrier watched continuously is valued by a series of mirror images, or of "
            "sines when its levels are near."
        )
    if any(_window_words(c.barrier) for _, c in contracts):
        parts.append(
            "A barrier watched for part of the life is valued by the bivariate normal (Heynen "
            "and Kat); the constant rate matters more here, since the curve's shape up to the "
            "window's date is not used."
        )
    if any(isinstance(c.barrier, Barrier) and c.barrier.monitoring != "continuous"
           for _, c in contracts):  # fmt: skip
        parts.append(
            "A barrier watched on dates by the closed form is Broadie, Glasserman and Kou's "
            "approximation, labelled so; Monte Carlo values it exactly."
        )
    return " ".join(parts)

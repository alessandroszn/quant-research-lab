r"""Protected sleeves: a block held with puts or collars rolled on it (design note 17.7, 17.7b).

A **sleeve** holds a building block with an option overlay rolled every :math:`h` months; its
monthly returns are what the Portfolio Lab receives as one more block. The overlay is

- ``put``: a put on the block's value, struck at a stated share of the value at the roll;
- ``collar``: the put, and a call sold, struck at a stated share or solved so that the call's
  bid pays the put's ask (``"zero_cost"``).

**The roll**, at the dates :math:`0, h, 2h, \dots` before the last one: the expiring options pay
their intrinsic value, cash settled, at no cost; the sleeve's value :math:`W` then buys
:math:`u = W / (S + P_{ask} - C_{bid})` units of the block with :math:`u` options each, so a
put's premium is paid out of the sleeve. Between rolls the sleeve is marked each month at mid,
:math:`W = u (S + P_{mid} - C_{mid})`, with that date's volatility and rate and the time left.

**The price is a stated rule**, because qrlab has no option quotes. Each date has an
at-the-money volatility and a rate, given by the caller (:func:`trailing_volatility` and
:func:`cash_rate` compute the history lab's from the months before the date). The smile is
:math:`\sigma(K) = \max(\sigma_{atm} - \beta \ln(K/F),\ 1\,\%)` with the forward
:math:`F = S e^{r \tau}`, so out-of-the-money puts cost more; a spread of :math:`s`
volatility points is paid half above mid when buying and half below when selling. There is no
dividend yield: a block is a total-return value, so the option is on that value. **The
contract is hypothetical**: listed index options are on price indices, and a block converted to
another currency has no listed option at all.

Everything is vectorised over paths: the block's returns are one series ``(n,)`` or paths
``(paths, n)``, and the rates and volatilities one value per date, ``(..., n + 1)``.

Research and learning, not trading: a model value is not a price.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import ndtr

from qrlab.core.errors import ValidationError
from qrlab.derivatives.contracts import OptionType

__all__ = [
    "STRATEGIES",
    "VOLATILITY_FLOOR",
    "Sleeve",
    "Strategy",
    "bsm_values",
    "cash_rate",
    "protected_returns",
    "skewed_volatility",
    "trailing_volatility",
    "zero_cost_strike",
]

STRATEGIES: Final = ("put", "collar")
"""The overlays a sleeve can hold."""
VOLATILITY_FLOOR: Final = 0.01
"""The lowest volatility the smile, and the bid of a sold call, ever give."""
_BISECTIONS: Final = 80  # the zero-cost strike's log-moneyness interval halved this many times
_SEARCH: Final = 6.0  # the zero-cost call is searched up to e^6 times the put's strike


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValidationError(f"{name} must be a finite number, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class Strategy:
    r"""An overlay rolled on a block.

    Parameters
    ----------
    kind
        ``"put"`` or ``"collar"``.
    put_strike
        The put's strike as a share of the block's value at the roll, above 0.
    call_strike
        For a collar, the call's strike as a share at least the put's, or ``"zero_cost"``;
        ``None`` for a put.
    roll_every
        Months between rolls, also the options' term (an int of at least 1).
    skew
        :math:`\beta \ge 0` of the smile.
    spread
        The bid-ask width in volatility (0.01 is one point), at least 0.
    """

    kind: str
    put_strike: float
    call_strike: float | str | None
    roll_every: int
    skew: float
    spread: float

    def __post_init__(self) -> None:
        """Validate the strategy."""
        if self.kind not in STRATEGIES:
            raise ValidationError(f"strategy must be one of {STRATEGIES}, got {self.kind!r}")
        if _finite_number(self.put_strike, "put_strike") <= 0:
            raise ValidationError(f"put_strike must be above 0, got {self.put_strike}")
        if self.kind == "put" and self.call_strike is not None:
            raise ValidationError("a put has no call: leave call_strike out")
        if self.kind == "collar":
            if self.call_strike is None:
                raise ValidationError('a collar needs call_strike: a share, or "zero_cost"')
            if isinstance(self.call_strike, str):
                if self.call_strike != "zero_cost":
                    raise ValidationError(
                        f'call_strike must be a share or "zero_cost", got {self.call_strike!r}'
                    )
            elif _finite_number(self.call_strike, "call_strike") < self.put_strike:
                raise ValidationError(
                    f"call_strike ({self.call_strike}) must be at least put_strike "
                    f"({self.put_strike})"
                )
        if type(self.roll_every) is not int or self.roll_every < 1:
            raise ValidationError(
                f"roll_every must be an int of at least 1, got {self.roll_every!r}"
            )
        if _finite_number(self.skew, "skew") < 0:
            raise ValidationError(f"skew must be at least 0, got {self.skew}")
        if _finite_number(self.spread, "spread") < 0:
            raise ValidationError(f"spread must be at least 0, got {self.spread}")


@dataclass(frozen=True)
class Sleeve:
    """A sleeve's path and what each roll held.

    ``returns`` has the shape of the block's returns, ``values`` one more date (starting at
    1). Every per-roll array has shape ``(..., rolls)``, with the rolls at ``roll_dates``:

    - ``put_strike`` and ``call_strike``: shares of the block's value at the roll (``NaN`` for
      a put's call);
    - ``put_volatility`` and ``call_volatility``: the smile's mid volatilities;
    - ``rate``: the continuous annual rate;
    - ``put_ask``, ``put_mid``, ``call_bid`` and ``call_mid``: values as shares of the block's
      value at the roll;
    - ``premium``: the net premium paid, :math:`u (P_{ask} - C_{bid}) / W`, a share of the
      sleeve's value; ``spread_paid``: the spread paid, as a share of the sleeve's value;
    - ``put_payoff`` and ``call_payoff``: the intrinsic value received from the put and paid on
      the call at expiry, as shares of the sleeve's value at the roll; ``NaN`` for a roll that
      has not expired by the last date.
    """

    returns: np.ndarray
    values: np.ndarray
    roll_dates: np.ndarray
    put_strike: np.ndarray
    call_strike: np.ndarray
    put_volatility: np.ndarray
    call_volatility: np.ndarray
    rate: np.ndarray
    put_ask: np.ndarray
    put_mid: np.ndarray
    call_bid: np.ndarray
    call_mid: np.ndarray
    premium: np.ndarray
    spread_paid: np.ndarray
    put_payoff: np.ndarray
    call_payoff: np.ndarray


def bsm_values(
    option_type: OptionType,
    *,
    spot: np.ndarray | float,
    strike: np.ndarray | float,
    time: np.ndarray | float,
    rate: np.ndarray | float,
    volatility: np.ndarray | float,
) -> np.ndarray:
    """Return Black-Scholes values without dividends, element by element.

    The same formula as :func:`~qrlab.derivatives.bsm_value` with no dividend yield, for arrays
    that broadcast together. The time and the volatility must be above 0 (not checked).
    """
    s, k, t, r, v = np.broadcast_arrays(
        *(np.asarray(x, dtype=np.float64) for x in (spot, strike, time, rate, volatility))
    )
    root = v * np.sqrt(t)
    d1 = (np.log(s / k) + (r + 0.5 * v * v) * t) / root
    d2 = d1 - root
    discounted = k * np.exp(-r * t)
    if option_type is OptionType.CALL:
        value = s * ndtr(d1) - discounted * ndtr(d2)
    else:
        value = discounted * ndtr(-d2) - s * ndtr(-d1)
    return np.asarray(value, dtype=np.float64)[()]


def skewed_volatility(
    atm: np.ndarray | float,
    *,
    strike: np.ndarray | float,
    forward: np.ndarray | float,
    skew: float,
) -> np.ndarray:
    r"""Return :math:`\max(\sigma_{atm} - \beta \ln(K/F),` :data:`VOLATILITY_FLOOR` :math:`)`."""
    a, k, f = (np.asarray(x, dtype=np.float64) for x in (atm, strike, forward))
    return np.asarray(np.maximum(a - skew * np.log(k / f), VOLATILITY_FLOOR))[()]


def _call_bid(
    spot: np.ndarray, strike: np.ndarray, time: float, rate: np.ndarray, atm: np.ndarray,
    skew: float, spread: float,
) -> np.ndarray:  # fmt: skip
    forward = spot * np.exp(rate * time)
    sigma = skewed_volatility(atm, strike=strike, forward=forward, skew=skew)
    bid = np.maximum(sigma - 0.5 * spread, VOLATILITY_FLOOR)
    return bsm_values(
        OptionType.CALL, spot=spot, strike=strike, time=time, rate=rate, volatility=bid
    )


def zero_cost_strike(
    *,
    spot: np.ndarray | float,
    premium: np.ndarray | float,
    time: float,
    rate: np.ndarray | float,
    atm: np.ndarray | float,
    skew: float,
    spread: float,
    put_strike: np.ndarray | float,
) -> np.ndarray:
    """Return the call strike whose bid pays ``premium`` (the put's ask), element by element.

    The call's bid falls as its strike rises (the smile never rises with the strike), so the
    strike is found by bisection on its log-moneyness, from the put's strike up to
    :math:`e^6` times it.

    Raises
    ------
    ValidationError
        A call struck at the put's strike is worth less than the premium: no zero-cost collar.
    """
    s, p, r, a, k = np.broadcast_arrays(
        *(np.asarray(x, dtype=np.float64) for x in (spot, premium, rate, atm, put_strike))
    )
    low = np.log(k)
    high = low + _SEARCH
    if (_call_bid(s, k, time, r, a, skew, spread) < p).any():
        raise ValidationError(
            "no zero-cost collar: a call struck at the put's strike is worth less than the put"
        )
    if (_call_bid(s, np.exp(high), time, r, a, skew, spread) > p).any():
        raise ValidationError(
            "no zero-cost collar: the call would be struck beyond e^6 times the put's strike"
        )
    for _ in range(_BISECTIONS):
        middle = 0.5 * (low + high)
        above = _call_bid(s, np.exp(middle), time, r, a, skew, spread) > p
        low = np.where(above, middle, low)
        high = np.where(above, high, middle)
    return np.asarray(np.exp(0.5 * (low + high)))[()]


def trailing_volatility(
    block_returns: np.ndarray, *, window: int, periods_per_year: int
) -> np.ndarray:
    r"""Return, at each date, the realised volatility of the ``window`` periods before it.

    Date :math:`t` (0 is before the first return) gets the sample standard deviation
    (``ddof=1``) of the log returns of periods :math:`t - w + 1, \dots, t`, times
    :math:`\sqrt{P}`: nothing after the date. The dates before the window has filled are
    ``NaN``. The shape is the returns' with one more date.
    """
    returns = _returns(block_returns)
    if type(window) is not int or window < 2:
        raise ValidationError(f"window must be an int of at least 2, got {window!r}")
    ppy = _periods(periods_per_year)
    out = np.full((*returns.shape[:-1], returns.shape[-1] + 1), np.nan)
    if returns.shape[-1] >= window:
        logs = sliding_window_view(np.log1p(returns), window, axis=-1)
        out[..., window:] = logs.std(axis=-1, ddof=1) * math.sqrt(ppy)
    return out


def cash_rate(cash_returns: np.ndarray, *, periods_per_year: int) -> np.ndarray:
    r"""Return each period's cash return as a continuous annual rate, :math:`P \ln(1 + r)`."""
    returns = np.asarray(cash_returns, dtype=np.float64)
    if not np.isfinite(returns).all() or (returns <= -1.0).any():
        raise ValidationError("cash returns must be finite and above -1")
    return np.asarray(_periods(periods_per_year) * np.log1p(returns))


def _periods(periods_per_year: int) -> int:
    if type(periods_per_year) is not int or periods_per_year < 1:
        raise ValidationError(
            f"periods_per_year must be an int of at least 1, got {periods_per_year!r}"
        )
    return periods_per_year


def _returns(block_returns: np.ndarray) -> np.ndarray:
    returns = np.asarray(block_returns, dtype=np.float64)
    if returns.ndim not in (1, 2) or returns.shape[-1] < 1:
        raise ValidationError("block_returns must hold at least one period, as (n,) or (paths, n)")
    if not np.isfinite(returns).all() or (returns <= -1.0).any():
        raise ValidationError("block returns must be finite and above -1")
    return returns


def _per_date(value: np.ndarray, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape[-1:] != shape[-1:]:
        raise ValidationError(
            f"{name} must give one value per date ({shape[-1]} dates), got shape {array.shape}"
        )
    try:
        return np.broadcast_to(array, shape)
    except ValueError:
        raise ValidationError(f"{name} of shape {array.shape} does not fit {shape}") from None


def protected_returns(
    block_returns: np.ndarray,
    *,
    rates: np.ndarray,
    volatility: np.ndarray,
    strategy: Strategy,
    periods_per_year: int,
) -> Sleeve:
    """Return the sleeve of ``strategy`` on a block, marked every period (see the module note).

    Parameters
    ----------
    block_returns
        The block's simple returns, ``(n,)`` or ``(paths, n)``, total return.
    rates
        The continuous annual rate at each date, ``(..., n + 1)``; date 0 is the start.
    volatility
        The at-the-money volatility at each date, ``(..., n + 1)``, above 0.
    strategy
        The overlay and its roll.
    periods_per_year
        Periods (months) a year: the options' term is ``roll_every / periods_per_year``.

    Raises
    ------
    ValidationError
        Returns at or below -1, a rate or volatility that is not finite, a volatility at or
        below 0, a shape that does not fit, or no zero-cost collar at a roll.
    """
    returns = _returns(block_returns)
    ppy = _periods(periods_per_year)
    n = returns.shape[-1]
    lead = returns.shape[:-1]
    dates = (*lead, n + 1)
    rate = _per_date(rates, dates, "rates")
    vol = _per_date(volatility, dates, "volatility")
    if not np.isfinite(rate).all():
        raise ValidationError("rates must be finite")
    if not np.isfinite(vol).all() or (vol <= 0).any():
        raise ValidationError("the volatility must be finite and above 0")
    h = strategy.roll_every
    term = h / ppy
    collar = strategy.kind == "collar"
    spot = np.concatenate([np.ones((*lead, 1)), np.cumprod(1.0 + returns, axis=-1)], axis=-1)
    values = np.empty(dates)
    values[..., 0] = 1.0
    roll_dates = np.arange(0, n, h)
    records = {name: np.full((*lead, len(roll_dates)), np.nan) for name in (
        "put_strike", "call_strike", "put_volatility", "call_volatility", "rate", "put_ask",
        "put_mid", "call_bid", "call_mid", "premium", "spread_paid", "put_payoff", "call_payoff",
    )}  # fmt: skip
    nothing = np.zeros(lead)
    for j, t in enumerate(roll_dates.tolist()):
        s, r, a = spot[..., t], rate[..., t], vol[..., t]
        forward = s * np.exp(r * term)
        put_k = strategy.put_strike * s
        put_vol = skewed_volatility(a, strike=put_k, forward=forward, skew=strategy.skew)
        put_mid = bsm_values(OptionType.PUT, spot=s, strike=put_k, time=term, rate=r,
                             volatility=put_vol)  # fmt: skip
        put_ask = bsm_values(OptionType.PUT, spot=s, strike=put_k, time=term, rate=r,
                             volatility=put_vol + 0.5 * strategy.spread)  # fmt: skip
        call_k, call_mid, call_bid = np.full(lead, np.inf), nothing, nothing
        if collar:
            if strategy.call_strike == "zero_cost":
                call_k = np.asarray(zero_cost_strike(
                    spot=s, premium=put_ask, time=term, rate=r, atm=a, skew=strategy.skew,
                    spread=strategy.spread, put_strike=put_k,
                ), dtype=np.float64)  # fmt: skip
            else:
                assert isinstance(strategy.call_strike, float | int)
                call_k = float(strategy.call_strike) * s
            call_vol = skewed_volatility(a, strike=call_k, forward=forward, skew=strategy.skew)
            call_mid = bsm_values(OptionType.CALL, spot=s, strike=call_k, time=term, rate=r,
                                  volatility=call_vol)  # fmt: skip
            call_bid = _call_bid(s, call_k, term, r, a, strategy.skew, strategy.spread)
            records["call_strike"][..., j] = call_k / s
            records["call_volatility"][..., j] = call_vol
            records["call_bid"][..., j] = call_bid / s
            records["call_mid"][..., j] = call_mid / s
        cost = s + put_ask - call_bid
        units = values[..., t] / cost
        records["put_strike"][..., j] = strategy.put_strike
        records["put_volatility"][..., j] = put_vol
        records["rate"][..., j] = r
        records["put_ask"][..., j] = put_ask / s
        records["put_mid"][..., j] = put_mid / s
        records["premium"][..., j] = (put_ask - call_bid) / cost
        records["spread_paid"][..., j] = (put_ask - put_mid + call_mid - call_bid) / cost
        for m in range(t + 1, min(t + h, n) + 1):
            s_m = spot[..., m]
            if m == t + h:
                put_pay = np.maximum(put_k - s_m, 0.0)
                call_pay = np.maximum(s_m - call_k, 0.0)
                values[..., m] = units * (s_m + put_pay - call_pay)
                records["put_payoff"][..., j] = units * put_pay / values[..., t]
                if collar:
                    records["call_payoff"][..., j] = units * call_pay / values[..., t]
                continue
            left = (t + h - m) / ppy
            r_m, f_m = rate[..., m], s_m * np.exp(rate[..., m] * left)
            mark = s_m + bsm_values(
                OptionType.PUT, spot=s_m, strike=put_k, time=left, rate=r_m,
                volatility=skewed_volatility(vol[..., m], strike=put_k, forward=f_m,
                                             skew=strategy.skew),
            )  # fmt: skip
            if collar:
                mark = mark - bsm_values(
                    OptionType.CALL, spot=s_m, strike=call_k, time=left, rate=r_m,
                    volatility=skewed_volatility(vol[..., m], strike=call_k, forward=f_m,
                                                 skew=strategy.skew),
                )  # fmt: skip
            values[..., m] = units * mark
    return Sleeve(
        returns=values[..., 1:] / values[..., :-1] - 1.0,
        values=values,
        roll_dates=roll_dates,
        **records,
    )

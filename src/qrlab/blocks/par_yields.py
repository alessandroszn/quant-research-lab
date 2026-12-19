r"""Bond blocks from published yields, where no zero-coupon curve is published (design note 22.4).

Two methods, each named in its blocks:

- **A whole par curve** (Belgium, Japan): :func:`par_to_zero` bootstraps discount factors from
  par yields, coupon date by coupon date, and :func:`curve_bond_returns` rolls a zero-coupon bond
  on the result each month, exactly as the other bond models
  (:func:`~qrlab.blocks.series.zero_coupon_returns`). The published yields are *taken* as par
  yields: neither source says so.
- **A single yield per maturity** (Spain, Italy): :func:`par_bond_returns` holds a par bond of
  constant maturity for one month, bought at par at one month end's yield and sold at the next
  month end's yield for its remaining life (Swinkels 2019). The yield one month later is that of
  the same maturity, not of a month less.

Every function is pure; nothing is filled. Rates are in decimals.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from qrlab.blocks.series import (
    DAYS_PER_YEAR,
    LAST_WEEK_DAYS,
    month_end_observations,
    unfinished_month,
    zero_coupon_returns,
)
from qrlab.core.errors import ValidationError

__all__ = [
    "COUPON_FREQUENCIES",
    "curve_bond_returns",
    "exact_par_bond_returns",
    "par_bond_returns",
    "par_to_zero",
    "yield_bond_returns",
    "zero_to_par",
]

COUPON_FREQUENCIES = (1, 2)
"""Coupons a year the methods accept: annual (OLOs, Bonos, Bunds) or semi-annual (JGBs, BTPs)."""


def _check_frequency(coupons_per_year: int) -> None:
    if coupons_per_year not in COUPON_FREQUENCIES:
        raise ValidationError(f"coupons_per_year must be one of {COUPON_FREQUENCIES}")


def par_to_zero(
    par: pd.DataFrame, *, coupons_per_year: int, maturities: Sequence[int]
) -> pd.DataFrame:
    r"""Return continuously compounded zero rates bootstrapped from par yields.

    Parameters
    ----------
    par
        One row per date; columns are maturities in years, increasing; values are par yields:
        the coupon rate a year of a bond priced at par, compounded ``coupons_per_year`` times a
        year. Every value must be finite.
    coupons_per_year
        1 or 2. The bond maturing at the ``k``-th coupon date :math:`t_k = k / f` pays
        :math:`y_k / f` each period, so :math:`DF_k = (1 - \tfrac{y_k}{f}\sum_{j<k} DF_j) /
        (1 + \tfrac{y_k}{f})`.
    maturities
        Whole years at which the zero rates are returned, at most the last column.

    Returns
    -------
    pandas.DataFrame
        The zero rates :math:`z = -\ln(DF) / T`, one column per maturity, same index.

    Notes
    -----
    The par yield at a coupon date between two columns is interpolated linearly in maturity;
    before the first column it is held at the first column's value.
    """
    _check_frequency(coupons_per_year)
    if not maturities:
        raise ValidationError("give at least one maturity")
    if any(isinstance(m, bool) or m < 1 for m in maturities):
        raise ValidationError("maturities must be whole numbers of years of at least 1")
    grid = np.asarray([float(c) for c in par.columns], dtype=np.float64)
    if grid.size == 0 or not (grid > 0).all() or not (np.diff(grid) > 0).all():
        raise ValidationError("the par curve's maturities must be positive and increasing")
    longest = max(maturities)
    if longest > grid[-1]:
        raise ValidationError(f"maturity {longest} is beyond the par curve's last ({grid[-1]:g})")
    values = par.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValidationError("the par curve has a missing or infinite value")
    f = coupons_per_year
    times = np.arange(1, f * longest + 1, dtype=np.float64) / f
    curve = np.empty((values.shape[0], times.size))
    for k, t in enumerate(times):
        upper = int(np.searchsorted(grid, t))
        if upper == 0:
            curve[:, k] = values[:, 0]
        elif grid[upper - 1] == t or upper == grid.size:
            curve[:, k] = values[:, upper - 1]
        else:
            weight = (t - grid[upper - 1]) / (grid[upper] - grid[upper - 1])
            curve[:, k] = (1 - weight) * values[:, upper - 1] + weight * values[:, upper]
    coupon = curve / f
    if not (coupon > -1.0).all():
        raise ValidationError("a par yield is -100 % or below")
    discount = np.empty_like(curve)
    annuity = np.zeros(values.shape[0])
    for k in range(times.size):
        discount[:, k] = (1.0 - coupon[:, k] * annuity) / (1.0 + coupon[:, k])
        if not (discount[:, k] > 0).all():
            raise ValidationError(
                f"the bootstrap gives no positive discount factor at {times[k]:g}"
            )
        annuity += discount[:, k]
    out = {m: -np.log(discount[:, f * m - 1]) / m for m in maturities}
    return pd.DataFrame(out, index=par.index)


def zero_to_par(zeros: pd.DataFrame, *, coupons_per_year: int) -> pd.DataFrame:
    r"""Return the par yields of annual-coupon bonds priced on a zero curve.

    ``zeros`` has columns 1, 2, ..., N (whole years, all of them), continuously compounded.
    The par yield at :math:`T` is :math:`(1 - DF_T) / \sum_{k \le T} DF_k`. Only annual coupons
    (``coupons_per_year=1``): it measures the methods on the Bundesbank's curve (design note 22.4).
    """
    if coupons_per_year != 1:
        raise ValidationError("zero_to_par prices annual-coupon bonds only (coupons_per_year=1)")
    columns = [int(c) for c in zeros.columns]
    if columns != list(range(1, len(columns) + 1)):
        raise ValidationError("the zero curve needs every whole maturity from 1 year, in order")
    values = zeros.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValidationError("the zero curve has a missing or infinite value")
    discount = np.exp(-values * np.arange(1, len(columns) + 1))
    par = (1.0 - discount) / np.cumsum(discount, axis=1)
    return pd.DataFrame(par, index=zeros.index, columns=columns)


def par_bond_returns(
    month_ends: pd.DataFrame, *, column: str, maturity: int, coupons_per_year: int
) -> pd.Series:
    r"""Return the monthly returns of a constant-maturity par bond held for one month.

    Parameters
    ----------
    month_ends
        From :func:`~qrlab.blocks.series.month_end_observations`: the yield in ``column``, in
        decimals and compounded once a year, and the ``observed`` dates.
    column
        The yield's column.
    maturity
        Whole years to maturity of the bond bought at each month end.
    coupons_per_year
        1 or 2.

    Returns
    -------
    pandas.Series
        For each month after the first: the bond bought at par at the yield :math:`y_0`, its
        coupon :math:`q = (1 + y_0)^{1/f} - 1` a period, priced :math:`\Delta` years later
        (days over 365.25) at the next yield :math:`y_1` for its remaining life,
        :math:`\sum_{k=1}^{fT} q (1 + y_1)^{-(k/f - \Delta)} + (1 + y_1)^{-(T - \Delta)}`,
        minus 1. The price includes the coupon accrued; no coupon falls within the month.
    """
    _check_frequency(coupons_per_year)
    if isinstance(maturity, bool) or maturity < 1:
        raise ValidationError("maturity must be a whole number of years of at least 1")
    for name in (column, "observed"):
        if name not in month_ends.columns:
            raise ValidationError(f"the month ends lack column {name!r}")
    if len(month_ends) < 2:
        raise ValidationError("need at least two month ends")
    y = month_ends[column].to_numpy(dtype=np.float64)
    if not (np.isfinite(y).all() and (y > -1.0).all()):
        raise ValidationError("the yields must be finite and above -100 %")
    days = np.diff(pd.DatetimeIndex(month_ends["observed"]).to_numpy()).astype("timedelta64[D]")
    delta = days.astype(np.float64) / DAYS_PER_YEAR
    f = coupons_per_year
    if not ((delta > 0) & (delta < 1.0 / f)).all():
        raise ValidationError("observations must be increasing and closer than one coupon period")
    y0, y1 = y[:-1], y[1:]
    coupon = (1.0 + y0) ** (1.0 / f) - 1.0
    times = np.arange(1, f * maturity + 1, dtype=np.float64) / f
    remaining = times[None, :] - delta[:, None]
    price = (coupon[:, None] * (1.0 + y1[:, None]) ** -remaining).sum(axis=1)
    price += (1.0 + y1) ** -(maturity - delta)
    return pd.Series(price - 1.0, index=month_ends.index[1:], name=f"par_bond_{maturity}y")


def exact_par_bond_returns(
    zeros: pd.DataFrame, observed: pd.DatetimeIndex, *, maturity: int
) -> pd.Series:
    r"""Return the monthly returns of an annual-coupon par bond priced on a zero curve.

    The benchmark of :func:`par_bond_returns` (design note 22.4): ``zeros`` has columns 1, ...,
    N (whole years), continuously compounded, one row per month end observed on ``observed``.
    The bond is bought at par at the month's par yield :math:`c` (:func:`zero_to_par`) and
    priced :math:`\Delta` years later on the next curve,
    :math:`\sum_{k=1}^{T} c\,e^{-z(k-\Delta)(k-\Delta)} + e^{-z(T-\Delta)(T-\Delta)}`, the rate
    between two whole maturities interpolated linearly and held at the 1-year rate below it.
    """
    if isinstance(maturity, bool) or maturity < 1:
        raise ValidationError("maturity must be a whole number of years of at least 1")
    if maturity > len(zeros.columns):
        raise ValidationError(f"the zero curve does not reach {maturity} years")
    if len(observed) != len(zeros):
        raise ValidationError("give one observation day per row")
    par = zero_to_par(zeros, coupons_per_year=1)[maturity].to_numpy(dtype=np.float64)
    values = zeros.to_numpy(dtype=np.float64)
    days = np.diff(pd.DatetimeIndex(observed).to_numpy()).astype("timedelta64[D]")
    delta = days.astype(np.float64) / DAYS_PER_YEAR
    if not ((delta > 0) & (delta < 1.0)).all():
        raise ValidationError("observations must be increasing and less than a year apart")
    grid = np.arange(1, values.shape[1] + 1, dtype=np.float64)
    out = np.empty(delta.size)
    for i, d in enumerate(delta):
        times = np.arange(1, maturity + 1, dtype=np.float64) - d
        rates = np.interp(times, grid, values[i + 1])
        discount = np.exp(-rates * times)
        out[i] = par[i] * discount.sum() + discount[-1] - 1.0
    return pd.Series(out, index=zeros.index[1:], name=f"exact_par_bond_{maturity}y")


def curve_bond_returns(
    par: pd.DataFrame, *, maturity: int, coupons_per_year: int, closed_month: bool
) -> pd.Series:
    """Return the monthly returns of a ``maturity``-year zero on a daily par curve (method A).

    ``par`` holds daily par yields, one column per maturity in years (:func:`par_to_zero`). Only
    the columns the bootstrap needs are used; a day lacking one of them is skipped. Each month's
    last such day is bootstrapped to zero rates at ``maturity - 1`` and ``maturity`` years and
    the zero is rolled as the other bond models. The last month is left out when it is still
    running: with ``closed_month`` always (a file without a holiday calendar, the Federal
    Reserve's rule), otherwise by the TARGET2 rule of
    :func:`~qrlab.blocks.series.unfinished_month`.
    """
    if isinstance(maturity, bool) or maturity < 2:
        raise ValidationError("a curve block needs a whole maturity of at least 2 years")
    grid = [float(c) for c in par.columns]
    if not grid or maturity > grid[-1]:
        raise ValidationError(f"the par curve does not reach {maturity} years")
    needed = [c for c, m in zip(par.columns, grid, strict=True) if m < maturity]
    needed += [next(c for c, m in zip(par.columns, grid, strict=True) if m >= maturity)]
    month_ends = month_end_observations(par[needed])
    if closed_month or unfinished_month(pd.DatetimeIndex(month_ends["observed"])) is not None:
        month_ends = month_ends.iloc[:-1]
    if len(month_ends) < 2:
        raise ValidationError("the curve must cover at least two finished months")
    zero = par_to_zero(
        month_ends[needed], coupons_per_year=coupons_per_year, maturities=(maturity - 1, maturity)
    )
    frame = pd.DataFrame(
        {"short": zero[maturity - 1], "long": zero[maturity], "observed": month_ends["observed"]}
    )
    returns = zero_coupon_returns(frame, short="short", long="long", maturity=float(maturity))
    return returns.rename(f"bond_{maturity}y")


def yield_bond_returns(yields: pd.Series, *, maturity: int, coupons_per_year: int) -> pd.Series:
    """Return the monthly returns of a par bond on a daily yield (method B), month end to month end.

    ``yields`` are daily, in decimals, compounded once a year; empty days are skipped. Each
    month's yield is its last one, which must fall in the month's last
    :data:`~qrlab.blocks.series.LAST_WEEK_DAYS` calendar days, or the month raises. A last month
    still running by the TARGET2 rule (:func:`~qrlab.blocks.series.unfinished_month`) is left
    out first.
    """
    month_ends = month_end_observations(yields.rename("yield").to_frame())
    if unfinished_month(pd.DatetimeIndex(month_ends["observed"])) is not None:
        month_ends = month_ends.iloc[:-1]
    observed = pd.DatetimeIndex(month_ends["observed"]).normalize()
    stale = (pd.DatetimeIndex(month_ends.index) - observed).days >= LAST_WEEK_DAYS
    if stale.any():
        month = pd.DatetimeIndex(month_ends.index)[stale][0]
        name = yields.name if yields.name is not None else "the yield"
        raise ValidationError(f"{name}: no value in the last week of {month:%Y-%m}")
    return par_bond_returns(
        month_ends, column="yield", maturity=maturity, coupons_per_year=coupons_per_year
    )

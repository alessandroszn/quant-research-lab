r"""A fund against the blocks it is mapped to, and continued by them (design note 15.4).

The comparison is with the **blocks**, not with the fund's index, so it measures the fund's
tracking of its index **plus** the index's difference from the blocks (another provider and
universe, net against gross dividends, fixed shares against drifting ones). The names say so:
*block difference* and *block tracking error*, never tracking difference.

Conventions:

- both series are monthly simple returns on the same calendar month ends, with no gap and no
  missing value (no silent alignment: the caller takes the window);
- the blocks' mix is rebalanced monthly to the shares: :math:`m_t = \sum_k s_k r_{k,t}`;
- the annualised returns are geometric with 12 periods a year, and only from 12 months on;
- the block difference is the fund's annualised return minus the mix's;
- the block tracking error is the sample standard deviation (``ddof=1``) of the monthly
  differences times :math:`\sqrt{12}`, from 3 months on;
- calendar years are only complete ones, January to December;
- beta is the OLS slope of the fund's monthly returns on the mix's, with an intercept, and
  correlation is Pearson's: both estimates, from 3 months on;
- a **splice** (15.4b) continues a fund backwards by its blocks' mix: the mix's months before
  the fund's first, then the fund's own, with nothing adjusted in the mix's months (no TER, no
  measured difference), and only from :data:`MIN_OWN_MONTHS` of the fund's own.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from qrlab.blocks.mapping import _shares
from qrlab.core.errors import ValidationError
from qrlab.core.series import NanPolicy, require_same_index, validate_frame, validate_series
from qrlab.metrics import annualised_geometric_return, tracking_error

__all__ = [
    "MAX_TER",
    "MIN_ANNUAL_MONTHS",
    "MIN_OWN_MONTHS",
    "MIN_SPREAD_MONTHS",
    "BlockComparison",
    "BlockFit",
    "Splice",
    "against_blocks",
    "check_shares",
    "fit_against_blocks",
    "mix_returns",
    "splice",
    "years_against_blocks",
]

MONTHS_PER_YEAR = 12
MIN_ANNUAL_MONTHS = 12
"""Annualised returns and the block difference need a year of months."""
MIN_SPREAD_MONTHS = 3
"""The block tracking error, beta and correlation need three months."""
MAX_TER = 0.05
"""A TER is a fraction a year in ``[0, MAX_TER)``."""
MIN_OWN_MONTHS = 36
"""A fund continued by its blocks needs three years of its own returns."""
_YEAR_COLUMNS = ["fund", "blocks", "difference"]


@dataclass(frozen=True)
class BlockComparison:
    """A fund's returns against its blocks' mix over the months both have.

    ``None`` marks what the months do not allow: the annualised values below
    :data:`MIN_ANNUAL_MONTHS`, the tracking error below :data:`MIN_SPREAD_MONTHS`, and the
    sum with the TER when no TER is given.
    """

    first: pd.Timestamp
    last: pd.Timestamp
    months: int
    fund_annualised: float | None
    blocks_annualised: float | None
    block_difference: float | None
    block_tracking_error: float | None
    ter: float | None
    difference_plus_ter: float | None


@dataclass(frozen=True)
class BlockFit:
    """Beta and correlation of a fund's monthly returns on its blocks' mix (estimates)."""

    months: int
    correlation: float | None
    beta: float | None


@dataclass(frozen=True)
class Splice:
    """A fund's returns continued backwards by its blocks' mix.

    ``returns`` holds the mix's months to ``blocks_to`` and the fund's own from ``own_from``,
    the month after; it carries the fund's name.
    """

    returns: pd.Series
    own_from: pd.Timestamp
    blocks_to: pd.Timestamp

    def source(self, first: pd.Timestamp, last: pd.Timestamp) -> str:
        """Return where the months ``first`` to ``last`` come from: fund, blocks or both."""
        own = self.own_from.to_period("M")
        if last.to_period("M") < own:
            return "blocks"
        if first.to_period("M") >= own:
            return "fund"
        return "both"


def check_shares(value: object, where: str) -> dict[str, float]:
    """Check one fund's ``block = share`` table with the rules of a 15.2 mapping.

    Each block is in the catalogue, each share in (0, 1], and they add up to 1 within
    :data:`qrlab.blocks.SHARE_TOLERANCE`. ``where`` names the table in messages.
    """
    return _shares(value, where)


def mix_returns(blocks: pd.DataFrame, shares: Mapping[str, float]) -> pd.Series:
    """Return the monthly returns of the blocks' mix, rebalanced each month to ``shares``.

    ``blocks`` holds one column of returns per block; the columns ``shares`` names must be
    there, without missing values.
    """
    absent = sorted(set(shares) - set(blocks.columns))
    if absent:
        raise ValidationError(f"the mix needs the returns of {absent}")
    frame = validate_frame(blocks[list(shares)], nan_policy=NanPolicy.RAISE, name="blocks")
    weights = np.array(list(shares.values()), dtype=np.float64)
    return pd.Series(frame.to_numpy() @ weights, index=frame.index, name="blocks", dtype=float)


def against_blocks(fund: pd.Series, mix: pd.Series, *, ter: float | None = None) -> BlockComparison:
    """Return the block difference and block tracking error of ``fund`` against ``mix``.

    Parameters
    ----------
    fund, mix
        Monthly simple returns on the same month ends (see the module's conventions).
    ter
        The fund's total expense ratio, a fraction a year, shown beside the difference.
    """
    f, m = _pair(fund, mix)
    if ter is not None and not (0.0 <= ter < MAX_TER):  # NaN fails too
        raise ValidationError(f"ter must be a fraction a year in [0, {MAX_TER}), got {ter}")
    months = len(f)
    fund_annual = blocks_annual = difference = None
    if months >= MIN_ANNUAL_MONTHS:
        fund_annual = annualised_geometric_return(f, periods_per_year=MONTHS_PER_YEAR)
        blocks_annual = annualised_geometric_return(m, periods_per_year=MONTHS_PER_YEAR)
        difference = fund_annual - blocks_annual
    spread = None
    if months >= MIN_SPREAD_MONTHS:
        spread = tracking_error(f, m, periods_per_year=MONTHS_PER_YEAR)
    plus_ter = None if ter is None or difference is None else difference + ter
    index = pd.DatetimeIndex(f.index)
    return BlockComparison(
        first=index[0],
        last=index[-1],
        months=months,
        fund_annualised=fund_annual,
        blocks_annualised=blocks_annual,
        block_difference=difference,
        block_tracking_error=spread,
        ter=ter,
        difference_plus_ter=plus_ter,
    )


def fit_against_blocks(fund: pd.Series, mix: pd.Series) -> BlockFit:
    """Return the OLS beta and the correlation of ``fund`` on ``mix``.

    Below :data:`MIN_SPREAD_MONTHS` both are ``None``; with a flat mix both are ``None``; with
    a flat fund the beta is 0 and the correlation ``None``.
    """
    f, m = _pair(fund, mix)
    months = len(f)
    if months < MIN_SPREAD_MONTHS:
        return BlockFit(months, None, None)
    x, y = m.to_numpy(), f.to_numpy()
    dx, dy = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(dx @ dx), float(dy @ dy), float(dx @ dy)
    if sxx == 0.0:
        return BlockFit(months, None, None)
    beta = sxy / sxx
    correlation = None if syy == 0.0 else sxy / math.sqrt(sxx * syy)
    return BlockFit(months, correlation, beta)


def years_against_blocks(fund: pd.Series, mix: pd.Series) -> pd.DataFrame:
    """Return, per complete calendar year, the fund's return, the mix's and the difference."""
    f, m = _pair(fund, mix)
    index = pd.DatetimeIndex(f.index)
    rows = {}
    for year in sorted(set(index.year)):
        inside = index.year == year
        if inside.sum() != MONTHS_PER_YEAR:
            continue
        fund_year = float(np.prod(1.0 + f[inside].to_numpy())) - 1.0
        mix_year = float(np.prod(1.0 + m[inside].to_numpy())) - 1.0
        rows[int(year)] = [fund_year, mix_year, fund_year - mix_year]
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=_YEAR_COLUMNS, dtype=float)
    frame.index.name = "year"
    return frame


def splice(fund: pd.Series, mix: pd.Series) -> Splice:
    """Return ``fund`` continued backwards by the months of ``mix`` before its first.

    Parameters
    ----------
    fund
        The fund's own monthly simple returns, named after it, at least
        :data:`MIN_OWN_MONTHS` of them.
    mix
        Its blocks' mix (:func:`mix_returns`) in the same currency and terms, with months
        before the fund's first and none missing up to it; its months from the fund's first on
        are not used.

    Raises
    ------
    ValidationError
        For too few own months, a mix that does not start before the fund or stops before it,
        a gap, a missing value or a label that is not a calendar month end.
    """
    f = validate_series(fund, nan_policy=NanPolicy.RAISE, name="fund")
    m = validate_series(mix, nan_policy=NanPolicy.RAISE, name="mix")
    name = str(f.name) if f.name is not None else "the fund"
    if len(f) < MIN_OWN_MONTHS:
        raise ValidationError(
            f"{name} has {len(f)} months of its own; a series continued by its blocks needs "
            f"{MIN_OWN_MONTHS}"
        )
    _contiguous(pd.DatetimeIndex(f.index))
    if m.empty:
        raise ValidationError("the blocks have no month")
    _contiguous(pd.DatetimeIndex(m.index))
    own_from = pd.Timestamp(f.index[0])
    before = m[pd.DatetimeIndex(m.index) < own_from]
    if before.empty:
        raise ValidationError(
            f"the blocks start in {pd.Timestamp(m.index[0]):%Y-%m}, not before {name}'s first "
            f"month {own_from:%Y-%m}: there is nothing to continue"
        )
    blocks_to = pd.Timestamp(before.index[-1])
    wanted = own_from - pd.offsets.MonthEnd(1)
    if blocks_to != wanted:
        raise ValidationError(
            f"the blocks have no return for {blocks_to + pd.offsets.MonthEnd(1):%Y-%m}, before "
            f"{name}'s first month {own_from:%Y-%m}"
        )
    returns = pd.concat([before, f]).rename(f.name)
    returns.index = pd.DatetimeIndex(returns.index, name=f.index.name)
    return Splice(returns, own_from, blocks_to)


def _pair(fund: pd.Series, mix: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Validate two monthly series on the same month ends, contiguous, without gaps."""
    f = validate_series(fund, nan_policy=NanPolicy.RAISE, name="fund")
    m = validate_series(mix, nan_policy=NanPolicy.RAISE, name="mix")
    require_same_index(f, m)
    if f.empty:
        raise ValidationError("no month to compare")
    _contiguous(pd.DatetimeIndex(f.index))
    return f, m


def _contiguous(index: pd.DatetimeIndex) -> None:
    """Refuse labels that are not calendar month ends, and missing months."""
    if not (index == index.normalize() + pd.offsets.MonthEnd(0)).all():
        raise ValidationError("returns must be labelled by calendar month end")
    expected = pd.date_range(index[0], index[-1], freq="ME")
    missing = expected.difference(index)
    if len(missing):
        raise ValidationError(f"no return for {missing[0]:%Y-%m}")

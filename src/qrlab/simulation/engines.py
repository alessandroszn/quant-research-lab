r"""Monte Carlo engines for simple asset returns (paths x periods x assets).

- **Normal:** log returns :math:`\ell_t\sim N(\mu,\Sigma)` i.i.d.; simple returns
  :math:`e^{\ell_t}-1` stay above -100 %.
- **Student-t:** :math:`\ell_t=\mu+\sqrt{(\nu-2)/\nu}\,Lz_t/\sqrt{w_t}`, :math:`z_t\sim N(0,I)`,
  :math:`w_t\sim\chi^2_\nu/\nu`, :math:`LL^\top=\Sigma`: covariance :math:`\Sigma`, fatter tails,
  :math:`\nu>2`.
- **Block bootstrap:** whole rows of historical simple returns in stationary-bootstrap blocks
  (Politis and Romano 1994) with an explicit mean block length, for a horizon of any length.

Every engine takes an explicit :class:`numpy.random.Generator` and a cell limit
(``max_cells``) checked before anything is allocated. Moments are per period of the stated
frequency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.core.returns import ReturnKind
from qrlab.core.series import NanPolicy, validate_frame

__all__ = [
    "MAX_CELLS",
    "LogMoments",
    "SimulatedReturns",
    "bootstrap_returns",
    "draw_moments",
    "log_moments",
    "normal_returns",
    "student_t_returns",
]

MAX_CELLS = 50_000_000
"""Suggested limit on paths x periods x assets (about 400 MB of float64)."""


@dataclass(frozen=True)
class LogMoments:
    """Mean and covariance of one-period log returns, with the sample they come from."""

    mean: pd.Series
    covariance: pd.DataFrame
    n_obs: int

    def __post_init__(self) -> None:
        """Check labels, symmetry and positive semi-definiteness."""
        if list(self.mean.index) != list(self.covariance.index) or list(
            self.covariance.index
        ) != list(self.covariance.columns):
            raise ValidationError("mean and covariance must have the same asset labels")
        values = self.covariance.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(self.mean.to_numpy())):
            raise ValidationError("moments must be finite")
        if not np.allclose(values, values.T, atol=0.0):
            raise ValidationError("covariance must be symmetric")
        smallest = float(np.linalg.eigvalsh(values)[0])
        if smallest < -1e-12 * max(1.0, float(np.abs(values).max())):
            raise ValidationError(f"covariance is not positive semi-definite ({smallest})")


@dataclass(frozen=True)
class SimulatedReturns:
    """Simulated simple returns of shape (paths, periods, assets)."""

    returns: np.ndarray
    assets: tuple[str, ...]
    engine: str
    params: dict[str, float] = field(default_factory=dict)

    @property
    def n_paths(self) -> int:
        """Number of paths."""
        return int(self.returns.shape[0])

    @property
    def n_periods(self) -> int:
        """Number of periods."""
        return int(self.returns.shape[1])


def log_moments(returns: pd.DataFrame, *, kind: ReturnKind, missing: NanPolicy) -> LogMoments:
    """Estimate the mean and ``ddof=1`` covariance of log returns from simple returns."""
    if kind is not ReturnKind.SIMPLE:
        raise ValidationError("pass simple returns; they are converted to log returns here")
    if missing not in (NanPolicy.RAISE, NanPolicy.DROP):
        raise ValidationError("missing must be NanPolicy.RAISE or NanPolicy.DROP")
    frame = validate_frame(returns, nan_policy=missing, name="returns")
    if len(frame) < 2 or frame.shape[1] == 0:
        raise ValidationError("need at least two observations of at least one asset")
    if (frame.to_numpy() <= -1.0).any():
        raise ValidationError("simple returns must be above -1")
    logs = pd.DataFrame(np.log1p(frame.to_numpy()), index=frame.index, columns=frame.columns)
    covariance = np.atleast_2d(np.cov(logs.to_numpy(), rowvar=False, ddof=1))
    return LogMoments(
        mean=logs.mean(),
        covariance=pd.DataFrame(covariance, index=frame.columns, columns=frame.columns),
        n_obs=len(frame),
    )


def draw_moments(
    moments: LogMoments, *, n_paths: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    r"""Draw one mean and one covariance per path, given the sample behind ``moments``.

    For normal log returns under the non-informative prior
    :math:`p(\mu, \Sigma) \propto |\Sigma|^{-(N+1)/2}`, with :math:`T` observations, sample mean
    :math:`m` and covariance :math:`S`:
    :math:`\Sigma^* \sim IW(T-1, (T-1) S)` and
    :math:`\mu^* \mid \Sigma^* \sim N(m, \Sigma^*/T)`. Returns drawn with them follow the
    predictive distribution: for one asset, a Student t with :math:`T - 1` degrees of freedom.

    Returns
    -------
    tuple of ndarray
        The means, shape (paths, assets), and the factors :math:`L` with
        :math:`L L' = \Sigma^*`, shape (paths, assets, assets).

    Raises
    ------
    ValidationError
        No more observations than assets: the covariance's distribution does not exist.
    """
    n = len(moments.mean)
    if moments.n_obs <= n:
        raise ValidationError(
            f"{moments.n_obs} periods for {n} series: estimation uncertainty needs more periods "
            "than series"
        )
    freedom = moments.n_obs - 1
    # Bartlett: B lower triangular, B B' a standard Wishart; its inverse is B^-T B^-1.
    bartlett = np.tril(rng.standard_normal((n_paths, n, n)), -1)
    diagonal = np.arange(n)
    bartlett[:, diagonal, diagonal] = np.sqrt(rng.chisquare(freedom - diagonal, (n_paths, n)))
    inverse = np.linalg.solve(bartlett, np.broadcast_to(np.eye(n), bartlett.shape))
    factors = math.sqrt(freedom) * (_factor(moments) @ np.swapaxes(inverse, 1, 2))
    z = rng.standard_normal((n_paths, n, 1))
    means = moments.mean.to_numpy() + (factors @ z)[:, :, 0] / math.sqrt(moments.n_obs)
    return means, factors


def _centre_and_noise(
    moments: LogMoments, z: np.ndarray, rng: np.random.Generator, *, uncertain: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean and the correlated noise of ``z``; per path when ``uncertain``."""
    if not uncertain:
        return moments.mean.to_numpy(), z @ _factor(moments).T
    means, factors = draw_moments(moments, n_paths=len(z), rng=rng)
    return means[:, None, :], z @ np.swapaxes(factors, 1, 2)


def normal_returns(
    moments: LogMoments,
    *,
    n_paths: int,
    n_periods: int,
    rng: np.random.Generator,
    max_cells: int,
    estimation_uncertainty: bool = False,
) -> SimulatedReturns:
    """Simulate i.i.d. multivariate normal log returns and return simple returns.

    With ``estimation_uncertainty`` each path has its own moments (:func:`draw_moments`).
    """
    n = _check_size(n_paths, n_periods, len(moments.mean), max_cells, rng)
    z = rng.standard_normal((n_paths, n_periods, n))
    centre, noise = _centre_and_noise(moments, z, rng, uncertain=estimation_uncertainty)
    logs = centre + noise
    return SimulatedReturns(np.expm1(logs), _labels(moments), "normal")


def student_t_returns(
    moments: LogMoments,
    *,
    dof: float,
    n_paths: int,
    n_periods: int,
    rng: np.random.Generator,
    max_cells: int,
    estimation_uncertainty: bool = False,
) -> SimulatedReturns:
    """Simulate i.i.d. multivariate Student-t log returns with covariance ``moments``.

    With ``estimation_uncertainty`` each path has its own moments (:func:`draw_moments`), drawn as
    if the sample were normal: an approximation for fat-tailed returns.
    """
    if type(dof) not in (int, float) or not dof > 2.0:
        raise ValidationError(f"dof must be a number above 2 (finite variance), got {dof!r}")
    n = _check_size(n_paths, n_periods, len(moments.mean), max_cells, rng)
    z = rng.standard_normal((n_paths, n_periods, n))
    w = rng.chisquare(dof, size=(n_paths, n_periods, 1)) / dof
    scale = math.sqrt((dof - 2.0) / dof)
    centre, noise = _centre_and_noise(moments, z, rng, uncertain=estimation_uncertainty)
    logs = centre + scale * noise / np.sqrt(w)
    return SimulatedReturns(np.expm1(logs), _labels(moments), "student_t", {"dof": float(dof)})


def bootstrap_returns(
    history: pd.DataFrame,
    *,
    kind: ReturnKind,
    missing: NanPolicy,
    mean_block_length: float,
    n_paths: int,
    n_periods: int,
    rng: np.random.Generator,
    max_cells: int,
    estimation_uncertainty: bool = False,
) -> SimulatedReturns:
    """Resample whole rows of historical simple returns in stationary-bootstrap blocks.

    With ``estimation_uncertainty`` each path first resamples the history itself, in blocks of the
    same mean length and with as many rows, then draws its periods from that resampled history.
    """
    if kind is not ReturnKind.SIMPLE:
        raise ValidationError("the bootstrap resamples simple returns")
    if missing not in (NanPolicy.RAISE, NanPolicy.DROP):
        raise ValidationError("missing must be NanPolicy.RAISE or NanPolicy.DROP")
    if type(mean_block_length) not in (int, float) or not mean_block_length >= 1.0:
        raise ValidationError(f"mean_block_length must be >= 1, got {mean_block_length!r}")
    frame = validate_frame(history, nan_policy=missing, name="history")
    if len(frame) < 2 or frame.shape[1] == 0:
        raise ValidationError("history needs at least two rows of at least one asset")
    _check_size(n_paths, n_periods, frame.shape[1], max_cells, rng)
    rows = len(frame)
    if estimation_uncertainty:
        _check_size(n_paths, n_periods * frame.shape[1] + rows, 1, max_cells, rng)
    indices = _block_rows(rows, (n_paths, n_periods), mean_block_length, rng)
    if estimation_uncertainty:
        histories = _block_rows(rows, (n_paths, rows), mean_block_length, rng)
        indices = np.take_along_axis(histories, indices, axis=1)
    values = frame.to_numpy()[indices]
    params = {"mean_block_length": float(mean_block_length), "history_rows": float(rows)}
    return SimulatedReturns(values, tuple(map(str, frame.columns)), "block_bootstrap", params)


def _block_rows(
    rows: int, shape: tuple[int, int], mean_block_length: float, rng: np.random.Generator
) -> np.ndarray:
    """Return rows drawn in stationary-bootstrap blocks that wrap around, one line per path."""
    new_block = rng.random(shape) < 1.0 / mean_block_length
    new_block[:, 0] = True
    starts = rng.integers(0, rows, size=shape)
    positions = np.arange(shape[1])
    last_start = np.maximum.accumulate(np.where(new_block, positions, 0), axis=1)
    start_rows = np.take_along_axis(starts, last_start, axis=1)
    out: np.ndarray = (start_rows + positions - last_start) % rows
    return out


def _factor(moments: LogMoments) -> np.ndarray:
    """Return L with L L' = covariance (eigen decomposition, valid for singular matrices)."""
    eigenvalues, eigenvectors = np.linalg.eigh(moments.covariance.to_numpy(dtype=np.float64))
    factor: np.ndarray = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
    return factor


def _labels(moments: LogMoments) -> tuple[str, ...]:
    return tuple(map(str, moments.mean.index))


def _check_size(
    n_paths: int, n_periods: int, n_assets: int, max_cells: int, rng: np.random.Generator
) -> int:
    for name, value in (("n_paths", n_paths), ("n_periods", n_periods), ("max_cells", max_cells)):
        if type(value) is not int or value < 1:
            raise ValidationError(f"{name} must be a positive int, got {value!r}")
    if not isinstance(rng, np.random.Generator):
        raise ValidationError("rng must be a numpy.random.Generator (seeded by the caller)")
    cells = n_paths * n_periods * n_assets
    if cells > max_cells:
        raise ValidationError(f"{cells} cells exceed max_cells={max_cells}")
    return n_assets

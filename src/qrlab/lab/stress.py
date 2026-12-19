r"""Stress tests run backwards, and shocks that spread (design note 16.5).

Both use one window of the blocks' simple returns, converted to log returns ``x``, with their
mean ``mu`` and covariance ``Sigma``; both take ``x`` as normal, a stated simplification.

**Shocks that spread** (:func:`propagate`). Given stated moves ``s`` of the shocked blocks
``S``, each other block gets ``B s``, with ``B`` the slopes of a least-squares regression (with
an intercept) of its log returns on those of ``S`` over the window: the conditional mean of a
normal model, the shock taken as a surprise against the window's mean, so no period of drift
is added. Each move comes with its standard error, :math:`\sqrt{s' \mathrm{Var}(B) s}`, the
regression's residual volatility and its :math:`R^2`.

**The reverse stress test** (:func:`reverse_stress`). Over ``h`` periods the blocks' log
returns are normal with mean ``h mu`` and covariance ``h Sigma`` (independent periods). The
most likely move with a candidate's simple return equal to ``-L``, its weights held, is

.. math:: x^* = \arg\min (x - h\mu)' (h\Sigma)^{-1} (x - h\mu)
          \quad \text{s.t.} \quad \sum_i w_i (e^{x_i} - 1) = -L,

found by SLSQP from the closed form of the linearised problem. Its Mahalanobis distance ``d``
says how many standard deviations away it is, and :math:`\Phi(-d)` is its probability under
the model by the first-order reliability method (FORM): exact when the loss is linear in
``x``, an approximation otherwise. Beside it, the count in the window: the candidate's worst
``h``-period return and how many of its overlapping ``h``-period stretches lost at least ``L``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, special

from qrlab.core.errors import ValidationError

__all__ = [
    "MIN_PERIODS",
    "PROBABILITY_FLOOR",
    "ReverseStress",
    "design_point",
    "propagate",
    "reverse_stress",
]

MIN_PERIODS = 36
"""The fewest periods a window may have (and more than twice the number of blocks)."""

PROBABILITY_FLOOR = 1e-12
"""Below this, a probability under the normal model is reported as this: it means nothing."""

_RANK_TOLERANCE = 1e-10
_MAX_LOG = 20.0  # e^x is taken at most at this: SLSQP's trial steps would overflow it


def _logs(window: pd.DataFrame) -> pd.DataFrame:
    frame = pd.DataFrame(window)
    if frame.isna().any().any():
        first = pd.Timestamp(frame.index[frame.isna().any(axis=1)][0])
        raise ValidationError(f"the window has no value for {first.date()}")
    n, d = frame.shape
    if n < MIN_PERIODS or n <= 2 * d:
        raise ValidationError(
            f"{n} periods; at least {MIN_PERIODS}, and more than twice the {d} blocks, are needed"
        )
    values = np.log1p(frame.to_numpy(dtype=np.float64))
    return pd.DataFrame(values, index=frame.index, columns=[str(c) for c in frame.columns])


def _known(names: Sequence[str], logs: pd.DataFrame) -> None:
    missing = sorted(set(names) - set(logs.columns))
    if missing:
        raise ValidationError(f"blocks not in the window: {missing}")


# ------------------------------------------------------------------------------ spreading
def propagate(
    window: pd.DataFrame, shocked: Mapping[str, float], targets: Sequence[str]
) -> pd.DataFrame:
    """Return each target block's move given the shocked blocks' stated simple returns.

    Columns: ``move`` (simple) and ``log_move``, their standard errors ``std_error`` and
    ``log_std_error``, ``residual_volatility`` (per period, of the log return), ``r_squared``,
    ``beta_from`` (the shocked blocks) and ``note``.

    Raises
    ------
    ValidationError
        No shocked block, a block not in the window, or a window too short or with a gap.
    """
    if not shocked:
        raise ValidationError("no shocked block: nothing to propagate from")
    logs = _logs(window)
    sources = [str(k) for k in shocked]
    _known([*sources, *targets], logs)
    x = logs[sources].to_numpy()
    x = x - x.mean(axis=0)  # the intercept, taken out
    s = np.log1p(np.array([float(shocked[k]) for k in sources]))
    n, k = x.shape
    rank = np.linalg.matrix_rank(x, tol=_RANK_TOLERANCE * max(1.0, float(np.abs(x).max())))
    gram = np.linalg.pinv(x.T @ x)
    note = ""
    if rank < k:
        note = (f"the shocked blocks {sources} move together almost exactly: solved by least "
                "squares, and their betas are not separately identified")  # fmt: skip
    rows = {}
    for target in targets:
        y = logs[target].to_numpy()
        y = y - y.mean()
        beta = gram @ x.T @ y
        residual = y - x @ beta
        dof = n - rank - 1
        variance = float(residual @ residual) / dof
        move = float(beta @ s)
        error = math.sqrt(max(float(s @ (variance * gram) @ s), 0.0))
        total = float(y @ y)
        rows[str(target)] = {
            "move": math.expm1(move),
            "log_move": move,
            "std_error": math.exp(move) * error,  # the delta method
            "log_std_error": error,
            "residual_volatility": math.sqrt(variance),
            "r_squared": 1.0 - float(residual @ residual) / total if total > 0 else math.nan,
            "beta_from": ", ".join(sources),
            "note": note,
        }
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index.name = "block"
    return frame


# ------------------------------------------------------------------------------ backwards
def design_point(
    mean: np.ndarray, cov: np.ndarray, weights: np.ndarray, *, target: float, linear: bool
) -> tuple[np.ndarray, float]:
    """Return the most likely ``x`` (normal with ``mean`` and ``cov``) on the loss surface.

    With ``linear``, the surface is ``w'x = target`` and the answer is closed:
    ``x = mean + (target - w'mean) cov w / w'cov w``. Otherwise it is
    ``sum w_i (e^{x_i} - 1) = target``, solved by SLSQP from the linear answer for
    ``log(1 + target)``. Also returns the Mahalanobis distance.
    """
    w = np.asarray(weights, dtype=np.float64)
    m = np.asarray(mean, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    spread = float(w @ c @ w)
    if linear:
        gap = target - float(w @ m)
        return m + gap * (c @ w) / spread, abs(gap) / math.sqrt(spread)
    start, _ = design_point(m, c, w, target=math.log1p(target), linear=True)
    inverse = np.linalg.inv(c)

    def distance(x: np.ndarray) -> float:
        return float((x - m) @ inverse @ (x - m))

    def gradient(x: np.ndarray) -> np.ndarray:
        return np.asarray(2.0 * inverse @ (x - m), dtype=np.float64)

    def surface(x: np.ndarray) -> np.ndarray:  # no answer is anywhere near the cap
        return np.array([float(w @ np.expm1(np.minimum(x, _MAX_LOG)))])

    def slope(x: np.ndarray) -> np.ndarray:
        return np.asarray((w * np.exp(np.minimum(x, _MAX_LOG)))[None, :], dtype=np.float64)

    constraint = optimize.NonlinearConstraint(surface, target, target, jac=slope)
    result = optimize.minimize(
        distance, start, jac=gradient, method="SLSQP", constraints=[constraint],
        options={"ftol": 1e-14, "maxiter": 500},
    )  # fmt: skip
    if not result.success:  # pragma: no cover - a smooth convex objective on a smooth surface
        raise ValidationError(f"the reverse stress test did not converge: {result.message}")
    x = np.asarray(result.x, dtype=np.float64)
    return x, math.sqrt(distance(x))


@dataclass(frozen=True)
class ReverseStress:
    """The most likely move behind a stated loss, its distance and the count in the window."""

    loss: float
    horizon: int
    distance: float  # Mahalanobis, in standard deviations
    probability: float  # Phi(-distance) under the normal model, floored at PROBABILITY_FLOOR
    moves: pd.Series  # each block's simple return over the horizon
    contributions: pd.Series  # weight times move: they add up to -loss
    worst: float  # the candidate's worst h-period return in the window
    stretches_lost: int  # overlapping h-period stretches that lost at least the loss
    stretches: int  # all of them


def _full_rank(logs: pd.DataFrame) -> None:
    """Refuse a window whose blocks move together exactly: its covariance has no inverse."""
    x = logs.to_numpy(dtype=np.float64)
    x = x - x.mean(axis=0)
    values = np.linalg.svd(x, compute_uv=False)
    if values[-1] > _RANK_TOLERANCE * values[0]:
        return
    _, _, vt = np.linalg.svd(x)
    loads = np.abs(vt[-1])
    names = sorted(str(c) for c, v in zip(logs.columns, loads, strict=True) if v > 1e-6)
    raise ValidationError(
        f"the blocks {names} move together exactly in the window, so the normal model has no "
        "likeliest move: keep one of them (an own series may equal a block)"
    )


def reverse_stress(
    window: pd.DataFrame, weights: pd.Series, *, loss: float, horizon: int
) -> ReverseStress:
    """Return the most likely move of the window's blocks that makes ``weights`` lose ``loss``.

    Raises
    ------
    ValidationError
        A loss outside (0, 1), a horizon outside 1 to the window's length, a weight on a block
        not in the window, a window too short or with a gap, or blocks that move together
        exactly.
    """
    if not 0.0 < loss < 1.0:
        raise ValidationError(f"loss must be strictly between 0 and 1, got {loss}")
    logs = _logs(window)
    n = len(logs)
    if type(horizon) is not int or not 1 <= horizon <= n:
        raise ValidationError(f"horizon must be a whole number of periods from 1 to {n}")
    _known([str(k) for k in weights.index], logs)
    w = weights.reindex(logs.columns, fill_value=0.0).to_numpy(dtype=np.float64)
    mean = horizon * logs.mean().to_numpy()
    cov = horizon * logs.cov().to_numpy()
    _full_rank(logs)
    x, distance = design_point(mean, cov, w, target=-loss, linear=False)
    moves = pd.Series(np.expm1(x), index=logs.columns, name="move")
    growth = np.exp(logs.rolling(horizon).sum().dropna().to_numpy()) - 1.0
    path = growth @ w
    probability = max(float(special.ndtr(-distance)), PROBABILITY_FLOOR)
    return ReverseStress(
        loss=loss,
        horizon=horizon,
        distance=distance,
        probability=probability,
        moves=moves,
        contributions=(moves * w).rename("contribution"),
        worst=float(path.min()),
        stretches_lost=int((path <= -loss).sum()),
        stretches=len(path),
    )

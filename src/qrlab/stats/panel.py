r"""Panel regression with fixed effects and cluster-robust standard errors.

Model: :math:`y_{it}=\alpha_i+x_{it}^\top\beta+\varepsilon_{it}`. The fixed effects are absorbed
by the within transformation (each variable minus its entity mean), which gives the same
:math:`\hat\beta` and residuals as OLS with one dummy per entity (Frisch-Waugh-Lovell).

Covariance clustered by an explicit grouping :math:`g` (e.g. the month, for cross-sectional
correlation): :math:`\hat V=c\,(\tilde X^\top\tilde X)^{-1}\big(\sum_g \tilde X_g^\top e_g
e_g^\top\tilde X_g\big)(\tilde X^\top\tilde X)^{-1}` with
:math:`c=\frac{G}{G-1}\frac{N-1}{N-K-E}`, where :math:`K` counts the regressors and :math:`E` the
absorbed entity effects, as in statsmodels' OLS with dummies and ``cov_type="cluster"``.
Inference is Student-t with :math:`G-1` degrees of freedom. Rows are observations; the index is
not required to be a time index.

**Two sets of effects** (design note 13.4): :math:`y_{it}=\alpha_i+\gamma_t+x_{it}^\top\beta
+\varepsilon_{it}` in an unbalanced panel. :func:`two_way_fixed_effects_ols` absorbs both by
alternating projections (demeaning by entity, then by time, until nothing moves; Guimarães and
Portugal 2010), which converges to the same :math:`\tilde X` and residuals as OLS with both sets
of dummies. The absorbed effects count as :math:`E=N_e+N_t-C`, with :math:`C` the connected
components of the bipartite entity-time graph (one effect is free in each component).

:func:`wald` tests :math:`R\beta=r` jointly: :math:`W=(R\hat\beta-r)^\top(R\hat VR^\top)^{-1}
(R\hat\beta-r)` and :math:`F=W/q` with :math:`(q,G-1)` degrees of freedom, as statsmodels' F
test after a clustered fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from qrlab.core.errors import ValidationError

__all__ = [
    "LinearContrast",
    "PanelResult",
    "WaldTest",
    "contrast",
    "fixed_effects_ols",
    "two_way_fixed_effects_ols",
    "wald",
]

_ABSORBED = 1e-8  # a regressor whose within part is this small, relative to it, is absorbed


@dataclass(frozen=True)
class PanelResult:
    """Fixed-effects estimates with cluster-robust inference.

    ``n_times`` and ``n_components`` are set by :func:`two_way_fixed_effects_ols` only.
    """

    params: pd.Series
    std_errors: pd.Series
    tvalues: pd.Series
    pvalues: pd.Series
    covariance: pd.DataFrame
    nobs: int
    n_entities: int
    n_clusters: int
    n_times: int | None = None
    n_components: int | None = None


@dataclass(frozen=True)
class LinearContrast:
    r"""Test of :math:`w^\top\beta = 0` (two-sided)."""

    estimate: float
    std_error: float
    tvalue: float
    pvalue: float


@dataclass(frozen=True)
class WaldTest:
    r"""Joint test of :math:`R\beta=r`: the Wald statistic and its F form.

    Attributes
    ----------
    statistic
        :math:`W`.
    f
        :math:`W/q`.
    df_num, df_den
        :math:`q` restrictions and :math:`G-1` clusters less one.
    pvalue
        Upper tail of the F distribution. Not rejecting is not evidence that the restrictions
        hold.
    """

    statistic: float
    f: float
    df_num: int
    df_den: int
    pvalue: float


def fixed_effects_ols(
    y: pd.Series, x: pd.DataFrame, *, entity: pd.Series, cluster: pd.Series
) -> PanelResult:
    """Regress ``y`` on ``x`` with ``entity`` fixed effects; errors clustered by ``cluster``.

    Raises
    ------
    ValidationError
        For misaligned inputs, missing or non-finite values, fewer than two clusters, too few
        observations, or regressors that are constant within every entity (absorbed).
    """
    values_y, values_x = _checked(y, x, {"entity": entity, "cluster": cluster})
    entities = pd.factorize(entity)[0]
    groups = pd.factorize(cluster)[0]
    n, k = values_x.shape
    e_count = int(np.max(entities)) + 1
    _check_size(n, k, e_count, groups)
    y_tilde = values_y - _group_means(values_y[:, None], entities)[:, 0]
    x_tilde = values_x - _group_means(values_x, entities)
    xtx = x_tilde.T @ x_tilde
    if np.linalg.matrix_rank(xtx) < k:
        raise ValidationError("regressors are collinear or absorbed by the entity effects")
    return _clustered(y_tilde, x_tilde, groups, absorbed=e_count, names=x.columns, entities=e_count)


def two_way_fixed_effects_ols(
    y: pd.Series,
    x: pd.DataFrame,
    *,
    entity: pd.Series,
    time: pd.Series,
    cluster: pd.Series,
    tol: float = 1e-12,
    max_iterations: int = 10_000,
) -> PanelResult:
    """Regress ``y`` on ``x`` with ``entity`` and ``time`` fixed effects, clustered by ``cluster``.

    Parameters
    ----------
    y, x
        The outcome and the regressors, on one index shared with the labels.
    entity, time
        Labels of the two sets of effects (e.g. the predictor and the month), without missing
        values.
    cluster
        Labels of the clusters (e.g. the month).
    tol
        Convergence of the alternating projections: the largest change of an iteration, relative
        to the largest value (at least 1), a float in (0, 1).
    max_iterations
        Cap on the iterations; reaching it raises rather than returning an unconverged answer.

    Raises
    ------
    ValidationError
        As :func:`fixed_effects_ols`, and for regressors absorbed by either set of effects or a
        transformation that does not converge.
    """
    values_y, values_x = _checked(y, x, {"entity": entity, "time": time, "cluster": cluster})
    if type(tol) is not float or not 0.0 < tol < 1.0:
        raise ValidationError(f"tol must be a float in (0, 1), got {tol!r}")
    if type(max_iterations) is not int or max_iterations < 1:
        raise ValidationError(f"max_iterations must be an int >= 1, got {max_iterations!r}")
    entities = pd.factorize(entity)[0]
    times = pd.factorize(time)[0]
    groups = pd.factorize(cluster)[0]
    n, k = values_x.shape
    e_count = int(np.max(entities)) + 1
    t_count = int(np.max(times)) + 1
    components = _components(entities, times, e_count, t_count)
    absorbed = e_count + t_count - components
    _check_size(n, k, absorbed, groups)
    stacked = np.column_stack([values_y, values_x])
    tilde = _alternating_projections(
        stacked, entities, times, tol=tol, max_iterations=max_iterations
    )
    y_tilde, x_tilde = tilde[:, 0], tilde[:, 1:]
    centred = values_x - values_x.mean(axis=0)
    scale = np.sqrt((centred**2).sum(axis=0))
    kept = np.sqrt((x_tilde**2).sum(axis=0))
    if np.any(kept <= _ABSORBED * np.maximum(scale, 1e-300)):
        raise ValidationError("a regressor is absorbed by the entity or time effects")
    if np.linalg.matrix_rank(x_tilde) < k:
        raise ValidationError("regressors are collinear or absorbed by the entity or time effects")
    result = _clustered(
        y_tilde, x_tilde, groups, absorbed=absorbed, names=x.columns, entities=e_count
    )
    return PanelResult(
        params=result.params,
        std_errors=result.std_errors,
        tvalues=result.tvalues,
        pvalues=result.pvalues,
        covariance=result.covariance,
        nobs=result.nobs,
        n_entities=result.n_entities,
        n_clusters=result.n_clusters,
        n_times=t_count,
        n_components=components,
    )


def contrast(result: PanelResult, weights: pd.Series) -> LinearContrast:
    """Test the linear combination ``weights @ params`` with the clustered covariance."""
    if set(weights.index) != set(result.params.index):
        raise ValidationError("contrast weights must name every coefficient")
    w = weights.reindex(result.params.index).to_numpy(dtype=np.float64)
    estimate = float(w @ result.params.to_numpy())
    variance = float(w @ result.covariance.to_numpy() @ w)
    if not variance > 0:
        raise ValidationError("the contrast has zero variance")
    se = math.sqrt(variance)
    t = estimate / se
    p = float(2.0 * scipy.stats.t.sf(abs(t), result.n_clusters - 1))
    return LinearContrast(estimate=estimate, std_error=se, tvalue=t, pvalue=p)


def wald(
    result: PanelResult, restrictions: pd.DataFrame, values: pd.Series | None = None
) -> WaldTest:
    r"""Test :math:`R\beta=r` jointly with the clustered covariance.

    Parameters
    ----------
    result
        A fit from :func:`fixed_effects_ols` or :func:`two_way_fixed_effects_ols`.
    restrictions
        :math:`R`: one row per restriction, one column per coefficient (every one named, in any
        order), of full row rank.
    values
        :math:`r`, one value per restriction (same index as ``restrictions``); zero when
        omitted.
    """
    given: object = restrictions
    if not isinstance(given, pd.DataFrame) or restrictions.shape[0] == 0:
        raise ValidationError("restrictions must be a DataFrame with at least one restriction")
    names = result.params.index
    if set(restrictions.columns) != set(names) or restrictions.columns.has_duplicates:
        raise ValidationError("restrictions must name every coefficient once")
    r_matrix = restrictions.reindex(columns=names).to_numpy(dtype=np.float64)
    if not np.isfinite(r_matrix).all():
        raise ValidationError("restrictions must be finite")
    q = r_matrix.shape[0]
    if values is None:
        r_values = np.zeros(q)
    else:
        if len(values) != q or not values.index.equals(restrictions.index):
            raise ValidationError("values must give one value per restriction, on its index")
        r_values = values.to_numpy(dtype=np.float64)
        if not np.isfinite(r_values).all():
            raise ValidationError("values must be finite")
    if np.linalg.matrix_rank(r_matrix) < q:
        raise ValidationError("restrictions must have full row rank")
    distance = r_matrix @ result.params.to_numpy(dtype=np.float64) - r_values
    middle = r_matrix @ result.covariance.to_numpy(dtype=np.float64) @ r_matrix.T
    if not np.linalg.eigvalsh(middle).min() > 0:
        raise ValidationError("the restrictions have zero variance")
    statistic = float(distance @ np.linalg.solve(middle, distance))
    df_den = result.n_clusters - 1
    f = statistic / q
    return WaldTest(
        statistic=statistic,
        f=f,
        df_num=q,
        df_den=df_den,
        pvalue=float(scipy.stats.f.sf(f, q, df_den)),
    )


# --------------------------------------------------------------------------- helpers
def _checked(
    y: pd.Series, x: pd.DataFrame, labels: dict[str, pd.Series]
) -> tuple[np.ndarray, np.ndarray]:
    for name, obj in (("y", y), *labels.items()):
        if not isinstance(obj, pd.Series):
            raise ValidationError(f"{name} must be a pandas Series")
    given: object = x
    if not isinstance(given, pd.DataFrame) or x.shape[1] == 0:
        raise ValidationError("x must be a DataFrame with at least one regressor")
    together = ", ".join(["y", "x", *labels])
    others: list[pd.DataFrame | pd.Series] = [x, *labels.values()]
    for other in others:
        if not y.index.equals(other.index):
            raise ValidationError(f"{together} must share the same index")
    if any(label.isna().any() for label in labels.values()):
        raise ValidationError(f"{' and '.join(labels)} labels must not be missing")
    values_y = y.to_numpy(dtype=np.float64)
    values_x = x.to_numpy(dtype=np.float64)
    if not (np.all(np.isfinite(values_y)) and np.all(np.isfinite(values_x))):
        raise ValidationError("y and x must be finite, without missing values")
    return values_y, values_x


def _check_size(n: int, k: int, absorbed: int, groups: np.ndarray) -> None:
    if int(np.max(groups)) + 1 < 2:
        raise ValidationError("at least two clusters are required")
    if n - k - absorbed < 1:
        raise ValidationError(
            f"{n} observations for {k} regressors and {absorbed} absorbed effects"
        )


def _clustered(
    y_tilde: np.ndarray,
    x_tilde: np.ndarray,
    groups: np.ndarray,
    *,
    absorbed: int,
    names: pd.Index,
    entities: int,
) -> PanelResult:
    n, k = x_tilde.shape
    g_count = int(np.max(groups)) + 1
    bread = np.linalg.inv(x_tilde.T @ x_tilde)
    beta = bread @ x_tilde.T @ y_tilde
    resid = y_tilde - x_tilde @ beta
    scores = np.zeros((g_count, k))
    np.add.at(scores, groups, x_tilde * resid[:, None])
    correction = g_count / (g_count - 1) * (n - 1) / (n - k - absorbed)
    cov = correction * bread @ (scores.T @ scores) @ bread
    se = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):  # an exact fit has zero errors
        t = beta / se
    p = 2.0 * scipy.stats.t.sf(np.abs(t), g_count - 1)
    labels = [str(c) for c in names]
    return PanelResult(
        params=pd.Series(beta, index=labels, name="params"),
        std_errors=pd.Series(se, index=labels, name="std_errors"),
        tvalues=pd.Series(t, index=labels, name="tvalues"),
        pvalues=pd.Series(p, index=labels, name="pvalues"),
        covariance=pd.DataFrame(cov, index=labels, columns=labels),
        nobs=n,
        n_entities=entities,
        n_clusters=g_count,
    )


def _components(entities: np.ndarray, times: np.ndarray, e_count: int, t_count: int) -> int:
    """Count the connected components of the graph linking each entity to its times."""
    edges = coo_matrix(
        (np.ones(len(entities)), (entities, e_count + times)),
        shape=(e_count + t_count, e_count + t_count),
    )
    count, _ = connected_components(edges, directed=False)
    return int(count)


def _alternating_projections(
    values: np.ndarray, entities: np.ndarray, times: np.ndarray, *, tol: float, max_iterations: int
) -> np.ndarray:
    """Demean by entity and by time in turn until the largest change is below ``tol``."""
    scale = max(1.0, float(np.max(np.abs(values))))
    current: np.ndarray = values - _group_means(values, entities)
    for _ in range(max_iterations):
        updated = current - _group_means(current, times)
        updated = updated - _group_means(updated, entities)
        change = float(np.max(np.abs(updated - current)))
        current = updated
        if change <= tol * scale:
            return current
    raise ValidationError(
        f"the two-way within transformation did not converge in {max_iterations} iterations"
    )


def _group_means(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    sums = np.zeros((int(np.max(codes)) + 1, values.shape[1]))
    np.add.at(sums, codes, values)
    counts = np.bincount(codes).astype(np.float64)
    means: np.ndarray = (sums / counts[:, None])[codes]
    return means

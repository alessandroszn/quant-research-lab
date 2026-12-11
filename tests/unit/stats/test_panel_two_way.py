"""Two-way fixed effects and the Wald test (design note 13.4, step 13.4a).

Hand calculations (from the approved design note):

- difference in differences, A (0, 0, 0) -> (1, 2, 3), B (0, 1, 1) -> (3, 6, 7): beta = 2;
- y = alpha_i + gamma_t + 0.5 x without noise, unbalanced: beta = 0.5;
- Wald, b = (1, 3), V = I, b1 = b2: W = 2, F = 2 (= contrast's t squared);
- Wald, b = (1, 2, 3), V = I, all equal: W = 2, F = 1.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from qrlab.core.errors import ValidationError
from qrlab.stats.panel import (
    PanelResult,
    WaldTest,
    contrast,
    fixed_effects_ols,
    two_way_fixed_effects_ols,
    wald,
)


def _unbalanced(rng: np.random.Generator, entities: int = 6, periods: int = 40) -> pd.DataFrame:
    rows = []
    gamma = rng.normal(0.0, 1.0, size=periods)
    for e in range(entities):
        alpha = rng.normal(0.0, 1.0)
        first, last = 2 * e, periods - 3 * (e % 3)
        for t in range(first, last):
            if (t + e) % 11 == 0:  # a gap inside the series
                continue
            post = float(t >= 15 + e)
            late = float(t >= 28 + e // 2)
            y = alpha + gamma[t] - 0.3 * post - 0.2 * late + rng.normal(0.0, 0.5)
            rows.append((f"e{e}", t, post, late, y))
    return pd.DataFrame(rows, columns=["entity", "month", "post", "late", "y"])


def _dummies_fit(panel: pd.DataFrame, regressors: list[str], drop: list[str]) -> object:
    entity = pd.get_dummies(panel["entity"], dtype=float)
    month = pd.get_dummies(panel["month"], prefix="m", dtype=float).drop(columns=drop)
    design = pd.concat([panel[regressors], entity, month], axis=1)
    return sm.OLS(panel["y"], design).fit(
        cov_type="cluster", cov_kwds={"groups": panel["month"]}, use_t=True
    )


# --------------------------------------------------------------------------- two-way effects
def test_difference_in_differences_by_hand() -> None:
    y = pd.Series([1.0, 2.0, 3.0, 3.0, 6.0, 7.0])
    x = pd.DataFrame({"x": [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]})
    entity = pd.Series(["A"] * 3 + ["B"] * 3)
    month = pd.Series([1, 2, 3] * 2)
    result = two_way_fixed_effects_ols(y, x, entity=entity, time=month, cluster=month)
    assert result.params["x"] == pytest.approx(2.0, abs=1e-12)
    assert result.nobs == 6
    assert result.n_entities == 2
    assert result.n_times == 3
    assert result.n_components == 1


def test_exact_recovery_on_an_unbalanced_panel() -> None:
    alpha = {"A": 1.0, "B": -2.0, "C": 0.5}
    gamma = {1: 0.0, 2: 0.3, 3: -0.7, 4: 1.1}
    cells = [("A", 1), ("A", 2), ("A", 3), ("B", 2), ("B", 3), ("B", 4), ("C", 1), ("C", 4)]
    x = pd.DataFrame({"x": [0.2, 1.5, -0.4, 2.0, 0.1, -1.3, 0.9, 0.6]})
    y = pd.Series([alpha[e] + gamma[t] + 0.5 * v for (e, t), v in zip(cells, x["x"], strict=True)])
    entity = pd.Series([e for e, _ in cells])
    month = pd.Series([t for _, t in cells])
    result = two_way_fixed_effects_ols(y, x, entity=entity, time=month, cluster=month)
    assert result.params["x"] == pytest.approx(0.5, abs=1e-12)


def test_matches_statsmodels_with_two_sets_of_dummies(rng: np.random.Generator) -> None:
    panel = _unbalanced(rng)
    regressors = ["post", "late"]
    result = two_way_fixed_effects_ols(
        panel["y"],
        panel[regressors],
        entity=panel["entity"],
        time=panel["month"],
        cluster=panel["month"],
    )
    fit = _dummies_fit(panel, regressors, drop=[f"m_{panel['month'].min()}"])
    assert result.n_components == 1
    assert result.n_times == panel["month"].nunique()
    assert result.params.to_numpy() == pytest.approx(fit.params[regressors].to_numpy(), abs=1e-10)  # type: ignore[attr-defined]
    # statsmodels' bse and pvalues cover every dummy too, and a month dummy can get a slightly
    # negative variance (a warning, so an error here): use the regressors' block instead.
    reference = fit.cov_params().loc[regressors, regressors].to_numpy()  # type: ignore[attr-defined]
    assert result.covariance.to_numpy() == pytest.approx(reference, abs=1e-12)
    se = np.sqrt(np.diag(reference))
    t = fit.params[regressors].to_numpy() / se  # type: ignore[attr-defined]
    p = 2.0 * sps.t.sf(np.abs(t), result.n_clusters - 1)
    assert result.std_errors.to_numpy() == pytest.approx(se, abs=1e-10)
    assert result.pvalues.to_numpy() == pytest.approx(p, abs=1e-10)


def test_disconnected_panel_counts_its_components(rng: np.random.Generator) -> None:
    """Two groups that share no month: one more effect is free, so E falls by one more."""
    first = _unbalanced(rng, entities=3, periods=40)
    second = _unbalanced(rng, entities=3, periods=40)
    second["entity"] = "g" + second["entity"]
    second["month"] = second["month"] + 100
    panel = pd.concat([first, second], ignore_index=True)
    regressors = ["post", "late"]
    result = two_way_fixed_effects_ols(
        panel["y"],
        panel[regressors],
        entity=panel["entity"],
        time=panel["month"],
        cluster=panel["month"],
    )
    assert result.n_components == 2
    first_month, second_month = first["month"].min(), second["month"].min()
    fit = _dummies_fit(panel, regressors, drop=[f"m_{first_month}", f"m_{second_month}"])
    assert result.params.to_numpy() == pytest.approx(fit.params[regressors].to_numpy(), abs=1e-10)  # type: ignore[attr-defined]
    # statsmodels' bse covers every dummy too; a month in one cluster only gives a slightly
    # negative variance there, so compare the regressors' block of the covariance.
    reference = fit.cov_params().loc[regressors, regressors].to_numpy()  # type: ignore[attr-defined]
    assert result.covariance.to_numpy() == pytest.approx(reference, abs=1e-12)


def test_one_way_results_keep_their_shape() -> None:
    """The fields added for two-way effects do not change one-way results."""
    y = pd.Series([1.0, 1.2, 0.7, 0.8, 2.0, 2.1, 1.7, 1.5])
    x = pd.DataFrame({"post": [0.0, 0.0, 1.0, 1.0] * 2})
    entity = pd.Series(["A"] * 4 + ["B"] * 4)
    cluster = pd.Series([0, 1, 2, 3] * 2)
    result = fixed_effects_ols(y, x, entity=entity, cluster=cluster)
    assert result.n_times is None
    assert result.n_components is None


def test_two_way_inputs_are_validated(rng: np.random.Generator) -> None:
    panel = _unbalanced(rng, entities=4, periods=20)
    y, x = panel["y"], panel[["post"]]
    ent, month = panel["entity"], panel["month"]
    with pytest.raises(ValidationError, match="same index"):
        two_way_fixed_effects_ols(y, x, entity=ent, time=month.iloc[1:], cluster=month)
    with pytest.raises(ValidationError, match="must not be missing"):
        two_way_fixed_effects_ols(y, x, entity=ent, time=month.where(month > 3), cluster=month)
    by_entity = pd.DataFrame({"z": pd.factorize(ent)[0].astype(float)}, index=y.index)
    with pytest.raises(ValidationError, match="absorbed"):
        two_way_fixed_effects_ols(y, by_entity, entity=ent, time=month, cluster=month)
    by_month = pd.DataFrame({"z": month.astype(float)}, index=y.index)
    with pytest.raises(ValidationError, match="absorbed"):
        two_way_fixed_effects_ols(y, by_month, entity=ent, time=month, cluster=month)
    with pytest.raises(ValidationError, match="did not converge"):
        two_way_fixed_effects_ols(y, x, entity=ent, time=month, cluster=month, max_iterations=1)
    small = pd.Series([1.0, 2.0, 3.0, 6.0])
    with pytest.raises(ValidationError, match="observations for"):
        two_way_fixed_effects_ols(
            small,
            pd.DataFrame({"x": [0.0, 0.0, 0.0, 1.0]}),
            entity=pd.Series(["A", "A", "B", "B"]),
            time=pd.Series([1, 2, 1, 2]),
            cluster=pd.Series([1, 2, 1, 2]),
        )
    with pytest.raises(ValidationError, match="tol"):
        two_way_fixed_effects_ols(y, x, entity=ent, time=month, cluster=month, tol=0.0)
    with pytest.raises(ValidationError, match="max_iterations"):
        two_way_fixed_effects_ols(y, x, entity=ent, time=month, cluster=month, max_iterations=0)
    twice = pd.DataFrame({"a": panel["post"], "b": 2.0 * panel["post"]})
    with pytest.raises(ValidationError, match="collinear"):
        two_way_fixed_effects_ols(y, twice, entity=ent, time=month, cluster=month)


# --------------------------------------------------------------------------- Wald
def _result(params: list[float], covariance: np.ndarray, clusters: int = 11) -> PanelResult:
    names = [f"b{i + 1}" for i in range(len(params))]
    se = np.sqrt(np.diag(covariance))
    with np.errstate(divide="ignore"):  # a zero error in the zero-variance case
        t = np.asarray(params) / se
    return PanelResult(
        params=pd.Series(params, index=names),
        std_errors=pd.Series(se, index=names),
        tvalues=pd.Series(t, index=names),
        pvalues=pd.Series(0.5, index=names),
        covariance=pd.DataFrame(covariance, index=names, columns=names),
        nobs=100,
        n_entities=5,
        n_clusters=clusters,
    )


def test_wald_one_restriction_by_hand() -> None:
    result = _result([1.0, 3.0], np.eye(2))
    test = wald(result, pd.DataFrame([[1.0, -1.0]], columns=["b1", "b2"]))
    assert isinstance(test, WaldTest)
    assert test.statistic == pytest.approx(2.0)
    assert test.f == pytest.approx(2.0)
    assert (test.df_num, test.df_den) == (1, 10)
    assert test.pvalue == pytest.approx(float(sps.f.sf(2.0, 1, 10)))
    t = contrast(result, pd.Series({"b1": 1.0, "b2": -1.0}))
    assert t.tvalue**2 == pytest.approx(test.f)
    assert t.pvalue == pytest.approx(test.pvalue)


def test_wald_two_restrictions_by_hand() -> None:
    result = _result([1.0, 2.0, 3.0], np.eye(3))
    restrictions = pd.DataFrame(
        [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]], columns=["b1", "b2", "b3"], index=["12", "23"]
    )
    test = wald(result, restrictions)
    assert test.statistic == pytest.approx(2.0)
    assert test.f == pytest.approx(1.0)
    assert (test.df_num, test.df_den) == (2, 10)
    assert test.pvalue == pytest.approx(float(sps.f.sf(1.0, 2, 10)))
    # Columns in another order, and a non-zero r: b1 - b2 = -1 and b2 - b3 = -1 hold exactly.
    shuffled = restrictions[["b3", "b1", "b2"]]
    exact = wald(result, shuffled, values=pd.Series([-1.0, -1.0], index=["12", "23"]))
    assert exact.statistic == pytest.approx(0.0)
    assert exact.pvalue == pytest.approx(1.0)


def test_wald_matches_statsmodels(rng: np.random.Generator) -> None:
    panel = _unbalanced(rng)
    regressors = ["post", "late"]
    result = two_way_fixed_effects_ols(
        panel["y"],
        panel[regressors],
        entity=panel["entity"],
        time=panel["month"],
        cluster=panel["month"],
    )
    fit = _dummies_fit(panel, regressors, drop=[f"m_{panel['month'].min()}"])
    restrictions = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], columns=regressors)
    test = wald(result, restrictions)
    full = np.zeros((2, len(fit.params)))  # type: ignore[attr-defined]
    full[0, 0] = full[1, 1] = 1.0
    reference = fit.wald_test(full, use_f=True, scalar=True)  # type: ignore[attr-defined]
    assert test.f == pytest.approx(float(reference.statistic), rel=1e-9)
    assert test.df_den == int(reference.df_denom)
    assert test.pvalue == pytest.approx(float(reference.pvalue), rel=1e-6)


def test_wald_inputs_are_validated() -> None:
    result = _result([1.0, 2.0, 3.0], np.eye(3))
    with pytest.raises(ValidationError, match="name every coefficient"):
        wald(result, pd.DataFrame([[1.0, -1.0]], columns=["b1", "b2"]))
    with pytest.raises(ValidationError, match="full row rank"):
        wald(result, pd.DataFrame([[1.0, -1.0, 0.0], [2.0, -2.0, 0.0]], columns=["b1", "b2", "b3"]))
    with pytest.raises(ValidationError, match="values"):
        wald(
            result,
            pd.DataFrame([[1.0, -1.0, 0.0]], columns=["b1", "b2", "b3"]),
            values=pd.Series([0.0, 0.0]),
        )
    with pytest.raises(ValidationError, match="finite"):
        wald(result, pd.DataFrame([[math.nan, -1.0, 0.0]], columns=["b1", "b2", "b3"]))
    with pytest.raises(ValidationError, match="at least one restriction"):
        wald(result, pd.DataFrame(columns=["b1", "b2", "b3"], dtype=float))
    one = pd.DataFrame([[1.0, -1.0, 0.0]], columns=["b1", "b2", "b3"], index=["r"])
    with pytest.raises(ValidationError, match="values must be finite"):
        wald(result, one, values=pd.Series([math.inf], index=["r"]))
    with pytest.raises(ValidationError, match="zero variance"):
        wald(_result([1.0, 2.0, 3.0], np.diag([1.0, 1.0, 0.0])), one.assign(b1=0.0, b2=0.0, b3=1.0))

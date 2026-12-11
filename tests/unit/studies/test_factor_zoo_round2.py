"""Study 3, second round (design note 13.4, step 13.4a): hand cases first, then cross-checks.

Hand values (from the approved design note):

- Example 6: y = alpha_i - 0.4 % PP - 0.1 % tau (tau in decades) gives beta_pp = -0.4 % and a
  trend of -0.1 % per decade.
- Example 7: category X earns 1 % in sample and 0.5 % after publication, Y 1 % and 0.8 %:
  beta_pp is -0.5 % and -0.2 %, the decays -50 % and -20 %.

Both add a deterministic wobble, 0.01 % times (+1, -1, -1, +1) every four months from January.
It sums to zero and is orthogonal to a constant and a linear trend within each year, so the
coefficients stay exact while the clustered errors are not zero (a noise-free fit has zero
variance, which the contrast and the Wald test refuse).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from qrlab.core.errors import ValidationError
from qrlab.stats.panel import two_way_fixed_effects_ols
from qrlab.studies.factor_zoo import (
    CategoryDecay,
    Trend,
    decay_by_category,
    decay_regression,
    decay_with_month_effects,
    decay_with_trend,
    long_panel,
    phase_labels,
    predictor_tests,
    romano_wolf_counts,
)

_WOBBLE = np.array([1.0, -1.0, -1.0, 1.0]) * 1e-4


def _months(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="ME")


def _decades(index: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((index.year - 1926 + (index.month - 1) / 12) / 10, dtype=np.float64)


def _panel(
    specs: dict[str, tuple[int, int, int]],
    value: object,
    *,
    start: str = "1980-01-31",
    end: str = "2009-12-31",
) -> pd.DataFrame:
    """Build a long panel; ``value(name, index, phases)`` gives each predictor's returns."""
    index = _months(start, end)
    doc = pd.DataFrame(
        {
            "SampleStartYear": [s for s, _, _ in specs.values()],
            "SampleEndYear": [e for _, e, _ in specs.values()],
            "Year": [p for _, _, p in specs.values()],
        },
        index=list(specs),
    )
    wide = {}
    for name, (s, e, p) in specs.items():
        phases = phase_labels(index, start_year=s, end_year=e, publication_year=p)
        wide[name] = value(name, index, phases)  # type: ignore[operator]
    returns = pd.DataFrame(wide, index=index)
    return long_panel(returns, doc)


# --------------------------------------------------------------------------- H5 (a): trend
def test_trend_recovers_the_hand_example() -> None:
    alpha = {"A": 0.010, "B": 0.006}

    def value(name: str, index: pd.DatetimeIndex, phases: pd.Series) -> np.ndarray:
        post_pub = (phases == "post_publication").to_numpy(dtype=float)
        wobble = np.tile(_WOBBLE, len(index) // 4)
        return alpha[name] - 0.004 * post_pub - 0.001 * _decades(index) + wobble

    panel = _panel({"A": (1990, 1995, 1998), "B": (1990, 1999, 2003)}, value, start="1990-01-31")
    decay, trend = decay_with_trend(panel)
    assert isinstance(trend, Trend)
    assert decay.beta_post_publication == pytest.approx(-0.004, abs=1e-12)
    assert trend.beta == pytest.approx(-0.001, abs=1e-12)
    assert decay.beta_post_sample == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(trend.std_error)
    assert trend.std_error > 0
    in_sample = float(panel.loc[panel["phase"] == "in_sample", "ret"].mean())
    assert decay.in_sample_mean == pytest.approx(in_sample)
    assert decay.decay_post_publication == pytest.approx(-0.004 / in_sample)


def test_trend_regression_matches_statsmodels(rng: np.random.Generator) -> None:
    panel = _random_panel(rng)
    decay, trend = decay_with_trend(panel)
    x = pd.DataFrame(
        {
            "post_sample": (panel["phase"] == "post_sample").astype(float),
            "post_publication": (panel["phase"] == "post_publication").astype(float),
            "trend": _decades(pd.DatetimeIndex(panel["month"])),
        }
    )
    design = pd.concat([x, pd.get_dummies(panel["predictor"], dtype=float)], axis=1)
    fit = sm.OLS(panel["ret"], design).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(panel["month"])[0]}, use_t=True
    )
    assert decay.beta_post_publication == pytest.approx(fit.params["post_publication"])
    assert decay.se_post_publication == pytest.approx(fit.bse["post_publication"])
    assert decay.p_post_publication == pytest.approx(fit.pvalues["post_publication"])
    assert trend.beta == pytest.approx(fit.params["trend"])
    assert trend.std_error == pytest.approx(fit.bse["trend"])
    assert trend.pvalue == pytest.approx(fit.pvalues["trend"])


# --------------------------------------------------------------------------- H5 (b): months
def test_month_effects_wrap_the_two_way_estimator(rng: np.random.Generator) -> None:
    panel = _random_panel(rng)
    decay = decay_with_month_effects(panel)
    x = pd.DataFrame(
        {
            "post_sample": (panel["phase"] == "post_sample").astype(float),
            "post_publication": (panel["phase"] == "post_publication").astype(float),
        }
    )
    result = two_way_fixed_effects_ols(
        panel["ret"], x, entity=panel["predictor"], time=panel["month"], cluster=panel["month"]
    )
    assert decay.beta_post_publication == pytest.approx(result.params["post_publication"])
    assert decay.se_post_sample == pytest.approx(result.std_errors["post_sample"])
    assert decay.n_months == result.n_clusters
    assert decay.n_predictors == panel["predictor"].nunique()
    assert decay.difference == pytest.approx(
        result.params["post_publication"] - result.params["post_sample"]
    )


def test_month_effects_remove_a_common_shock() -> None:
    """A shock common to every predictor in a month changes the one-way fit, not the two-way."""
    shock: dict[str, np.ndarray] = {}

    def value(name: str, index: pd.DatetimeIndex, phases: pd.Series) -> np.ndarray:
        post_pub = (phases == "post_publication").to_numpy(dtype=float)
        if not shock:
            shock["s"] = np.random.default_rng(7).normal(0.0, 0.02, size=len(index))
        level = {"A": 0.01, "B": 0.008, "C": 0.012}[name]
        wobble = np.tile(_WOBBLE, len(index) // 4) * {"A": 1.0, "B": -1.0, "C": 0.5}[name]
        out: np.ndarray = level - 0.003 * post_pub + shock["s"] + wobble
        return out

    specs = {"A": (1980, 1985, 1988), "B": (1980, 1992, 1995), "C": (1980, 1998, 2001)}
    panel = _panel(specs, value)
    two_way = decay_with_month_effects(panel)
    assert two_way.beta_post_publication == pytest.approx(-0.003, abs=1e-4)
    one_way = decay_regression(panel)
    assert abs(one_way.beta_post_publication + 0.003) > abs(two_way.beta_post_publication + 0.003)


# --------------------------------------------------------------------------- H6: categories
def _category_panel() -> pd.DataFrame:
    level = {"in_sample": 0.01, "post_sample": 0.01}
    post_pub = {"X": 0.005, "Y": 0.008}
    groups = {"X1": "X", "X2": "X", "Y1": "Y", "Y2": "Y"}

    def value(name: str, index: pd.DatetimeIndex, phases: pd.Series) -> np.ndarray:
        base = phases.map(
            lambda ph: post_pub[groups[name]] if ph == "post_publication" else level.get(ph, 0.0)
        ).to_numpy(dtype=float)
        wobble = np.tile(_WOBBLE, len(index) // 4) * (1.0 + 0.5 * int(name[1]))
        return base + wobble

    specs = {
        "X1": (1990, 1997, 2000),
        "X2": (1990, 1997, 2000),
        "Y1": (1992, 2001, 2004),
        "Y2": (1992, 2001, 2004),
    }
    return _panel(specs, value, start="1990-01-31", end="2012-12-31")


def test_decay_by_category_by_hand() -> None:
    panel = _category_panel()
    groups = pd.Series({"X1": "X", "X2": "X", "Y1": "Y", "Y2": "Y"})
    result = decay_by_category(panel, groups, order=("X", "Y"))
    assert isinstance(result, CategoryDecay)
    table = result.table
    assert list(table.index) == ["X", "Y"]
    assert table.loc["X", "beta_post_publication"] == pytest.approx(-0.005, abs=1e-12)
    assert table.loc["Y", "beta_post_publication"] == pytest.approx(-0.002, abs=1e-12)
    assert table.loc["X", "beta_post_sample"] == pytest.approx(0.0, abs=1e-12)
    assert table.loc["X", "in_sample_mean"] == pytest.approx(0.01, abs=1e-12)
    assert table.loc["X", "decay_post_publication"] == pytest.approx(-0.5, abs=1e-9)
    assert table.loc["Y", "decay_post_publication"] == pytest.approx(-0.2, abs=1e-9)
    assert table.loc["X", "predictors"] == 2
    assert result.wald.df_num == 1
    assert np.isfinite(result.wald.f)


def test_decay_by_category_matches_statsmodels(rng: np.random.Generator) -> None:
    panel = _random_panel(rng, predictors=9)
    names = sorted(panel["predictor"].unique())
    groups = pd.Series({name: ("G1", "G2", "G3")[i % 3] for i, name in enumerate(names)})
    result = decay_by_category(panel, groups, order=("G1", "G2", "G3"))
    group = panel["predictor"].map(groups)
    columns = {}
    for g in ("G1", "G2", "G3"):
        columns[f"ps_{g}"] = ((panel["phase"] == "post_sample") & (group == g)).astype(float)
        columns[f"pp_{g}"] = ((panel["phase"] == "post_publication") & (group == g)).astype(float)
    x = pd.DataFrame(columns)
    design = pd.concat([x, pd.get_dummies(panel["predictor"], dtype=float)], axis=1)
    fit = sm.OLS(panel["ret"], design).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(panel["month"])[0]}, use_t=True
    )
    for g in ("G1", "G2", "G3"):
        assert result.table.loc[g, "beta_post_publication"] == pytest.approx(fit.params[f"pp_{g}"])
        assert result.table.loc[g, "se_post_publication"] == pytest.approx(fit.bse[f"pp_{g}"])
        assert result.table.loc[g, "p_post_sample"] == pytest.approx(fit.pvalues[f"ps_{g}"])
    restrictions = np.zeros((2, len(fit.params)))
    position = {name: i for i, name in enumerate(fit.params.index)}
    restrictions[0, position["pp_G1"]], restrictions[0, position["pp_G2"]] = 1.0, -1.0
    restrictions[1, position["pp_G2"]], restrictions[1, position["pp_G3"]] = 1.0, -1.0
    reference = fit.wald_test(restrictions, use_f=True, scalar=True)
    assert result.wald.f == pytest.approx(float(reference.statistic), rel=1e-9)
    assert result.wald.pvalue == pytest.approx(float(reference.pvalue), rel=1e-6)
    assert (result.wald.df_num, result.wald.df_den) == (2, int(reference.df_denom))


def test_decay_by_category_is_validated() -> None:
    panel = _category_panel()
    groups = pd.Series({"X1": "X", "X2": "X", "Y1": "Y", "Y2": "Y"})
    with pytest.raises(ValidationError, match="no group"):
        decay_by_category(panel, groups.drop("Y2"), order=("X", "Y"))
    with pytest.raises(ValidationError, match="order"):
        decay_by_category(panel, groups, order=("X",))
    with pytest.raises(ValidationError, match="two groups"):
        decay_by_category(panel, pd.Series("X", index=groups.index), order=("X",))


# --------------------------------------------------------------------------- H4: Romano-Wolf
def test_romano_wolf_counts_use_the_tested_predictors(rng: np.random.Generator) -> None:
    panel = _random_panel(rng, predictors=6, signal=0.004)
    tests, counts = romano_wolf_counts(
        panel,
        phase="in_sample",
        hac_lags=3,
        min_months=12,
        block_length=6,
        n_resamples=199,
        rng=np.random.default_rng(1),
        significance=0.05,
    )
    tested = predictor_tests(panel, phase="in_sample", hac_lags=3, min_months=12).dropna()
    assert list(tests.index) == list(tested.index)
    assert (tests["n"] == tested["n"]).all()
    assert tests["mean"].to_numpy() == pytest.approx(tested["mean"].to_numpy())
    assert list(tests.columns) == [
        "mean", "statistic", "pvalue", "adjusted", "rejected", "n", "thin_draws",
    ]  # fmt: skip
    row = counts.loc["Romano-Wolf"]
    assert row["tested"] == len(tests)
    assert row["significant"] == int(tests["rejected"].sum())
    assert row["positive"] == int((tests["rejected"] & (tests["statistic"] > 0)).sum())
    assert (tests["adjusted"] >= tests["pvalue"] - 1e-12).all()


def test_romano_wolf_counts_skip_short_phases(rng: np.random.Generator) -> None:
    panel = _random_panel(rng, predictors=4)
    with pytest.raises(ValidationError, match="enough months"):
        romano_wolf_counts(
            panel,
            phase="post_sample",
            hac_lags=2,
            min_months=1000,
            block_length=6,
            n_resamples=199,
            rng=np.random.default_rng(1),
            significance=0.05,
        )
    with pytest.raises(ValidationError, match="min_months"):
        romano_wolf_counts(
            panel,
            phase="in_sample",
            hac_lags=2,
            min_months=2,
            block_length=6,
            n_resamples=199,
            rng=np.random.default_rng(1),
            significance=0.05,
        )
    with pytest.raises(ValidationError, match="phase"):
        romano_wolf_counts(
            panel,
            phase="pre_sample",
            hac_lags=2,
            min_months=12,
            block_length=6,
            n_resamples=199,
            rng=np.random.default_rng(1),
            significance=0.05,
        )


# --------------------------------------------------------------------------- helpers
def _random_panel(
    rng: np.random.Generator, predictors: int = 6, signal: float = 0.0
) -> pd.DataFrame:
    specs = {
        f"P{i}": (1980 + i, 1990 + 2 * i, 1993 + 2 * i) for i in range(predictors)
    }  # fmt: skip
    common = rng.normal(0.0, 0.01, size=len(_months("1980-01-31", "2009-12-31")))

    def value(name: str, index: pd.DatetimeIndex, phases: pd.Series) -> np.ndarray:
        post_pub = (phases == "post_publication").to_numpy(dtype=float)
        own = rng.normal(0.0, 0.02, size=len(index))
        return 0.006 + signal - 0.003 * post_pub + common + own

    return _panel(specs, value)

"""Fama-MacBeth on unbalanced panels with lagged characteristics (design note 19.3).

Hand example of the note: five assets A-E, one characteristic x dated 0, 1, 2 and returns dated
1, 2, 3, lag 1.

- Period 1 (A, B, C, E): gamma (4/5, 13/10), R^2 169/175.
- Period 2 (A, B, C, D): gamma (-1/10, 7/5), R^2 49/50.
- Period 3 (A, B, C, D): gamma (-1, 17/10), R^2 289/295.
- Premia (-1/10, 22/15); FM variances 27/100 and 13/900.
- Pricing errors A 1/6 (3), B -4/15 (3), C -1/15 (3), D 3/20 (2), E 1/5 (1).
- Mean R^2 60409/61950.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from qrlab.core.errors import ValidationError
from qrlab.stats import (
    CharacteristicPremiaResult,
    characteristic_premia,
    cross_sectional_premia,
)

NAN = math.nan
DATES = pd.date_range("2020-01-31", periods=4, freq="ME")  # rows 0..3
# Row 0 holds x0 and no return; rows 1-3 hold R1-R3 and x1, x2 (x3 is never used with lag 1).
RETURNS = pd.DataFrame(
    {
        "A": [NAN, 2, 3, 1],
        "B": [NAN, 3, 1, 4],
        "C": [NAN, 5, 4, 2],
        "D": [NAN, 2, 0, 6],
        "E": [NAN, 1, NAN, NAN],
    },
    index=DATES,
    dtype=float,
)
X = pd.DataFrame(
    {
        "A": [1, 2, 1, 9],
        "B": [2, 1, 3, 9],
        "C": [3, 3, 2, 9],
        "D": [NAN, 0, 4, 9],
        "E": [0, 4, NAN, 9],
    },
    index=DATES,
    dtype=float,
)


def _example(**kwargs: object) -> CharacteristicPremiaResult:
    settings: dict[str, object] = {"lag": 1, "intercept": True, "hac_lags": 0, "min_assets": 3}
    settings.update(kwargs)
    return characteristic_premia(RETURNS, {"x": X}, **settings)  # type: ignore[arg-type]


def _panel(
    rng: np.random.Generator, *, periods: int, assets: int, premium: float, presence: float
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Return an unbalanced panel whose returns pay ``premium`` per unit of lagged z."""
    dates = pd.date_range("1990-01-31", periods=periods, freq="ME")
    z = rng.normal(0.0, 1.0, size=(periods, assets))
    returns = np.full((periods, assets), NAN)
    returns[1:] = 0.002 + premium * z[:-1] + rng.normal(0.0, 0.05, size=(periods - 1, assets))
    alive = rng.uniform(size=(periods, assets)) < presence
    columns = [f"a{i:02d}" for i in range(assets)]
    frame = pd.DataFrame(np.where(alive, returns, NAN), index=dates, columns=columns)
    exposures = pd.DataFrame(np.where(alive, z, NAN), index=dates, columns=columns)
    return frame, {"z": exposures}


# ------------------------------------------------------------------------- the hand example
def test_the_hand_example() -> None:
    result = _example()
    assert result.gammas.index.tolist() == list(DATES[1:])
    expected = [[4 / 5, 13 / 10], [-1 / 10, 7 / 5], [-1, 17 / 10]]
    assert result.gammas.to_numpy() == pytest.approx(np.array(expected), abs=1e-12)
    assert result.n_assets.tolist() == [4, 4, 4]
    table = result.table
    assert table.index.tolist() == ["const", "x"]
    assert table["premium"].tolist() == pytest.approx([-1 / 10, 22 / 15], abs=1e-12)
    errors = [math.sqrt(27 / 100), math.sqrt(13 / 900)]
    assert table["std_error"].tolist() == pytest.approx(errors, abs=1e-12)
    assert table["tvalue"].tolist() == pytest.approx([-0.192450089730, 12.203404316955], abs=1e-9)
    pvalues = [2 * sps.t.sf(abs(t), 2) for t in table["tvalue"]]
    assert table["pvalue"].tolist() == pytest.approx(pvalues, abs=1e-12)
    assert result.pricing_errors.to_dict() == pytest.approx(
        {"A": 1 / 6, "B": -4 / 15, "C": -1 / 15, "D": 3 / 20, "E": 1 / 5}, abs=1e-12
    )
    assert result.periods_per_asset.to_dict() == {"A": 3, "B": 3, "C": 3, "D": 2, "E": 1}
    assert result.r_squared.tolist() == pytest.approx([169 / 175, 49 / 50, 289 / 295], abs=1e-12)
    assert result.mean_r_squared == pytest.approx(60409 / 61950, abs=1e-12)
    assert result.skipped.empty
    assert (result.lag, result.hac_lags, result.intercept) == (1, 0, True)


# One more period for the tests that leave a period out: R4 on x3, and x4 never used.
LONG = pd.date_range("2020-01-31", periods=5, freq="ME")
LONG_RETURNS = pd.concat(
    [RETURNS, pd.DataFrame([[2.0, 2.0, 3.0, 5.0, NAN]], index=LONG[4:], columns=RETURNS.columns)]
)
LONG_X = pd.concat(
    [X.iloc[:3], pd.DataFrame([[1.0, 2.0, 0.0, 3.0, NAN], [9.0] * 5], index=LONG[3:],
                              columns=X.columns)]
)  # fmt: skip


def _long(x: pd.DataFrame = LONG_X, **kwargs: object) -> CharacteristicPremiaResult:
    settings: dict[str, object] = {"lag": 1, "intercept": True, "hac_lags": 0, "min_assets": 3}
    settings.update(kwargs)
    return characteristic_premia(LONG_RETURNS, {"x": x}, **settings)  # type: ignore[arg-type]


def test_a_characteristic_dated_after_the_return_never_enters() -> None:
    """Changing x at or after a return's date leaves every period unchanged (lag 1)."""
    base = _long()
    assert base.gammas.iloc[:3].to_numpy() == pytest.approx(_example().gammas.to_numpy())
    later = LONG_X.copy()
    later.iloc[4] = [-5.0, 7.0, 0.5, 2.0, 3.0]  # x4: after every return
    pd.testing.assert_frame_equal(_long(later).gammas, base.gammas)
    # With lag 2, R2 is the first return used, on x0: A, B and C (D has no x0, E no R2).
    shifted = _long(lag=2)
    assert shifted.gammas.index.tolist() == list(LONG[2:])
    assert shifted.n_assets.tolist() == [3, 4, 4]  # R3 on x1 and R4 on x2: A to D


def test_too_few_assets_skip_a_period_and_list_it() -> None:
    stricter = characteristic_premia(
        LONG_RETURNS.assign(E=NAN), {"x": LONG_X}, lag=1, intercept=True, hac_lags=0,
        min_assets=4,
    )  # fmt: skip
    assert stricter.gammas.index.tolist() == list(LONG[2:])
    assert stricter.skipped.index.tolist() == [LONG[1]]
    assert "3 assets, fewer than min_assets 4" in stricter.skipped["reason"].iloc[0]
    with pytest.raises(ValidationError, match="no period has min_assets 5"):
        _example(min_assets=5)


# ---------------------------------------------------------------------------- cross-checks
def test_every_period_equals_statsmodels(rng: np.random.Generator) -> None:
    returns, chars = _panel(rng, periods=40, assets=30, premium=0.01, presence=0.7)
    other = pd.DataFrame(
        rng.normal(size=returns.shape), index=returns.index, columns=returns.columns
    )
    chars = {**chars, "w": other}
    result = characteristic_premia(returns, chars, lag=1, intercept=True, hac_lags=0, min_assets=5)
    for row, when in enumerate(returns.index[1:], start=1):
        y = returns.iloc[row]
        x = pd.DataFrame({k: v.iloc[row - 1] for k, v in chars.items()})
        keep = y.notna() & x.notna().all(axis=1)
        fit = sm.OLS(y[keep].to_numpy(), sm.add_constant(x[keep].to_numpy())).fit()
        assert result.gammas.loc[when].to_numpy() == pytest.approx(fit.params, abs=1e-12)
        assert result.r_squared.loc[when] == pytest.approx(fit.rsquared, abs=1e-12)
        assert result.n_assets.loc[when] == int(keep.sum())


@pytest.mark.parametrize(("intercept", "lags"), [(True, 0), (True, 3), (False, 2)])
def test_a_balanced_panel_with_fixed_exposures_equals_13_2(
    rng: np.random.Generator, intercept: bool, lags: int
) -> None:
    dates = pd.date_range("2000-01-31", periods=61, freq="ME")
    exposures = pd.DataFrame(rng.normal(size=(12, 2)), columns=["u", "v"],
                             index=[f"p{i}" for i in range(12)])  # fmt: skip
    returns = pd.DataFrame(rng.normal(0.01, 0.05, (61, 12)), index=dates, columns=exposures.index)
    chars = {c: pd.DataFrame(np.tile(exposures[c].to_numpy(), (61, 1)), index=dates,
                             columns=exposures.index) for c in ("u", "v")}  # fmt: skip
    got = characteristic_premia(
        returns, chars, lag=1, intercept=intercept, hac_lags=lags, min_assets=5
    )
    expected = cross_sectional_premia(
        returns.iloc[1:], exposures, intercept=intercept, hac_lags=lags
    )
    np.testing.assert_allclose(got.table.to_numpy(), expected.table.to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(
        got.pricing_errors.to_numpy(), expected.pricing_errors.to_numpy(), atol=1e-15
    )


def test_a_known_premium_is_recovered_on_an_unbalanced_panel(rng: np.random.Generator) -> None:
    """400 seeded panels with random entry and exit: unbiased, 95 % coverage in [93, 97] %."""
    truth, draws = 0.01, 400
    estimates, covered = [], 0
    for _ in range(draws):
        returns, chars = _panel(rng, periods=120, assets=40, premium=truth, presence=0.6)
        row = characteristic_premia(
            returns, chars, lag=1, intercept=True, hac_lags=0, min_assets=10
        ).table.loc["z"]
        estimates.append(row["premium"])
        half = sps.t.ppf(0.975, 118) * row["std_error"]
        covered += abs(row["premium"] - truth) <= half
    mean = float(np.mean(estimates))
    assert abs(mean - truth) < 3 * float(np.std(estimates)) / math.sqrt(draws)
    assert 0.93 <= covered / draws <= 0.97


# ------------------------------------------------------------------------------ refusals
def test_a_gap_inside_the_kept_periods_is_refused_with_lags_only(rng: np.random.Generator) -> None:
    returns, chars = _panel(rng, periods=30, assets=12, premium=0.01, presence=1.0)
    returns.iloc[10, 3:] = NAN  # 3 assets in row 10: below min_assets
    kept = characteristic_premia(returns, chars, lag=1, intercept=True, hac_lags=0, min_assets=5)
    assert kept.skipped.index.tolist() == [returns.index[10]]
    with pytest.raises(ValidationError, match="skipped period inside"):
        characteristic_premia(returns, chars, lag=1, intercept=True, hac_lags=2, min_assets=5)
    # A short period at the start is a trim, not a gap: fine with lags.
    returns.iloc[10, 3:] = returns.iloc[11, 3:]
    returns.iloc[1, 3:] = NAN
    trimmed = characteristic_premia(returns, chars, lag=1, intercept=True, hac_lags=2,
                                    min_assets=5)  # fmt: skip
    assert trimmed.skipped.index.tolist() == [returns.index[1]]


def test_collinear_characteristics_skip_the_period(rng: np.random.Generator) -> None:
    returns, chars = _panel(rng, periods=30, assets=12, premium=0.01, presence=1.0)
    chars["z"].iloc[5] = 2.0  # equal for every asset: the next period has no slope
    result = characteristic_premia(returns, chars, lag=1, intercept=True, hac_lags=0,
                                   min_assets=5)  # fmt: skip
    assert result.skipped.index.tolist() == [returns.index[6]]
    assert "collinear" in result.skipped["reason"].iloc[0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"lag": 0}, "lag must be an int >= 1"),
        ({"lag": 1.0}, "lag must be an int >= 1"),
        ({"min_assets": 2}, "min_assets must be above the 2 coefficients"),
        ({"hac_lags": -1}, "hac_lags must be an int >= 0"),
        ({"intercept": "yes"}, "intercept must be a bool"),
    ],
)
def test_bad_settings_are_refused(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _example(**kwargs)


def test_bad_inputs_are_refused() -> None:
    settings = {"lag": 1, "intercept": True, "hac_lags": 0, "min_assets": 3}
    with pytest.raises(ValidationError, match="at least one characteristic"):
        characteristic_premia(RETURNS, {}, **settings)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="same index and columns"):
        characteristic_premia(RETURNS, {"x": X.iloc[:, :4]}, **settings)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="same index and columns"):
        characteristic_premia(RETURNS, {"x": X.iloc[1:]}, **settings)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="clashes with the intercept"):
        characteristic_premia(RETURNS, {"const": X}, **settings)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="fewer than 3 periods"):
        characteristic_premia(RETURNS.iloc[:3], {"x": X.iloc[:3]}, **settings)  # type: ignore[arg-type]
    unsorted = RETURNS.iloc[::-1]
    with pytest.raises(ValidationError):
        characteristic_premia(unsorted, {"x": X.iloc[::-1]}, **settings)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="infinite"):
        characteristic_premia(RETURNS, {"x": X.replace(9.0, math.inf)}, **settings)  # type: ignore[arg-type]

"""Kinds risk_report, scenario_analysis and optimisation: hand-checked cases and the examples."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.workspace import config_template
from qrlab.risk import (
    GarchSpec,
    evt_var_es,
    filtered_evt,
    fit_garch,
    garch_evt,
    garch_filtered_historical,
    garch_var_es,
)
from qrlab.risk.copula import (
    empirical_joint_crash,
    fit_copula,
    kendall_tau,
    pseudo_observations,
)
from qrlab.risk.dcc import fit_dcc
from qrlab.risk.regimes import fit_regimes

ROOT = Path(__file__).parents[3]
FORMAT = (
    'returns_format = { date_column = "date", date_format = "%Y-%m-%d", delimiter = ",", '
    'decimal_separator = "." }\nreturns_price_type = "total_return"'
)


def _returns(tmp: Path, columns: dict[str, list[float]]) -> Path:
    n = len(next(iter(columns.values())))
    frame = pd.DataFrame(columns, index=pd.date_range("2020-01-31", periods=n, freq="ME"))
    frame.index.name = "date"
    path = tmp / "returns.csv"
    frame.to_csv(path)
    return path


def _config(tmp: Path, kind: str, inputs: dict[str, Path], parameters: str, name: str) -> Path:
    lines = "\n".join(f'{k} = "{v.as_posix()}"' for k, v in inputs.items())
    text = (
        f'[experiment]\nname = "{name}"\nkind = "{kind}"\nhypothesis = "descriptive"\n\n'
        f"[inputs]\n{lines}\n\n[parameters]\n{parameters}\n\n"
        f'[output]\ndirectory = "{(tmp / "out" / name).as_posix()}"\n'
    )
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _record(result_dir: Path) -> dict[str, object]:
    return json.loads((result_dir / "record.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------------- risk_report
RISK = f"""confidence = 0.95
periods_per_year = 12
{FORMAT}
weights = {{ a = 0.5, b = 0.5 }}
covariance = {{ estimator = "sample" }}
filtered = {{ decay = 0.9, warmup = 10 }}
backtest = {{ window = 20, model = "normal" }}"""


def test_risk_contributions_by_hand(tmp_path: Path) -> None:
    # b moves exactly twice as much as a: perfectly correlated, sigma_b = 2 sigma_a.
    # 50/50 weights: vol = 0.5 sigma_a + 0.5 sigma_b, so a contributes 1/3 and b 2/3.
    a = [0.01 if i % 2 == 0 else -0.01 for i in range(40)]
    path = _returns(tmp_path, {"a": a, "b": [2 * x for x in a]})
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, RISK, "risk"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    contributions = pd.read_csv(result.output_dir / "contributions.csv", index_col="asset")
    assert contributions["volatility_share"].to_numpy() == pytest.approx([1 / 3, 2 / 3])
    sigma_a = math.sqrt(40 * 0.0001 / 39)
    vol = 0.5 * sigma_a + 0.5 * 2 * sigma_a
    scalars = result.record["scalars"]
    assert scalars["volatility_annual"]["value"] == pytest.approx(vol * math.sqrt(12))
    assert scalars["volatility_annual"]["tag"] == "descriptive"
    assert scalars["kupiec_pvalue"]["tag"] == "out_of_sample"
    var_es = pd.read_csv(result.output_dir / "var_es.csv", index_col="method")
    assert list(var_es.index) == ["historical", "normal", "cornish_fisher", "filtered_historical"]
    assert list(var_es.columns) == ["var", "es", "note"]  # no EVT columns without [evt]
    assert not (result.output_dir / "evt_tail.csv").exists()
    # +-1.5 % returns have excess kurtosis -2: Cornish-Fisher is not a quantile, left empty.
    assert var_es["var"].isna()["cornish_fisher"]
    assert "not a quantile" in str(var_es.loc["cornish_fisher", "note"])
    # Portfolio returns are +-1.5 %: the historical 95 % VaR is a 1.5 % loss.
    assert var_es.loc["historical", "var"] == pytest.approx(0.015)
    path_table = pd.read_csv(result.output_dir / "var_backtest.csv", index_col=0)
    assert len(path_table) == 40 - 20
    assert scalars["backtest_exceedances"]["value"] == float(path_table["exceedance"].sum())


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("confidence = 0.95", "confidence = 0.4", "confidence must be in"),
        ('model = "normal"', 'model = "garch"', "model"),
        ("weights = { a = 0.5, b = 0.5 }", "weights = {}", "non-empty table"),
        ('estimator = "sample"', 'estimator = "ewma"', "missing"),
        ('estimator = "sample"', 'estimator = "magic"', "estimator"),
        ('covariance = { estimator = "sample" }', 'covariance = "sample"', "covariance must be a"),
    ],
)
def test_risk_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "b": [0.02, -0.02] * 20})
    config = _config(tmp_path, "risk_report", {"returns": path}, RISK.replace(old, new), "bad")
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


def test_risk_weights_must_match_the_assets(tmp_path: Path) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "c": [0.02, -0.02] * 20})
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, RISK, "mismatch"),
        kinds=KINDS,
        overwrite=False,
    )
    assert not result.succeeded
    assert "must cover exactly the assets" in str(result.record["error"])


def test_risk_with_ewma_and_other_backtest_models(tmp_path: Path, rng: np.random.Generator) -> None:
    returns = {"a": list(rng.standard_t(4, 80) * 0.03), "b": list(rng.normal(0.002, 0.02, 80))}
    path = _returns(tmp_path, returns)
    params = RISK.replace('estimator = "sample"', 'estimator = "ewma", decay = 0.94, demean = true')
    params = params.replace('model = "normal"', 'model = "historical"')
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, params, "hist"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    var_es = pd.read_csv(result.output_dir / "var_es.csv", index_col="method")
    assert var_es["var"].notna().all()  # fat tails: Cornish-Fisher is defined here
    # A Cornish-Fisher backtest stops with the library's reason when a window is not valid.
    flat = _returns(tmp_path, {"a": [0.01, -0.01] * 30, "b": [0.02, -0.02] * 30})
    params = params.replace('model = "historical"', 'model = "cornish_fisher"')
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": flat}, params, "cf"),
        kinds=KINDS,
        overwrite=False,
    )
    assert not result.succeeded
    assert "not a quantile" in str(result.record["error"])


# ------------------------------------------------------------------------- risk_report: EVT
EVT = "evt = { threshold_quantile = 0.9, min_exceedances = 50 }"


def _fat_tails(tmp: Path, rng: np.random.Generator, n: int = 600) -> tuple[Path, pd.Series]:
    """Two assets with Student-t(4) returns; the 50/50 portfolio as the kind computes it."""
    a, b = rng.standard_t(4, n) * 0.01, rng.standard_t(4, n) * 0.02
    path = _returns(tmp, {"a": list(a), "b": list(b)})
    returns = pd.read_csv(path, index_col="date", parse_dates=True)
    return path, (returns["a"] * 0.5 + returns["b"] * 0.5).rename("portfolio")


def test_risk_evt_rows_and_tables(tmp_path: Path, rng: np.random.Generator) -> None:
    path, portfolio = _fat_tails(tmp_path, rng)
    params = RISK.replace("confidence = 0.95", "confidence = 0.99").replace(
        'window = 20, model = "normal"', 'window = 500, model = "evt"'
    )
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{params}\n{EVT}", "evt"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    var_es = pd.read_csv(out / "var_es.csv", index_col="method")
    assert list(var_es.columns) == ["var", "es", "se_var", "se_es", "note"]
    assert list(var_es.index)[-2:] == ["evt", "evt_filtered"]
    assert var_es["se_var"].isna()["historical"]  # only the tail fits have standard errors
    # The rows are the library's results on the portfolio's returns, unchanged.
    settings = {"confidence": 0.99, "threshold_quantile": 0.9, "min_exceedances": 50}
    plain = evt_var_es(portfolio, **settings)  # type: ignore[arg-type]
    assert var_es.loc["evt", ["var", "es", "se_var", "se_es"]].to_numpy().tolist() == pytest.approx(
        [plain.var, plain.es, plain.se_var, plain.se_es]
    )
    conditional = filtered_evt(portfolio, decay=0.9, warmup=10, **settings)  # type: ignore[arg-type]
    assert var_es.loc["evt_filtered", "var"] == pytest.approx(conditional.var)
    tail = pd.read_csv(out / "evt_tail.csv", index_col="method")
    assert tail.loc["evt", "exceedances"] == 60  # floor(600 * 0.1)
    assert tail.loc["evt", "xi"] == pytest.approx(plain.tail.fit.xi)
    assert math.isnan(float(tail.loc["evt", "next_volatility"]))  # type: ignore[arg-type]
    # The filtered fit is shown in return units: standardised threshold and scale times the
    # next period's volatility, which is how its VaR is built.
    vol = conditional.next_volatility
    assert vol is not None
    assert tail.loc["evt_filtered", "next_volatility"] == pytest.approx(vol)
    assert tail.loc["evt_filtered", "threshold"] == pytest.approx(conditional.tail.threshold * vol)
    assert tail.loc["evt_filtered", "beta"] == pytest.approx(conditional.tail.fit.beta * vol)
    assert tail.loc["evt_filtered", "exceedances"] == 59  # floor(590 * 0.1) after the warm-up
    stability = pd.read_csv(out / "evt_stability.csv", index_col="threshold_quantile")
    assert stability.index.tolist() == pytest.approx([0.80 + 0.01 * i for i in range(19)])
    assert stability["var"][0.9] == pytest.approx(plain.var)
    assert "need 50" in str(stability["note"][0.98])  # 12 exceedances: refused, reported
    excess = pd.read_csv(out / "evt_mean_excess.csv", index_col="threshold_quantile")
    assert excess["exceedances"][0.9] == 60
    # The backtest's first forecast is the EVT VaR of the 500 returns before it.
    backtest = pd.read_csv(out / "var_backtest.csv", index_col=0)
    assert len(backtest) == 100
    first = evt_var_es(portfolio.iloc[:500], **settings)  # type: ignore[arg-type]
    assert backtest["var"].iloc[0] == pytest.approx(first.var)
    assert "Extreme value theory extrapolates" in str(result.record["notice"])


def test_risk_evt_refusals_are_reported(tmp_path: Path, rng: np.random.Generator) -> None:
    # 100 returns: 10 exceedances above the 90 % quantile, fewer than the 50 asked for.
    path, _ = _fat_tails(tmp_path, rng, n=100)
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{EVT}", "few"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    var_es = pd.read_csv(result.output_dir / "var_es.csv", index_col="method")
    assert var_es.loc[["evt", "evt_filtered"], "var"].isna().all()
    assert "10 exceedances above the 0.9 quantile of 100 losses; need 50" in str(
        var_es.loc["evt", "note"]
    )
    tail = pd.read_csv(result.output_dir / "evt_tail.csv")
    assert tail.empty  # no fit to show


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (EVT, "", "backtest model 'evt' needs \\[parameters.evt\\]"),
        ("confidence = 0.95", "confidence = 0.9", "must be above evt.threshold_quantile"),
        ("window = 500", "window = 400", "gives 40 exceedances per forecast with model 'evt'"),
        ("0.9, min", "0.7, min", "between 0.8 and 0.99"),
        ("min_exceedances = 50", "min_exceedances = 10", "min_exceedances"),
        (", min_exceedances = 50", "", "missing"),
    ],
)
def test_risk_evt_parameters_are_validated(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "b": [0.02, -0.02] * 20})
    params = RISK.replace('window = 20, model = "normal"', 'window = 500, model = "evt"')
    params = f"{params}\n{EVT}".replace(old, new)
    config = _config(tmp_path, "risk_report", {"returns": path}, params, "bad")
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


def test_risk_evt_filtered_window_counts_after_the_warmup(tmp_path: Path) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "b": [0.02, -0.02] * 20})
    # 500 returns less a warm-up of 10 leave 490: 49 exceedances, one short of 50.
    params = RISK.replace('window = 20, model = "normal"', 'window = 500, model = "evt_filtered"')
    config = _config(tmp_path, "risk_report", {"returns": path}, f"{params}\n{EVT}", "bad")
    with pytest.raises(ValidationError, match="gives 49 exceedances"):
        validate_experiment(config, kinds=KINDS)


# ----------------------------------------------------------------------- risk_report: GARCH
GARCH = (
    'garch = { model = "garch", distribution = "normal", mean = "constant", '
    "diagnostic_lags = 5, refit_every = 50, dcc = false }"
)


def _clustered(tmp: Path, rng: np.random.Generator, n: int = 600) -> tuple[Path, pd.Series]:
    """Two assets driven by one GARCH(1,1) shock; the 50/50 portfolio as the kind computes it."""
    shock, variance = np.empty(n), 1e-4
    z = rng.standard_normal(n)
    for t in range(n):
        shock[t] = math.sqrt(variance) * z[t]
        variance = 4e-6 + 0.12 * shock[t] ** 2 + 0.84 * variance
    a, b = 0.0005 + shock, 0.0002 + 0.5 * shock + rng.normal(0.0, 0.003, n)
    path = _returns(tmp, {"a": list(a), "b": list(b)})
    returns = pd.read_csv(path, index_col="date", parse_dates=True)
    return path, (returns["a"] * 0.5 + returns["b"] * 0.5).rename("portfolio")


def test_risk_garch_rows_and_tables(tmp_path: Path, rng: np.random.Generator) -> None:
    path, portfolio = _clustered(tmp_path, rng)
    params = RISK.replace("confidence = 0.95", "confidence = 0.99").replace(
        'window = 20, model = "normal"', 'window = 300, model = "garch"'
    )
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{params}\n{GARCH}", "garch"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    var_es = pd.read_csv(out / "var_es.csv", index_col="method")
    assert list(var_es.columns) == ["var", "es", "se_var", "se_es", "note"]
    assert list(var_es.index)[-2:] == ["garch", "garch_filtered_historical"]  # no EVT asked
    fit = fit_garch(portfolio, GarchSpec("garch", "normal", "constant"))
    assert var_es.loc["garch", ["var", "es"]].to_numpy().tolist() == pytest.approx(
        list(garch_var_es(fit, confidence=0.99))
    )
    assert var_es.loc["garch_filtered_historical", "var"] == pytest.approx(
        garch_filtered_historical(fit, confidence=0.99)[0]
    )
    table = pd.read_csv(out / "garch_fit.csv", index_col="series")
    assert list(table.index) == ["portfolio"]
    assert table.loc["portfolio", "alpha"] == pytest.approx(fit.params["alpha"])
    assert table.loc["portfolio", "se_beta"] == pytest.approx(fit.std_errors["beta"])
    assert "gamma" not in table.columns  # GARCH, not GJR
    assert "nu" not in table.columns  # normal innovations
    annual = math.sqrt(12)
    assert table.loc["portfolio", "long_run_volatility_annual"] == pytest.approx(
        fit.long_run_volatility * annual
    )
    assert table.loc["portfolio", "observations"] == 600
    diagnostics = pd.read_csv(out / "garch_diagnostics.csv", index_col="series")
    assert diagnostics["lags"].unique().tolist() == [5]
    assert len(diagnostics) == 6
    volatility = pd.read_csv(out / "garch_volatility.csv", index_col="date")
    assert volatility["volatility_annual"].to_numpy() == pytest.approx(
        fit.volatility.to_numpy() * annual
    )
    scalars = result.record["scalars"]
    assert scalars["garch_next_volatility_annual"]["value"] == pytest.approx(
        fit.next_volatility * annual
    )
    # The backtest's first forecast is the GARCH VaR fitted on the 300 returns before it.
    backtest = pd.read_csv(out / "var_backtest.csv", index_col=0)
    first = fit_garch(portfolio.iloc[:300], GarchSpec("garch", "normal", "constant"))
    assert backtest["var"].iloc[0] == pytest.approx(garch_var_es(first, confidence=0.99)[0])
    assert "GARCH volatility is estimated" in str(result.record["notice"])


def test_risk_garch_with_evt(tmp_path: Path, rng: np.random.Generator) -> None:
    path, portfolio = _clustered(tmp_path, rng)
    params = RISK.replace("confidence = 0.95", "confidence = 0.99").replace(
        'window = 20, model = "normal"', 'window = 500, model = "evt_garch"'
    )
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{params}\n{EVT}\n{GARCH}", "both"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    var_es = pd.read_csv(result.output_dir / "var_es.csv", index_col="method")
    assert list(var_es.index)[-5:] == [
        "evt", "evt_filtered", "garch", "garch_filtered_historical", "evt_garch"
    ]  # fmt: skip
    fit = fit_garch(portfolio, GarchSpec("garch", "normal", "constant"))
    tail = garch_evt(fit, confidence=0.99, threshold_quantile=0.9, min_exceedances=50)
    assert var_es.loc["evt_garch", ["var", "es", "se_var"]].to_numpy().tolist() == pytest.approx(
        [tail.var, tail.es, tail.se_var]
    )
    assert len(pd.read_csv(result.output_dir / "var_backtest.csv")) == 100


def test_risk_evt_garch_refused_while_garch_fits(tmp_path: Path, rng: np.random.Generator) -> None:
    # 300 returns: enough for GARCH (250), but 30 exceedances above 90 %, fewer than 50.
    path, _ = _clustered(tmp_path, rng, n=300)
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{EVT}\n{GARCH}", "mixed"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    var_es = pd.read_csv(result.output_dir / "var_es.csv", index_col="method")
    assert var_es.loc[["garch", "garch_filtered_historical"], "var"].notna().all()
    assert var_es["var"].isna()["evt_garch"]
    assert "30 exceedances above the 0.9 quantile of 300 losses; need 50" in str(
        var_es.loc["evt_garch", "note"]
    )


def test_risk_garch_refusals_are_reported(tmp_path: Path, rng: np.random.Generator) -> None:
    path, _ = _clustered(tmp_path, rng, n=100)  # fewer than a GARCH fit needs
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{GARCH}", "short"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    var_es = pd.read_csv(result.output_dir / "var_es.csv", index_col="method")
    assert var_es.loc[["garch", "garch_filtered_historical"], "var"].isna().all()
    assert "100 returns; a GARCH fit needs at least 250" in str(var_es.loc["garch", "note"])
    assert pd.read_csv(result.output_dir / "garch_fit.csv").empty
    assert "garch_next_volatility_annual" not in result.record["scalars"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (GARCH, "", "backtest model 'garch' needs \\[parameters.garch\\]"),
        (
            'window = 300, model = "garch"',
            'window = 300, model = "evt_garch"',
            "'evt_garch' needs \\[parameters.evt\\] too",
        ),
        ("window = 300", "window = 200", "too short for a GARCH fit; it needs at least 250"),
        ('"garch", distribution', '"egarch", distribution', "model"),
        ("diagnostic_lags = 5, ", "", "missing"),
        ("refit_every = 50", "refit_every = 0", "refit_every"),
        (", dcc = false", "", "missing \\['dcc'\\]"),
        ("dcc = false", "dcc = 1", "dcc"),
    ],
)
def test_risk_garch_parameters_are_validated(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "b": [0.02, -0.02] * 20})
    params = RISK.replace('window = 20, model = "normal"', 'window = 300, model = "garch"')
    params = f"{params}\n{GARCH}".replace(old, new)
    config = _config(tmp_path, "risk_report", {"returns": path}, params, "bad")
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


def test_risk_evt_garch_window_needs_the_exceedances(tmp_path: Path) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "b": [0.02, -0.02] * 20})
    # 300 returns above the 90 % quantile: 30 exceedances, fewer than 50.
    params = RISK.replace('window = 20, model = "normal"', 'window = 300, model = "evt_garch"')
    config = _config(tmp_path, "risk_report", {"returns": path}, f"{params}\n{EVT}\n{GARCH}", "w")
    with pytest.raises(ValidationError, match="gives 30 exceedances per forecast"):
        validate_experiment(config, kinds=KINDS)


# --------------------------------------------------------------------------------- optimisation
def _optimisation(method: str, bounds: str = "{ min = 0.0, max = 1.0 }") -> str:
    return f"""periods_per_year = 12
{FORMAT}
method = {method}
covariance = {{ estimator = "sample" }}
bounds = {bounds}"""


def test_minimum_variance_by_hand(tmp_path: Path) -> None:
    # Uncorrelated, zero-mean returns with variances in ratio 1:4: w is proportional to 1/var,
    # so (0.8, 0.2).
    a = [0.1, -0.1, 0.1, -0.1] * 6
    b = [0.2, 0.2, -0.2, -0.2] * 6
    path = _returns(tmp_path, {"a": a, "b": b})
    result = run_experiment(
        _config(
            tmp_path,
            "optimisation",
            {"returns": path},
            _optimisation('{ name = "minimum_variance" }'),
            "minvar",
        ),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    weights = pd.read_csv(result.output_dir / "weights.csv", index_col="asset")["weight"]
    assert weights.to_numpy() == pytest.approx([0.8, 0.2], abs=1e-6)
    assert result.record["outputs"]["weights.csv"]["tag"] == "in_sample"


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ('{ name = "equal_weights" }', [0.5, 0.5]),
        ('{ name = "risk_parity" }', [2 / 3, 1 / 3]),  # 1/sigma: sigma_b = 2 sigma_a
        ('{ name = "hrp" }', [0.8, 0.2]),  # two uncorrelated clusters: inverse variance
        ('{ name = "maximum_diversification" }', [2 / 3, 1 / 3]),
        ('{ name = "mean_variance", risk_aversion = 4.0 }', None),
        ('{ name = "maximum_sharpe", risk_free_per_period = 0.0 }', None),
    ],
)
def test_every_method_runs(tmp_path: Path, method: str, expected: list[float] | None) -> None:
    a = [0.11, -0.09, 0.11, -0.09] * 6
    b = [0.21, 0.21, -0.19, -0.19] * 6
    path = _returns(tmp_path, {"a": a, "b": b})
    result = run_experiment(
        _config(tmp_path, "optimisation", {"returns": path}, _optimisation(method), "m"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    weights = pd.read_csv(result.output_dir / "weights.csv", index_col="asset")["weight"]
    assert weights.sum() == pytest.approx(1.0)
    if expected is not None:
        assert weights.to_numpy() == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(
    ("method", "bounds", "message"),
    [
        ('{ name = "magic" }', "{ min = 0.0, max = 1.0 }", "name"),
        ('{ name = "mean_variance" }', "{ min = 0.0, max = 1.0 }", "missing"),
        ('{ name = "equal_weights" }', "{ min = 0.5, max = 0.4 }", "min <= max"),
        ('"x"', "{ min = 0.0, max = 1.0 }", "method must be a table"),
    ],
)
def test_optimisation_parameters_are_validated(
    tmp_path: Path, method: str, bounds: str, message: str
) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 5, "b": [0.02, -0.02] * 5})
    config = _config(
        tmp_path, "optimisation", {"returns": path}, _optimisation(method, bounds), "x"
    )
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


# ---------------------------------------------------------------------------- scenario_analysis
SCENARIOS = """[equity_minus_30]
kind = "hypothetical"
description = "Equity -30 %"
factors = { "Mkt-RF" = -0.30 }
positions = {}
currencies = {}

[usd_minus_10]
kind = "hypothetical"
description = "USD -10 %"
factors = {}
positions = {}
currencies = { USD = -0.10 }

[replay]
kind = "historical"
description = "Two months"
start = 2020-01-31
end = 2020-03-31
"""

SCENARIO_PARAMS = (
    'as_of = 2026-10-30\nvalue = 100000\ncurrency = "EUR"\nposition_returns_currency = "EUR"\n'
    + FORMAT.replace("returns_format", "csv_format").replace(
        "returns_price_type", "position_returns_price_type"
    )
)


def _stress_files(tmp: Path) -> dict[str, Path]:
    files = {
        "holdings": "holding,type,weight,currency\nIE0000000012,position,0.6,EUR\n"
        "US0000000002,position,0.3,USD\nEUR,cash,0.1,EUR\n",
        "betas": "holding,Mkt-RF\nIE0000000012,1.0\nUS0000000002,0.5\n",
        "position_returns": "date,IE0000000012\n2020-01-31,0.0\n2020-02-29,0.1\n2020-03-31,-0.2\n",
        "factors": "date,Mkt-RF\n2020-01-31,0.0\n2020-02-29,0.05\n2020-03-31,-0.1\n",
        "fx": "date,USD\n2020-01-31,0.0\n2020-02-29,0.0\n2020-03-31,0.02\n",
    }
    paths = {}
    for name, text in files.items():
        paths[name] = tmp / f"{name}.csv"
        paths[name].write_text(text, encoding="utf-8")
    paths["scenarios"] = tmp / "scenarios.toml"
    paths["scenarios"].write_text(SCENARIOS, encoding="utf-8")
    return paths


def test_scenarios_by_hand(tmp_path: Path) -> None:
    paths = _stress_files(tmp_path)
    result = run_experiment(
        _config(tmp_path, "scenario_analysis", paths, SCENARIO_PARAMS, "stress"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    summary = pd.read_csv(result.output_dir / "scenarios.csv", index_col="scenario")
    # Equity -30 %: 0.6 x (1.0 x -30 %) + 0.3 x (0.5 x -30 %) = -22.5 %, -22,500 EUR.
    assert summary.loc["equity_minus_30", "portfolio_return"] == pytest.approx(-0.225)
    assert summary.loc["equity_minus_30", "pnl"] == pytest.approx(-22500.0)
    # USD -10 % hits only the USD position: 0.3 x -10 % = -3 %.
    assert summary.loc["usd_minus_10", "portfolio_return"] == pytest.approx(-0.03)
    # Replay: IE own series 1.1 x 0.8 - 1 = -12 %; US by proxy 0.5 x (5 %, -10 %) compounded
    # = 1.025 x 0.95 - 1 = -2.625 %, then USD 1.0 x 1.02 - 1 = 2 %: (0.97375 x 1.02) - 1.
    us = (1.025 * 0.95) * 1.02 - 1
    assert summary.loc["replay", "portfolio_return"] == pytest.approx(0.6 * -0.12 + 0.3 * us)
    positions = pd.read_csv(result.output_dir / "positions.csv")
    methods = positions[positions["scenario"] == "replay"].set_index("holding")["method"]
    assert methods.to_dict() == {
        "IE0000000012": "direct",
        "US0000000002": "proxy",
        "cash EUR": "cash",
    }


def test_scenarios_without_optional_inputs(tmp_path: Path) -> None:
    paths = _stress_files(tmp_path)
    required = {k: paths[k] for k in ("holdings", "scenarios")}
    scenarios = SCENARIOS.split("[replay]")[0].replace('{ "Mkt-RF" = -0.30 }', "{}")
    paths["scenarios"].write_text(scenarios, encoding="utf-8")
    result = run_experiment(
        _config(tmp_path, "scenario_analysis", required, SCENARIO_PARAMS, "bare"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    summary = pd.read_csv(result.output_dir / "scenarios.csv", index_col="scenario")
    assert summary.loc["usd_minus_10", "portfolio_return"] == pytest.approx(-0.03)


@pytest.mark.parametrize(
    ("holdings", "message"),
    [
        ("holding,type,weight\nIE0000000012,position,1.0\n", "lacks columns"),
        ("holding,type,weight,currency\nIE0000000012,bond,1.0,EUR\n", "type must be"),
        (
            "holding,type,weight,currency\nIE0000000012,position,0.5,EUR\n"
            "IE0000000012,position,0.5,EUR\n",
            "listed twice",
        ),
    ],
)
def test_holdings_are_validated(tmp_path: Path, holdings: str, message: str) -> None:
    paths = _stress_files(tmp_path)
    paths["holdings"].write_text(holdings, encoding="utf-8")
    result = run_experiment(
        _config(tmp_path, "scenario_analysis", paths, SCENARIO_PARAMS, "h"),
        kinds=KINDS,
        overwrite=False,
    )
    assert not result.succeeded
    assert message in str(result.record["error"])


def test_betas_need_a_holding_column(tmp_path: Path) -> None:
    paths = _stress_files(tmp_path)
    paths["betas"].write_text("isin,Mkt-RF\nIE0000000012,1.0\n", encoding="utf-8")
    result = run_experiment(
        _config(tmp_path, "scenario_analysis", paths, SCENARIO_PARAMS, "b"),
        kinds=KINDS,
        overwrite=False,
    )
    assert not result.succeeded
    assert "'holding' column" in str(result.record["error"])


def test_unknown_and_optional_inputs(tmp_path: Path) -> None:
    paths = _stress_files(tmp_path)
    paths["typo"] = paths["fx"]
    config = _config(tmp_path, "scenario_analysis", paths, SCENARIO_PARAMS, "u")
    with pytest.raises(ValidationError, match=r"unknown \['typo'\]"):
        validate_experiment(config, kinds=KINDS)
    template = config_template(KINDS["scenario_analysis"])
    assert '# fx = "../data/FILL-IN"  # optional' in template
    bad = _config(
        tmp_path,
        "scenario_analysis",
        _stress_files(tmp_path),
        SCENARIO_PARAMS.replace("value = 100000", "value = 0"),
        "v",
    )
    with pytest.raises(ValidationError, match="value must be positive"):
        validate_experiment(bad, kinds=KINDS)


# ------------------------------------------------------------------------------ the examples
@pytest.mark.parametrize(
    "name",
    [
        "example_risk_report.toml",
        "example_risk_report_es.toml",
        "example_risk_report_evt.toml",
        "example_risk_report_garch.toml",
        "example_risk_report_copula.toml",
        "example_risk_report_regimes.toml",
        "example_optimisation.toml",
        "example_scenarios.toml",
    ],
)
def test_examples_run(tmp_path: Path, name: str) -> None:
    text = (ROOT / "configs" / "experiments" / name).read_text(encoding="utf-8")
    text = text.replace('"../../', f'"{ROOT.as_posix()}/').replace(
        '"../', f'"{(ROOT / "configs").as_posix()}/'
    )
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + f'directory = "{(tmp_path / "out").as_posix()}"' + text[end + 1 :]
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assert _record(result.output_dir)["status"] == "success"


# ----------------------------------------------------------------------- risk_report: DCC
def test_risk_dcc_tables(tmp_path: Path, rng: np.random.Generator) -> None:
    path, _ = _clustered(tmp_path, rng)
    params = RISK.replace('window = 20, model = "normal"', 'window = 300, model = "garch"')
    garch = GARCH.replace("dcc = false", "dcc = true")
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{params}\n{garch}", "dcc"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    returns = pd.read_csv(path, index_col="date", parse_dates=True)
    fit = fit_dcc(returns, GarchSpec("garch", "normal", "constant"))
    table = pd.read_csv(out / "dcc_fit.csv", index_col="model")
    assert table.loc["dcc", "a"] == pytest.approx(fit.a)
    assert table.loc["dcc", "se_b"] == pytest.approx(fit.std_errors["b"])
    assert table.loc["dcc", "gain"] == pytest.approx(fit.gain)
    assert table.loc["dcc", "observations"] == 600
    pairs = pd.read_csv(out / "dcc_correlations.csv", index_col="date")
    assert list(pairs.columns) == ["a / b"]
    assert pairs["a / b"].to_numpy() == pytest.approx(fit.pair_correlations()["a / b"].to_numpy())
    forecast = pd.read_csv(out / "dcc_forecast.csv", index_col="asset")
    assert forecast.loc["a", "b"] == pytest.approx(fit.next_correlation.loc["a", "b"])
    garch_fit = pd.read_csv(out / "garch_fit.csv", index_col="series")
    assert list(garch_fit.index) == ["portfolio", "a", "b"]  # each asset's first step too
    assert garch_fit.loc["b", "beta"] == pytest.approx(fit.fits["b"].params["beta"])
    scalars = result.record["scalars"]
    expected = fit.portfolio_volatility({"a": 0.5, "b": 0.5}) * math.sqrt(12)
    assert scalars["dcc_next_volatility_annual"]["value"] == pytest.approx(expected)
    assert "standard errors of a and b ignore the first step" in str(result.record["notice"])


def test_risk_dcc_refusals_are_reported(tmp_path: Path, rng: np.random.Generator) -> None:
    path, _ = _clustered(tmp_path, rng, n=100)  # fewer than a fit needs
    garch = GARCH.replace("dcc = false", "dcc = true")
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{garch}", "short"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    table = pd.read_csv(result.output_dir / "dcc_fit.csv", index_col="model")
    assert "100 returns; a GARCH fit needs at least 250" in str(table.loc["dcc", "note"])
    assert pd.read_csv(result.output_dir / "dcc_correlations.csv").empty
    assert "dcc_next_volatility_annual" not in result.record["scalars"]
    garch_fit = pd.read_csv(result.output_dir / "garch_fit.csv")
    assert garch_fit.empty  # neither the portfolio nor the assets could be fitted


def test_risk_dcc_needs_two_assets(tmp_path: Path) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "b": [0.02, -0.02] * 20})
    params = RISK.replace("weights = { a = 0.5, b = 0.5 }", "weights = { a = 1.0 }")
    params = params.replace('window = 20, model = "normal"', 'window = 300, model = "garch"')
    garch = GARCH.replace("dcc = false", "dcc = true")
    config = _config(tmp_path, "risk_report", {"returns": path}, f"{params}\n{garch}", "one")
    with pytest.raises(ValidationError, match=r"garch.dcc needs at least two assets"):
        validate_experiment(config, kinds=KINDS)


# ----------------------------------------------------------------------- risk_report: copulas
def _cell(frame: pd.DataFrame, row: str, column: str) -> float:
    """One number of a table read back from its CSV."""
    return float(frame[column].astype(float).to_dict()[row])


COPULA = (
    'copula = { families = ["gaussian", "t", "clayton"], margins = "garch", tail_quantile = 0.05 }'
)


def test_risk_copula_tables(tmp_path: Path, rng: np.random.Generator) -> None:
    path, _ = _clustered(tmp_path, rng)
    params = f"{RISK}\n{GARCH}\n{COPULA}"
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, params, "copula"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    # The same steps by hand: each asset's GARCH residuals, their ranks, the three fits.
    returns = pd.read_csv(path, index_col="date", parse_dates=True)
    spec = GarchSpec("garch", "normal", "constant")
    residuals = pd.DataFrame({n: fit_garch(returns[n], spec).standardised for n in ("a", "b")})
    u = pseudo_observations(residuals)
    fits = {family: fit_copula(u, family) for family in ("gaussian", "t", "clayton")}
    table = pd.read_csv(out / "copula_fit.csv", index_col="family")
    assert list(table.index) == ["gaussian", "t", "clayton"]
    assert list(table.columns) == [
        "nu", "se_nu", "theta", "se_theta", "loglik", "aic", "parameters", "observations", "note"
    ]  # fmt: skip
    for family, fit in fits.items():
        assert table.loc[family, "loglik"] == pytest.approx(fit.loglik)
        assert table.loc[family, "aic"] == pytest.approx(fit.aic)
        assert table.loc[family, "observations"] == 600
    assert table.loc["t", "nu"] == pytest.approx(fits["t"].nu)
    assert table.loc["t", "se_nu"] == pytest.approx(fits["t"].std_errors["nu"])
    assert table.loc["clayton", "theta"] == pytest.approx(fits["clayton"].theta)
    assert table.loc["clayton", "parameters"] == 1
    assert math.isnan(_cell(table, "gaussian", "nu"))
    correlation = pd.read_csv(out / "copula_correlation.csv", index_col="pair")
    assert list(correlation.columns) == ["gaussian", "se_gaussian", "t"]
    assert correlation.loc["a / b", "gaussian"] == pytest.approx(fits["gaussian"].rho("a", "b"))
    assert correlation.loc["a / b", "se_gaussian"] == pytest.approx(
        fits["gaussian"].std_errors["a / b"]
    )
    assert correlation.loc["a / b", "t"] == pytest.approx(fits["t"].rho("a", "b"))
    tail = pd.read_csv(out / "copula_tail.csv", index_col="pair")
    count = empirical_joint_crash(u["a"].to_numpy(), u["b"].to_numpy(), 0.05)
    assert tail.loc["a / b", "kendall_tau"] == pytest.approx(kendall_tau(u).loc["a", "b"])
    assert tail.loc["a / b", "first_below"] == count.below == 30  # 5 % of 600
    assert tail.loc["a / b", "joint_events"] == count.events
    assert tail.loc["a / b", "joint_crash_counted"] == pytest.approx(count.probability)
    for family, fit in fits.items():
        assert tail.loc["a / b", f"joint_crash_{family}"] == pytest.approx(
            fit.joint_crash("a", "b", 0.05)
        )
        assert tail.loc["a / b", f"tail_dependence_{family}"] == pytest.approx(
            fit.tail_dependence("a", "b")
        )
    scalars = result.record["scalars"]
    assert scalars["copula_joint_crash_counted"]["value"] == pytest.approx(count.probability)
    assert scalars["copula_joint_crash_gaussian"]["value"] == pytest.approx(
        fits["gaussian"].joint_crash("a", "b", 0.05)
    )
    notice = str(result.record["notice"])
    assert "Copulas are fitted to ranks" in notice
    assert "fitted to raw returns" not in notice  # the GARCH residuals were ranked


def test_risk_copula_on_returns_without_garch(tmp_path: Path, rng: np.random.Generator) -> None:
    path, _ = _clustered(tmp_path, rng)
    copula = COPULA.replace('["gaussian", "t", "clayton"]', '["clayton"]').replace(
        '"garch"', '"returns"'
    )
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{copula}", "returns"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    returns = pd.read_csv(path, index_col="date", parse_dates=True)
    fit = fit_copula(pseudo_observations(returns), "clayton")
    table = pd.read_csv(out / "copula_fit.csv", index_col="family")
    assert list(table.index) == ["clayton"]
    assert table.loc["clayton", "theta"] == pytest.approx(fit.theta)
    assert not (out / "copula_correlation.csv").exists()  # no elliptical family asked
    tail = pd.read_csv(out / "copula_tail.csv", index_col="pair")
    assert list(tail.columns) == [
        "kendall_tau", "first_below", "joint_events", "joint_crash_counted",
        "joint_crash_clayton", "tail_dependence_clayton",
    ]  # fmt: skip
    scalars = result.record["scalars"]
    assert "copula_joint_crash_counted" in scalars
    assert "copula_joint_crash_gaussian" not in scalars  # no Gaussian asked
    assert "fitted to raw returns" in str(result.record["notice"])


def test_risk_copula_refusals_are_reported(tmp_path: Path, rng: np.random.Generator) -> None:
    # Too few returns for a GARCH margin: every family says why, and nothing else is written.
    path, _ = _clustered(tmp_path, rng, n=100)
    params = f"{RISK}\n{GARCH}\n{COPULA}"
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, params, "short"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    table = pd.read_csv(out / "copula_fit.csv", index_col="family")
    assert table["note"].str.contains("100 returns; a GARCH fit needs at least 250").all()
    assert table["loglik"].isna().all()
    assert pd.read_csv(out / "copula_tail.csv").empty
    assert pd.read_csv(out / "copula_correlation.csv").empty
    assert "copula_joint_crash_counted" not in result.record["scalars"]
    # Too few returns for a copula: each family says so; the counted crashes are still there.
    path, _ = _clustered(tmp_path, rng, n=50)
    copula = COPULA.replace('"garch"', '"returns"')
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{copula}", "few"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    table = pd.read_csv(result.output_dir / "copula_fit.csv", index_col="family")
    assert table["note"].str.contains("50 observations; a copula fit needs at least 60").all()
    tail = pd.read_csv(result.output_dir / "copula_tail.csv", index_col="pair")
    assert tail.loc["a / b", "first_below"] == 2  # 5 % of 50, rounded down
    assert tail[["joint_crash_gaussian", "joint_crash_t", "joint_crash_clayton"]].isna().all().all()
    assert "copula_joint_crash_gaussian" not in result.record["scalars"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('["gaussian", "t", "clayton"]', "[]", "families"),
        ('["gaussian", "t", "clayton"]', '"t"', "families"),
        ('["gaussian", "t", "clayton"]', '["t", "gumbel"]', "gumbel"),
        ('["gaussian", "t", "clayton"]', '["t", "t"]', "a family twice"),
        ('margins = "garch"', 'margins = "prices"', "margins"),
        ("tail_quantile = 0.05", "tail_quantile = 0.0", "tail_quantile"),
        ("tail_quantile = 0.05", "tail_quantile = 0.3", "tail_quantile"),
        (", tail_quantile = 0.05", "", "missing"),
    ],
)
def test_risk_copula_parameters_are_validated(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "b": [0.02, -0.02] * 20})
    params = f"{RISK}\n{GARCH}\n{COPULA}".replace(old, new)
    config = _config(tmp_path, "risk_report", {"returns": path}, params, "bad")
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


def test_risk_copula_needs_garch_for_garch_margins_and_two_assets(tmp_path: Path) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "b": [0.02, -0.02] * 20})
    config = _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{COPULA}", "nogarch")
    with pytest.raises(ValidationError, match=r'margins = "garch" needs \[parameters.garch\]'):
        validate_experiment(config, kinds=KINDS)
    one = RISK.replace("weights = { a = 0.5, b = 0.5 }", "weights = { a = 1.0 }")
    copula = COPULA.replace('"garch"', '"returns"')
    config = _config(tmp_path, "risk_report", {"returns": path}, f"{one}\n{copula}", "one")
    with pytest.raises(ValidationError, match="a copula needs at least two assets"):
        validate_experiment(config, kinds=KINDS)


def test_the_copula_example_against_the_truth(tmp_path: Path) -> None:
    # The example's generator gives the true residuals: equity_world's is the shared Student-t
    # shock z; equity_em's is (1.1 sigma z + 0.008 e) over its true volatility, with its own
    # Student-t noise e. Simulated over 300 000 days, the two equities are both in their worst
    # 5 % on about 51 % of the days one is (0.512 over 500 000 days by hand). The counted share
    # in the example's 3000 days is close; the t copula closes most of the Gaussian's gap.
    rng = np.random.default_rng(7)
    n, scale = 300_000, math.sqrt(2 / 4)
    z, e = rng.standard_t(4, n) * scale, rng.standard_t(4, n) * scale
    sigma2, v = np.empty(n), 2e-6 / (1 - 0.08 - 0.90)
    for t in range(n):
        sigma2[t] = v
        v = 2e-6 + 0.08 * v * z[t] ** 2 + 0.90 * v
    em = (1.1 * np.sqrt(sigma2) * z + 0.008 * e) / np.sqrt(1.21 * sigma2 + 0.008**2)
    truth_u = pseudo_observations(pd.DataFrame({"world": z, "em": em}))
    truth = empirical_joint_crash(truth_u["world"].to_numpy(), truth_u["em"].to_numpy(), 0.05)
    assert truth.probability == pytest.approx(0.512, abs=0.01)
    text = (ROOT / "configs" / "experiments" / "example_risk_report_copula.toml").read_text(
        encoding="utf-8"
    )
    text = text.replace('"../../', f'"{ROOT.as_posix()}/')
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + f'directory = "{(tmp_path / "out").as_posix()}"' + text[end + 1 :]
    config = tmp_path / "example.toml"
    config.write_text(text, encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    tail = pd.read_csv(result.output_dir / "copula_tail.csv", index_col="pair")
    pair = "equity_world / equity_em"
    counted = _cell(tail, pair, "joint_crash_counted")
    gaussian = _cell(tail, pair, "joint_crash_gaussian")
    assert counted == pytest.approx(truth.probability, abs=0.03)
    assert gaussian < truth.probability - 0.06  # the correlation misses it
    gap_t = truth.probability - _cell(tail, pair, "joint_crash_t")
    gap_gaussian = truth.probability - gaussian
    assert 0 < gap_t < 0.6 * gap_gaussian  # the t closes most of the gap, not all of it
    fit = pd.read_csv(result.output_dir / "copula_fit.csv", index_col="family")
    assert _cell(fit, "t", "aic") < _cell(fit, "gaussian", "aic") - 100
    note = str(fit.loc["clayton", "note"])
    assert "equity_world / bonds has a negative Kendall's tau" in note
    scalars = result.record["scalars"]
    assert scalars["copula_joint_crash_counted"]["value"] == pytest.approx(counted)


def test_risk_copula_with_an_asset_that_never_moves(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    # Regression: the t fit raised a LinAlgError and stopped the whole report.
    path = _returns(tmp_path, {"a": list(rng.normal(0.0, 0.01, 80)), "b": [0.0] * 80})
    copula = COPULA.replace('"garch"', '"returns"')
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{copula}", "still"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    table = pd.read_csv(result.output_dir / "copula_fit.csv", index_col="family")
    assert table["note"].str.contains("b does not move: all its ranks are tied").all()
    tail = pd.read_csv(result.output_dir / "copula_tail.csv", index_col="pair")
    assert math.isnan(_cell(tail, "a / b", "kendall_tau"))
    assert "copula_joint_crash_counted" not in result.record["scalars"]


def test_risk_copula_edges_of_the_report(tmp_path: Path, rng: np.random.Generator) -> None:
    # A GARCH margin that cannot be fitted, with Clayton alone: no correlation table at all.
    path, _ = _clustered(tmp_path, rng, n=100)
    only = COPULA.replace('["gaussian", "t", "clayton"]', '["clayton"]')
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{GARCH}\n{only}", "short"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    assert not (result.output_dir / "copula_correlation.csv").exists()
    assert pd.read_csv(result.output_dir / "copula_tail.csv").empty
    # A level so low that no period falls below it: nothing is counted, the model still speaks.
    path, _ = _clustered(tmp_path, rng)
    low = COPULA.replace('"garch"', '"returns"').replace("0.05", "0.001")
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{low}", "low"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    tail = pd.read_csv(result.output_dir / "copula_tail.csv", index_col="pair")
    assert _cell(tail, "a / b", "first_below") == 0  # 0.1 % of 600 is below one period
    assert math.isnan(_cell(tail, "a / b", "joint_crash_counted"))
    scalars = result.record["scalars"]
    assert "copula_joint_crash_counted" not in scalars
    assert "copula_joint_crash_gaussian" in scalars


# ----------------------------------------------------------------------- risk_report: regimes
REGIMES = 'regimes = { regimes = 2, starts = 2, series = "portfolio", seed = 7 }'


def test_risk_regime_tables(tmp_path: Path, rng: np.random.Generator) -> None:
    path, portfolio = _clustered(tmp_path, rng)
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{REGIMES}", "regimes"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    # The same fit by hand: the portfolio's log returns, the same seed.
    logs = pd.DataFrame({"portfolio": np.log1p(portfolio.to_numpy())}, index=portfolio.index)
    fit = fit_regimes(logs, regimes=2, starts=2, rng=np.random.default_rng(7))
    table = pd.read_csv(out / "regime_fit.csv", index_col="regime")
    assert list(table.index) == ["regime 1", "regime 2"]
    assert _cell(table, "regime 1", "volatility_annual") == pytest.approx(
        math.sqrt(fit.covariances[0, 0, 0] * 12)
    )
    assert _cell(table, "regime 2", "mean_annual") == pytest.approx(fit.means[1, 0] * 12)
    assert _cell(table, "regime 1", "duration_periods") == pytest.approx(fit.durations[0])
    assert _cell(table, "regime 2", "se_share") == pytest.approx(fit.std_errors["share[2]"])
    transition = pd.read_csv(out / "regime_transition.csv")
    assert len(transition) == 4
    first = transition[(transition["from"] == "regime 1") & (transition["to"] == "regime 1")]
    assert float(first["probability"].iloc[0]) == pytest.approx(fit.transition[0, 0])
    probabilities = pd.read_csv(out / "regime_probabilities.csv", index_col="date")
    assert list(probabilities.columns) == [
        "smoothed regime 1", "smoothed regime 2", "filtered regime 1", "filtered regime 2"
    ]  # fmt: skip
    assert len(probabilities) == 600
    comparison = pd.read_csv(out / "regime_comparison.csv", index_col="model")
    assert _cell(comparison, "2 regimes", "loglik") == pytest.approx(fit.loglik)
    assert _cell(comparison, "one regime", "bic") == pytest.approx(fit.bic_one)
    assert not (out / "regime_correlations.csv").exists()  # one series
    scalars = result.record["scalars"]
    assert scalars["regime_turbulent_probability"]["value"] == pytest.approx(
        float(fit.filtered.to_numpy()[-1, -1])
    )
    assert scalars["regime_bic_gain"]["value"] == pytest.approx(fit.bic_one - fit.bic)
    assert "Regimes are fitted in sample and are easy to overfit" in str(result.record["notice"])


def test_risk_regimes_on_every_asset(tmp_path: Path, rng: np.random.Generator) -> None:
    path, _ = _clustered(tmp_path, rng)
    regimes = REGIMES.replace('"portfolio"', '"assets"')
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{regimes}", "assets"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    out = result.output_dir
    returns = pd.read_csv(path, index_col="date", parse_dates=True)
    fit = fit_regimes(returns.apply(np.log1p), regimes=2, starts=2, rng=np.random.default_rng(7))
    moments = pd.read_csv(out / "regime_moments.csv")
    assert len(moments) == 4  # two regimes, two assets
    correlations = pd.read_csv(out / "regime_correlations.csv")
    assert list(correlations["pair"]) == ["a / b", "a / b"]
    table = pd.read_csv(out / "regime_fit.csv", index_col="regime")
    w = np.array([0.5, 0.5])
    assert _cell(table, "regime 1", "mean_annual") == pytest.approx(float(w @ fit.means[0]) * 12)


def test_risk_regime_refusals_are_reported(tmp_path: Path, rng: np.random.Generator) -> None:
    path, _ = _clustered(tmp_path, rng, n=50)  # two regimes on one series need 60 periods
    result = run_experiment(
        _config(tmp_path, "risk_report", {"returns": path}, f"{RISK}\n{REGIMES}", "short"),
        kinds=KINDS,
        overwrite=False,
    )
    assert result.succeeded, result.record["error"]
    table = pd.read_csv(result.output_dir / "regime_fit.csv", index_col="regime")
    note = str(table.loc["regimes", "note"])
    assert "50 periods; 2 regimes on 1 series have 6 parameters" in note
    assert "regime_turbulent_probability" not in result.record["scalars"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("regimes = 2,", "regimes = 4,", "2 or 3"),
        ("starts = 2", "starts = -1", "starts"),
        ('"portfolio"', '"prices"', "series"),
        (", seed = 7", "", "missing"),
    ],
)
def test_risk_regime_parameters_are_validated(
    tmp_path: Path, old: str, new: str, message: str
) -> None:
    path = _returns(tmp_path, {"a": [0.01, -0.01] * 20, "b": [0.02, -0.02] * 20})
    params = f"{RISK}\n{REGIMES}".replace(old, new)
    config = _config(tmp_path, "risk_report", {"returns": path}, params, "bad")
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)


def test_the_regime_example_against_the_truth(tmp_path: Path) -> None:
    # The generator's portfolio is 0.675 times the shared GARCH shock plus small noise of
    # constant variance, so its true volatility is known day by day, rebuilt from the shocks as
    # for DCC. Measured: the turbulent regime's smoothed probability has a correlation of 0.74
    # with it (0.72 filtered); it averages 0.61 on the 20 % most volatile true days, 0.06 on the
    # rest.
    text = (ROOT / "configs" / "experiments" / "example_risk_report_regimes.toml").read_text(
        encoding="utf-8"
    )
    text = text.replace('"../../', f'"{ROOT.as_posix()}/')
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + f'directory = "{(tmp_path / "out").as_posix()}"' + text[end + 1 :]
    config = tmp_path / "example.toml"
    config.write_text(text, encoding="utf-8")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    returns = pd.read_csv(ROOT / "examples" / "data" / "daily_returns.csv", index_col="date")
    variance, sigma = 2e-6 / (1 - 0.08 - 0.90), []
    for value in (returns["equity_world"] - 0.0003).to_numpy():
        sigma.append(math.sqrt(variance))
        variance = 2e-6 + 0.08 * value * value + 0.90 * variance
    truth = np.sqrt(0.675**2 * np.array(sigma) ** 2 + 0.0016**2 + 0.0009**2)
    probabilities = pd.read_csv(result.output_dir / "regime_probabilities.csv", index_col="date")
    smoothed = probabilities["smoothed regime 2"].to_numpy()
    filtered = probabilities["filtered regime 2"].to_numpy()
    assert np.corrcoef(smoothed, truth)[0, 1] > 0.65
    assert np.corrcoef(filtered, truth)[0, 1] > 0.65
    high = truth > np.quantile(truth, 0.8)
    assert smoothed[high].mean() > 0.5
    assert smoothed[~high].mean() < 0.1
    fit = pd.read_csv(result.output_dir / "regime_fit.csv", index_col="regime")
    calm = _cell(fit, "regime 1", "volatility_annual")
    assert _cell(fit, "regime 2", "volatility_annual") > 2 * calm
    assert result.record["scalars"]["regime_bic_gain"]["value"] > 100

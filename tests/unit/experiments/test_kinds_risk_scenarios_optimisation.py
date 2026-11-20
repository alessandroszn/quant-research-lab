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
from qrlab.risk.dcc import fit_dcc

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
        "example_risk_report_evt.toml",
        "example_risk_report_garch.toml",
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

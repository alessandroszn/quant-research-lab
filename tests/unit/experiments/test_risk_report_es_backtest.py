"""risk_report: the Basel zones and the expected-shortfall backtests (design note 19.1)."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds.risk_report import BACKTEST_MODELS, EVT_MODELS, GARCH_MODELS
from qrlab.risk import (
    GarchFit,
    GarchSpec,
    TailLaw,
    cornish_fisher_tail_law,
    es_backtest,
    evt_tail_law,
    evt_var_es,
    filtered_evt,
    filtered_historical_tail_law,
    garch_evt,
    garch_filtered_historical_tail_law,
    garch_tail_law,
    garch_tail_laws,
    historical_tail_law,
    normal_tail_law,
    rolling_tail_laws,
    traffic_light,
)

ES = "{ draws = 999, seed = 7 }"
EVT = "evt = { threshold_quantile = 0.9, min_exceedances = 25 }"
GARCH = (
    'garch = { model = "garch", distribution = "t", mean = "constant", '
    "diagnostic_lags = 5, refit_every = 20, dcc = false }"
)


def _config(
    tmp: Path,
    returns: list[float],
    *,
    model: str = "historical",
    window: int = 20,
    confidence: float = 0.95,
    es: str | None = None,
    more: str = "",
) -> Path:
    """One asset held at 100 %, so the portfolio's returns are the ones given."""
    data = pd.DataFrame(
        {"a": returns}, index=pd.bdate_range("2020-01-01", periods=len(returns), name="date")
    )
    data.to_csv(tmp / "returns.csv")
    tests = "" if es is None else f", expected_shortfall = {es}"
    text = f"""[experiment]
name = "es"
kind = "risk_report"
hypothesis = "descriptive"

[inputs]
returns = "{(tmp / "returns.csv").as_posix()}"

[parameters]
confidence = {confidence}
periods_per_year = 252
returns_format = {{ date_column = "date", date_format = "%Y-%m-%d", delimiter = ",", \
decimal_separator = "." }}
returns_price_type = "total_return"
weights = {{ a = 1.0 }}
covariance = {{ estimator = "sample" }}
filtered = {{ decay = 0.9, warmup = 10 }}
backtest = {{ window = {window}, model = "{model}"{tests} }}
{more}

[output]
directory = "{(tmp / "out").as_posix()}"
"""
    path = tmp / "es.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(config: Path) -> tuple[Path, dict[str, dict[str, object]], str]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    return result.output_dir, result.record["scalars"], str(result.record["notice"])


def _table(out: Path, name: str, index: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=index, keep_default_na=False, na_values=[""])


def _fat(rng: np.random.Generator, n: int) -> list[float]:
    return [float(x) for x in np.round(0.01 * rng.standard_t(4, n), 6)]


# ------------------------------------------------------------------------------- the zones
def test_zones_by_hand(tmp_path: Path) -> None:
    # 20 returns of +-1 %: the historical 95 % VaR of the first window is 1 %. Of the 20 that
    # follow, three lose 2 %. The first of them enters the windows after it: with 20 returns
    # the 95 % VaR is the worst one, 2 %, and the other two equal it, which is not a hit.
    calm = [0.01, -0.01] * 10
    after = [0.01, -0.02, *[0.01, -0.01] * 4, -0.02, *[0.01, -0.01] * 4, -0.02]
    out, _, notice = _run(_config(tmp_path, [*calm, *after]))
    zones = _table(out, "traffic_light", "period")
    assert list(zones.index) == ["all"]  # fewer than 250 forecasts: no second row
    row = zones.loc["all"]
    assert (row["forecasts"], row["exceedances"]) == (20, 1)
    assert row["expected"] == pytest.approx(1.0)
    # Binomial(20, 5 %): P(X <= 1) = 0.95^20 + 20 * 0.05 * 0.95^19 = 0.7358.
    assert row["cumulative_probability"] == pytest.approx(0.95**20 + 0.95**19)
    assert row["zone"] == "green"
    assert (row["amber_from"], row["red_from"]) == (3, 6)
    assert row["note"] == "Basel sets these zones at confidence 0.99, not 0.95"
    assert "Basel's rule for daily VaR at 99 %" in notice


def test_the_latest_250_forecasts_have_their_own_zone(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    out, _, _ = _run(_config(tmp_path, _fat(rng, 700), window=200, confidence=0.99))
    zones = _table(out, "traffic_light", "period")
    hits = _table(out, "var_backtest", "date")["exceedance"].astype(bool)
    assert list(zones.index) == ["all", "latest_250"]
    for name, part in (("all", hits), ("latest_250", hits.iloc[-250:])):
        light = traffic_light(int(part.sum()), len(part), confidence=0.99)
        assert zones.loc[name, "zone"] == light.zone
        assert zones.loc[name, "exceedances"] == light.exceedances
        assert zones.loc[name, "amber_from"] == light.amber_from
        assert zones["note"].isna()[name]  # 99 % is Basel's own
    assert zones.loc["latest_250", "amber_from"] == 5
    assert zones.loc["latest_250", "red_from"] == 10


def test_exactly_250_forecasts_are_one_row(tmp_path: Path, rng: np.random.Generator) -> None:
    out, _, _ = _run(_config(tmp_path, _fat(rng, 450), window=200, confidence=0.99))
    assert list(_table(out, "traffic_light", "period").index) == ["all"]


def test_too_few_forecasts_have_no_zone(tmp_path: Path, rng: np.random.Generator) -> None:
    out, _, _ = _run(_config(tmp_path, _fat(rng, 125), window=120, confidence=0.99))
    zones = _table(out, "traffic_light", "period")
    assert zones["zone"].isna()["all"]
    assert zones["amber_from"].isna()["all"]
    assert zones.loc["all", "note"] == "5 forecasts at confidence 0.99 are too few for a green zone"


# ------------------------------------------------------------------------------ the ES tests
def test_without_the_table_nothing_is_simulated(tmp_path: Path, rng: np.random.Generator) -> None:
    out, scalars, notice = _run(_config(tmp_path, _fat(rng, 100)))
    assert not (out / "es_backtest.csv").exists()
    assert "es" not in _table(out, "var_backtest", "date").columns
    assert "es_z1_pvalue" not in scalars
    assert "p-values" not in notice


Model = Callable[[pd.Series], TailLaw]
AT = {"confidence": 0.95}
TAIL = {**AT, "threshold_quantile": 0.9, "min_exceedances": 25}
PLAIN: dict[str, Model] = {
    "historical": lambda r: historical_tail_law(r, confidence=0.95),
    "normal": lambda r: normal_tail_law(r, confidence=0.95),
    "cornish_fisher": lambda r: cornish_fisher_tail_law(r, confidence=0.95),
    "filtered_historical": lambda r: filtered_historical_tail_law(
        r, confidence=0.95, decay=0.9, warmup=10
    ),
    "evt": lambda r: evt_tail_law(
        evt_var_es(r, **TAIL),  # type: ignore[arg-type]
        confidence=0.95,
        location=0.0,
    ),
    "evt_filtered": lambda r: evt_tail_law(
        filtered_evt(r, decay=0.9, warmup=10, **TAIL),  # type: ignore[arg-type]
        confidence=0.95,
        location=0.0,
    ),
}


def _evt_garch(fit: GarchFit) -> TailLaw:
    tail = garch_evt(fit, **TAIL)  # type: ignore[arg-type]
    return evt_tail_law(tail, confidence=0.95, location=fit.params["mu"])


CONDITIONAL: dict[str, Callable[[GarchFit], TailLaw]] = {
    "garch": lambda fit: garch_tail_law(fit, confidence=0.95),
    "garch_filtered_historical": lambda fit: garch_filtered_historical_tail_law(
        fit, confidence=0.95
    ),
    "evt_garch": _evt_garch,
}


def test_every_backtest_model_is_checked_here() -> None:
    assert {*PLAIN, *CONDITIONAL} == {*BACKTEST_MODELS, *EVT_MODELS, *GARCH_MODELS}


@pytest.mark.parametrize("model", [*PLAIN, *CONDITIONAL])
def test_the_report_equals_the_library(
    tmp_path: Path, rng: np.random.Generator, model: str
) -> None:
    values = [float(x) for x in np.round(rng.normal(0.0, 0.01, 360), 6)]
    if model in ("evt", "evt_filtered", "garch", "garch_filtered_historical", "evt_garch"):
        values = _fat(rng, 360)
    config = _config(tmp_path, values, model=model, window=300, es=ES, more=f"{EVT}\n{GARCH}")
    out, scalars, notice = _run(config)
    returns = pd.read_csv(tmp_path / "returns.csv", index_col="date", parse_dates=True)["a"]
    if model in PLAIN:
        laws = rolling_tail_laws(returns, window=300, model=PLAIN[model])
    else:
        spec = GarchSpec("garch", "t", "constant")
        laws = garch_tail_laws(
            returns, window=300, refit_every=20, spec=spec, model=CONDITIONAL[model]
        )
    expected = es_backtest(
        returns.iloc[300:], laws, confidence=0.95, draws=999, rng=np.random.default_rng(7)
    )
    path = _table(out, "var_backtest", "date")
    assert list(path.columns) == ["return", "var", "es", "exceedance"]
    assert path["var"].to_numpy() == pytest.approx([law.var for law in laws])
    assert path["es"].to_numpy() == pytest.approx([law.es for law in laws], nan_ok=True)
    table = _table(out, "es_backtest", "test")
    assert list(table.index) == ["z1", "z2"]
    got = [float(table.loc[t, c]) for t in ("z1", "z2") for c in ("statistic", "pvalue")]  # type: ignore[arg-type]
    want = [expected.z1, expected.z1_pvalue, expected.z2, expected.z2_pvalue]
    assert got == pytest.approx(want, nan_ok=True)
    assert math.isfinite(expected.z2_pvalue)  # the comparison above is of numbers
    assert table["forecasts"].tolist() == [60, 60]
    assert table["exceedances"].tolist() == [expected.exceedances] * 2
    assert table["expected"].tolist() == pytest.approx([3.0, 3.0])
    assert table["draws"].tolist() == [999 - expected.draws_without_exceedance, 999]
    for name, value in (("es_z1_pvalue", want[1]), ("es_z2_pvalue", want[3])):
        assert scalars[name]["value"] == pytest.approx(value, nan_ok=True)
        assert scalars[name]["tag"] == "out_of_sample"
    assert "take each forecast as given" in notice


def test_the_notice_counts_the_returns_in_a_historical_tail(
    tmp_path: Path, rng: np.random.Generator
) -> None:
    values = _fat(rng, 150)
    for i, (model, count) in enumerate((("historical", "5"), ("filtered_historical", "4.5"))):
        folder = tmp_path / str(i)
        folder.mkdir()
        _, _, notice = _run(_config(folder, values, model=model, window=100, es=ES))
        assert f"Each ES here averages the worst {count} returns" in notice
    folder = tmp_path / "normal"
    folder.mkdir()
    _, _, notice = _run(_config(folder, values, model="normal", window=100, es=ES))
    assert "averages the worst" not in notice


def test_a_forecast_that_is_not_a_loss_stops_the_es_tests_only(tmp_path: Path) -> None:
    # Every return is a gain, so each VaR and ES is negative and a ratio to it means nothing.
    out, scalars, _ = _run(_config(tmp_path, [0.01, 0.02] * 20, es=ES))
    table = _table(out, "es_backtest", "test")
    note = "not run: the VaR or ES is not a loss on 20 of 20 dates (the first is 2020-01-29)"
    assert table["note"].tolist() == [note, note]
    assert table[["statistic", "pvalue"]].isna().all(axis=None)
    assert math.isnan(float(scalars["es_z2_pvalue"]["value"]))  # type: ignore[arg-type]
    assert math.isfinite(float(scalars["kupiec_pvalue"]["value"]))  # type: ignore[arg-type]


def test_no_exceedance_leaves_z1_empty_with_its_reason(tmp_path: Path) -> None:
    out, _, _ = _run(_config(tmp_path, [0.01, -0.01] * 20, es=ES))
    table = _table(out, "es_backtest", "test")
    assert table["statistic"].isna()["z1"]
    assert table.loc["z1", "note"] == "no exceedance: Z1 is not defined"
    assert table.loc["z2", "statistic"] == 1.0
    assert table["note"].isna()["z2"]  # the reason is Z1's alone


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"es": "{ draws = 998, seed = 7 }"}, "draws must be an int >= 999"),
        ({"es": "{ draws = 999, seed = -1 }"}, "seed must be an int >= 0"),
        ({"es": "{ draws = 999 }"}, "seed"),
        ({"es": "{ draws = 999, seed = 7, level = 0.05 }"}, "level"),
        ({"es": "true"}, "expected_shortfall"),
        ({"model": "filtered_historical", "window": 10}, "longer than filtered.warmup"),
    ],
)
def test_the_parameters_are_validated(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    config = _config(tmp_path, [0.01, -0.01] * 20, **change)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match=message):
        validate_experiment(config, kinds=KINDS)

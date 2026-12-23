"""The ES tests and the Basel zones in ``portfolio_report`` (design note 20.4), with hand values.

**The report.** Two funds with the same returns, so the portfolio's are (1, -1, 2, 0, -5, 1, 3,
-4) %. With a window of 4 and the normal model at 95 % only -5 % is beyond its VaR (1.6235 %). The
window before it is (1, -1, 2, 0) %: mean 0.5 %, deviation sqrt(5/3) = 1.29099 %, and the normal
ES multiplier is 2.062713, so its ES is 2.062713 x 1.290994 - 0.5 = 2.162951 %. The loss is
5 / 2.162951 = 2.311657 times the ES:

    Z1 = 1 - 2.311657 = -1.311657,    Z2 = 1 - 2.311657 / (4 x 0.05) = -10.558284.

**The zone.** Binomial(4, 5 %): P(X <= 0) = 0.81451, P(X <= 1) = 0.98598, P(X <= 2) = 0.99952 and
P(X <= 3) = 0.99999. So one loss is amber (from 95 %) and three are red (from 99.99 %).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds._es_tests import (
    basel_zones,
    es_frame,
    short_tail,
    without_z1_pvalue,
    zone_frame,
)
from qrlab.experiments.kinds._portfolio_risk import BACKTEST_MODELS
from qrlab.reporting.formatting import Language
from qrlab.reporting.messages import translate
from qrlab.risk import (
    cornish_fisher_tail_law,
    es_backtest,
    historical_tail_law,
    normal_tail_law,
    rolling_tail_laws,
    traffic_light,
)
from unit.experiments import test_portfolio_report_risk as base
from unit.experiments.test_portfolio_report_risk import (
    BACKTEST_RETURNS,
    _backtested,
    _run,
    _scalar,
)

ES = "expected_shortfall = { draws = 2000, seed = 7 }\n"
TESTS = {
    "historical": historical_tail_law,
    "normal": normal_tail_law,
    "cornish_fisher": cornish_fisher_tail_law,
}


def _tested(tmp: Path, *, es: str = ES, language: str = "en", **options: object) -> Path:
    """Return the report of the 11.4 tests, with the ES tests on."""
    config = _backtested(tmp, **options)  # type: ignore[arg-type]
    text = config.read_text(encoding="utf-8")
    head, found, tail = text.partition("[parameters.risk.backtest]\n")
    assert found
    text = head + found + es + tail
    text = text.replace('language = "en"', f'language = "{language}"')
    config.write_text(text, encoding="utf-8")
    return config


def _frame(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0, keep_default_na=False, na_values=[""])


def _html(out: Path) -> str:
    return (out / "report.html").read_text(encoding="utf-8")


# --------------------------------------------------------------------- the note's hand example
def _constant_law() -> tuple[pd.Series, pd.Series]:
    """Five dates with one forecast: VaR 4 %, ES 5 %, from a tail of -6 % and -4 %."""
    past = pd.Series(
        [-0.06, -0.04, -0.02, 0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.04],
        index=pd.date_range("2020-01-31", periods=10, freq="ME"),
    )
    law = historical_tail_law(past, confidence=0.8)
    assert [law.var, law.es] == pytest.approx([0.04, 0.05])
    index = pd.date_range("2021-01-31", periods=5, freq="ME")
    realised = pd.Series([-0.05, 0.01, -0.07, 0.0, 0.02], index=index)
    return realised, pd.Series([law] * 5, index=index, dtype=object)


def test_the_statistics_and_their_exact_pvalues() -> None:
    realised, laws = _constant_law()
    test = es_backtest(
        realised, laws, confidence=0.8, draws=100_000, rng=np.random.default_rng(204)
    )
    frame = es_frame(test)
    assert frame["statistic"].tolist() == pytest.approx([-0.2, -1.4])
    # Z2: three hits or more, or two of 1.2 times the ES. Z1: every hit is 1.2 times the ES.
    three = sum(math.comb(5, k) * 0.2**k * 0.8 ** (5 - k) for k in (3, 4, 5))
    exact_z2 = three + math.comb(5, 2) * 0.1**2 * 0.8**3
    exact_z1 = (0.9**5 - 0.8**5) / (1.0 - 0.8**5)
    assert [exact_z1, exact_z2] == pytest.approx([0.39090, 0.10912], abs=1e-5)
    # four standard errors of the simulation: 0.0075 for Z1 (67,000 paths), 0.0039 for Z2
    assert frame.loc["z1", "pvalue"] == pytest.approx(exact_z1, abs=0.0075)
    assert frame.loc["z2", "pvalue"] == pytest.approx(exact_z2, abs=0.0039)


# ------------------------------------------------------------------------- the report by hand
def test_the_report_by_hand(tmp_path: Path) -> None:
    record, out = _run(_tested(tmp_path))
    assert record["status"] == "success", record["error"]
    tests = _frame(out, "es_backtest")
    assert tests["statistic"].tolist() == pytest.approx([-1.311657, -10.558284], abs=1e-6)
    path = _frame(out, "var_backtest")
    assert list(path.columns) == ["return", "var", "es", "exceedance"]
    assert path["es"].iloc[0] == pytest.approx(0.02162951, abs=1e-8)
    zone = _frame(out, "traffic_light").loc["all"]
    assert (zone["forecasts"], zone["exceedances"], zone["zone"]) == (4, 1, "amber")
    assert (zone["amber_from"], zone["red_from"]) == (1, 3)
    assert zone["cumulative_probability"] == pytest.approx(0.98598, abs=1e-5)
    outputs = record["outputs"]
    for name in ("es_backtest.csv", "traffic_light.csv"):
        assert outputs[name]["tag"] == "out_of_sample"  # type: ignore[index]
    # the normal model has no window tail to count: both p-values are given
    for name in ("z1", "z2"):
        assert _scalar(record, f"es_{name}_pvalue") == tests.loc[name, "pvalue"]
    html = _html(out)
    assert "Backtest of the expected shortfall" in html
    assert "amber (amber from 1, red from 3)" in html
    assert "Basel set this scale for daily VaR at 99 %" in html
    assert "not reliable" not in html


def test_without_the_key_there_is_a_zone_and_no_simulation(tmp_path: Path) -> None:
    record, out = _run(_backtested(tmp_path))
    assert record["status"] == "success", record["error"]
    assert (out / "traffic_light.csv").exists()
    assert not (out / "es_backtest.csv").exists()
    assert list(_frame(out, "var_backtest").columns) == ["return", "var", "exceedance"]
    assert not [name for name in record["scalars"] if name.startswith("es_z")]  # type: ignore[attr-defined]
    assert "Backtest of the expected shortfall" not in _html(out)


@pytest.mark.parametrize("model", BACKTEST_MODELS)
def test_the_report_equals_the_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    # Returns that never repeat: a loss equal to the VaR is a hit or not by a rounding error.
    # With this seed the Cornish-Fisher expansion is a quantile on every window.
    values = np.round(0.02 * np.random.default_rng(1).standard_t(3, 60), 4).tolist()
    monkeypatch.setattr(base, "BACKTEST_RETURNS", tuple(values))
    record, out = _run(_tested(tmp_path, model=model, window=40, confidence="0.9"))
    assert record["status"] == "success", record["error"]
    series = pd.Series(values, index=pd.date_range(end="2026-05-31", periods=60, freq="ME"))
    laws = rolling_tail_laws(series, window=40, model=lambda r: TESTS[model](r, confidence=0.9))
    expected = es_backtest(
        series.loc[laws.index], laws, confidence=0.9, draws=2000, rng=np.random.default_rng(7)
    )
    assert expected.exceedances >= 2
    tests = _frame(out, "es_backtest")
    assert tests["statistic"].tolist() == pytest.approx([expected.z1, expected.z2], abs=1e-9)
    assert tests.loc["z2", "pvalue"] == pytest.approx(expected.z2_pvalue, abs=1e-12)
    if model == "historical":  # four returns in the tail
        assert math.isnan(tests.loc["z1", "pvalue"])  # type: ignore[arg-type]
    else:
        assert tests.loc["z1", "pvalue"] == pytest.approx(expected.z1_pvalue, abs=1e-12)
    path = _frame(out, "var_backtest")
    assert path["es"].tolist() == pytest.approx([law.es for law in laws], abs=1e-10)
    assert path["var"].tolist() == pytest.approx([law.var for law in laws], abs=1e-10)


def test_every_model_has_a_tail_law(rng: np.random.Generator) -> None:
    """The VaR of each law is the very number of 11.4's functions."""
    from qrlab.experiments.kinds._portfolio_risk import _tail_model
    from qrlab.metrics.risk import historical_var, parametric_var
    from qrlab.risk.var_methods import cornish_fisher

    assert set(TESTS) == set(BACKTEST_MODELS)
    index = pd.date_range("2016-01-31", periods=120, freq="ME")
    returns = pd.Series(0.005 + 0.02 * rng.standard_t(5, 120), index=index)
    var = {
        "historical": historical_var(returns, confidence=0.95),
        "normal": parametric_var(returns, confidence=0.95),
        "cornish_fisher": cornish_fisher(returns, confidence=0.95).var,
    }
    for name in BACKTEST_MODELS:
        assert _tail_model(name, 0.95)(returns).var == var[name]


def test_a_return_never_moves_its_own_forecast(tmp_path: Path) -> None:
    """With the last return changed, every forecast stays: it uses only the returns before it."""
    first = _run(_tested(tmp_path / "a", repeat=2))[1]
    changed = (*BACKTEST_RETURNS[:-1], -0.10)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base, "BACKTEST_RETURNS", (*BACKTEST_RETURNS, *changed))
        second = _run(_tested(tmp_path / "b"))[1]
    one, two = _frame(first, "var_backtest"), _frame(second, "var_backtest")
    assert two["return"].iloc[-1] == pytest.approx(-0.10)
    for name in ("var", "es"):
        assert two[name].tolist() == pytest.approx(one[name].tolist(), abs=1e-9)


def test_the_seed_moves_the_pvalues_and_nothing_else(tmp_path: Path) -> None:
    results = {}
    for name, seed in (("a", 7), ("b", 7), ("c", 8)):
        es = f"expected_shortfall = {{ draws = 2000, seed = {seed} }}\n"
        results[name] = _run(_tested(tmp_path / name, es=es, repeat=4))[1]
    a, b, c = (_frame(results[k], "es_backtest") for k in "abc")
    pd.testing.assert_frame_equal(a, b)
    assert a["pvalue"].tolist() != c["pvalue"].tolist()
    assert a["statistic"].tolist() == c["statistic"].tolist()
    for name in ("var_backtest", "traffic_light"):
        assert (results["a"] / f"{name}.csv").read_bytes() == (
            results["c"] / f"{name}.csv"
        ).read_bytes()


# ------------------------------------------------------------------- Z1 with a short tail
@pytest.mark.parametrize(
    ("model", "window", "confidence", "count"),
    [
        ("historical", 60, 0.95, 3.0),
        ("historical", 199, 0.95, 9.95),
        ("historical", 200, 0.95, None),  # 200 x (1 - 0.95) is 10.000000000000009 in binary
        ("historical", 999, 0.99, 9.99),
        ("historical", 1000, 0.99, None),  # and 1000 x (1 - 0.99) is 10.000000000000009
        ("historical", 50, 0.8, None),  # 50 x (1 - 0.8) is 9.999999999999998
        ("normal", 20, 0.95, None),
        ("cornish_fisher", 20, 0.95, None),
    ],
)
def test_when_a_tail_is_too_short(
    model: str, window: int, confidence: float, count: float | None
) -> None:
    assert short_tail(model, window, confidence) == count


def test_a_short_tail_withholds_the_pvalue_of_z1(tmp_path: Path) -> None:
    config = _tested(tmp_path, model="historical", window=10, confidence="0.8", repeat=4)
    record, out = _run(config)
    assert record["status"] == "success", record["error"]
    tests = _frame(out, "es_backtest")
    assert math.isfinite(tests.loc["z1", "statistic"])  # type: ignore[arg-type]
    assert math.isnan(tests.loc["z1", "pvalue"])  # type: ignore[arg-type]
    assert tests.loc["z1", "note"] == "not reliable: 2 returns in the tail"
    assert math.isfinite(tests.loc["z2", "pvalue"])  # type: ignore[arg-type]
    assert tests["note"].isna()["z2"]
    scalars = record["scalars"]
    assert "es_z1_pvalue" not in scalars  # type: ignore[operator]
    assert "es_z2_pvalue" in scalars  # type: ignore[operator]
    html = _html(out)
    assert "not reliable: 2 returns in the tail" in html
    assert "fewer than 10 returns in the tail" in html


def test_an_undefined_z1_keeps_its_own_reason() -> None:
    realised, laws = _constant_law()
    test = es_backtest(
        realised.abs(), laws, confidence=0.8, draws=999, rng=np.random.default_rng(1)
    )
    assert math.isnan(test.z1)
    assert test.z2 == 1.0
    assert without_z1_pvalue(test, 2.0) is test


# ------------------------------------------------------------------------------- the zones
@pytest.mark.parametrize(("hits", "zone"), [(5, "green"), (6, "amber"), (10, "amber"), (11, "red")])
def test_zones_of_sixty_months(hits: int, zone: str) -> None:
    index = pd.date_range("2020-01-31", periods=60, freq="ME")
    beyond = pd.Series([i < hits for i in range(60)], index=index)
    light = basel_zones(beyond, 0.95)["all"]
    assert not isinstance(light, str)
    assert (light.zone, light.amber_from, light.red_from) == (zone, 6, 11)
    assert zone_frame(beyond, 0.95).loc["all", "zone"] == zone


def test_the_latest_250_and_too_few() -> None:
    index = pd.bdate_range("2020-01-01", periods=251)
    beyond = pd.Series([True, *[False] * 250], index=index)
    zones = basel_zones(beyond, 0.99)
    assert zones == {
        "all": traffic_light(1, 251, confidence=0.99),
        "latest_250": traffic_light(0, 250, confidence=0.99),
    }
    few = basel_zones(beyond.iloc[:5], 0.99)
    assert few == {"all": "5 forecasts at confidence 0.99 are too few for a green zone"}
    row = zone_frame(beyond.iloc[:5], 0.99).loc["all"]
    assert (row["zone"], row["note"]) == ("", few["all"])


def test_too_few_forecasts_say_so_in_the_report(tmp_path: Path) -> None:
    record, out = _run(_backtested(tmp_path, confidence="0.99"))
    assert record["status"] == "success", record["error"]
    assert "4 forecasts at confidence 0.99 are too few for a green zone" in _html(out)


# ------------------------------------------------------------------- refusals and languages
@pytest.mark.parametrize(
    ("es", "message"),
    [
        ("expected_shortfall = { draws = 998, seed = 7 }\n", "draws"),
        ("expected_shortfall = { draws = 2000 }\n", "seed"),
        ("expected_shortfall = { draws = 2000, seed = 7, more = 1 }\n", "more"),
        ("expected_shortfall = 2000\n", "expected_shortfall"),
    ],
)
def test_wrong_settings_are_refused(tmp_path: Path, es: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_tested(tmp_path, es=es), kinds=KINDS)


def test_a_var_that_is_not_a_loss_stops_the_tests_only(tmp_path: Path) -> None:
    """At 60 % the historical VaR of (-1, 0, 1, 2) % is 0: the ES tests give the reason."""
    config = _tested(tmp_path, model="historical", confidence="0.6")
    record, out = _run(config)
    assert record["status"] == "success", record["error"]
    tests = _frame(out, "es_backtest")
    assert tests[["statistic", "pvalue"]].isna().all(axis=None)
    assert tests["note"].str.startswith("not run: the VaR or ES is not a loss").all()
    assert not [name for name in record["scalars"] if name.startswith("es_z")]  # type: ignore[attr-defined]
    assert "not run: the VaR or ES is not a loss" in _html(out)


def test_the_report_in_italian(tmp_path: Path) -> None:
    config = _tested(
        tmp_path, language="it", model="historical", window=10, confidence="0.8", repeat=4
    )
    record, out = _run(config)
    assert record["status"] == "success", record["error"]
    html = _html(out)
    for text in (
        "Backtest dell'expected shortfall",
        "Zona di Basilea",
        "verde (ambra da",
        "non affidabile: 2 rendimenti nella coda",
        "meno di 10 rendimenti nella coda",
    ):
        assert text in html or text.replace("'", "&#x27;") in html, text
    for text in ("green", "not reliable", "Basel", "expected-shortfall test"):
        assert text not in html, text
    assert translate("not reliable: 9.95 returns in the tail", Language.IT) == (
        "non affidabile: 9,95 rendimenti nella coda"
    )

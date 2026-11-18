"""Headline numbers and the main chart (design note 14.6b, step R3)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from qrlab.experiments.headlines import MAX_HEADLINES, headlines, main_chart
from qrlab.experiments.labels import Unit


def _run(
    folder: Path,
    kind: str,
    scalars: dict[str, float] | None = None,
    tables: dict[str, pd.DataFrame] | None = None,
    status: str = "success",
) -> Path:
    """Write a record and its tables as a run would."""
    folder.mkdir(parents=True)
    outputs: dict[str, Any] = {}
    for name, frame in (tables or {}).items():
        frame.to_csv(folder / f"{name}.csv", index=False)
        outputs[f"{name}.csv"] = {"tag": "in_sample"}
    record = {
        "experiment": {"kind": kind},
        "status": status,
        "outputs": outputs,
        "scalars": {k: {"value": v, "tag": "descriptive"} for k, v in (scalars or {}).items()},
    }
    (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def test_scalars_are_copied_with_their_label_and_tag(tmp_path: Path) -> None:
    run = _run(tmp_path / "a", "future_lab", {"growth_p_goal": 0.5435, "balanced_p_goal": 0.4995,
                                              "paths": 2000.0})  # fmt: skip
    found = headlines(run)
    assert [(h.it, h.value, h.unit, h.tag) for h in found] == [
        ("balanced: probabilità dell'obiettivo", 0.4995, Unit.PERCENT, "descriptive"),
        ("growth: probabilità dell'obiettivo", 0.5435, Unit.PERCENT, "descriptive"),
    ]  # sorted by name; "paths" is not a headline of this kind
    assert found[0].text("en") == "balanced: chance of the goal"
    assert found[0].text("it") == found[0].it


def test_at_most_six_and_never_a_missing_number(tmp_path: Path) -> None:
    scalars = {f"c{i}_p_goal": 0.1 * i for i in range(8)} | {"c9_p_goal": math.nan}
    found = headlines(_run(tmp_path / "a", "future_lab", scalars))
    assert len(found) == MAX_HEADLINES
    assert all(not math.isnan(float(h.value)) for h in found)  # type: ignore[arg-type]


def test_nothing_for_a_failed_run_or_a_kind_without_headlines(tmp_path: Path) -> None:
    assert headlines(_run(tmp_path / "a", "future_lab", {"x_p_goal": 0.5}, status="failure")) == []
    assert headlines(_run(tmp_path / "b", "study_one_over_n", {"x": 1.0})) == []
    assert headlines(_run(tmp_path / "c", "backtest", {})) == []  # its scalars are missing


def test_rows_are_named_by_their_cells(tmp_path: Path) -> None:
    summary = pd.DataFrame({"block": ["euro_cash", "gold"], "annualised_return": [-0.0095, 0.18]})
    found = headlines(_run(tmp_path / "a", "asset_history", tables={"summary": summary}))
    assert [h.it for h in found] == [
        "Liquidità in euro: rendimento annualizzato",  # a block by its name
        "gold: rendimento annualizzato",  # an own series by its key
    ]
    assert [h.value for h in found] == [-0.0095, 0.18]  # the cells themselves
    assert found[0].text("en") == "Euro cash: annualised return"


def test_a_row_filter_and_a_template(tmp_path: Path) -> None:
    coverage = pd.DataFrame({
        "method": ["normal", "normal", "blocks"], "horizon_years": [1, 1, 5],
        "band": [80.0, 90.0, 90.0], "observed": [0.7, 0.86, 0.88],
    })  # fmt: skip
    found = headlines(_run(tmp_path / "a", "model_check", tables={"coverage": coverage}))
    assert [(h.it, h.value) for h in found] == [
        ("normal (orizzonte 1 a.): la banda del 90 % ha contenuto", 0.86),
        ("blocks (orizzonte 5 a.): la banda del 90 % ha contenuto", 0.88),
    ]
    assert found[1].en == "blocks (5-year horizon): the 90% band held"
    # Only the candidates of the construction lab, not the constructed portfolios.
    portfolios = pd.DataFrame({"portfolio": ["mine", "hrp"], "source": ["candidate", "method"],
                               "annual_volatility": [0.09, 0.03]})  # fmt: skip
    found = headlines(_run(tmp_path / "b", "construction_lab", tables={"portfolios": portfolios}))
    assert [(h.it, h.value) for h in found] == [("mine: volatilità annua", 0.09)]


def test_the_worst_row_is_a_cell_of_the_table(tmp_path: Path) -> None:
    shocks = pd.DataFrame({
        "candidate": ["a", "a", "b", "b"], "shock": ["s1", "s2", "s1", "s2"],
        "nominal_return": [-0.1, -0.3, -0.2, float("nan")],
    })  # fmt: skip
    found = headlines(_run(tmp_path / "a", "shock_lab", tables={"shocks": shocks}))
    assert [(h.it, h.value) for h in found] == [
        ("a: shock peggiore (s2)", -0.3),
        ("b: shock peggiore (s1)", -0.2),  # the missing value is skipped
    ]
    assert isinstance(found[0].value, float)  # a plain number, not a NumPy scalar
    scenarios = pd.DataFrame({"scenario": ["gfc", "covid"], "portfolio_return": [-0.35, -0.2]})
    found = headlines(_run(tmp_path / "b", "scenario_analysis", tables={"scenarios": scenarios}))
    assert [(h.en, h.value) for h in found] == [("Worst scenario (gfc)", -0.35)]


def test_risk_report_headlines_with_and_without_evt(tmp_path: Path) -> None:
    scalars = {"volatility_annual": 0.1, "backtest_exceedances": 20.0}
    var_es = pd.DataFrame({
        "method": ["historical", "evt", "evt_filtered"], "var": [0.017, 0.018, 0.013],
        "es": [0.026, 0.027, 0.017],
    })  # fmt: skip
    found = headlines(_run(tmp_path / "a", "risk_report", scalars, {"var_es": var_es}))
    assert [(h.en, h.it, h.value) for h in found] == [
        ("Volatility a year", "Volatilità annua", 0.1),
        ("EVT: value at risk", "EVT: value at risk", 0.018),
        ("EVT: expected shortfall", "EVT: expected shortfall", 0.027),
        ("Losses beyond the VaR", "Perdite oltre il VaR", 20.0),
        ("Filtered EVT: value at risk", "EVT filtrato: value at risk", 0.013),
    ]
    plain = headlines(_run(tmp_path / "b", "risk_report", scalars, {"var_es": var_es[:1]}))
    assert [h.en for h in plain] == ["Volatility a year", "Losses beyond the VaR"]
    # With GARCH as well: its two numbers come second and third, six at most.
    garch = pd.concat([var_es, pd.DataFrame({"method": ["garch"], "var": [0.014], "es": [0.02]})])
    both = headlines(
        _run(
            tmp_path / "c",
            "risk_report",
            scalars | {"garch_next_volatility_annual": 0.08},
            {"var_es": garch},
        )
    )
    assert [(h.en, h.value) for h in both] == [
        ("Volatility a year", 0.1),
        ("GARCH volatility, next period, a year", 0.08),
        ("GARCH: value at risk", 0.014),
        ("EVT: value at risk", 0.018),
        ("EVT: expected shortfall", 0.027),
        ("Losses beyond the VaR", 20.0),
    ]


def test_missing_tables_or_columns_give_nothing(tmp_path: Path) -> None:
    assert headlines(_run(tmp_path / "a", "asset_history")) == []
    other = pd.DataFrame({"block": ["x"], "something_else": [1.0]})
    assert headlines(_run(tmp_path / "b", "asset_history", tables={"summary": other})) == []
    assert headlines(_run(tmp_path / "c", "shock_lab", tables={"shocks": other})) == []


def test_main_chart_columns() -> None:
    fan = pd.DataFrame(columns=["balanced_p5", "balanced_p50", "growth_p50", "growth_p95"])
    assert main_chart("future_lab", fan) == ["balanced_p50", "growth_p50"]
    assert main_chart("history_lab", pd.DataFrame(columns=["gross", "net", "net_real"])) == [
        "net", "net_real"
    ]  # fmt: skip
    assert main_chart("history_lab", pd.DataFrame(columns=["gross"])) is None
    assert main_chart("model_check", fan) is None

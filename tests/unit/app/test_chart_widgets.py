"""Interactive charts off-screen (design note 12.3b): which outputs get one, and the widget."""

from __future__ import annotations

import re
import tomllib
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import dates as mdates
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.legend import Legend
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QTabWidget

from qrlab.experiments import run_experiment
from qrlab.experiments.answers import ANSWERS
from qrlab.experiments.headlines import chart_plan
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.labels import Unit
from qrlab_app.chart_widgets import COLOURS, ChartView
from qrlab_app.charts import MAX_LINES, ChartModel, column_names
from qrlab_app.viewmodels import ResultView, TableView, load_result
from qrlab_app.widgets import ResultsPanel

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
CHARTABLE = {
    "example_asset_history.toml": ["growth", "returns"],
    "example_asset_history_own.toml": ["growth", "returns"],
    "example_asset_history_jst.toml": ["growth", "returns"],
    "example_asset_history_funds.toml": ["growth", "returns"],
    "example_history_lab.toml": ["path"],
    "example_history_lab_funds.toml": ["path"],
    "example_history_lab_jst.toml": ["path"],
    "example_history_lab_plan.toml": ["path"],
    "example_history_lab_protection.toml": ["path"],
    "example_future_lab.toml": ["fan_real"],
    "example_future_lab_typed.toml": ["fan_real"],
    "example_future_lab_bootstrap.toml": ["fan_real"],
    "example_future_lab_copula.toml": ["fan_real"],
    "example_future_lab_regimes.toml": ["fan_real", "regime_probabilities"],
    "example_future_lab_protection.toml": ["fan_real"],
    "example_model_check.toml": [],
    "example_model_check_jst.toml": [],
    "example_model_check_panel.toml": [],
    "example_model_check_regimes.toml": [],
    "example_shock_lab.toml": [],
    "example_shock_lab_stress.toml": [],
    "example_construction_lab.toml": [],
    "example_construction_lab_views.toml": [],
    "example_fama_macbeth.toml": ["cumulative", "per_period"],  # 13.2b
    "example_backtest.toml": ["values", "weights"],
    "example_backtest_lab.toml": [
        "drawdowns",
        "gross_values",
        "net_values",
        "real_values",
        "weights",
    ],
    "example_optimisation.toml": [],
    "example_options_lab.toml": ["profile"],  # a line per column over the spot (22.10c)
    "example_option_pricing.toml": ["profiles"],  # over the spot (17.1c)
    "example_option_pricing_futures.toml": ["profiles"],
    "example_option_pricing_position.toml": ["position", "profiles"],  # 17.7c
    "example_option_pricing_american.toml": ["convergence", "exercise_boundary", "profiles"],
    "example_option_pricing_trees.toml": ["convergence", "exercise_boundary", "profiles"],
    "example_option_pricing_monte_carlo.toml": ["convergence", "profiles"],
    "example_option_pricing_double_barriers.toml": ["profiles"],  # 21.4
    "example_option_pricing_exotics.toml": ["profiles"],  # 17.4c
    "example_option_pricing_exotics_mc.toml": ["convergence", "profiles"],
    "example_option_pricing_sobol.toml": ["convergence", "profiles"],
    "example_option_pricing_heston.toml": ["profiles", "smile"],  # 17.6c
    "example_option_pricing_heston_mc.toml": ["step_bias"],
    "example_option_pricing_bates.toml": ["profiles", "smile"],  # 21.3
    "example_option_pricing_heston_grid.toml": ["convergence", "profiles"],  # 21.1
    "example_option_pricing_heston_american.toml": [  # 21.2
        "convergence",
        "exercise_boundary",
        "profiles",
    ],
    "example_vol_surface.toml": ["local_volatility", "surface"],  # over log-moneyness (17.5c)
    "example_vol_surface_svi.toml": ["local_volatility", "surface"],
    "example_vol_surface_heston.toml": ["local_volatility", "surface"],
    "example_vol_surface_stochastic_local.toml": ["local_volatility", "mixing_prices", "surface"],
    "example_hedging_lab.toml": ["distribution", "frontier"],  # over the P&L and the dates (17.7a)
    "example_hedging_lab_costs.toml": ["distribution", "frontier", "hedgers"],  # 21.5
    "example_hedging_lab_heston.toml": ["distribution", "frontier"],
    "example_hedging_lab_heston_hedgers.toml": ["distribution", "frontier", "hedgers"],
    "example_portfolio_report.toml": ["twr", "value"],
    "example_portfolio_report_full.toml": ["twr", "value"],
    "example_portfolio_report_blocks.toml": ["twr", "value"],
    "example_projection.toml": ["fan_real"],
    "example_risk_report.toml": ["var_backtest"],
    "example_risk_report_es.toml": ["var_backtest"],
    "example_risk_report_evt.toml": ["var_backtest"],
    "example_risk_report_garch.toml": ["dcc_correlations", "garch_volatility", "var_backtest"],
    "example_risk_report_copula.toml": ["garch_volatility", "var_backtest"],
    "example_risk_report_regimes.toml": ["regime_probabilities", "var_backtest"],
    "example_risk_report_prices.toml": ["var_backtest"],
    "example_scenarios.toml": [],
}


def _localise(name: str, tmp: Path) -> Path:
    text = (CONFIGS / name).read_text(encoding="utf-8").replace("paths = 5000", "paths = 50")
    text = text.replace('"../../', f'"{ROOT.as_posix()}/').replace(
        '"../', f'"{(ROOT / "configs").as_posix()}/'
    )
    directory = tomllib.loads(text)["output"]["directory"]
    text = text.replace(f'directory = "{directory}"', f'directory = "{(tmp / "out").as_posix()}"')
    path = tmp / name
    path.write_text(text, encoding="utf-8")
    return path


def _legend(view: ChartView) -> Legend | None:
    """Read the legend afresh (mypy keeps no narrowing across calls)."""
    return view.legend


def test_every_example_lists_its_charts() -> None:
    assert sorted(CHARTABLE) == sorted(p.name for p in CONFIGS.glob("example_*.toml"))


@pytest.mark.parametrize(("name", "expected"), sorted(CHARTABLE.items()))
def test_which_outputs_are_charts(tmp_path: Path, name: str, expected: list[str]) -> None:
    result = run_experiment(_localise(name, tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    view = load_result(result.output_dir)
    for language in ("en", "it"):
        drawn = {t.name: ChartModel.for_table(view.kind, t.name, t.frame, language)
                 for t in view.tables}  # fmt: skip
        assert sorted(name for name, chart in drawn.items() if chart is not None) == expected
        for table in view.tables:
            _speaks(drawn[table.name], table.frame)
    # Every example of a kind with a sentence gets one (design note 14.6b, R9).
    assert view.kind in ANSWERS
    assert view.answer is not None


OWN_NAMES = {"const", "Mkt-RF", "SMB", "HML"}  # a source's own names, shown as they are


def _speaks(chart: ChartModel | None, frame: pd.DataFrame) -> None:
    """Check that a details chart has the headers' words, not the columns' names."""
    if chart is None:
        return
    assert chart.x_name != str(frame.index.name)
    names = {str(c) for c in frame.columns} - OWN_NAMES
    for line in chart.columns:
        assert not names & set(line.split(" · ")), line
        # a block of the user's own keeps its name inside the words: "Weight: equity_put90"
        assert "_" not in line or line.startswith(("Weight: ", "Peso: ")), line
        assert not re.search(r"\d\.\d{7}", line), line


def _curves() -> pd.DataFrame:
    data = {"hedger": ["Dates", "Dates", "Band"], "sd_pnl": [2.0, 1.0, 0.7]}
    return pd.DataFrame(data, index=pd.Index([0.1, 0.3, 0.2], name="mean_cost"))


def test_curves_each_have_their_own_points(qapp: QApplication) -> None:
    """Width against cost (21.5): the hedgers' costs differ, and a lone point is still seen."""
    chart = ChartModel.for_table("hedging_lab", "hedgers", _curves(), "it")
    assert chart is not None
    assert chart.numbers == (0.1, 0.2, 0.3)
    assert chart.columns == ("Dates", "Band")
    assert (chart.x_name, chart.x_unit, chart.unit) == ("Costo medio", Unit.MONEY, Unit.MONEY)
    view = ChartView(chart, "en")
    view.draw()
    assert np.asarray(view.lines["Dates"].get_xdata()).tolist() == [0.1, 0.3]
    assert np.asarray(view.lines["Dates"].get_ydata()).tolist() == [2.0, 1.0]
    assert np.asarray(view.lines["Band"].get_xdata()).tolist() == [0.2]
    assert view.lines["Band"].get_marker() == "o"


def test_curves_that_cannot_be_drawn() -> None:
    table = _curves()
    assert ChartModel.from_curves(table, "nobody", "sd_pnl", x_name="") is None
    assert ChartModel.from_curves(table, "hedger", "nothing", x_name="") is None
    assert ChartModel.from_curves(table.set_index("hedger"), "sd_pnl", "sd_pnl", x_name="") is None
    free = table.set_axis(pd.Index([0.0, 0.0, 0.0], name="mean_cost"))  # no costs at all
    assert ChartModel.from_curves(free, "hedger", "sd_pnl", x_name="") is None
    twice = table.set_axis(pd.Index([0.1, 0.1, 0.2], name="mean_cost"))
    assert ChartModel.from_curves(twice, "hedger", "sd_pnl", x_name="") is None


def test_a_details_chart_has_the_words_of_its_table() -> None:
    """The lines were named by the columns, beside a table whose headers are translated."""
    dates = ["2026-01-31", "2026-02-28"]
    frame = pd.DataFrame({"gross": [100.0, 101.0], "net": [100.0, 100.5]}, index=dates)
    chart = ChartModel.for_table("backtest", "values", frame, "it")
    assert chart is not None
    assert chart.columns == ("Valore prima dei costi", "Valore dopo costi e tasse")
    assert chart.series["Valore dopo costi e tasse"] == (100.0, 100.5)
    assert chart.unit is Unit.MONEY
    mixed = frame.assign(turnover=[0.1, 0.2])  # money and a share: no unit for both
    drawn = ChartModel.for_table("backtest", "values", mixed, "it")
    assert drawn is not None
    assert drawn.unit is None


def test_names_that_read_the_same_stay_apart() -> None:
    """A line is found by its words, so two columns may not have the same ones."""
    frame = pd.DataFrame({"least_risk": [1.0], "least risk": [2.0], "calm": [3.0]})
    names, _ = column_names("backtest_lab", "net_values", frame, "en")
    assert names["calm"] == "Calm"
    assert len(set(names.values())) == 3
    assert names["least_risk"].endswith("(least_risk)")


def test_a_group_that_is_a_number_is_written_as_one() -> None:
    """The local volatility's times: "Anni 0,04247", not 0.04246575342465753."""
    frame = pd.DataFrame({"time": [31 / 730, 31 / 730, 1.0, 1.0],
                          "local_volatility": [0.3, 0.2, 0.25, 0.2]},
                         index=pd.Index([-0.1, 0.1] * 2, name="log_moneyness"))  # fmt: skip
    chart = ChartModel.for_table("vol_surface", "local_volatility", frame, "it")
    assert chart is not None
    assert chart.columns == ("Anni 0,04247 · Volatilità locale", "Anni 1 · Volatilità locale")
    near = frame.assign(time=[0.041101, 0.041101, 0.041102, 0.041102])  # the same four digits
    chart = ChartModel.for_table("vol_surface", "local_volatility", near, "it")
    assert chart is not None
    assert chart.columns == ("0.041101 · Volatilità locale", "0.041102 · Volatilità locale")


def _chart(columns: int = 2) -> ChartModel:
    index = ["2026-01-31", "2026-02-28", "2026-03-31", "2026-04-30"]
    data = {
        f"line_{n:02d}": [100.0 + n, 101.0 + n, float("nan"), 103.0 + n] for n in range(columns)
    }
    chart = ChartModel.from_frame(pd.DataFrame(data, index=index))
    assert chart is not None
    return chart


def test_the_chart_is_drawn_once_and_only_when_shown(qapp: QApplication) -> None:
    view = ChartView(_chart(), "en")
    assert (view.drawn, view.lines) == (False, {})
    view.show()
    assert view.drawn  # the first show draws it
    lines = dict(view.lines)
    view.draw()
    assert view.lines == lines  # once
    assert len(view.axes.get_lines()) == 2 + 1  # two series and the cursor line
    assert isinstance(view.toolbar, NavigationToolbar2QT)
    assert view.choices.isVisibleTo(view)
    view.close()


def test_the_cursor_and_the_readout(qapp: QApplication) -> None:
    view = ChartView(_chart(), "it")
    view.resize(800, 500)
    view.draw()
    view.canvas.draw()  # type: ignore[no-untyped-call]  # the transforms need a drawn canvas
    day = date(2026, 2, 28)
    where = mdates.date2num(day)  # type: ignore[no-untyped-call]
    x, y = view.axes.transData.transform((where, 101.0))
    event = MouseEvent("motion_notify_event", view.canvas, x, y)
    view.canvas.callbacks.process("motion_notify_event", event)
    assert view.readout.text() == "28/02/2026  ·  line_00: 101  ·  line_01: 102"
    assert view.marker is not None
    assert view.marker.get_visible()
    outside = MouseEvent("motion_notify_event", view.canvas, -50, -50)
    view.canvas.callbacks.process("motion_notify_event", outside)
    assert view.readout.text().startswith("28/02/2026")  # unchanged off the axes
    view.point_at(date(2026, 3, 30))
    assert view.readout.text() == "31/03/2026  ·  line_00: —  ·  line_01: —"  # a gap


def test_tick_boxes_show_and_hide_lines(qapp: QApplication) -> None:
    view = ChartView(_chart(10), "en")
    assert view.choices.count() == 10
    checked = [view.choices.item(i).checkState() == Qt.CheckState.Checked for i in range(10)]
    assert checked == [True] * MAX_LINES + [False] * 2
    view.choices.item(9).setCheckState(Qt.CheckState.Checked)  # before drawing: drawn first
    assert view.drawn
    assert view.shown() == [f"line_{n:02d}" for n in [*range(MAX_LINES), 9]]
    for row in range(10):
        view.choices.item(row).setCheckState(Qt.CheckState.Unchecked)
    assert view.shown() == []
    assert _legend(view) is None  # no lines, no legend
    view.choices.item(0).setCheckState(Qt.CheckState.Checked)
    legend = _legend(view)
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["line_00"]
    view.point_at(date(2026, 1, 1))
    assert view.readout.text() == "2026-01-31  ·  line_00: 100"


def test_one_line_needs_no_tick_boxes(qapp: QApplication) -> None:
    view = ChartView(_chart(1), "en")
    assert not view.choices.isVisibleTo(view)
    assert not view.choices_label.isVisibleTo(view)


def test_the_results_panel_puts_a_chart_next_to_dated_tables(
    qapp: QApplication, tmp_path: Path
) -> None:
    dated = pd.DataFrame({"x": [1.0, 2.0]}, index=["2026-01-31", "2026-02-28"])
    named = pd.DataFrame({"weight": [0.6, 0.4]}, index=["equity", "bonds"])
    view = ResultView(
        output_dir=tmp_path,
        status="success",
        error=None,
        tables=(
            TableView("series", "descriptive", dated),
            TableView("weights", "in_sample", named),
        ),
        scalars=(),
        figures=(),
        report=None,
    )
    panel = ResultsPanel("it", lambda path: None)
    panel.show_result(view)
    assert len(panel.charts) == 1
    series_tab = panel.tabs.widget(0)
    assert isinstance(series_tab, QTabWidget)
    assert [series_tab.tabText(i) for i in range(2)] == ["Tabella", "Grafico"]
    assert not isinstance(panel.tabs.widget(1), QTabWidget)  # no chart for named rows
    panel.show_result(None)
    assert panel.charts == []


# ------------------------------------------------------------------- main charts (14.6b, R8)
def _planned() -> ChartView:
    index = ["1936-12-31", "1937-12-31", "1938-12-31"]
    frame = pd.DataFrame(
        {"a_p5": [1.0, 2.0, 3.0], "a_p25": [2.0, 3.0, 4.0], "a_p50": [3.0, 4.0, 5.0],
         "a_p75": [4.0, 5.0, 6.0], "a_p95": [5.0, 6.0, 7.0], "b_p50": [3.0, 3.5, 4.0],
         "hit": [False, True, False]},
        index=index,
    )  # fmt: skip
    plan = chart_plan("future_lab", frame, {})
    assert plan is not None
    plan = replace(plan, markers="hit")
    chart = ChartModel.from_plan(
        frame, plan, {}, unit=None, markers_label="hits",
        references=[("y", "Goal", 4.5), ("x", "Ran out", "1937"), ("x", "Never", "2100"),
                    ("y", "Not a number", "x")],
    )  # fmt: skip
    assert chart is not None
    return ChartView(chart, "en")


def test_bands_references_and_markers_are_drawn(qapp: QApplication) -> None:
    view = _planned()
    view.draw()
    assert len(view.fills["a_p50"]) == 2  # the 25-75 and the 5-95 band
    assert view.fills["b_p50"] == []
    assert [line.get_label() for line in view.extras] == ["Goal", "Ran out", "hits"]
    legend = _legend(view)
    assert legend is not None
    assert [t.get_text() for t in legend.get_texts()] == ["a_p50", "b_p50", "Goal", "Ran out",
                                                        "hits"]  # fmt: skip
    points = view.extras[-1]
    marked = points.get_ydata()
    assert hasattr(marked, "tolist")
    assert marked.tolist() == [4.0]  # the marked row, on the first line
    view.choices.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert not any(fill.get_visible() for fill in view.fills["a_p50"])  # with its line
    assert view.lines["a_p50"].get_color() == COLOURS[0]


def test_the_toolbar_in_words(qapp: QApplication) -> None:
    view = _planned()
    view.draw()
    assert [b.toolTip() for b in view.buttons.values()] == [
        "Zoom", "Pan", "Whole chart", "Save image…", "Copy data"
    ]  # fmt: skip
    assert not view.toolbar.isVisibleTo(view)  # Matplotlib's own bar: its actions only
    view.buttons["chart.zoom"].click()
    assert view.buttons["chart.zoom"].isChecked()
    view.buttons["chart.pan"].click()
    assert view.buttons["chart.pan"].isChecked()
    assert not view.buttons["chart.zoom"].isChecked()  # one mode at a time
    view.buttons["chart.pan"].click()
    view.buttons["chart.home"].click()
    view.buttons["chart.copy"].click()
    copied = QApplication.clipboard().text()
    assert copied.splitlines()[0] == "date	a_p50	b_p50"
    assert copied.splitlines()[2] == "1937-12-31	4.0	3.5"


def _numeric() -> ChartModel:
    frame = pd.DataFrame(
        {"contract": ["call"] * 3 + ["put"] * 3, "value": [2.0, 6.0, 12.5, 11.0, 5.0, 1.5]},
        index=pd.Index([90.0, 100.0, 110.0] * 2, name="spot"),
    )
    chart = ChartModel.from_long(frame, "contract", ("value",), {"value": "Value"},
                                 x_name="Spot", x_unit=Unit.MONEY, unit=Unit.MONEY)  # fmt: skip
    assert chart is not None
    return chart


def test_a_chart_over_a_numeric_axis(qapp: QApplication) -> None:
    view = ChartView(_numeric(), "en")
    view.resize(800, 500)
    view.draw()
    view.canvas.draw()  # type: ignore[no-untyped-call]  # the transforms need a drawn canvas
    assert np.asarray(view.lines["Call · Value"].get_xdata(), dtype=float).tolist() == [
        90.0,
        100.0,
        110.0,
    ]
    assert view.axes.get_xlabel() == "Spot"
    call, put = view.lines["Call · Value"], view.lines["Put · Value"]
    assert (call.get_color(), put.get_color()) == (COLOURS[0], COLOURS[1])
    x, y = view.axes.transData.transform((101.0, 6.0))
    event = MouseEvent("motion_notify_event", view.canvas, x, y)
    view.canvas.callbacks.process("motion_notify_event", event)
    assert view.readout.text() == "Spot 100.00  ·  Call · Value: 6.00  ·  Put · Value: 5.00"
    assert view.marker is not None
    assert np.asarray(view.marker.get_xdata(), dtype=float).tolist() == [100.0, 100.0]
    view.copy_data()
    assert QApplication.clipboard().text().startswith("Spot\tCall · Value\tPut · Value\n90.0")
    view.close()


def test_a_chart_over_a_log_axis(qapp: QApplication) -> None:
    view = ChartView(replace(_numeric(), log_x=True), "en")
    view.resize(800, 500)
    view.draw()
    assert view.axes.get_xscale() == "log"
    view.close()


def test_the_option_pricing_main_chart(qapp: QApplication, tmp_path: Path) -> None:
    result = run_experiment(_localise("example_option_pricing.toml", tmp_path), kinds=KINDS,
                            overwrite=False)  # fmt: skip
    assert result.succeeded, result.record["error"]
    view = load_result(result.output_dir)
    assert view.chart is not None
    assert view.chart.lines == ("value", "payoff_at_expiry")
    assert view.chart.by == "contract"
    panel = ResultsPanel("en", lambda path: None)
    panel.show_result(view)
    chart = panel.main_chart
    assert chart is not None
    assert chart.chart.numeric
    assert chart.chart.x_name == "Spot"
    assert chart.chart.columns[:2] == (
        "Put 3800 · Model value today",
        "Put 3800 · Payoff at expiry",
    )
    assert len(chart.chart.columns) == 12
    assert len(chart.chart.numbers) == 41
    panel.close()


def test_a_long_chart_without_names_or_units(qapp: QApplication) -> None:
    frame = pd.DataFrame(
        {"contract": ["a", "a", "b", "b"], "delta": [0.1, 0.2, -0.9, -0.8]}, index=[1.0, 2.0] * 2
    )
    chart = ChartModel.from_long_frame(frame)
    assert chart is not None
    assert chart.x_name == ""
    assert chart.readout(0, ["A · delta"], "it") == "1  ·  A · delta: 0,1"
    view = ChartView(chart, "it")
    view.resize(600, 400)
    view.draw()
    view.canvas.draw()  # type: ignore[no-untyped-call]
    assert view.axes.get_xlabel() == ""
    view.close()

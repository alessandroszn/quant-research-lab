"""Kind ``backtest_lab`` end to end on the synthetic example files (design note 22.10b)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qrlab.cli import main
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import backtest_lab as kind
from qrlab.experiments.kinds._strategy_schema import RULES

ROOT = Path(__file__).parents[3]
EXAMPLE = (ROOT / "configs/experiments/example_backtest_lab.toml").read_text(encoding="utf-8")
HEAD, BODY = EXAMPLE.split("[parameters]", 1)
HEAD = HEAD.replace("../../examples", (ROOT / "examples").as_posix())
BODY = BODY.split("[output]", 1)[0]
PLAIN = """
blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]
currency = "EUR"
real = false
decide_every = 1
execution_lag = 1
capital_gains_tax = 0.26
initial_value = 10000

[parameters.strategies.mix]
rule = "fixed"

[parameters.strategies.mix.weights]
developed_equity = 0.6
euro_gov_10y = 0.4

[parameters.policy]
type = "calendar"
every = 12

[parameters.costs]
proportional = 0.001
fixed = 0.0
"""


def _config(
    tmp: Path, body: str = PLAIN, *, out: str = "run", replace: Mapping[str, str] | None = None,
    drop: tuple[str, ...] = (),
) -> Path:  # fmt: skip
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    head = "\n".join(
        line for line in HEAD.splitlines() if not any(line.startswith(f"{d} =") for d in drop)
    )
    folder = (tmp / "results" / out).as_posix()
    path = tmp / f"{out}.toml"
    path.write_text(f'{head}\n[parameters]{body}\n[output]\ndirectory = "{folder}"\n', "utf-8")
    return path


def _run(config: Path) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    tables = {f.stem: pd.read_csv(f, index_col=0) for f in result.output_dir.glob("*.csv")}
    return tables, dict(result.record)


@pytest.fixture(scope="module")
def example(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    return _run(_config(tmp_path_factory.mktemp("lab"), BODY, drop=()))


Example = tuple[dict[str, pd.DataFrame], dict[str, object]]
PLAIN_DROP = ("kf_us", "hicp")
"""Inputs the plain config's blocks do not read."""


def test_the_example_s_tables_agree_with_each_other(example: Example) -> None:
    tables, record = example
    assert set(tables) == {
        "summary", "net_values", "gross_values", "real_values", "drawdowns", "weights", "trades",
        "years", "benchmark", "subperiods", "sensitivity", "grid", "luck",
    }  # fmt: skip
    names = ["calm", "trend", "strongest", "least_risk", "benchmark"]
    summary, values = tables["summary"], tables["net_values"]
    assert summary.index.to_list() == names
    assert values.columns.to_list() == names
    months = len(values) - 1
    growth = values.iloc[-1] / values.iloc[0]
    assert summary["net_return"].to_numpy() == pytest.approx(growth ** (12 / months) - 1)
    assert summary["final_value"].to_numpy() == pytest.approx(values.iloc[-1].to_numpy())
    assert summary["max_drawdown"].to_numpy() == pytest.approx(tables["drawdowns"].min())
    assert (summary["gross_return"] >= summary["net_return"]).all()
    assert (summary["value_if_sold"] < summary["final_value"]).all()
    years = (1 + tables["years"].drop(columns="months")).prod()
    assert years.to_numpy() == pytest.approx(growth.to_numpy())
    trades = tables["trades"]
    for column, total in (("cost", "costs_paid"), ("tax", "taxes_paid")):
        assert trades.groupby("strategy")[column].sum()["trend"] == pytest.approx(
            summary[total]["trend"]
        )
    weights = tables["weights"]
    assert weights.drop(columns="strategy").sum(axis=1).to_numpy() == pytest.approx(1.0)
    assert record["status"] == "success"


def test_the_example_counts_its_trials(example: Example) -> None:
    tables, record = example
    scalars = record["scalars"]
    assert isinstance(scalars, dict)
    # four strategies, five new grid cells (12 and 1 is the strategy itself) and the variations
    # that are not already a cell
    varied = tables["sensitivity"]
    again = varied[(varied["setting"] == "lookback") & (varied["value"] == 6)]
    assert "strongest" in again.index
    repeated = 2  # strongest with lookback 6, and with hold 2
    assert scalars["trials"]["value"] == 4 + 5 + len(varied) - repeated
    luck = tables["luck"]
    assert luck["trials"].to_list() == [scalars["trials"]["value"]] * 2
    assert luck["name"].iloc[0] == tables["summary"]["sharpe"].drop("benchmark").idxmax()
    assert luck["name"].iloc[1] == "lookback 12, hold 1"


def test_samples_are_tagged(example: Example) -> None:
    tables, record = example
    outputs = record["outputs"]
    assert isinstance(outputs, dict)
    assert {o["tag"] for n, o in outputs.items() if n != "NOTICE.txt"} == {"in_sample"}
    assert tables["summary"]["sample"].to_dict() == {
        "calm": "in_sample", "trend": "in_sample", "strongest": "in_sample",
        "least_risk": "out_of_sample", "benchmark": "in_sample"}  # fmt: skip


def test_one_fixed_strategy_is_the_history_lab(tmp_path: Path) -> None:
    lab, _ = _run(_config(tmp_path, replace={"real = false": "real = false\nstart = 2016-01-01"},
                          drop=PLAIN_DROP))  # fmt: skip
    body = PLAIN.split("[parameters.strategies.mix]")[0].replace("decide_every = 1\n", "")
    body = body.replace("execution_lag = 1\n", "start = 2016-01-01\nhorizons = [1]\n")
    body = body.replace(', "euro_cash"', "")
    weights = "[parameters.weights]\ndeveloped_equity = 0.6\neuro_gov_10y = 0.4\n"
    rest = PLAIN[PLAIN.index("[parameters.policy]") :]
    config = _config(tmp_path, f"{body}{weights}{rest}", out="history",
                     drop=(*PLAIN_DROP, "eonia", "estr"))  # fmt: skip
    text = config.read_text(encoding="utf-8").replace('"backtest_lab"', '"history_lab"')
    config.write_text(text, encoding="utf-8")
    old, _ = _run(config)
    assert len(lab["net_values"]) == len(old["path"])
    np.testing.assert_array_equal(lab["net_values"]["mix"], old["path"]["net"])
    np.testing.assert_array_equal(lab["gross_values"]["mix"], old["path"]["gross"])


def test_every_rule_runs(tmp_path: Path) -> None:
    mix = "{ developed_equity = 0.6, euro_gov_10y = 0.4 }"
    both = '["developed_equity", "euro_gov_10y"]'
    settings = {
        "fixed": f"weights = {mix}",
        "volatility_target": f'weights = {mix}\ntarget = 0.08\nlookback = 12\nmaximum = 1.0\n'
        'defensive = "euro_cash"',
        "trend": f'weights = {mix}\nsignal = "trailing_return"\nlookback = 10\n'
        'defensive = "euro_cash"',
        "momentum": f"blocks = {both}\nlookback = 6\nskip = 0\nhold = 1",
        "dual_momentum": f'blocks = {both}\nlookback = 6\nskip = 0\nhold = 1\n'
        'defensive = "euro_cash"',
        "risk_budget": "budgets = { developed_equity = 0.5, euro_gov_10y = 0.5 }",
        "maximum_sharpe": f"blocks = {both}\nshrinkage = 0.5",
        **dict.fromkeys(("inverse_volatility", "minimum_variance"), f"blocks = {both}"),
        **dict.fromkeys(("maximum_diversification", "hrp"), f"blocks = {both}"),
    }  # fmt: skip
    assert set(settings) == set(RULES)
    estimation = (
        '\n[parameters.estimation]\nwindow = "growing"\nmonths = 24\ncovariance = "ewma"\n'
        "decay = 0.97\n"
    )
    rules = list(settings)
    tails = []
    for part, group in enumerate((rules[:6], rules[6:])):
        written = "\n".join(
            f'[parameters.strategies.{r}]\nrule = "{r}"\n{settings[r]}\n' for r in group
        )
        start = PLAIN.index("[parameters.strategies.mix]")
        body = PLAIN[:start] + written + PLAIN[PLAIN.index("[parameters.policy]") :] + estimation
        body = body.replace("real = false", 'real = false\nrisk_free = "euro_cash"')
        tables, _ = _run(_config(tmp_path, body, out=f"part{part}", drop=PLAIN_DROP))
        assert tables["summary"].index.to_list() == group
        assert tables["net_values"].notna().all().all()
        tails.append(tables)
    assert set(tails[1]["summary"]["sample"]) == {"out_of_sample"} | (
        {"in_sample"} if set(rules[6:]) & {"momentum", "dual_momentum"} else set()
    )


def test_estimated_rules_alone_are_out_of_sample(tmp_path: Path) -> None:
    body = PLAIN[: PLAIN.index("[parameters.strategies.mix]")] + (
        '[parameters.strategies.calm]\nrule = "hrp"\nblocks = ["developed_equity", '
        '"euro_gov_10y"]\n\n[parameters.estimation]\nwindow = "rolling"\nmonths = 24\n'
        'covariance = "sample"\n\n'
    )
    body += PLAIN[PLAIN.index("[parameters.policy]") :]
    _, record = _run(_config(tmp_path, body, drop=PLAIN_DROP))
    outputs = record["outputs"]
    assert isinstance(outputs, dict)
    assert outputs["net_values.csv"]["tag"] == "out_of_sample"
    assert outputs["luck.csv"]["tag"] == "in_sample"  # one was picked after the fact


def test_a_choice_is_judged_on_later_months(tmp_path: Path) -> None:
    config = _config(tmp_path, BODY,
                     replace={'strategy = "strongest"': 'strategy = "strongest"\n'
                              "choose_until = 2020-06-30"})  # fmt: skip
    tables, record = _run(config)
    grid, choice = tables["grid"], tables["choice"]
    outputs = record["outputs"]
    assert isinstance(outputs, dict)
    assert outputs["choice.csv"]["tag"] == "out_of_sample"
    best = grid["sharpe_before"].idxmax()
    assert choice.index.to_list() == ["2020-06"]
    assert choice["cell"].iloc[0] == best
    assert choice["sharpe_after"].iloc[0] == pytest.approx(grid["sharpe_after"].to_dict()[best])
    late = _config(tmp_path, BODY, out="late",
                   replace={'strategy = "strongest"': 'strategy = "strongest"\n'
                            "choose_until = 2030-01-01"})  # fmt: skip
    assert "choose_until must fall inside" in _failure(late)


def _failure(config: Path) -> str:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    return str(result.record["error"])


def test_a_plan_fees_losses_and_trading_limits(tmp_path: Path) -> None:
    extra = """
[parameters.plan]
flow = 100
indexed = true

[parameters.losses]
carry_years = 4
fund_assets = ["developed_equity"]

[parameters.trading]
max_turnover = 0.2
min_trade = 0.01
"""
    body = BODY.replace("[parameters.validation]", extra + "\n[parameters.validation]", 1)
    tables, record = _run(_config(tmp_path, body, out="plan"))
    summary = tables["summary"]
    assert {"money_weighted_return", "depleted_on"} <= set(summary.columns)
    assert (tables["trades"]["turnover"] <= 0.2 + 1e-9).all()
    assert (summary["fees_paid"] > 0).all()
    notice = (tmp_path / "results/plan/NOTICE.txt").read_text(encoding="utf-8")
    assert "never mixed" in notice
    assert record["status"] == "success"


def test_a_start_leaves_earlier_months_to_the_rules(tmp_path: Path) -> None:
    config = _config(
        tmp_path, BODY, replace={"execution_lag = 1": "execution_lag = 1\nstart = 2019-01-01"}
    )
    _, record = _run(config)
    scalars = record["scalars"]
    assert isinstance(scalars, dict)
    assert scalars["first_month"]["value"] == "2019-01"
    early = _config(
        tmp_path,
        BODY,
        out="early",
        replace={"execution_lag = 1": "execution_lag = 1\nstart = 2016-01-01"},
    )
    assert re.search(r"needs \d+ months before 2016-01.*first possible start", _failure(early))


def test_a_plan_that_empties_it_at_once(tmp_path: Path) -> None:
    body = PLAIN + "\n[parameters.plan]\nflow = -9000\nindexed = false\n"
    assert "strategy mix: the plan empties it at once" in _failure(
        _config(tmp_path, body, drop=PLAIN_DROP)
    )


def test_native_currency(tmp_path: Path) -> None:
    body = PLAIN.replace('"developed_equity", "euro_gov_10y", "euro_cash"',
                         '"euro_gov_10y", "euro_cash"').replace('"EUR"', '"native"')  # fmt: skip
    body = body.replace("developed_equity = 0.6\neuro_gov_10y = 0.4", "euro_gov_10y = 1")
    _, record = _run(_config(tmp_path, body, drop=(*PLAIN_DROP, "kf_developed", "ecb_fx")))
    assert record["status"] == "success"


STRONGEST = 'rule = "dual_momentum"\nblocks = ["developed_equity", "us_equity", "euro_gov_10y"]'


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("real = true", "real = true\nstart = 2020-01-01\nend = 2019-01-01", "start must not"),
        ('"us_equity", "euro_gov_10y", "euro_cash"]', '"us_equity", "euro_gov_10y"]', "euro_cash"),
        ("initial_value = 10000", "initial_value = 0", "initial_value must be positive"),
        ("capital_gains_tax = 0.26", "capital_gains_tax = 1.0", r"in \[0, 1\)"),
        ("decide_every = 1", "decide_every = 0", "decide_every"),
        ("[parameters.strategies.calm]", "[parameters.strategies.benchmark]", "its own table"),
        ("[parameters.strategies.calm.weights]", "[parameters.strategies.benchmark.weights]",
         "its own table|rule|weights"),
        (STRONGEST, STRONGEST.replace("dual_momentum", "luck"), "rule must be one of"),
        ("hold = 1\n", "hold = 4\n", "strategies.strongest.*hold"),
        ("skip = 1", "skip = 12", "strategies.strongest.*skip"),
        ("maximum = 1.0", "maximum = 1.5", "strategies.calm.*maximum"),
        ("max_weight = 0.8", "max_weight = 0.2", "strategies.least_risk: no weights"),
        ("[parameters.limits]", "[parameters.limits]\nbounds = 3", "limits.bounds must be"),
        ("cash = 0.005", "cash = 1.0", "yearly fee of euro_cash"),
        ("[parameters.fees.by_block]", "[parameters.fees.by_block]\neuro_cash = 0.01",
         "a fee of its own"),
        ("[parameters.fees.by_block]", "[parameters.fees.by_block]\ngold = 0.01", "gold"),
        ("vary_by = [0.5, 1.5]", "vary_by = [1.0]", "above 0 and not 1"),
        ("vary_by = [0.5, 1.5]", "vary_by = [0.5, 0.5]", "different numbers"),
        ("vary_by = [0.5, 1.5]", "vary_by = []", "different numbers"),
        ('strategy = "strongest"', 'strategy = "weakest"', "no strategy is named"),
        ("lookback = [6, 9, 12]\nhold = [1, 2]", "", "at least one setting"),
        ("lookback = [6, 9, 12]", f"lookback = {list(range(2, 110))}", "at most 200"),
        ("lookback = [6, 9, 12]", "target = [0.1, 0.2]", "no setting"),
        ("months = 24", "months = 3", "more than 3 months"),
        ('covariance = "ledoit_wolf"', 'covariance = "ewma"', "decay"),
        ('type = "threshold"\nband = 0.05\nto = "target"', 'type = "buy_and_hold"',
         "never rebalancing"),
        ('rule = "minimum_variance"', 'rule = "maximum_sharpe"\nshrinkage = 2', "shrinkage"),
    ],
)  # fmt: skip
def test_configs_that_are_refused(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, BODY, replace={old: new}), kinds=KINDS)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("[parameters.plan]\nflow = 100\nindexed = true\n", "set real = true"),
        ("[parameters.fees]\ncash = 0.01\n", "no chosen block is cash"),
        ("[parameters.benchmark]\nweights = { gold = 1 }\n", "benchmark.weights"),
        ("[parameters.benchmark]\nweights = 3\n", "must be a table block = number"),
        ('[parameters.losses]\ncarry_years = 4\nfund_assets = ["gold"]\n', "losses.fund_assets"),
        ("[parameters.trading]\nmax_turnover = 0\n", "turnover"),
        ("[parameters.validation]\nsubperiods = 1\n", "subperiods"),
    ],
)
def test_tables_that_are_refused(tmp_path: Path, extra: str, message: str) -> None:
    body = PLAIN.replace(', "euro_cash"', "") + "\n" + extra
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, body, drop=(*PLAIN_DROP, "eonia", "estr")),
                            kinds=KINDS)  # fmt: skip


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"strategies": {}}, "one table per strategy"),
        ({"strategies": {"a": 3}}, "strategies.a must be a table"),
        ({"strategies": {f"s{i}": {"rule": "fixed", "weights": {"euro_cash": 1.0}}
                         for i in range(7)}}, "at most 6"),
        ({"strategies": {"a": {"rule": "hrp", "blocks": "euro_cash"}}}, "must be a list"),
        ({"strategies": {"a": {"rule": "hrp", "blocks": ["euro_cash", "euro_gov_10y"]}}},
         r"parameters.estimation"),
        ({"policy": 3}, "policy must be a table"),
        ({"blocks": ["jst_equity_usa"], "currency": "native"}, "month by month"),
        ({"blocks": ["us_equity", "euro_cash"], "currency": "native"}, "one currency"),
        ({"risk_free": "gold"}, "risk_free"),
    ],
)  # fmt: skip
def test_parameters_that_are_refused(change: dict[str, object], message: str) -> None:
    base: dict[str, object] = {
        "blocks": ["euro_gov_10y", "euro_cash"], "currency": "EUR", "real": False,
        "strategies": {"a": {"rule": "fixed", "weights": {"euro_cash": 1.0}}},
        "decide_every": 1, "execution_lag": 1, "policy": {"type": "trade_on_signal"},
        "costs": {"proportional": 0.0, "fixed": 0.0}, "capital_gains_tax": 0.0,
        "initial_value": 1000,
    }  # fmt: skip
    assert kind.KIND.parse(base)
    with pytest.raises(ValidationError, match=message):
        kind.KIND.parse(base | change)


def test_maximum_sharpe_needs_the_risk_free_block() -> None:
    base: dict[str, object] = {
        "blocks": ["euro_gov_10y", "us_equity", "euro_cash"], "currency": "EUR", "real": False,
        "strategies": {"a": {"rule": "maximum_sharpe", "shrinkage": 0.5,
                             "blocks": ["euro_gov_10y", "euro_cash"]}},
        "estimation": {"window": "growing", "months": 24, "covariance": "sample"},
        "decide_every": 1, "execution_lag": 1, "policy": {"type": "trade_on_signal"},
        "costs": {"proportional": 0.0, "fixed": 0.0, "by_block": {"us_equity": 0.01}},
        "capital_gains_tax": 0.0, "initial_value": 1000,
    }  # fmt: skip
    with pytest.raises(ValidationError, match="needs risk_free"):
        kind.KIND.parse(base)
    with pytest.raises(ValidationError, match="leave the risk-free block out"):
        kind.KIND.parse(base | {"risk_free": "euro_cash"})


def test_the_command_line_runs_the_example(tmp_path: Path) -> None:
    assert main(["run", str(_config(tmp_path, BODY))]) == 0
    record = json.loads((tmp_path / "results/run/record.json").read_text(encoding="utf-8"))
    assert math.isfinite(record["scalars"]["deflated_probability"]["value"])

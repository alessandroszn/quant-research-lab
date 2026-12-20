"""Kind ``backtest_lab`` with a margin account (design note 22.7), on the example files."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
EXAMPLE = (ROOT / "configs/experiments/example_backtest_lab.toml").read_text(encoding="utf-8")
HEAD = EXAMPLE.split("[parameters]", 1)[0].replace("../../examples", (ROOT / "examples").as_posix())
BODY = """
blocks = ["developed_equity", "euro_gov_10y"]
currency = "EUR"
real = false
decide_every = 1
execution_lag = 1
capital_gains_tax = 0.26
initial_value = 10000

[parameters.strategies.long_short]
rule = "fixed"

[parameters.strategies.long_short.weights]
developed_equity = 1.3
euro_gov_10y = -0.3

[parameters.strategies.mix]
rule = "fixed"

[parameters.strategies.mix.weights]
developed_equity = 0.6
euro_gov_10y = 0.4

[parameters.strategies.least_risk]
rule = "minimum_variance"
blocks = ["developed_equity", "euro_gov_10y"]

[parameters.estimation]
window = "rolling"
months = 24
covariance = "sample"

[parameters.policy]
type = "calendar"
every = 12

[parameters.costs]
proportional = 0.001
fixed = 0.0

[parameters.financing]
cash = "euro_cash"
credit_spread = 0.0
debit_spread = 0.01
initial_margin = 0.5
maintenance_margin = 0.25

[parameters.financing.borrow_fee]
rate = 0.01
sensitivity = [0, 1, 3]
"""


def _config(tmp: Path, *, out: str = "run", replace: Mapping[str, str] | None = None) -> Path:
    body = BODY
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    folder = (tmp / "results" / out).as_posix()
    path = tmp / f"{out}.toml"
    path.write_text(f'{HEAD}\n[parameters]{body}\n[output]\ndirectory = "{folder}"\n', "utf-8")
    return path


def _run(config: Path) -> dict[str, pd.DataFrame]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assert "A margin account" in str(result.record["notice"])
    return {f.stem: pd.read_csv(f, index_col=0) for f in result.output_dir.glob("*.csv")}


def _at(table: pd.DataFrame, row: str, column: str) -> float:
    return float(table[column].to_dict()[row])


def test_a_long_short_strategy_next_to_long_only_ones(tmp_path: Path) -> None:
    tables = _run(_config(tmp_path))
    summary = tables["summary"]
    assert _at(summary, "long_short", "borrow_fees_paid") > 0
    assert _at(summary, "mix", "borrow_fees_paid") == 0.0
    assert _at(summary, "least_risk", "interest_paid") == 0.0  # fully invested, no cash
    assert _at(summary, "long_short", "mean_exposure") > 1.5
    assert _at(summary, "mix", "mean_exposure") == pytest.approx(1.0)
    weights = tables["weights"]
    held = weights[weights["strategy"] == "long_short"].drop(columns="strategy")
    assert (held["euro_gov_10y"] < 0).all()
    borrowed = tables["borrow_sensitivity"]
    assert set(borrowed.index) == {"long_short"}  # only the strategy with a short
    assert borrowed["multiplier"].tolist() == [0.0, 1.0, 3.0]
    stated = borrowed[borrowed["multiplier"] == 1.0].iloc[0]
    assert stated["final_value"] == pytest.approx(_at(summary, "long_short", "final_value"))
    assert borrowed["final_value"].is_monotonic_decreasing


def test_the_value_if_sold_pays_to_close_the_short(tmp_path: Path) -> None:
    summary = _run(_config(tmp_path))["summary"]
    assert _at(summary, "long_short", "value_if_sold") < _at(summary, "long_short", "final_value")


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        ({"developed_equity = 1.3": "developed_equity = 2.0"}, "long_short.weights: gross"),
        ({"rate = 0.01\n": "rate = 0.01\nby_block = { us_equity = 0.02 }\n"}, "by_block"),
        (
            {'blocks = ["developed_equity", "euro_gov_10y"]\ncurrency':
                'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]\ncurrency'},
            "leave it out of blocks",
        ),
        ({"[parameters.policy]": "[parameters.plan]\nflow = 100\nindexed = false\n\n"
          "[parameters.policy]"}, "a plan is not modelled"),
    ],
)  # fmt: skip
def test_bad_margin_accounts_are_refused(
    tmp_path: Path, replace: dict[str, str], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, replace=replace), kinds=KINDS)


def test_without_financing_a_short_is_still_refused(tmp_path: Path) -> None:
    body_end = BODY.index("[parameters.financing]")
    path = _config(tmp_path, replace={BODY[body_end:]: ""})
    with pytest.raises(ValidationError, match="not negative"):
        validate_experiment(path, kinds=KINDS)

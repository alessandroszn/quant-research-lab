"""Kind ``history_lab`` with a margin account (design note 22.7), on the synthetic example files."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import pytest

from qrlab.cli import main
from qrlab.core.errors import ValidationError
from qrlab.experiments import validate_experiment
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
BLOCKS = ROOT / "examples" / "data" / "blocks"
MONTHLY = {
    "kf_us": "F-F_Research_Data_Factors_CSV.zip",
    "kf_developed": "Developed_3_Factors_CSV.zip",
    "ecb_fx": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp": "hicp_euro_area.csv",
    "yc_9y": "yc_aaa_spot_9y.csv",
    "yc_10y": "yc_aaa_spot_10y.csv",
}
PARAMETERS = """[parameters]
blocks = ["developed_equity", "euro_gov_10y"]
currency = "EUR"
real = true
capital_gains_tax = 0.26
initial_value = 10000
horizons = [1, 3, 5]

[parameters.weights]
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
    tmp: Path,
    *,
    out: str = "run",
    inputs: Mapping[str, str] = MONTHLY,
    body: str = PARAMETERS,
    replace: Mapping[str, str] | None = None,
) -> Path:
    for old, new in (replace or {}).items():
        assert old in body, old
        body = body.replace(old, new)
    lines = "\n".join(f'{k} = "{(BLOCKS / v).as_posix()}"' for k, v in inputs.items())
    text = (
        '[experiment]\nname = "lab"\nkind = "history_lab"\nhypothesis = "descriptive"\n\n'
        f"[inputs]\n{lines}\n\n{body}\n"
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"lab-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


FINANCING = """
[parameters.financing]
cash = "euro_cash"
credit_spread = 0.0
debit_spread = 0.0
initial_margin = 0.5
maintenance_margin = 0.25

[parameters.financing.borrow_fee]
rate = 0.01
"""
LONG_SHORT = {
    "developed_equity = 0.6": "developed_equity = 1.3",
    "euro_gov_10y = 0.4": "euro_gov_10y = -0.3",
}


def _run(tmp: Path, out: str, body: str, replace: dict[str, str] | None = None) -> Path:
    assert main(["run", str(_config(tmp, out=out, body=body, replace=replace))]) == 0
    return tmp / "results" / out


def _scalars(folder: Path) -> dict[str, object]:
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    return {k: v["value"] for k, v in record["scalars"].items()}


def test_a_long_short_portfolio_through_history(tmp_path: Path) -> None:
    out = _run(tmp_path, "ls", PARAMETERS + FINANCING, LONG_SHORT)
    path = pd.read_csv(out / "path.csv", index_col=0, parse_dates=True)
    assert {"exposure", "cash_weight"} <= set(path.columns)
    first = path.iloc[1]
    assert first["exposure"] == pytest.approx(
        abs(first["weight_developed_equity"]) + abs(first["weight_euro_gov_10y"])
    )
    assert first["cash_weight"] == pytest.approx(
        1.0 - first["weight_developed_equity"] - first["weight_euro_gov_10y"]
    )
    scalars = _scalars(out)
    assert scalars["borrow_fees_paid"] > 0  # type: ignore[operator]
    assert scalars["margin_call"] == "never"
    assert scalars["wiped_out"] == "no"
    assert scalars["owed"] == 0.0
    table = pd.read_csv(out / "borrow_sensitivity.csv", index_col=0)
    assert table.index.tolist() == [0.0, 1.0, 2.0, 4.0]
    assert table["fee"].tolist() == pytest.approx([0.0, 0.01, 0.02, 0.04])
    stated, free = table.iloc[1], table.iloc[0]
    # the stated fee reproduces the run; a dearer one costs more and ends lower
    assert stated["final_value"] == pytest.approx(path["net"].iloc[-1], rel=1e-12)
    assert stated["borrow_fees_paid"] == pytest.approx(scalars["borrow_fees_paid"])
    assert free["borrow_fees_paid"] == 0.0
    assert table["final_value"].is_monotonic_decreasing
    notice = json.loads((out / "record.json").read_text(encoding="utf-8"))["notice"]
    assert "A margin account" in notice


def test_a_margin_account_with_no_short_and_no_cash_changes_nothing(tmp_path: Path) -> None:
    today = _run(tmp_path, "today", PARAMETERS)
    financed = _run(tmp_path, "financed", PARAMETERS + FINANCING)
    a = pd.read_csv(today / "summary.csv", index_col=0)
    b = pd.read_csv(financed / "summary.csv", index_col=0)
    pd.testing.assert_frame_equal(a, b, rtol=1e-12)
    assert not (financed / "borrow_sensitivity.csv").exists()
    assert _scalars(financed)["interest_paid"] == 0.0


def test_leverage_pays_the_cash_rate_plus_the_spread(tmp_path: Path) -> None:
    replace = {"developed_equity = 0.6": "developed_equity = 1.2"}  # 1.6 in all, cash -0.6
    plain = _run(tmp_path, "plain", PARAMETERS + FINANCING, replace)
    dearer = _run(
        tmp_path, "dearer", PARAMETERS + FINANCING,
        {**replace, "debit_spread = 0.0": "debit_spread = 0.02"},
    )  # fmt: skip
    assert _scalars(dearer)["interest_paid"] > _scalars(plain)["interest_paid"]  # type: ignore[operator]
    end_plain = pd.read_csv(plain / "path.csv")["net"].iloc[-1]
    end_dearer = pd.read_csv(dearer / "path.csv")["net"].iloc[-1]
    assert end_dearer < end_plain
    path = pd.read_csv(plain / "path.csv")
    assert path["cash_weight"].iloc[1] < 0  # the account borrows


@pytest.mark.parametrize(
    ("extra", "replace", "message"),
    [
        ("", {"developed_equity = 0.6": "developed_equity = 2.5"}, "gross exposure 2.9"),
        ("", {"maintenance_margin = 0.25": "maintenance_margin = 0.75"}, "maintenance_margin"),
        ("", {'cash = "euro_cash"': 'cash = "us_cash"'}, "us_cash is in USD"),
        ("", {'cash = "euro_cash"': 'cash = "euro_gov_10y"'}, "not a cash block"),
        ("by_block = { us_equity = 0.02 }\n", {}, "no weight for"),
        ("sensitivity = [1, 1]\n", {}, "distinct numbers"),
        ("sensitivity = [200]\n", {}, "a fee must stay below 1"),
    ],
)
def test_bad_financing_is_refused(
    tmp_path: Path, extra: str, replace: dict[str, str], message: str
) -> None:
    body = PARAMETERS + FINANCING + extra
    path = _config(tmp_path, body=body, replace=replace)
    with pytest.raises(ValidationError, match=message):
        validate_experiment(path, kinds=KINDS)


def test_a_plan_or_the_cash_block_held_is_refused(tmp_path: Path) -> None:
    plan = "\n[parameters.plan]\nflow = 100\nindexed = false\n"
    with pytest.raises(ValidationError, match="a plan is not modelled"):
        validate_experiment(_config(tmp_path, body=PARAMETERS + plan + FINANCING), kinds=KINDS)
    held = {
        'blocks = ["developed_equity", "euro_gov_10y"]':
            'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]',
        "euro_gov_10y = 0.4": "euro_gov_10y = 0.4\neuro_cash = 0.0",
    }  # fmt: skip
    with pytest.raises(ValidationError, match="leave it out of blocks"):
        validate_experiment(
            _config(tmp_path, body=PARAMETERS + FINANCING, replace=held), kinds=KINDS
        )


def test_without_financing_a_short_is_still_refused(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="long only"):
        validate_experiment(_config(tmp_path, replace=LONG_SHORT), kinds=KINDS)

"""Kind ``option_pricing`` with double and partial-time barriers (design note 21.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs" / "experiments" / "example_option_pricing_double_barriers.toml"
GRID = 'method = "crank_nicolson"\n\n[parameters.grid]\nspot_steps = 100\ntime_steps = 100\n'
PATHS = """method = "monte_carlo"

[parameters.monte_carlo]
paths = 8192
generator = "sobol"
antithetic = false
control_variate = true
replications = 8
"""
_HEAD = """[experiment]
name = "x"
kind = "option_pricing"
hypothesis = "descriptive"

[inputs]

[parameters]
model = "black_scholes"
underlying = "x"
currency = "USD"
valuation_date = 2026-01-02
spot = 100.0
volatility = {volatility}
day_count = "ACT/365F"
{extra}
[parameters.rates]
type = "flat"
rate = 0.05

[[parameters.contracts]]
name = "a"
type = "call"
strike = 100
expiry = 2027-01-02
{more}
barrier = {{ {barrier} }}

[output]
directory = "{out}"
"""


def _example(tmp: Path, name: str, extra: str = "", *swaps: tuple[str, str]) -> Path:
    text = EXAMPLE.read_text(encoding="utf-8")
    text = text.replace("../../results/example-option-pricing-double-barriers",
                        (tmp / name).as_posix())  # fmt: skip
    text = text.replace('day_count = "ACT/365F"\n', f'day_count = "ACT/365F"\n{extra}')
    if "monte_carlo" in extra:
        text = text.replace(
            'hypothesis = "descriptive"\n', 'hypothesis = "descriptive"\nseed = 7\n'
        )
    for old, new in swaps:
        assert old in text
        text = text.replace(old, new, 1)
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(config: Path) -> tuple[dict[str, pd.DataFrame], str]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    tables = {p.stem: pd.read_csv(p, index_col=0) for p in result.output_dir.glob("*.csv")}
    return tables, (result.output_dir / "NOTICE.txt").read_text(encoding="utf-8")


def _one(tmp: Path, barrier: str, *, extra: str = "", more: str = "",
         volatility: float = 0.25) -> Path:  # fmt: skip
    path = tmp / "one.toml"
    path.write_text(_HEAD.format(barrier=barrier, extra=extra, more=more, volatility=volatility,
                                 out=(tmp / "one").as_posix()), encoding="utf-8")  # fmt: skip
    return path


VALUES = {"double_out": 1.881584, "double_in": 9.242178, "whole_life": 0.086816,
          "until_july": 1.385656, "from_july_at_once": 0.131529,
          "from_july_crossing": 3.393682}  # fmt: skip


def test_the_example_by_the_formulas(tmp_path: Path) -> None:
    tables, notice = _run(_example(tmp_path, "closed"))
    prices, checks = tables["prices"], tables["checks"]
    assert prices["price"].to_dict() == pytest.approx(VALUES, abs=1e-6)
    assert prices.loc["double_out", "payoff"] == (
        "double barrier, knock-out at 80 and 130, continuous"
    )
    assert prices.loc["until_july", "payoff"] == ("barrier, down_and_out at 90, until 2026-07-02")
    assert "from 2026-07-02, crossing only" in str(prices.loc["from_july_crossing", "payoff"])
    assert checks["passed"].all()
    assert sorted(checks["check"].value_counts().to_dict().items()) == [
        ("formula and integral", 3),
        ("images and sines", 2),
        ("in + out", 1),
    ]
    assert "mirror images" in notice
    assert "bivariate normal" in notice
    profiles = tables["profiles"]
    double = profiles.loc[profiles["contract"] == "double_out", "value"]
    assert (double[(double.index <= 80) | (double.index >= 130)] == 0).all()
    assert (double[(double.index > 80) & (double.index < 130)] > 0).all()
    late = profiles[profiles["contract"] == "from_july_at_once"]["value"]
    assert (late > 0).all()  # not watched today: alive below 90 too


def test_the_example_on_the_grid(tmp_path: Path) -> None:
    tables, _ = _run(_example(tmp_path, "grid", GRID))
    prices = tables["prices"]
    assert prices["price"].to_dict() == pytest.approx(VALUES, abs=0.03)
    columns = ("barrier", "barrier_level", "barrier_upper")
    assert [prices[c]["double_out"] for c in columns] == ["double_knock_out", 80.0, 130.0]
    assert np.isnan(prices["barrier_upper"].to_numpy(float)[prices.index == "whole_life"]).all()
    assert prices.loc["from_july_at_once", "barrier_watched"] == "from 2026-07-02, beyond knocks"
    assert tables["checks"]["passed"].all()
    assert set(tables["checks"]["check"]) == {"closed form"}


def test_the_example_on_paths_with_a_double_barrier_on_dates(tmp_path: Path) -> None:
    dated = ("lower = 80, upper = 130 }", "lower = 80, upper = 130, monitoring = 12 }")
    tables, _ = _run(_example(tmp_path, "paths", PATHS, dated))
    prices, checks = tables["prices"], tables["checks"]
    assert checks["passed"].astype(bool).all()
    assert prices.loc["double_out", "closed_form_kind"] == "none"
    assert prices.loc["double_out", "continuous"] == pytest.approx(1.881584, abs=1e-6)
    assert prices["price"]["double_out"] > 2.5
    assert not checks["check"].eq("BGK").any()
    rest = [name for name in VALUES if name != "double_out"]
    assert (prices.loc[rest, "closed_form_kind"] == "exact").all()


def test_a_run_without_the_new_barriers_keeps_its_columns(tmp_path: Path) -> None:
    tables, notice = _run(_one(tmp_path, 'type = "down_and_out", level = 90', extra=GRID))
    assert not {"barrier_upper", "barrier_watched"} & set(tables["prices"].columns)
    assert "mirror" not in notice


def test_a_pair_that_differs_in_its_watch_is_no_parity(tmp_path: Path) -> None:
    swap = ('type = "double_knock_in", lower = 80', 'type = "double_knock_in", lower = 81')
    tables, _ = _run(_example(tmp_path, "pair", "", swap))
    assert not tables["checks"]["check"].eq("in + out").any()


def test_a_tiny_volatility_is_not_checked(tmp_path: Path) -> None:
    barrier = 'type = "double_knock_out", lower = 80, upper = 130'
    tables, _ = _run(_one(tmp_path, barrier, volatility=0.005))
    row = tables["checks"].iloc[0]
    assert pd.isna(row["passed"])
    assert "not checked" in row["note"]


UNTIL = 'type = "down_and_out", level = 90, watched_until = 2026-07-02'
FROM = 'type = "down_and_out", level = 90, watched_from = 2026-07-02'
DOUBLE = 'type = "double_knock_out", lower = 80, upper = 130'
REFUSED: list[tuple[str, dict[str, Any], str]] = [
    (FROM, {}, "needs at_start"),
    (f'{UNTIL}, at_start = "beyond_knocks"', {}, "at_start goes with watched_from"),
    ('type = "down_and_out", level = 90, at_start = "beyond_knocks"', {}, "at_start goes with"),
    (f"{UNTIL}, watched_from = 2026-07-02", {}, "not both"),
    (f'{FROM}, at_start = "never"', {}, "at_start must be one of"),
    (f"{UNTIL}, rebate = 1", {}, "takes no rebate"),
    (f"{UNTIL}, monitoring = 12", {}, "not on dates"),
    (UNTIL.replace("2026-07-02", "2027-01-02"), {}, "before the expiry"),
    (UNTIL.replace("2026-07-02", "2026-01-02"), {}, "a vanilla one now"),
    (f"{DOUBLE}, rebate = 1", {}, "takes no rebate"),
    (f"{DOUBLE}, level = 90", {}, "level"),
    (f"{DOUBLE}, watched_until = 2026-07-02", {}, "watched_until"),
    ('type = "double_knock_out", lower = 130, upper = 80', {}, "must be below the upper"),
    ('type = "double_knock_out", lower = 101, upper = 130', {}, "not between the barriers"),
    ('type = "down_and_out"', {}, "level"),
    ('type = "sideways", level = 90', {}, "type must be one of"),
    (f"{DOUBLE}, monitoring = 12", {}, "needs Monte Carlo"),
    (f"{DOUBLE}, monitoring = 12", {"extra": GRID}, "needs Monte Carlo"),
    (DOUBLE, {"extra": 'method = "binomial"\nsteps = 10\n'}, "a barrier needs method"),
    (DOUBLE, {"extra": GRID, "more": 'style = "american"'}, "European here"),
    (UNTIL, {"extra": GRID, "more": 'style = "american"'}, "European here"),
]  # fmt: skip


@pytest.mark.parametrize(("barrier", "changes", "message"), REFUSED)
def test_refusals(tmp_path: Path, barrier: str, changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_one(tmp_path, barrier, **changes), kinds=KINDS)


@pytest.mark.parametrize("barrier", [DOUBLE, UNTIL])
@pytest.mark.parametrize("method", ["adi", "monte_carlo", "closed_form"])
def test_heston_refuses_them(tmp_path: Path, barrier: str, method: str) -> None:
    source = {
        "adi": "example_option_pricing_heston_grid.toml",
        "monte_carlo": "example_option_pricing_heston_mc.toml",
        "closed_form": "example_option_pricing_heston.toml",
    }[method]
    text = (ROOT / "configs" / "experiments" / source).read_text(encoding="utf-8")
    text = text[: text.index("[[parameters.contracts]]")] + (
        '[[parameters.contracts]]\nname = "a"\ntype = "call"\nstrike = 100\n'
        f"expiry = 2027-01-02\nbarrier = {{ {barrier} }}\n\n"
    ) + text[text.index("[output]") :]  # fmt: skip
    path = tmp_path / "heston.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError, match="barrier"):
        validate_experiment(path, kinds=KINDS)


def test_the_record_says_the_barriers(tmp_path: Path) -> None:
    config = _one(tmp_path, f'{FROM}, at_start = "crossing_only"')
    out = run_experiment(config, kinds=KINDS, overwrite=False).output_dir
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert "crossing_only" in json.dumps(record)

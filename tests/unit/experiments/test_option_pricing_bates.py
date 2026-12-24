"""Kind ``option_pricing`` with jumps on Heston, the model of Bates (design note 21.3).

The example's one-year call is Broadie and Kaya's (Winter Simulation Conference 2004, Table 2,
model SVJ), printed 6.7578. Every other value is checked against the library it calls, bit for
bit, and every refusal of the note against its words. Runs without the table are Heston's, in
``test_option_pricing_heston.py``.
"""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    Barrier,
    BarrierKind,
    DayCount,
    ExerciseStyle,
    FlatRate,
    HestonParameters,
    Market,
    OptionContract,
    OptionType,
    PriceJumps,
    contract_seed,
    heston,
    heston_monte_carlo,
    heston_sensitivities,
    heston_smile,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs" / "experiments" / "example_option_pricing_bates.toml"
MODEL = HestonParameters(v0=0.008836, kappa=3.99, theta=0.014, sigma=0.27, rho=-0.79)
JUMPS = PriceJumps(intensity=0.11, average=-0.12, volatility=0.15)
MARKET = Market(date(2026, 1, 2), 100.0, 0.2, FlatRate(0.0319), None, DayCount.ACT_365F)
MONTH, YEAR = date(2026, 2, 2), date(2027, 1, 2)
PATHS = """[parameters.monte_carlo]
paths = 8192
generator = "pseudo"
antithetic = true
control_variate = true
scheme = "qe_m"
steps = 16

[parameters.rates]"""
ON_PATHS = """[[parameters.contracts]]
name = "put_90"
type = "put"
strike = 90
expiry = 2027-01-02

[[parameters.contracts]]
name = "watched"
type = "put"
strike = 100
expiry = 2027-01-02
barrier = { type = "down_and_out", level = 85 }

"""


def _option(kind: OptionType, strike: float, expiry: date,
            barrier: Barrier | None = None) -> OptionContract:  # fmt: skip
    return OptionContract(kind, ExerciseStyle.EUROPEAN, strike, expiry, "x", "USD", barrier)


def _config(tmp: Path, name: str, **changes: str) -> Path:
    text = EXAMPLE.read_text(encoding="utf-8")
    for old, new in changes.items():
        assert old in text, old
        text = text.replace(old, new, 1)
    start = text.index('directory = "')
    text = text[:start] + f'directory = "{(tmp / name).as_posix()}"\n'
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _paths_config(tmp: Path, name: str = "paths") -> Path:
    path = _config(tmp, name, **{'"closed_form"': '"monte_carlo"', "[parameters.rates]": PATHS,
                                 'hypothesis = "descriptive"': 'hypothesis = "descriptive"\n'
                                 "seed = 213"})  # fmt: skip
    text = path.read_text(encoding="utf-8")
    first, last = text.index("[[parameters.contracts]]"), text.index("[output]")
    path.write_text(text[:first] + ON_PATHS + text[last:], encoding="utf-8")
    return path


def _run(config: Path) -> tuple[Path, dict[str, Any]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = json.loads((result.output_dir / "record.json").read_text(encoding="utf-8"))
    return result.output_dir, record


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0)


@pytest.fixture(scope="module")
def closed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_config(tmp_path_factory.mktemp("bates"), "closed"))


@pytest.fixture(scope="module")
def paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_paths_config(tmp_path_factory.mktemp("bates")))


# --- by the characteristic function -----------------------------------------------------------


def test_the_example_gives_the_published_call(closed: tuple[Path, dict[str, Any]]) -> None:
    prices = _csv(closed[0], "prices")
    assert prices.loc["call_100", "price"] == pytest.approx(6.7578, abs=5e-5)
    assert prices.loc["call_100", "delta"] == pytest.approx(0.6976, abs=5e-5)
    assert prices.loc["call_100", "gamma"] == pytest.approx(0.0264, abs=5e-5)


def test_every_value_is_the_librarys(closed: tuple[Path, dict[str, Any]]) -> None:
    prices = _csv(closed[0], "prices")
    contract = _option(OptionType.PUT, 90.0, MONTH)
    row = prices.loc["put_90_one_month"]
    assert row["price"] == heston(contract, MARKET, MODEL, JUMPS).price
    assert row["without_jumps"] == heston(contract, MARKET, MODEL).price
    for name, value in heston_sensitivities(contract, MARKET, MODEL, JUMPS).items():
        assert row[f"d_{name}"] == value
    assert row["price"] > 10 * row["without_jumps"]  # what the jumps are for


def test_every_check_passes_and_the_tables_have_names(
    closed: tuple[Path, dict[str, Any]], paths: tuple[Path, dict[str, Any]]
) -> None:
    for out, record in (closed, paths):
        assert (_csv(out, "checks")["passed"].dropna() == True).all()  # noqa: E712
        assert_labelled(record, out)


def test_the_jumps_table_is_the_notes_example(closed: tuple[Path, dict[str, Any]]) -> None:
    table = _csv(closed[0], "jumps")
    assert table.index.name == "years"
    assert list(table["expiry"]) == [MONTH.isoformat(), YEAR.isoformat()]
    month, year = table.iloc[0], table.iloc[1]
    assert (month.name, year.name) == pytest.approx((31 / 365, 1.0))
    assert year["log_mean"] == pytest.approx(-0.139083, abs=1e-6)
    assert year["yearly_variance"] == pytest.approx(0.004603, abs=1e-6)
    assert year["no_jump"] == pytest.approx(0.8958, abs=1e-4)
    assert year["expected_jumps"] == pytest.approx(0.11)
    assert month["no_jump"] == pytest.approx(math.exp(-0.11 * 31 / 365))


def test_the_smile_has_both_volatilities(closed: tuple[Path, dict[str, Any]]) -> None:
    smile = _csv(closed[0], "smile")
    month = smile[smile["expiry"] == MONTH.isoformat()]
    inputs = {"forward": float(month["forward"].iloc[0]), "strikes": month["strike"].to_numpy(),
              "time": 31 / 365, "discount": math.exp(-0.0319 * 31 / 365),
              "parameters": MODEL}  # fmt: skip
    for column, jumps in (("implied_volatility", JUMPS), ("without_jumps", None)):
        expected = heston_smile(jumps=jumps, **inputs)  # type: ignore[arg-type]
        np.testing.assert_allclose(month[column], expected, rtol=1e-9)
    low = month[month.index == -0.4].iloc[0]
    assert low["implied_volatility"] > low["without_jumps"] + 0.05


def test_the_run_says_what_it_did(closed: tuple[Path, dict[str, Any]],
                                  paths: tuple[Path, dict[str, Any]]) -> None:  # fmt: skip
    for _, record in (closed, paths):
        assert "0.11 times a year on average, by -12 % on average" in record["notice"]
        assert "a standard deviation of 15 % in the logarithm" in record["notice"]
        assert "its difference mixes the jumps' shape with the variance they add" \
            in record["notice"]  # fmt: skip


# --- on paths ---------------------------------------------------------------------------------


def test_every_path_value_is_the_librarys(paths: tuple[Path, dict[str, Any]]) -> None:
    prices = _csv(paths[0], "prices")
    put = _option(OptionType.PUT, 90.0, YEAR)
    watched = _option(OptionType.PUT, 100.0, YEAR, Barrier(BarrierKind.DOWN_AND_OUT, 85.0))
    for name, contract in (("put_90", put), ("watched", watched)):
        for jumps, value, error in ((JUMPS, "price", "standard_error"),
                                    (None, "without_jumps", "without_jumps_error")):  # fmt: skip
            found = heston_monte_carlo(contract, MARKET, MODEL, scheme="qe_m", steps=16,
                                       paths=8192, antithetic=True, control_variate=True,
                                       seed=contract_seed(213, name), jumps=jumps)  # fmt: skip
            if name == "put_90" and jumps is None:
                assert prices.loc[name, value] == found.vanilla
                assert np.isnan(prices[error].to_numpy(dtype=float)[0])
            else:
                assert prices.loc[name, value] == found.price.value
                assert prices.loc[name, error] == found.price.standard_error


def test_a_barrier_with_jumps_is_not_checked_and_says_why(
    paths: tuple[Path, dict[str, Any]],
) -> None:
    checks = _csv(paths[0], "checks").set_index("contract")
    assert list(checks["passed"].isna()) == [False, True]
    assert list(checks.index) == ["put_90", "watched"]
    assert "with jumps a barrier has neither a closed form nor a grid" in str(
        checks.loc["watched", "note"]
    )


def test_the_profiles_and_the_steps_have_the_jumps(paths: tuple[Path, dict[str, Any]]) -> None:
    profiles = _csv(paths[0], "profiles")
    at_spot = profiles[(profiles["contract"] == "put_90") & (profiles.index == 100.0)]
    put = _option(OptionType.PUT, 90.0, YEAR)
    exact = heston(put, MARKET, MODEL, JUMPS).price
    assert at_spot["closed_form"].iloc[0] == exact
    steps = _csv(paths[0], "step_bias")
    assert set(steps[steps["contract"] == "put_90"]["reference"]) == {exact}


# --- refusals ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new", "words"),
    [
        ("intensity = 0.11", "intensity = -1.0", "intensity must be at least zero"),
        ("average = -0.12", "average = -1.0", "average must be above -1"),
        ("average = -0.12", "", r"jumps: missing \['average'\]"),
        ('method = "closed_form"', 'method = "adi"', 'method = "adi" has no jumps'),
        ("strike = 90\n", 'strike = 90\nstyle = "american"\n',
         "contract put_90_one_month: American exercise with jumps"),
        ('model = "heston"', 'model = "black_scholes"\nvolatility = 0.2', "belongs to model"),
    ],
)  # fmt: skip
def test_what_jumps_do_not_go_with_is_refused(tmp_path: Path, old: str, new: str,
                                              words: str) -> None:  # fmt: skip
    with pytest.raises(ValidationError, match=words):
        validate_experiment(_config(tmp_path, "refused", **{old: new}), kinds=KINDS)


def test_jumps_need_heston(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    first, last = text.index("[parameters.heston]"), text.index("[parameters.jumps]")
    path = tmp_path / "bs.toml"
    text = text[:first] + text[last:]
    text = text.replace('model = "heston"', 'model = "black_scholes"\nvolatility = 0.2')
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError, match=r'\[parameters.jumps\] adds jumps to model = "hes'):
        validate_experiment(path, kinds=KINDS)


def test_too_many_jumps_on_paths_are_refused(tmp_path: Path) -> None:
    path = _paths_config(tmp_path)
    text = path.read_text(encoding="utf-8").replace("intensity = 0.11", "intensity = 500")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValidationError, match="contract put_90: the paths take at most 200"):
        validate_experiment(path, kinds=KINDS)


def test_a_run_without_the_table_has_none_of_the_new_columns(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    first, last = text.index("[parameters.jumps]"), text.index("[parameters.rates]")
    start = text.index('directory = "')
    text = text[:first] + text[last:start] + f'directory = "{(tmp_path / "plain").as_posix()}"\n'
    path = tmp_path / "plain.toml"
    path.write_text(text, encoding="utf-8")
    out, record = _run(path)
    assert not (out / "jumps.csv").exists()
    assert "without_jumps" not in _csv(out, "prices")
    assert "without_jumps" not in _csv(out, "smile")
    assert "jumps" not in record["notice"]
    contract = _option(OptionType.CALL, 100.0, YEAR)
    assert _csv(out, "prices").loc["call_100", "price"] == heston(contract, MARKET, MODEL).price

"""Kind ``option_pricing`` by Monte Carlo (design note 17.3, step 17.3b).

Every value is checked against the library it calls, bit for bit (the same seed and the same
contract name give the same numbers); the variance reduction against the note's exact
ratios; and every refusal of the note's rules. The examples are the textbook option on
pseudo-random numbers and on Sobol points.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    DayCount,
    ExerciseStyle,
    FlatRate,
    Market,
    OptionContract,
    OptionType,
    black_scholes,
    contract_seed,
    monte_carlo_value,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _monte_carlo_options as mc

ROOT = Path(__file__).parents[3]
PSEUDO = ROOT / "configs" / "experiments" / "example_option_pricing_monte_carlo.toml"
SOBOL = ROOT / "configs" / "experiments" / "example_option_pricing_sobol.toml"
MARKET = Market(date(2026, 1, 2), 100.0, 0.20, FlatRate(0.05), None, DayCount.ACT_365F)
STRIKES = {"call_100": (OptionType.CALL, 100.0), "put_100": (OptionType.PUT, 100.0),
           "call_110": (OptionType.CALL, 110.0), "put_90": (OptionType.PUT, 90.0)}  # fmt: skip


def _config(tmp: Path, source: Path, name: str, **replace: str) -> Path:
    text = source.read_text(encoding="utf-8")
    for old, new in replace.items():
        assert old in text, old
        text = text.replace(old, new, 1)
    start = text.index('directory = "')
    end = text.index('"', start + len('directory = "'))
    text = text[:start] + f'directory = "{(tmp / name).as_posix()}"' + text[end + 1 :]
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(config: Path) -> tuple[Path, dict[str, Any]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = json.loads((result.output_dir / "record.json").read_text(encoding="utf-8"))
    return result.output_dir, record


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0)


def _contract(name: str) -> OptionContract:
    kind, strike = STRIKES[name]
    return OptionContract(kind, ExerciseStyle.EUROPEAN, strike, date(2027, 1, 2), "x", "USD")


@pytest.fixture(scope="module")
def pseudo(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_config(tmp_path_factory.mktemp("mc"), PSEUDO, "pseudo"))


@pytest.fixture(scope="module")
def sobol(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_config(tmp_path_factory.mktemp("mc"), SOBOL, "sobol"))


def test_the_pseudo_random_example(pseudo: tuple[Path, dict[str, Any]]) -> None:
    out, record = pseudo
    assert record["seed"] == 17
    prices = _csv(out, "prices")
    assert list(prices.index) == list(STRIKES)
    for name in STRIKES:
        expected = monte_carlo_value(_contract(name), MARKET, paths=65_536, generator="pseudo",
                                     antithetic=True, control_variate=True, replications=None,
                                     seed=contract_seed(17, name))  # fmt: skip
        row = prices.loc[name]
        assert row["price"] == pytest.approx(expected.price.value, rel=1e-14)
        assert row["price_standard_error"] == pytest.approx(expected.price.standard_error,
                                                            rel=1e-12)  # fmt: skip
        assert row["gamma"] == pytest.approx(expected.gamma.value, rel=1e-12)
        assert row["vega_per_point"] == pytest.approx(expected.vega.value / 100, rel=1e-12)
        assert row["theta_per_day"] == pytest.approx(expected.theta.value / 365, rel=1e-12)
        low, high = expected.price.interval(0.95)
        assert (row["price_lower"], row["price_upper"]) == pytest.approx((low, high))
    assert set(prices["method"]) == {"monte_carlo"}
    assert set(prices["generator"]) == {"pseudo"}
    assert prices["replications"].isna().all()
    assert prices["antithetic"].all()
    assert prices["control_variate"].all()
    checks = _csv(out, "checks")
    assert len(checks) == 36  # the price and eight Greeks, four contracts
    assert checks["passed"].all()
    assert set(checks.loc[checks["contract"] == "call_100", "check"]) == {
        "price", "delta (pathwise)", "gamma (mixed)", "vega (pathwise)", "theta (pathwise)",
        "rho (pathwise)", "delta (likelihood ratio)", "gamma (likelihood ratio)",
        "vega (likelihood ratio)",
    }  # fmt: skip
    price = checks.loc["price: call_100"]
    assert price["second_route"] == pytest.approx(black_scholes(_contract("call_100"),
                                                                MARKET).price)  # fmt: skip
    se = float(prices.to_dict("index")["call_100"]["price_standard_error"])
    assert price["tolerance"] == pytest.approx(3.890592 * se, rel=1e-6)
    assert "(normal)" in price["note"]
    scalars = record["scalars"]
    assert scalars["checks_passed"]["value"] == 36.0
    assert scalars["checks_failed"]["value"] == 0.0
    assert "36 checks fails with a probability of 0.4%" in record["notice"]
    assert "antithetic pairs and a control variate" in record["notice"]


def test_the_greeks_table(pseudo: tuple[Path, dict[str, Any]]) -> None:
    out, _ = pseudo
    greeks = _csv(out, "greeks")
    assert len(greeks) == 32
    call = greeks[greeks["contract"] == "call_100"].set_index(["greek", "estimator"])
    exact = black_scholes(_contract("call_100"), MARKET)
    assert call.loc[("delta", "pathwise"), "closed_form"] == pytest.approx(exact.delta)
    variance = call["variance_per_path"]
    # Measured, not assumed: plain, the likelihood ratio needs 6 to 13 times the paths (17.3a);
    # with antithetic pairs and the control, a pair's likelihood-ratio delta is nearly
    # quadratic in Z, like the control, which then removes almost all of its variance.
    assert variance[("delta", "likelihood ratio")] < variance[("delta", "pathwise")] / 5
    assert variance[("gamma", "likelihood ratio")] > 10 * variance[("gamma", "mixed")]
    assert variance[("vega", "likelihood ratio")] > 10 * variance[("vega", "pathwise")]
    row = call.to_dict("index")[("delta", "pathwise")]
    assert row["distance"] == pytest.approx(
        (row["estimate"] - row["closed_form"]) / row["standard_error"]
    )
    assert row["variance_per_path"] == pytest.approx(row["standard_error"] ** 2 * 65_536)


def test_the_variance_reduction_table(pseudo: tuple[Path, dict[str, Any]]) -> None:
    out, _ = pseudo
    table = _csv(out, "variance_reduction")
    assert len(table) == 24
    call = table[table["contract"] == "call_100"]
    assert list(call.index) == ["pseudo-random", "pseudo-random, antithetic",
                                "pseudo-random, control",
                                "pseudo-random, antithetic and control", "Sobol",
                                "Sobol, control"]  # fmt: skip
    ratio = call["variance_ratio"]
    assert ratio["pseudo-random"] == pytest.approx(1.0)
    assert ratio["pseudo-random, antithetic"] == pytest.approx(2.0040, rel=0.1)  # exact 2.0040
    assert ratio["pseudo-random, control"] == pytest.approx(6.8827, rel=0.1)  # exact 6.8827
    assert ratio["pseudo-random, antithetic and control"] > ratio["pseudo-random, control"]
    assert ratio["Sobol"] > 50
    assert ratio["Sobol, control"] > ratio["Sobol"]
    sobol = call.loc["Sobol"]
    assert (sobol["paths"], sobol["replications"]) == (4_096, 16)  # 65,536 numbers either way
    assert call.loc["pseudo-random", "paths"] == 65_536
    assert call["note"].isna().all()  # every way was run


def test_the_convergence_and_profiles(pseudo: tuple[Path, dict[str, Any]]) -> None:
    out, _ = pseudo
    convergence = _csv(out, "convergence")
    call = convergence[convergence["contract"] == "call_100"]
    assert list(call.index) == [1_024 * 2**k for k in range(7)]
    errors = call["standard_error"].to_numpy()
    assert errors[:-1] / errors[1:] == pytest.approx([2**0.5] * 6, rel=0.15)  # 1 / sqrt(N)
    assert (call["lower"] < call["value"]).all()
    assert (call["value"] < call["upper"]).all()
    assert call["reference"].iloc[0] == pytest.approx(10.450584, abs=1e-6)
    prices = _csv(out, "prices")
    assert call["value"].iloc[-1] == prices.loc["call_100", "price"]
    profiles = _csv(out, "profiles")
    assert len(profiles) == 4 * 41
    assert {"value", "standard_error", "payoff_at_expiry", "delta", "gamma"} <= set(
        profiles.columns
    )
    at_spot = profiles[(profiles["contract"] == "put_90") & (profiles.index == 100.0)]
    assert at_spot["value"].iloc[0] == prices.loc["put_90", "price"]  # the same numbers


def test_the_sobol_example(sobol: tuple[Path, dict[str, Any]]) -> None:
    out, record = sobol
    prices = _csv(out, "prices")
    expected = monte_carlo_value(_contract("put_100"), MARKET, paths=16_384, generator="sobol",
                                 antithetic=False, control_variate=True, replications=16,
                                 seed=contract_seed(17, "put_100"))  # fmt: skip
    assert prices.loc["put_100", "price"] == pytest.approx(expected.price.value, rel=1e-14)
    assert set(prices["replications"]) == {16}
    checks = _csv(out, "checks")
    assert checks["passed"].all()
    assert "Student-t, 15 degrees of freedom" in str(checks.loc["price: put_100", "note"])
    assert prices["price_standard_error"].max() < 1e-4  # pseudo-random: about 3e-2
    convergence = _csv(out, "convergence")
    assert list(convergence[convergence["contract"] == "put_100"].index) == [
        1_024,
        2_048,
        4_096,
        8_192,
        16_384,
    ]
    assert "16 scramblings of 16,384 Sobol points" in record["notice"]
    table = _csv(out, "variance_reduction")
    assert set(table[table.index == "Sobol"]["paths"]) == {16_384}


def test_the_values_depend_on_the_seed_and_the_name_only(tmp_path: Path) -> None:
    small = {"paths = 65536": "paths = 4096"}
    first, _ = _run(_config(tmp_path, PSEUDO, "first", **small))
    again, _ = _run(_config(tmp_path, PSEUDO, "again", **small))
    for table in ("prices", "checks", "greeks", "variance_reduction", "convergence"):
        assert (first / f"{table}.csv").read_bytes() == (again / f"{table}.csv").read_bytes()
    text = PSEUDO.read_text(encoding="utf-8")
    start = text.index("[[parameters.contracts]]")
    end = text.index("[output]")
    blocks = text[start:end].split("[[parameters.contracts]]")[1:]
    reordered = text[:start] + "".join(f"[[parameters.contracts]]{b}" for b in blocks[::-1])
    path = tmp_path / "source.toml"
    path.write_text(reordered + text[end:], encoding="utf-8")
    flipped, _ = _run(_config(tmp_path, path, "flipped", **small))
    a, b = _csv(first, "prices"), _csv(flipped, "prices")
    assert list(b.index) == list(STRIKES)[::-1]
    pd.testing.assert_frame_equal(a, b.loc[a.index])
    other, _ = _run(_config(tmp_path, PSEUDO, "other", **small, **{"seed = 17": "seed = 18"}))
    assert (_csv(other, "prices")["price"] != a["price"]).all()


def test_a_curve_and_cash_dividends(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, PSEUDO, "curve", **{
        "paths = 65536": "paths = 16384",
        '[parameters.rates]\ntype = "flat"\nrate = 0.05':
            '[parameters.rates]\ntype = "curve"\nmaturities = [0.5, 2.0]\n'
            'rates = [0.03, 0.06]\nbelow_first = "flat"\n\n[parameters.dividends]\n'
            'type = "cash"\npayments = [{ date = 2026-06-01, amount = 1.5 }]',
    }))  # fmt: skip
    assert _csv(out, "checks")["passed"].all()
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert "escrowed model" in record["notice"]


def test_too_few_numbers_for_the_sobol_rows(tmp_path: Path) -> None:
    out, _ = _run(_config(tmp_path, PSEUDO, "few", **{"paths = 65536": "paths = 1024"}))
    table = _csv(out, "variance_reduction")
    sobol = table.loc["Sobol"]
    assert sobol["value"].isna().all()
    assert sobol["note"].str.startswith("not run: fewer than 1024 points").all()
    assert table[table.index == "pseudo-random"]["value"].notna().all()


def test_a_failed_check_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mc, "CHECK_LEVEL", 1e-9)  # a band of almost nothing
    out, record = _run(_config(tmp_path, PSEUDO, "failed", **{"paths = 65536": "paths = 4096"}))
    assert not _csv(out, "checks")["passed"].all()
    assert "checks failed" in record["notice"]
    assert record["scalars"]["checks_failed"]["value"] > 0


def test_settings() -> None:
    settings = mc.parse({"monte_carlo": {"paths": 4096, "generator": "sobol",
                                         "antithetic": False, "control_variate": False,
                                         "replications": 8}})  # fmt: skip
    assert settings.numbers == 4096 * 8
    assert mc.parse({"monte_carlo": {"paths": 5000, "generator": "pseudo", "antithetic": False,
                                     "control_variate": True}}).numbers == 5000  # fmt: skip


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        ({"seed = 17\n": ""}, "with method = monte_carlo, .* uses random numbers"),
        ({'method = "monte_carlo"\n': ""}, "needs that method"),
        (
            {"[parameters.monte_carlo]\n": "steps = 50\n\n[parameters.monte_carlo]\n"},
            "not to monte_carlo",
        ),
        ({"paths = 65536": "paths = 1000"}, "at least 1024 paths"),
        ({"paths = 65536": "paths = 4097"}, "even number of paths"),
        ({"antithetic = true": "antithetic = true\nreplications = 8"}, "only with Sobol"),
        ({'generator = "pseudo"': 'generator = "sobol"'}, "need replications"),
        ({'generator = "pseudo"': 'generator = "halton"'}, "generator"),
        ({"antithetic = true": 'antithetic = "yes"'}, "antithetic"),
        ({'model = "black_scholes"': 'model = "black76"'}, "black_scholes"),
        ({"strike = 100\nexpiry": 'strike = 100\nstyle = "american"\nexpiry'}, "tree or a grid"),
        (
            {
                "strike = 100\nexpiry": 'strike = 100\nbarrier = { type = "down_and_out", '
                "level = 80 }\nexpiry"
            },
            "vanilla ones, not both",  # 17.4c: Monte Carlo values the barrier, not the mix
        ),
        (
            {"strike = 100\nexpiry": "strike = 100\nmarket_price = 10.0\nexpiry"},
            "closed forms only",
        ),
        ({"expiry = 2027-01-02": "expiry = 2025-01-02"}, "after the valuation date"),
    ],
)
def test_refusals(tmp_path: Path, replace: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, PSEUDO, "refused", **replace), kinds=KINDS)


def test_a_seed_is_refused_without_monte_carlo(tmp_path: Path) -> None:
    closed = ROOT / "configs" / "experiments" / "example_option_pricing.toml"
    seeded = {'kind = "option_pricing"': 'kind = "option_pricing"\nseed = 1'}
    config = _config(tmp_path, closed, "closed", **seeded)
    with pytest.raises(ValidationError, match=r"only with method = monte_carlo, .*: remove"):
        validate_experiment(config, kinds=KINDS)
    assert KINDS["option_pricing"].seed_words == (
        "required with method = monte_carlo, or method = adi and an American option, "
        "refused otherwise"
    )

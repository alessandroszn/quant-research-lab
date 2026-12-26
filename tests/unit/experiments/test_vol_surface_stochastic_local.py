"""Kind ``vol_surface`` with stochastic local volatility (design note 21.6).

The library's numbers are tested in ``tests/unit/derivatives/test_stochastic_local.py``. Here the
run's are those numbers, bit for bit: Heston's best fit, mixed, calibrated and valued on the
run's seeds. A weight that misses the surface gives no value, with its reason, and a run without
the new table is unchanged.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.core.errors import ValidationError
from qrlab.derivatives import (
    BarrierKind,
    HestonParameters,
    LeverageOption,
    LocalVolatility,
    OptionType,
    SviSlice,
    VolSurface,
    calibrate_leverage,
    leverage_times,
    leverage_values,
    mixed_parameters,
    repricing_errors,
    repricing_options,
)
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds._stochastic_local import _miss

ROOT = Path(__file__).parents[3]
EXAMPLE = ROOT / "configs" / "experiments" / "example_vol_surface_stochastic_local.toml"
FEWER = {
    "spot_steps = 200": "spot_steps = 60",
    "time_steps = 100": "time_steps = 20",
    "\npaths = 10000\nsteps = 40\n": "\npaths = 200\nsteps = 10\n",
    "starts = 4 ": "starts = 1 ",
    "redraws = 10 ": "redraws = 2 ",
    "\npaths = 20000 ": "\npaths = 1024 ",
    "\nsteps = 100\n": "\nsteps = 10\n",
    "mixing = [0.0, 0.5, 1.0]": "mixing = [1.0, 0.0]",
    "particles = 50000 ": "particles = 2000 ",
    "paths = 200000 ": "paths = 2048 ",
    "steps_per_year = 200": "steps_per_year = 20",
    "steps_between_expiries = 50 ": "steps_between_expiries = 4 ",
    "largest_error = 0.5 ": "largest_error = 9.0 ",
}


def _config(tmp: Path, name: str, changes: dict[str, str], *, bare: bool = False) -> Path:
    text = EXAMPLE.read_text(encoding="utf-8")
    for old, new in changes.items():
        assert text.count(old) == 1, (old, text.count(old))
        text = text.replace(old, new)
    if bare:
        start = text.index("[parameters.stochastic_local]")
        text = text[:start] + text[text.index("[[parameters.contracts]]") :]
    old = 'directory = "../../results/example-vol-surface-stochastic-local"'
    text = text.replace(old, f'directory = "{(tmp / name).as_posix()}"')
    path = tmp / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _run(config: Path) -> tuple[Path, dict[str, Any]]:
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    record = json.loads((result.output_dir / "record.json").read_text(encoding="utf-8"))
    return result.output_dir, record


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / f"{name}.csv", index_col=0, keep_default_na=False, na_values=[""])


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    return _run(_config(tmp_path_factory.mktemp("mixing"), "run", FEWER))


def _model(out: Path) -> LocalVolatility:
    """Rebuild the run's local volatility from what it wrote."""
    fit, carry = _csv(out, "fit"), _csv(out, "forwards")
    slices = tuple(SviSlice(time=float(r["time"]), a=float(r["a"]), b=float(r["b"]),
                            m=float(r["m"]), rho=float(r["rho"]), sigma=float(r["sigma"]))
                   for _, r in fit.iterrows())  # fmt: skip
    return LocalVolatility(VolSurface(slices), 100.0, tuple(carry["discount"].astype(float)),
                           tuple(carry["forward"].astype(float)))  # fmt: skip


def test_the_values_are_the_librarys(run: tuple[Path, dict[str, Any]]) -> None:
    out = run[0]
    model, best = _model(out), _csv(out, "heston").iloc[0]
    fitted = HestonParameters(*(float(best[n]) for n in ("v0", "kappa", "theta", "sigma", "rho")))
    prices, guard = _csv(out, "mixing_prices"), _csv(out, "repricing")
    assert list(dict.fromkeys(prices.index)) == [0.0, 1.0]  # in order, whatever was typed
    contracts = [LeverageOption(OptionType.CALL, 100.0, 1.0, barrier)
                 for barrier in (None, (BarrierKind.DOWN_AND_OUT, 85.0),
                                 (BarrierKind.UP_AND_OUT, 120.0))]  # fmt: skip
    times = leverage_times(model, [1.0], steps_per_year=20, steps_between_expiries=4)
    options = repricing_options(model, 1.0)
    for weight in (0.0, 1.0):
        fine, coarse = (
            calibrate_leverage(model, mixed_parameters(fitted, weight), times=times,
                               particles=2000, seed=np.random.SeedSequence([7, 4]), halved=halved)
            for halved in (False, True)
        )  # fmt: skip
        values = leverage_values([*contracts, *options], fine=fine, coarse=coarse, paths=2048,
                                 seed=np.random.SeedSequence([7, 5]))  # fmt: skip
        rows = prices[prices.index == weight]
        for column, expected in (("value", [v.price.value for v in values[:3]]),
                                 ("standard_error", [v.price.standard_error for v in values[:3]]),
                                 ("bias", [v.bias.value for v in values[:3]])):  # fmt: skip
            np.testing.assert_allclose(rows[column], expected, rtol=1e-7, atol=1e-9)
        errors = repricing_errors(model, options, values[3:])
        written = guard[guard["mixing"] == weight]
        np.testing.assert_allclose(written["error_points"], [100 * e.error for e in errors],
                                   atol=1e-6)  # fmt: skip
        assert list(dict.fromkeys(written["expiry"])) == ["2026-02-02", "2026-04-02",
                                                          "2026-07-02", "2027-01-02"]  # fmt: skip
        assert rows["largest_error_points"].iloc[0] == pytest.approx(
            written["error_points"].abs().max(), rel=1e-12)  # fmt: skip


def test_the_pure_models_stand_beside(run: tuple[Path, dict[str, Any]]) -> None:
    prices, both = _csv(run[0], "prices").set_index("contract"), _csv(run[0], "mixing_prices")
    for _, rows in both.groupby(level=0):
        for column in ("local_volatility_value", "heston_value"):
            np.testing.assert_array_equal(rows[column], prices.loc[rows["contract"], column])
    assert both["reason"].isna().all()


def test_the_leverage_table(run: tuple[Path, dict[str, Any]]) -> None:
    """At a weight of 0 the variance is known: L = local volatility / its square root."""
    table = _csv(run[0], "leverage")
    assert set(table["mixing"]) == {0.0, 1.0}
    assert float(table["time"].max()) == 1.0  # up to the last contract
    assert (table["leverage"] > 0).all()
    known, found = table[table["mixing"] == 0], table[table["mixing"] == 1]
    assert len(known) == 8 * 41
    assert 0 < len(found) < len(known)  # only where the particles are
    best, model = _csv(run[0], "heston").iloc[0], _model(run[0])
    row = known[(known["expiry"] == "2027-01-02") & (known["log_moneyness"] == 0)].iloc[0]
    times = leverage_times(model, [1.0], steps_per_year=20, steps_between_expiries=4)
    start, dt = float(times[-2]), float(times[-1] - times[-2])
    theta, kappa = float(best["theta"]), float(best["kappa"])
    before = theta + (float(best["v0"]) - theta) * math.exp(-kappa * start)
    mean = theta + (before - theta) * (1 - math.exp(-kappa * dt)) / (kappa * dt)
    local = float(model.variance([row["strike"]], start + dt / 2)[0])
    assert row["leverage"] == pytest.approx(math.sqrt(local / mean), rel=1e-9)


def test_the_run_says_what_it_did(run: tuple[Path, dict[str, Any]]) -> None:
    out, record = run
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "read the range, not one number" in notice
    assert notice.rstrip().endswith("not investment advice.")
    assert_labelled(record, out)
    scalars = {name: value["value"] for name, value in record["scalars"].items()}
    assert (scalars["mixing_weights"], scalars["mixing_refused"]) == (2, 0)
    guard = _csv(out, "repricing")
    assert scalars["mixing_largest_error"] == pytest.approx(guard["error_points"].abs().max())
    found = answer(out)
    assert found is not None
    assert "Between local volatility and Heston, up_and_out_120 is worth from" in found.en
    assert "the quotes do not say where" in found.en
    assert "these models are off by at most" in found.en
    # In words, as the tables show it (design note 22.17); the English sentence stays as recorded.
    assert "Tra volatilità locale e Heston, «Up and out 120» vale da" in found.it


def test_a_weight_that_misses_the_surface_gives_no_value(tmp_path: Path) -> None:
    changes = {**FEWER, "largest_error = 0.5 ": "largest_error = 0.01 "}
    out, record = _run(_config(tmp_path, "missed", changes))
    prices = _csv(out, "mixing_prices")
    assert prices[["value", "standard_error", "bias"]].isna().all().all()
    assert prices["reason"].str.contains("the model misses the surface by").all()
    assert prices["reason"].str.contains("above the limit of 0.01").all()
    assert record["scalars"]["mixing_refused"]["value"] == 2
    assert len(_csv(out, "repricing")) == 40  # the check itself is always written
    found = answer(out)
    assert found is not None
    assert found.en.endswith("2 of 2 mixing weights give no value: they miss the surface.")
    assert found.it.endswith("2 pesi su 2 non danno valori: mancano la superficie.")
    assert "is worth from" not in found.en


def test_a_contract_that_cannot_be_valued_gives_its_reason(tmp_path: Path) -> None:
    changes = {**FEWER, "level = 120 }": "level = 99 }\n\n[[parameters.contracts]]\n"
               "name = \"late\"\ntype = \"put\"\nstrike = 90\nexpiry = 2029-01-02"}  # fmt: skip
    out, record = _run(_config(tmp_path, "reasons", changes))
    prices = _csv(out, "mixing_prices").loc[1.0].set_index("contract")
    assert "knocked out" in str(prices["reason"].loc["up_and_out_120"])
    assert "beyond the surface's last" in str(prices["reason"].loc["late"])
    assert prices["value"].isna().tolist() == [False, False, True, True]
    assert record["scalars"]["mixing_refused"]["value"] == 0


def test_only_contracts_that_cannot_be_valued(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    start, end = text.index("[[parameters.contracts]]"), text.index("[output]")
    late = '[[parameters.contracts]]\nname = "late"\ntype = "call"\nstrike = 100\n'
    changes = {**FEWER, text[start:end]: late + "expiry = 2029-01-02\n\n"}
    out, record = _run(_config(tmp_path, "late", changes))
    assert _csv(out, "mixing_prices")["value"].isna().all()
    assert not (out / "repricing.csv").exists()
    assert "mixing_largest_error" not in record["scalars"]
    found = answer(out)
    assert found is not None
    assert "mixing" not in found.en


def test_a_surface_with_arbitrage_gives_the_reason(tmp_path: Path) -> None:
    """Raw SVI on noisy quotes crosses itself between two expiries, or in a wing."""
    changes = {**FEWER, "noise = 0.002 ": "noise = 0.02 ", 'fit = "ssvi"': 'fit = "svi"'}
    out, record = _run(_config(tmp_path, "arbitrage", changes))
    prices = _csv(out, "mixing_prices")
    assert prices["reason"].str.contains("local volatility is not defined").all()
    assert record["scalars"]["mixing_refused"]["value"] == 2
    found = answer(out)
    assert found is not None
    assert found.en.endswith("they miss the surface.")


def test_an_option_without_a_volatility_is_named() -> None:
    from qrlab.derivatives import RepricingError

    lost = RepricingError(0.5, 80.0, -2.0, 0.2, math.nan, math.nan, 0.001)
    fine = RepricingError(0.5, 100.0, 0.0, 0.2, 0.2, 0.0, 0.001)
    assert "80 expiring on 2026-07-02 has no implied" in _miss([fine, lost], 1.0,
                                                               {0.5: "2026-07-02"})  # fmt: skip
    assert _miss([fine], 1.0, {0.5: "2026-07-02"}) == ""


def test_noise_is_not_called_a_miss() -> None:
    """An error within the limit whose noise is not: the remedy is more paths."""
    from qrlab.derivatives import RepricingError

    dates = {0.5: "2026-07-02"}
    noisy = RepricingError(0.5, 80.0, -2.0, 0.2, 0.202, 0.002, 0.002)
    assert _miss([noisy], 0.5, dates).endswith("Use more paths")
    assert "is 0.20 volatility points" in _miss([noisy], 0.5, dates)
    wrong = RepricingError(0.5, 80.0, -2.0, 0.2, 0.206, 0.006, 0.0001)
    assert "misses the surface by 0.60 volatility points" in _miss([noisy, wrong], 0.5, dates)


def test_without_the_table_nothing_changes(run: tuple[Path, dict[str, Any]],
                                           tmp_path: Path) -> None:  # fmt: skip
    kept = {k: v for k, v in FEWER.items() if "steps = 10" in v or "= 1024" in v
            or "starts" in k or "redraws" in k or "= 200" in v or "= 60" in v
            or "= 20\"" in v or "time_steps" in k}  # fmt: skip
    out, record = _run(_config(tmp_path, "plain", kept, bare=True))
    for name in ("mixing_prices", "repricing", "leverage"):
        assert not (out / f"{name}.csv").exists()
    assert not any(name.startswith("mixing") for name in record["scalars"])
    for path in out.glob("*.csv"):
        assert path.read_bytes() == (run[0] / path.name).read_bytes(), path.name


@pytest.mark.parametrize(
    ("old", "new", "words"),
    [
        ("mixing = [0.0, 0.5, 1.0]", "mixing = []", "non-empty"),
        ("mixing = [0.0, 0.5, 1.0]", "mixing = [0.5, 1.5]", "between 0 and 1"),
        ("mixing = [0.0, 0.5, 1.0]", "mixing = [0.5, 0.5]", "twice"),
        ("particles = 50000 ", "particles = 998 ", "particles"),
        ("particles = 50000 ", "particles = 50001 ", "even"),
        ("paths = 200000 ", "paths = 200001 ", "even"),
        ("steps_between_expiries = 50 ", "steps_between_expiries = 1 ", "steps_between_expiries"),
        ("largest_error = 0.5 ", "largest_error = 0.0 ", "largest_error"),
        ("steps_per_year = 200\n", "", "missing"),
    ],
)
def test_bad_settings_are_refused(tmp_path: Path, old: str, new: str, words: str) -> None:
    with pytest.raises(ValidationError, match=words):
        validate_experiment(_config(tmp_path, "bad", {old: new}), kinds=KINDS)


def test_heston_and_contracts_are_needed(tmp_path: Path) -> None:
    text = EXAMPLE.read_text(encoding="utf-8")
    heston = text[text.index("[parameters.heston]") : text.index("[parameters.stochastic_local]")]
    contracts = text[text.index("[[parameters.contracts]]") : text.index("[output]")]
    for name, removed, words in (("one", heston, r"needs \[parameters.heston\]"),
                                 ("two", contracts, "at least one contract")):  # fmt: skip
        with pytest.raises(ValidationError, match=words):
            validate_experiment(_config(tmp_path, name, {removed: ""}), kinds=KINDS)

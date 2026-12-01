"""Kind ``study_protection`` (study 5) end to end on the synthetic example data.

The example data have no European equities: the Developed file stands in for ``kf_europe``
(the same Ken French format). Example 7 of the design note is the second route: the kind's put
equals ``history_lab``'s protected sleeve on the same data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from labelled import assert_labelled
from qrlab.cli import main
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds.study_protection import INPUTS
from qrlab.studies.protection import SERIES, paired_quarters, statistics

ROOT = Path(__file__).parents[3]
BLOCKS = ROOT / "examples" / "data" / "blocks"
FILES = {
    "kf_europe": "Developed_3_Factors_CSV.zip",
    "ecb_fx": "eurofxref-hist.zip",
    "eonia": "eonia.csv",
    "estr": "estr.csv",
    "hicp": "hicp_euro_area.csv",
}
PARAMETERS = """[parameters]
end = 2021-12-31
put_strike = 0.9
roll_every = 3
window = 36
ratio = 1.2
skew = 0.15
spread_points = 1.0
n_resamples = 199
mean_block_length = 4.0
alpha = 0.05

[parameters.grid]
ratios = [0.8, 1.2, 1.6]
skews = [0.0, 0.3]
spreads = [0.0, 2.0]
put_strikes = [0.85, 0.95]
rolls = [1, 6]
call_strikes = [1.1]

[parameters.break_even]
low = 0.2
high = 3.0
tolerance = 1e-6
"""


def _config(tmp: Path, *, out: str = "run", **replace: str) -> Path:
    body = PARAMETERS
    for old, new in replace.items():
        assert old in body, old
        body = body.replace(old, new)
    inputs = "\n".join(f'{k} = "{(BLOCKS / v).as_posix()}"' for k, v in FILES.items())
    text = (
        '[experiment]\nname = "study5"\nkind = "study_protection"\n'
        'hypothesis = "H1 to H5 of design note 17.7-study-5"\nseed = 20261201\n\n'
        f"[inputs]\n{inputs}\n\n{body}\n"
        f'[output]\ndirectory = "{(tmp / "results" / out).as_posix()}"\n'
    )
    path = tmp / f"study5-{out}.toml"
    path.write_text(text, encoding="utf-8")
    return path


def _record(folder: Path) -> dict[str, object]:
    return json.loads((folder / "record.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("study5")
    assert main(["run", str(_config(tmp))]) == 0
    return tmp / "results" / "run"


def test_the_kind() -> None:
    kind = KINDS["study_protection"]
    assert kind.inputs == tuple(INPUTS) == tuple(FILES)
    assert kind.needs_seed


def test_the_run_and_its_tables(ran: Path) -> None:
    record = _record(ran)
    assert record["status"] == "success", record["error"]
    assert_labelled(record, ran)
    outputs = record["outputs"]
    assert isinstance(outputs, dict)
    for name in ("hypotheses", "measures", "path", "rolls", "sensitivity", "break_even"):
        assert outputs[f"{name}.csv"]["tag"] == "descriptive", name
    assert "hypothetical option" in (ran / "NOTICE.txt").read_text(encoding="utf-8")
    tests = pd.read_csv(ran / "hypotheses.csv", index_col=0)
    assert list(tests.index) == ["H1", "H2", "H3", "H4", "H5"]
    # The estimates are the module's statistics of the path's monthly returns.
    path = pd.read_csv(ran / "path.csv", index_col=0)
    monthly = {name: path[name].pct_change().to_numpy()[1:] for name in SERIES}
    values = statistics(paired_quarters(monthly, months=3))
    rows = tests.to_dict(orient="index")
    for key, row in rows.items():
        assert row["estimate"] == pytest.approx(values[str(key)], abs=1e-12), key
    assert rows["H1"]["per_year"] == pytest.approx(4 * rows["H1"]["estimate"])
    assert np.isnan(rows["H2"]["per_year"])
    assert len(path) - 1 == 48  # 2018 to 2021: the 36-month window takes 2015 to 2017
    assert path.index[0] == "2017-12-31"
    recorded = record["scalars"]
    assert isinstance(recorded, dict)
    scalars = {k: v["value"] for k, v in recorded.items()}
    assert scalars["protection_first_roll"] == "2017-12-31"
    assert scalars["roll_periods"] == 16.0
    assert {f"H{i}_main_supported" for i in range(1, 6)} <= set(scalars)


def test_example_7_the_put_is_history_labs_sleeve(ran: Path, tmp_path: Path) -> None:
    inputs = {"kf_developed": FILES["kf_europe"], **{k: v for k, v in FILES.items()
                                                    if k != "kf_europe"}}  # fmt: skip
    lines = "\n".join(f'{k} = "{(BLOCKS / v).as_posix()}"' for k, v in inputs.items())
    text = (
        '[experiment]\nname = "lab"\nkind = "history_lab"\nhypothesis = "descriptive"\n\n'
        f"[inputs]\n{lines}\n\n"
        '[parameters]\nblocks = ["developed_equity"]\ncurrency = "EUR"\nreal = false\n'
        "capital_gains_tax = 0.0\ninitial_value = 1\nhorizons = [1]\nend = 2021-12-31\n"
        'weights = { put = 1.0 }\npolicy = { type = "buy_and_hold" }\n'
        "costs = { proportional = 0.0, fixed = 0.0 }\n\n"
        '[parameters.protection.put]\nblock = "developed_equity"\nstrategy = "put"\n'
        "put_strike = 0.9\nroll_every = 3\n"
        'volatility = { rule = "realised", window = 36, ratio = 1.2 }\nskew = 0.15\n'
        'spread_points = 1.0\nrate = { source = "euro_cash" }\n\n'
        f'[output]\ndirectory = "{(tmp_path / "lab").as_posix()}"\n'
    )
    config = tmp_path / "lab.toml"
    config.write_text(text, encoding="utf-8")
    assert run_experiment(config, kinds=KINDS, overwrite=False).succeeded
    lab = pd.read_csv(tmp_path / "lab" / "path.csv", index_col=0)
    path = pd.read_csv(ran / "path.csv", index_col=0)
    assert f"{pd.Timestamp(lab.index[0]):%Y-%m-%d}" == path.index[0]
    assert path["put"].pct_change().to_numpy()[1:] == pytest.approx(
        lab["net_return"].to_numpy()[1:], abs=1e-12
    )
    assert path["unprotected"].to_numpy() == pytest.approx(lab["net_without"].to_numpy(),
                                                           rel=1e-12)  # fmt: skip


def test_the_sensitivity_and_the_break_even(ran: Path, tmp_path: Path) -> None:
    grid = pd.read_csv(ran / "sensitivity.csv")
    measures = pd.read_csv(ran / "measures.csv", index_col=0)
    main_put = grid[(grid["change"] == "ratio") & (grid["value"] == 1.2)
                    & (grid["strategy"] == "put")].iloc[0]  # fmt: skip
    returns = measures["annualised_return"].to_dict()
    assert main_put["return_difference"] == pytest.approx(returns["put"] - returns["unprotected"])
    put_ratios = grid[(grid["change"] == "ratio") & (grid["strategy"] == "put")]
    assert put_ratios["return_difference"].is_monotonic_decreasing  # dearer, costlier
    assert set(grid["change"]) == {"ratio", "skew", "spread_points", "put_strike", "roll_every",
                                   "call_strike"}  # fmt: skip
    assert grid["applicable"].all()
    found = float(pd.read_csv(ran / "break_even.csv")["ratio"].to_numpy()[0])
    assert 0.2 < found < 3.0
    # A second route: priced at the break-even ratio, the put's mean difference is about 0.
    again = tmp_path / "results" / "again"
    assert main(["run", str(_config(tmp_path, out="again",
                                    **{"ratio = 1.2": f"ratio = {found!r}"}))]) == 0  # fmt: skip
    estimate = pd.read_csv(again / "hypotheses.csv")["estimate"].to_numpy()[0]  # H1
    assert abs(float(estimate)) < 1e-6


def test_a_break_even_outside_the_search(tmp_path: Path) -> None:
    config = _config(tmp_path, out="narrow", **{"low = 0.2\nhigh = 3.0": "low = 2.9\nhigh = 3.0"})
    assert main(["run", str(config)]) == 0
    search = pd.read_csv(tmp_path / "results" / "narrow" / "break_even.csv", index_col=0)
    assert np.isnan(search.loc["put", "ratio"])
    assert "does not change sign" in str(search.loc["put", "note"])


def test_a_variant_that_cannot_be_priced_is_said(tmp_path: Path) -> None:
    config = _config(tmp_path, out="odd", **{"call_strikes = [1.1]": "call_strikes = [0.5]"})
    assert main(["run", str(config)]) == 0
    grid = pd.read_csv(tmp_path / "results" / "odd" / "sensitivity.csv")
    odd = grid[grid["change"] == "call_strike"].iloc[0]
    assert not odd["applicable"]
    assert isinstance(odd["note"], str)
    assert odd["note"]


@pytest.mark.parametrize(
    ("replace", "message"),
    [
        ({"alpha = 0.05": "alpha = 1.0"}, "alpha must be strictly between 0 and 1"),
        ({"rolls = [1, 6]": "rolls = [1.5]"}, "grid.rolls must be whole months"),
        ({"rolls = [1, 6]": "rolls = []"}, "grid.rolls must be a non-empty list"),
        ({"low = 0.2\nhigh = 3.0": "low = 3.0\nhigh = 0.2"}, "0 < low < high"),
        ({"tolerance = 1e-6": "tolerance = 0.0"}, "tolerance must be above 0"),
        ({"put_strike = 0.9": "put_strike = 0.0"}, "put_strike must be above 0"),
        ({"skew = 0.15": "skew = -0.1"}, "skew and spread_points must be at least 0"),
        ({"mean_block_length = 4.0": "mean_block_length = 0.5"}, "mean_block_length"),
    ],
)
def test_refusals(tmp_path: Path, replace: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, **replace), kinds=KINDS)


def test_too_few_months_after_the_first_roll(tmp_path: Path) -> None:
    config = _config(tmp_path, out="short", **{"end = 2021-12-31": "end = 2018-03-31"})
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "at least two whole roll periods" in str(result.record["error"])

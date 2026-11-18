"""Kind ``history_lab`` end to end on the synthetic example files (design note 14.2a)."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qrlab.cli import main
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.lab import EPISODES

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


def _record(folder: Path) -> dict[str, object]:
    return json.loads((folder / "record.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def test_a_monthly_allocation_through_history(tmp_path: Path) -> None:
    assert main(["run", str(_config(tmp_path))]) == 0
    out = tmp_path / "results" / "run"
    record = _record(out)
    for name in ("path", "summary", "rolling", "episodes", "episode_blocks", "drawdowns",
                 "trades"):  # fmt: skip
        assert record["outputs"][f"{name}.csv"]["tag"] == "descriptive"  # type: ignore[index]
    path = pd.read_csv(out / "path.csv", index_col=0, parse_dates=True)
    assert path.index[0] == pd.Timestamp("2014-12-31")  # the start, before the first return
    assert path.iloc[0][["gross", "net", "gross_real", "net_real"]].tolist() == [10000.0] * 4
    # Each month's net return is the change in net value; the real value is the net value over
    # the price index built from the HICP.
    net = path["net"]
    assert path["net_return"].iloc[1:].to_numpy() == pytest.approx(
        (net / net.shift(1) - 1).iloc[1:].to_numpy(), rel=1e-12
    )
    hicp = pd.read_csv(BLOCKS / "hicp_euro_area.csv")["OBS_VALUE"].to_numpy()
    months = pd.date_range("2014-12-31", "2021-12-31", freq="ME")
    index = pd.Series(hicp, index=months).reindex(path.index)
    assert path["net_real"].to_numpy() == pytest.approx(
        (net / index * index.iloc[0]).to_numpy(), rel=1e-10
    )
    # Yearly rebalancing: twelve months apart, and costs paid only in the net ledger.
    trades = pd.read_csv(out / "trades.csv")
    assert len(trades) == len(path.iloc[1:]) // 12
    assert (trades["cost"] > 0).all()
    assert path["gross"].iloc[-1] > path["net"].iloc[-1]
    assert record["scalars"]["costs_paid"]["value"] > 0  # type: ignore[index]

    # The summary from the path itself.
    summary = pd.read_csv(out / "summary.csv", index_col=0)
    r = path["net_real_return"].iloc[1:].to_numpy()
    net_real = summary.loc["net_real"]
    assert net_real["annualised_return"] == pytest.approx(np.prod(1 + r) ** (12 / len(r)) - 1)
    assert net_real["annualised_volatility"] == pytest.approx(np.std(r, ddof=1) * math.sqrt(12))
    assert net_real["final_value"] == pytest.approx(path["net_real"].iloc[-1])
    assert set(summary.index) == {"gross_nominal", "net_nominal", "gross_real", "net_real"}

    rolling = pd.read_csv(out / "rolling.csv", index_col=0)
    wealth = np.concatenate([[1.0], np.cumprod(1 + r)])
    one_year = wealth[12:] / wealth[:-12] - 1
    assert rolling.loc[1, "windows"] == len(one_year)
    assert rolling.loc[1, "worst"] == pytest.approx(one_year.min())
    assert rolling.loc[1, "share_below_zero"] == pytest.approx(np.mean(one_year < 0))
    assert "not a probability" in str(rolling.loc[1, "note"])

    episodes = pd.read_csv(out / "episodes.csv", index_col=0)
    assert list(episodes.index) == list(EPISODES)
    assert episodes["covered"].tolist().count(True) == 1  # the data run from 2015 to 2021
    covid = episodes.loc["covid_2020"]
    february_march = path.loc["2020-02-29":"2020-03-31", "net_real_return"].to_numpy()
    assert len(february_march) == 2
    assert covid["real_return"] == pytest.approx(np.prod(1 + february_march) - 1)
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "not probabilities" in notice
    assert "survived and kept records" in notice
    assert "Euro government bond blocks are a model" in notice
    scalars = record["scalars"]
    assert scalars["months"]["value"] == 84.0  # type: ignore[index]
    assert scalars["net_real_annualised_return"]["value"] == pytest.approx(  # type: ignore[index]
        net_real["annualised_return"]
    )


def test_buy_and_hold_in_nominal_terms(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        out="bh",
        replace={
            'type = "calendar"\nevery = 12': 'type = "buy_and_hold"',
            "real = true": "real = false",
            "horizons = [1, 3, 5]\n": "",
        },
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "bh"
    path = pd.read_csv(out / "path.csv", index_col=0)
    assert "net_real" not in path.columns
    assert path["gross"].tolist() == pytest.approx(path["net"].tolist())  # nothing traded
    assert pd.read_csv(out / "trades.csv").empty
    rolling = pd.read_csv(out / "rolling.csv", index_col=0)
    assert list(rolling.index) == [1, 3, 5, 10, 20]  # the default horizons
    assert rolling.loc[10, "windows"] == 0
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "Buy and hold: no trade after the start" in notice
    assert "net_real_annualised_return" not in _record(out)["scalars"]  # type: ignore[operator]


def test_an_annual_jst_allocation(tmp_path: Path) -> None:
    body = """[parameters]
blocks = ["jst_equity_ita", "jst_bonds_ita", "jst_bills_ita"]
currency = "native"
real = true
capital_gains_tax = 0.0
initial_value = 10000
horizons = [1, 5, 10, 20]
episodes = ["crash_1929", "war_1939", "japan_1990"]

[parameters.weights]
jst_equity_ita = 0.5
jst_bonds_ita = 0.3
jst_bills_ita = 0.2

[parameters.policy]
type = "threshold"
band = 0.05
to = "target"

[parameters.costs]
proportional = 0.0
fixed = 0.0
"""
    config = _config(tmp_path, out="jst", inputs={"jst": "JSTdatasetR6.xlsx"}, body=body)
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "jst"
    record = _record(out)
    assert record["scalars"]["years"]["value"] == 50.0  # type: ignore[index]
    assert record["scalars"]["first_year"]["value"] == "1901"  # type: ignore[index]
    path = pd.read_csv(out / "path.csv", index_col=0)
    assert path.index[0] == "1900-12-31"
    episodes = pd.read_csv(out / "episodes.csv", index_col=0)
    assert list(episodes.index) == ["crash_1929", "war_1939", "japan_1990"]
    assert episodes.loc["crash_1929", "covered"]
    assert not episodes.loc["japan_1990", "covered"]
    crash = path.loc["1929-12-31":"1932-12-31", "net_real_return"].to_numpy()
    assert episodes.loc["crash_1929", "real_return"] == pytest.approx(np.prod(1 + crash) - 1)
    rolling = pd.read_csv(out / "rolling.csv", index_col=0)
    assert rolling.loc[20, "windows"] == 31
    assert "CC BY-NC-SA 4.0" in (out / "NOTICE.txt").read_text(encoding="utf-8")


def test_own_series_in_a_portfolio(tmp_path: Path) -> None:
    body = """[parameters]
blocks = ["german_gov_10y"]
currency = "EUR"
real = false
capital_gains_tax = 0.0
initial_value = 1000

[parameters.weights]
german_gov_10y = 0.7
gold = 0.3

[parameters.policy]
type = "buy_and_hold"

[parameters.costs]
proportional = 0.0
fixed = 0.0

[parameters.own_series.gold]
column = "GOLD"
name_en = "Gold"
name_it = "Oro"
asset_class = "gold"
returns = "total"
"""
    gold = (BLOCKS / "own_gold.csv").as_posix()
    mapping = (BLOCKS / "own_gold_mapping.toml").as_posix()
    config = _config(
        tmp_path,
        out="own",
        inputs={"bund_9y": "bund_spot_9y.csv", "bund_10y": "bund_spot_10y.csv"},
        body=body
        + f'\n[inputs.own_series]\ngold = "{gold}"\n\n'
        + f'[inputs.own_series_mapping]\ngold = "{mapping}"\n',
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    path = pd.read_csv(tmp_path / "results" / "own" / "path.csv", index_col=0)
    assert [c for c in path.columns if "weight" in c] == ["weight_german_gov_10y", "weight_gold"]
    assert path.iloc[1][["weight_german_gov_10y", "weight_gold"]].sum() == pytest.approx(1.0)


def test_a_dollar_own_series_without_fx(tmp_path: Path) -> None:
    usd = tmp_path / "usd.toml"
    usd.write_text(
        (BLOCKS / "own_gold_mapping.toml")
        .read_text(encoding="utf-8")
        .replace('currency = "EUR"', 'currency = "USD"'),
        encoding="utf-8",
    )
    body = """[parameters]
blocks = []
currency = "native"
real = false
capital_gains_tax = 0.0
initial_value = 1000

[parameters.weights]
gold = 1.0

[parameters.policy]
type = "buy_and_hold"

[parameters.costs]
proportional = 0.0
fixed = 0.0

[parameters.own_series.gold]
column = "GOLD"
name_en = "Gold"
name_it = "Oro"
asset_class = "gold"
returns = "total"
"""
    gold = (BLOCKS / "own_gold.csv").as_posix()
    own = (
        f'\n[inputs.own_series]\ngold = "{gold}"\n\n'
        f'[inputs.own_series_mapping]\ngold = "{usd.as_posix()}"\n'
    )
    alone = _config(tmp_path, out="alone", inputs={}, body=body + own)
    assert run_experiment(alone, kinds=KINDS, overwrite=False).succeeded  # in its own dollars
    with_eur = _config(tmp_path, out="eur", inputs={}, body=body.replace('"native"', '"EUR"') + own)
    result = run_experiment(with_eur, kinds=KINDS, overwrite=False)
    assert "the own series (in ['USD']) need ['ecb_fx']" in str(result.record["error"])
    mixed = _config(
        tmp_path,
        out="mixed",
        inputs={"bund_9y": "bund_spot_9y.csv", "bund_10y": "bund_spot_10y.csv"},
        body=body.replace("blocks = []", 'blocks = ["german_gov_10y"]').replace(
            "gold = 1.0", "gold = 0.5\ngerman_gov_10y = 0.5"
        )
        + own,
    )
    result = run_experiment(mixed, kinds=KINDS, overwrite=False)
    assert "a portfolio has one currency: the blocks are in ['EUR', 'USD']" in str(
        result.record["error"]
    )


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("euro_gov_10y = 0.4", "euro_gov_10y = 0.3", "add up to 1"),
        ("euro_gov_10y = 0.4", "euro_gov_10y = 0.4\nus_equity = 0.0", "not chosen"),
        ("euro_gov_10y = 0.4\n", "", "no weight for"),
        ("[parameters.weights]\ndeveloped_equity = 0.6\neuro_gov_10y = 0.4\n",
         "weights = 1\n", "weights must be a table"),
        ('blocks = ["developed_equity", "euro_gov_10y"]',
         'blocks = ["developed_equity", "euro_gov_10y", "euro_cash"]', "no weight for"),
        ('currency = "EUR"\nreal = true', 'currency = "native"\nreal = false', "one currency"),
        ("horizons = [1, 3, 5]", "horizons = [0]", "horizons must be"),
        ("horizons = [1, 3, 5]", "horizons = [1, 1]", "horizons must be"),
        ("horizons = [1, 3, 5]", 'horizons = [1, 3, 5]\nepisodes = ["brexit"]',
         "unknown episode"),
        ("horizons = [1, 3, 5]", 'horizons = [1, 3, 5]\nepisodes = ["gfc_2007", "gfc_2007"]',
         "listed twice"),
        ("horizons = [1, 3, 5]", "horizons = [1, 3, 5]\nepisodes = []", "non-empty list"),
        ('type = "calendar"\nevery = 12', 'type = "monthly"', "type must be one of"),
        ('type = "calendar"\nevery = 12', 'type = "threshold"\nband = 0.05', "to"),
        ('type = "calendar"\nevery = 12', 'type = "buy_and_hold"\nevery = 12', "every"),
        ('[parameters.policy]\ntype = "calendar"\nevery = 12\n', "",
         "missing \\['policy'\\]"),
        ("capital_gains_tax = 0.26", "capital_gains_tax = 1.0", "capital_gains_tax"),
        ("initial_value = 10000", "initial_value = 0", "initial_value must be positive"),
        ("horizons = [1, 3, 5]", "horizons = [1, 3, 5]\nstart = 2020-01-01\nend = 2019-01-01",
         "start must not be after end"),
    ],
)  # fmt: skip
def test_parameters_are_validated(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_config(tmp_path, replace={old: new}), kinds=KINDS)


def test_the_policy_must_be_a_table(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        replace={
            '[parameters.policy]\ntype = "calendar"\nevery = 12\n': "",
            "horizons = [1, 3, 5]": "horizons = [1, 3, 5]\npolicy = 1",
        },
    )
    with pytest.raises(ValidationError, match="policy must be a table"):
        validate_experiment(config, kinds=KINDS)


def test_jst_portfolios_use_one_country(tmp_path: Path) -> None:
    body = PARAMETERS.replace(
        'blocks = ["developed_equity", "euro_gov_10y"]',
        'blocks = ["jst_equity_ita", "jst_bonds_usa"]',
    ).replace('currency = "EUR"', 'currency = "native"')
    with pytest.raises(ValidationError, match=r"one country's blocks .* \['ita', 'usa'\]"):
        validate_experiment(
            _config(tmp_path, inputs={"jst": "JSTdatasetR6.xlsx"}, body=body), kinds=KINDS
        )


def test_the_inputs_the_blocks_need(tmp_path: Path) -> None:
    inputs = {k: v for k, v in MONTHLY.items() if k != "hicp"}
    with pytest.raises(
        ValidationError, match=r"\[inputs\] for history_lab: the chosen blocks need \['hicp'\]"
    ):
        validate_experiment(_config(tmp_path, inputs=inputs), kinds=KINDS)


def test_a_single_month(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        out="one",
        replace={"horizons = [1, 3, 5]": "horizons = [1]\nstart = 2021-12-01\nend = 2021-12-31"},
    )
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "one"
    summary = pd.read_csv(out / "summary.csv", index_col=0)
    assert summary["annualised_volatility"].isna().all()  # one return has no volatility
    assert pd.read_csv(out / "rolling.csv", index_col=0).loc[1, "windows"] == 0


PLAN_BODY = """[parameters]
blocks = ["jst_equity_ita", "jst_bonds_ita", "jst_bills_ita"]
currency = "native"
real = true
capital_gains_tax = 0.26
initial_value = 10000
horizons = [1, 5, 10]

[parameters.weights]
jst_equity_ita = 0.5
jst_bonds_ita = 0.3
jst_bills_ita = 0.2

[parameters.policy]
type = "calendar"
every = 1

[parameters.costs]
proportional = 0.001
fixed = 0.0

[parameters.plan]
flow = -400
indexed = true
cohort_years = 30
"""


def _plan(tmp: Path, *, out: str = "plan", replace: Mapping[str, str] | None = None) -> Path:
    return _config(
        tmp, out=out, inputs={"jst": "JSTdatasetR6.xlsx"}, body=PLAN_BODY, replace=replace
    )


def test_a_withdrawal_plan_and_its_cohorts(tmp_path: Path) -> None:
    result = run_experiment(_plan(tmp_path), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "plan"
    record = _record(out)
    scalars = {k: v["value"] for k, v in record["scalars"].items()}  # type: ignore[attr-defined]
    path = pd.read_csv(out / "path.csv", index_col=0)
    flows = pd.read_csv(out / "flows.csv")
    # The path's flow column is what the engine made, indexed to the CPI.
    made = path["flow"].iloc[1:]
    assert made.iloc[: len(flows)].tolist() == pytest.approx(flows["made"].tolist())
    assert flows["requested"].iloc[0] == pytest.approx(-400.0)
    level = (path["net"] / path["net_real"]).to_numpy()  # the price index on each date
    assert flows["requested"].iloc[1] == pytest.approx(-400.0 * level[1])
    # Depleted: the net value is 0 from then on and the time-weighted returns stop.
    depleted = str(scalars["depleted_on"])
    assert depleted != "never"
    after = path.loc[f"{depleted}-12-31" :]
    assert (after["net"] == 0.0).all()
    assert after["net_return"].isna().all()
    assert scalars["flow_taxes"] > 0
    assert -1 < scalars["money_weighted_real_return"] < scalars["money_weighted_return"]
    # The summary chains the time-weighted returns, flows removed.
    summary = pd.read_csv(out / "summary.csv", index_col=0)
    twr = path["net_return"].dropna().to_numpy()
    assert summary.loc["net_nominal", "total_return"] == pytest.approx(np.prod(1 + twr) - 1)
    # Cohorts: every 30-year start in 1901 to 1950, and their summary from the table.
    table = pd.read_csv(out / "cohorts.csv", dtype={"start": str, "end": str})
    assert len(table) == 21
    assert (table["start"].iloc[0], table["end"].iloc[-1]) == ("1900", "1950")
    summary_c = pd.read_csv(out / "cohort_summary.csv", index_col=0)
    finals = table["final_real_value"].to_numpy()
    assert summary_c.loc["final_real_value", "p50"] == pytest.approx(np.median(finals))
    assert summary_c.loc["final_real_value", "share_depleted"] == pytest.approx(
        table["depleted"].mean()
    )
    notice = (out / "NOTICE.txt").read_text(encoding="utf-8")
    assert "The two are never mixed." in notice
    assert "Cohorts start at every period" in notice


def test_a_contribution_plan_without_cohorts(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        out="save",
        replace={"horizons = [1, 3, 5]": "horizons = [1]\n\n[parameters.plan]\nflow = 200\n"
                 "indexed = false"},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "save"
    assert not (out / "cohorts.csv").exists()
    flows = pd.read_csv(out / "flows.csv")
    assert (flows["made"] == 200.0).all()
    assert flows["cost"].tolist() == pytest.approx([0.2] * len(flows))  # 0.1 % of 200
    path = pd.read_csv(out / "path.csv", index_col=0)
    # Time-weighted: each month's return over its start value plus the contribution.
    begin = path["net"].shift(1) + path["flow"]
    assert path["net_return"].iloc[1:].to_numpy() == pytest.approx(
        (path["net"] / begin - 1).iloc[1:].to_numpy(), rel=1e-12
    )
    assert _record(out)["scalars"]["depleted_on"]["value"] == "never"  # type: ignore[index]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("real = true", "real = false", "an indexed plan follows the price index"),
        ("cohort_years = 30", "cohort_years = 0", "cohort_years"),
        ("cohort_years = 30", "cohort_years = 30\nmonthly = true", "unknown"),
        ("flow = -400\n", "", "missing"),
    ],
)
def test_plan_parameters(tmp_path: Path, old: str, new: str, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        validate_experiment(_plan(tmp_path, replace={old: new}), kinds=KINDS)


def test_a_plan_that_empties_the_portfolio_at_once(tmp_path: Path) -> None:
    config = _plan(tmp_path, out="gone", replace={"flow = -400": "flow = -20000"})
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert not result.succeeded
    assert "the plan empties the portfolio in its first period" in str(result.record["error"])


def test_a_nominal_plan(tmp_path: Path) -> None:
    config = _plan(
        tmp_path, out="nominal",
        replace={"real = true": "real = false", "indexed = true": "indexed = false",
                 "cohort_years = 30": "cohort_years = 40"},
    )  # fmt: skip
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp_path / "results" / "nominal"
    scalars = _record(out)["scalars"]
    assert "money_weighted_real_return" not in scalars  # type: ignore[operator]
    assert set(pd.read_csv(out / "summary.csv", index_col=0).index) == {
        "gross_nominal", "net_nominal",
    }  # fmt: skip
    summary = pd.read_csv(out / "cohort_summary.csv", index_col=0)
    assert list(summary.index) == ["final_value"]

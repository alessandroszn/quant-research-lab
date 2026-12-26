"""What an analysis is about to do: counts and sums of what is typed (design note 22.10a)."""

from __future__ import annotations

import hashlib
import math
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments.run_facts import FileFacts, RunFact, file_facts, run_facts, unused_settings

ROOT = Path(__file__).parents[3]
CONFIGS = ROOT / "configs" / "experiments"
FORMAT = {
    "date_column": "date",
    "date_format": "%Y-%m-%d",
    "delimiter": ",",
    "decimal_separator": ".",
}


def _told(facts: tuple[RunFact, ...], language: str = "en") -> dict[str, str]:
    return {fact.label(language): fact.value(language) for fact in facts}


def _example(name: str) -> dict[str, object]:
    parameters = tomllib.loads((CONFIGS / name).read_text("utf-8"))["parameters"]
    assert isinstance(parameters, dict)
    return parameters


def test_the_money_of_a_plan_by_hand() -> None:
    """10,000 and 200 a month for ten years: 10,000 + 200 x 120 = 34,000 in; 12 x 300 out."""
    parameters = {
        "plan": {"initial_wealth": 10_000},
        "paths": 1_000,
        "candidates": {"a": {}, "b": {}, "c": {}},
        "flows": [
            {"kind": "contribution", "amount": 200, "first": 0, "last": 119, "indexed": True},
            {"kind": "withdrawal", "amount": 300, "first": 120, "last": 131, "indexed": True},
            {"kind": "contribution", "amount": 5, "first": 9, "last": 3},  # never happens
            {"kind": "contribution", "amount": "", "first": 0, "last": 3},  # not typed yet
            "not a flow",
        ],
    }
    assert _told(run_facts("future_lab", parameters)) == {
        "Portfolios": "3",
        "Simulated futures in all": "3,000",
        "You put in, with the start": "34,000",
        "You take out": "3,600",
    }
    italian = _told(run_facts("projection", parameters), "it")
    assert italian["Versi in tutto, capitale compreso"] == "34.000"


def test_the_months_the_blocks_share() -> None:
    parameters: dict[str, object] = {
        "blocks": ["developed_equity", "euro_gov_10y", "us_equity"],
        "start": date(1990, 1, 1),
    }
    facts = run_facts("history_lab", parameters)
    told = _told(facts)
    assert told["Building blocks"] == "3"
    assert told["All have data since"] == "2004-10"
    assert told["The youngest one"] == "Euro government bonds, 10 years"
    assert told["The period asked starts before"] == "1990-01"
    assert facts[-1].warning
    assert _told(facts, "it")["Tutti hanno dati dal"] == "10/2004"
    parameters["start"] = date(2010, 1, 1)
    assert not any(f.warning for f in run_facts("history_lab", parameters))
    # A projection's start is its own first day; its window of history is another key.
    parameters |= {"candidates": {}, "assumptions": {"window_start": date(2000, 1, 1)}}
    parameters["start"] = date(1990, 1, 1)
    assert _told(run_facts("future_lab", parameters))["The period asked starts before"] == "2000-01"
    alone = run_facts("asset_history", {"blocks": ["jst_equity_ita"]})
    assert list(_told(alone)) == ["Building blocks", "All have data since"]
    assert len(alone[1].value("it")) == 4  # a year stays a year


def test_the_returns_of_a_backtest() -> None:
    path = ROOT / "examples" / "data" / "asset_returns.csv"
    found = file_facts(path, FORMAT)
    lines = path.read_text("utf-8").splitlines()
    assert found.columns == tuple(lines[0].split(",")[1:])
    assert found.first is not None
    assert found.last is not None
    assert found.first.isoformat() == lines[1].split(",")[0]
    assert found.last.isoformat() == lines[-1].split(",")[0]
    assert found.rows == len(lines) - 1
    parameters = _example("example_backtest.toml")
    facts = run_facts("backtest", parameters, {"returns": found})
    assert _told(facts)["Only to learn from"] == f"36 of {found.rows}"
    assert _told(facts, "it")["Le sue date"].startswith(f"{found.first:%d/%m/%Y}")
    parameters["strategy"] = {"name": "trend", "lookback": found.rows}
    last = run_facts("backtest", parameters, {"returns": found})[-1]
    assert last.warning  # nothing would be left to trade


def test_a_backtest_lab_counts_what_it_will_run() -> None:
    parameters = _example("example_backtest_lab.toml")
    told = _told(run_facts("backtest_lab", parameters))
    assert told["Strategies"] == "4 and a benchmark"
    assert told["Trials it counts as"] == "36"  # what the run itself counts
    assert told["Months only to learn from"] == "37"  # 24 x 1.5 months of estimation, and the lag
    parameters["start"] = date(2019, 1, 1)  # the variations may then miss the start
    assert _told(run_facts("backtest_lab", parameters))["Months only to learn from"] == "25"
    del parameters["benchmark"], parameters["validation"]
    told = _told(run_facts("backtest_lab", parameters), "it")
    assert (told["Strategie"], told["Prove che conta"]) == ("4", "4")
    parameters["strategies"] = {}
    assert "Strategies" not in _told(run_facts("backtest_lab", parameters))


def test_a_strategy_counts_its_options_and_their_days() -> None:
    parameters = _example("example_options_lab.toml")
    facts = run_facts("options_lab", parameters)
    assert _told(facts)["Options"] == "3"
    assert _told(facts, "it")["Giorni alla scadenza"] == "120 \N{EN DASH} 274"
    assert not any(f.warning for f in facts)
    parameters["legs"] = [{"expiry": {"as": "date", "date": date(2026, 12, 17)}}, {}, 3]
    facts = run_facts("options_lab", parameters)  # half typed, and already expired
    assert _told(facts)["Days to expiry"] == "0"
    assert facts[-1].warning
    parameters["legs"] = [{"expiry": {"as": "days"}}]
    assert "Days to expiry" not in _told(run_facts("options_lab", parameters))
    assert "Options" not in _told(run_facts("options_lab", {"legs": []}))


def test_the_grid_settings_a_rule_does_not_use() -> None:
    grid = ("validation", "grid")
    parameters = _example("example_backtest_lab.toml")
    assert unused_settings("backtest_lab", parameters, grid) == {
        "target", "maximum", "shrinkage", "estimation_months"}  # fmt: skip
    parameters["strategies"] = {"strongest": {"rule": "maximum_sharpe"}}
    assert unused_settings("backtest_lab", parameters, grid) == {
        "lookback", "skip", "hold", "target", "maximum"}  # fmt: skip
    halves: list[dict[str, object]] = [
        {},
        {"strategies": 3, "validation": 4},
        {"validation": {"grid": {}}},
        {"strategies": {"a": {}}, "validation": {"grid": {"strategy": "a"}}},
    ]
    for half in halves:
        assert unused_settings("backtest_lab", half, grid) == frozenset()
    assert unused_settings("backtest", parameters, grid) == frozenset()


def test_the_variance_and_the_scheme_are_only_hestons_grids() -> None:
    """Without a method, or with Heston's (21.1), the form shows them."""
    for method, unused in (("crank_nicolson", {"variance_steps", "scheme"}), ("adi", set())):
        assert unused_settings("option_pricing", {"method": method}, ("grid",)) == unused
    assert unused_settings("option_pricing", {}, ("grid",)) == frozenset()
    assert unused_settings("option_pricing", {"method": "crank_nicolson"}, ()) == frozenset()


def test_the_dates_of_exercise_are_only_for_americans_under_heston() -> None:
    key = ("monte_carlo",)
    puts = [{"style": "european"}, {"style": "american"}]
    heston = {"model": "heston", "contracts": puts}
    assert unused_settings("option_pricing", heston, key) == frozenset()
    for other in ({"model": "black_scholes", "contracts": puts}, {}, {"model": "heston"},
                  {"model": "heston", "contracts": puts[:1]}):  # fmt: skip
        assert unused_settings("option_pricing", other, key) == {"american"}


def test_options_and_hedges() -> None:
    today = date(2026, 1, 2)
    contracts = [{"expiry": date(2026, 1, 12)}, {"expiry": date(2026, 2, 1)}, {"expiry": ""}]
    parameters: dict[str, object] = {"valuation_date": today, "contracts": contracts}
    facts = run_facts("option_pricing", parameters)
    assert _told(facts) == {"Options": "3", "Days to expiry": "10 \N{EN DASH} 30"}
    parameters["contracts"] = [{"expiry": today}]
    last = run_facts("option_pricing", parameters)[-1]
    assert (last.value("en"), last.warning) == ("0", True)
    hedges = {"hedge_volatilities": [0.2, 0.3], "rebalance_every": [1, 5, 21]}
    assert _told(run_facts("hedging_lab", hedges)) == {"Hedges compared": "6"}
    others = {
        "leland": True,
        "risk_aversions": [1],
        "heston_deltas": ["model"],
        "second_option": {"strike": 110},
    }
    more = run_facts("hedging_lab", {**hedges, "compare": others})
    assert _told(more) == {"Hedges compared": "16"}  # 6, three hedgers at 3 frequencies, a band


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"blocks": "x", "plan": 3, "flows": 4, "contracts": [], "strategy": 1, "paths": True},
        {"blocks": ["nothing"], "plan": {"initial_wealth": math.inf}, "contracts": [3],
         "valuation_date": "today", "flows": [], "hedge_volatilities": []},
    ],
)  # fmt: skip
def test_half_typed_settings_give_no_line_and_no_error(parameters: dict[str, object]) -> None:
    for kind in (
        "future_lab",
        "backtest",
        "backtest_lab",
        "option_pricing",
        "hedging_lab",
        "study_factor_zoo",
    ):
        files = {"returns": FileFacts("r.csv", found=True)}
        assert set(_told(run_facts(kind, parameters, files))) <= {"Options"}


def test_what_is_known_of_a_file(tmp_path: Path) -> None:
    assert file_facts(tmp_path / "gone.csv") == FileFacts("gone.csv", found=False)
    content = b"whatever"
    stored = RawStore(tmp_path).put(
        content,
        Provenance(
            source="ecb", dataset="estr", url="https://example.org/estr.csv",
            retrieved_at=datetime(2026, 12, 17, 23, tzinfo=UTC),
            sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content), terms="x",
        ),
    )  # fmt: skip
    assert file_facts(stored.path).downloaded == date(2026, 12, 17)
    loose = tmp_path / "loose.csv"
    loose.write_text("x", "utf-8")
    loose.with_name("loose.csv.provenance.json").write_text("{}", "utf-8")  # not a record
    assert file_facts(loose) == FileFacts("loose.csv", found=True)
    odd = tmp_path / "odd.csv"
    odd.write_text("day;a\n2020-01-31;0,1\n", "utf-8")
    assert file_facts(odd, FORMAT) == FileFacts("odd.csv", found=True)  # not in this format
    assert file_facts(odd, {"delimiter": ";"}) == FileFacts("odd.csv", found=True)
    odd.write_text("date,a\n", "utf-8")
    assert file_facts(odd, FORMAT) == FileFacts("odd.csv", found=True, columns=("a",))


def test_the_explain_lab_s_start_is_history_s() -> None:
    p = {"blocks": ["euro_gov_10y"], "candidates": {}, "reference": {}, "start": date(1990, 1, 1)}
    said = [f.en for f in run_facts("explain_lab", p)]
    assert "The period asked starts before" in said

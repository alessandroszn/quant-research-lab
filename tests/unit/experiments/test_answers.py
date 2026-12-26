"""The answer in a sentence (design note 14.6b, step R9).

Every expected sentence below is written by hand from the numbers given to the fake run. Each
test also checks the two rules of the step: every value the sentence quotes is one the run
wrote (a scalar, a parameter or a table cell), and nothing else in it is a number.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from qrlab.experiments.answers import ANSWERS, Answer, answer, italian_article
from qrlab.experiments.labels import format_value


def _run(
    folder: Path,
    kind: str,
    scalars: Mapping[str, object] | None = None,
    tables: Mapping[str, pd.DataFrame] | None = None,
    parameters: Mapping[str, object] | None = None,
    status: str = "success",
) -> Path:
    """Write a record and its tables as a run would."""
    folder.mkdir(parents=True)
    outputs: dict[str, Any] = {}
    for name, frame in (tables or {}).items():
        frame.to_csv(folder / f"{name}.csv", index=False)
        outputs[f"{name}.csv"] = {"tag": "in_sample"}
    record = {
        "experiment": {"kind": kind},
        "status": status,
        "outputs": outputs,
        "scalars": {k: {"value": v, "tag": "descriptive"} for k, v in (scalars or {}).items()},
        "config": {"content": {"parameters": dict(parameters or {})}},
    }
    (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")
    return folder


def _leaves(node: object) -> Iterator[object]:
    if isinstance(node, Mapping):
        for key, value in node.items():
            yield key  # a candidate's name is a key of [parameters.candidates]
            yield from _leaves(value)
    elif isinstance(node, list):
        for value in node:
            yield from _leaves(value)
    else:
        yield node


def _run_values(folder: Path) -> list[object]:
    """Every value the run wrote: scalars, parameters and table cells."""
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    values = [item["value"] for item in record["scalars"].values()]
    values += list(_leaves(record["config"]["content"]["parameters"]))
    for name in record["outputs"]:
        frame = pd.read_csv(folder / name, keep_default_na=False, na_values=[""])
        values += [v.item() if hasattr(v, "item") else v for v in frame.to_numpy().ravel()]
    return values


def _same(a: object, b: object) -> bool:
    if isinstance(a, int | float) and isinstance(b, int | float):
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)
    return str(a) == str(b)


def _check(found: Answer | None, folder: Path) -> Answer:
    """Every quoted value is the run's, and the words around them hold no number."""
    assert found is not None
    values = _run_values(folder)
    for value, _unit in found.quotes:
        assert any(_same(value, v) for v in values), value
    for language in ("en", "it"):
        text = found.text(language)
        shown = sorted({format_value(v, u, language) for v, u in found.quotes}, key=len)
        for item in reversed(shown):  # the longest first: "18,1 %" before "1"
            text = text.replace(item, "")
        assert not re.search(r"\d", text), (language, text)
    return found


# ------------------------------------------------------------------------- Italian articles
@pytest.mark.parametrize(
    ("preposition", "word", "expected"),
    [
        ("in", "37,2 %", "nel 37,2 %"),
        ("in", "0,0 %", "nello 0,0 %"),
        ("in", "11,9 %", "nell'11,9 %"),  # undici
        ("in", "1,5 %", "nell'1,5 %"),  # uno
        ("di", "8,3 %", "dell'8,3 %"),  # otto
        ("di", "80,1 %", "dell'80,1 %"),  # ottanta
        ("di", "18,0 %", "del 18,0 %"),  # diciotto
        ("di", "10,4 %", "del 10,4 %"),
        ("a", "110,0 %", "al 110,0 %"),  # centodieci
        ("a", "11.000", "all'11.000"),  # undicimila
        ("a", "1.000", "al 1.000"),  # mille
        ("da", "2015-01", "dal 2015-01"),  # a month
        ("da", "1801", "dal 1801"),  # milleottocentouno
        ("", "-1,0 %", "il -1,0 %"),  # meno uno
        ("", "800", "l'800"),
        ("su", "5.000", "sul 5.000"),
    ],
)
def test_italian_articles(preposition: str, word: str, expected: str) -> None:
    assert italian_article(preposition, word) == expected


def test_an_unknown_preposition_is_refused() -> None:
    with pytest.raises(ValueError, match="preposition"):
        italian_article("per", "1")


# ------------------------------------------------------------------------------ the kinds
def test_future_lab_best_first(tmp_path: Path) -> None:
    scalars = {"balanced_p_goal": 0.5, "growth_p_goal": 0.544, "cautious_p_goal": 0.162,
               "none_p_goal": math.nan, "paths": 2000.0}  # fmt: skip
    candidates: dict[str, object] = {
        "candidates": {"balanced": {}, "growth": {}, "cautious": {}, "none": {}}
    }
    folder = _run(tmp_path / "a", "future_lab", scalars, parameters=candidates)
    found = _check(answer(folder), folder)
    assert found.en == (
        "Growth reaches the goal in 54.4% of the simulated futures, Balanced in 50.0% and "
        "Cautious in 16.2%."
    )
    assert found.it == (
        "Growth raggiunge l'obiettivo nel 54,4 % dei futuri simulati, Balanced nel 50,0 % e "
        "Cautious nel 16,2 %."
    )
    one = _run(tmp_path / "b", "future_lab", {"solo_p_goal": 0.08}, parameters={"candidates":
               {"solo": {}}})  # fmt: skip
    assert _check(answer(one), one).it == (
        "Solo raggiunge l'obiettivo nell'8,0 % dei futuri simulati."
    )
    assert answer(_run(tmp_path / "c", "future_lab", {"x_p_goal": math.nan})) is None


def test_projection(tmp_path: Path) -> None:
    folder = _run(tmp_path / "a", "projection", {"p_goal": 0.372, "p_depleted": 0.0,
                  "terminal_mean_real": 191837.9}, parameters={"goal_real": 200000,
                  "paths": 5000})  # fmt: skip
    found = _check(answer(folder), folder)
    assert found.en == (
        "Across 5,000 simulated futures, the goal of 200,000 in today's money is reached in "
        "37.2%; the money runs out in 0.0%."
    )
    assert found.it == (
        "Su 5.000 futuri simulati, l'obiettivo di 200.000 a prezzi di oggi è raggiunto nel "
        "37,2 %; il patrimonio si esaurisce nello 0,0 %."
    )
    # Without a goal: the mean final wealth; without the number of paths: no count.
    plain = _run(tmp_path / "b", "projection", {"p_goal": math.nan, "terminal_mean_real":
                 191837.9})  # fmt: skip
    found = _check(answer(plain), plain)
    assert (
        found.en == "In the simulated futures, the mean final wealth is 191,838 in today's money."
    )
    assert found.it == (
        "Nei futuri simulati, il patrimonio finale medio è di 191.838 a prezzi di oggi."
    )
    assert answer(_run(tmp_path / "c", "projection", {})) is None


def test_history_lab(tmp_path: Path) -> None:
    scalars = {
        "net_annualised_return": 0.022,
        "net_real_annualised_return": 0.015,
        "net_max_drawdown": -0.159,
        "first_month": "2015-01",
        "last_month": "2021-12",
    }
    folder = _run(tmp_path / "a", "history_lab", scalars)
    found = _check(answer(folder), folder)
    assert found.en == (
        "From 2015-01 to 2021-12, after costs, the portfolio returned 2.2% a year (1.5% after "
        "inflation); its largest fall was -15.9%."
    )
    assert found.it == (
        "Dal 2015-01 al 2021-12, dopo i costi, il portafoglio ha reso il 2,2 % l'anno (1,5 % al "
        "netto dell'inflazione); la caduta massima è stata -15,9 %."
    )
    # A plan: time- and money-weighted, never mixed; the year the money ran out.
    plan = {
        "net_annualised_return": 0.045,
        "net_max_drawdown": -0.249,
        "first_year": "1901",
        "last_year": "1950",
        "money_weighted_return": 0.081,
        "depleted_on": "1937",
    }
    folder = _run(tmp_path / "b", "history_lab", plan)
    found = _check(answer(folder), folder)
    assert found.en == (
        "From 1901 to 1950, after costs, the portfolio returned 4.5% a year time-weighted and "
        "8.1% money-weighted; its largest fall was -24.9%. The money ran out in 1937."
    )
    assert found.it == (
        "Dal 1901 al 1950, dopo i costi, il portafoglio ha reso il 4,5 % l'anno ponderato per "
        "il tempo e l'8,1 % ponderato per il denaro; la caduta massima è stata -24,9 %. Il "
        "patrimonio si è esaurito nel 1937."
    )


def test_asset_history(tmp_path: Path) -> None:
    summary = pd.DataFrame({"block": ["us_equity", "gold", "euro_cash"],
                            "annualised_return": [0.077, 0.181, -0.01]})  # fmt: skip
    folder = _run(tmp_path / "a", "asset_history", {"first_month": "2016-01",
                  "last_month": "2021-12"}, {"summary": summary}, {"real": True})  # fmt: skip
    found = _check(answer(folder), folder)
    assert found.en == (
        "From 2016-01 to 2021-12, after inflation, gold had the highest annualised return "
        "(18.1%) and Euro cash the lowest (-1.0%)."
    )
    assert found.it == (
        "Dal 2016-01 al 2021-12, al netto dell'inflazione, il rendimento annualizzato più alto "
        "è stato quello di gold (18,1 %), il più basso quello di Liquidità in euro (-1,0 %)."
    )
    one = _run(tmp_path / "b", "asset_history", {"first_year": "1871", "last_year": "2020"},
               {"summary": summary.iloc[:1]}, {"real": False})  # fmt: skip
    found = _check(answer(one), one)
    assert found.en == "From 1871 to 2020, the annualised return of US equities was 7.7%."
    assert (
        found.it == "Dal 1871 al 2020, il rendimento annualizzato di Azioni USA è stato del 7,7 %."
    )
    assert answer(_run(tmp_path / "c", "asset_history", {"first_year": "1871"})) is None
    # A name with a comma or a colon is quoted, so the sentence still reads.
    bund = _run(tmp_path / "d", "asset_history", tables={"summary": pd.DataFrame({
                "block": ["german_gov_10y"], "annualised_return": [0.077]})})  # fmt: skip
    found = _check(answer(bund), bund)
    assert found.en == ("The annualised return of “German government bonds, 10 years” was 7.7%.")
    assert found.it == (
        "Il rendimento annualizzato di «Titoli di Stato tedeschi, 10 anni» è stato del 7,7 %."
    )


def test_model_check(tmp_path: Path) -> None:
    coverage = pd.DataFrame({
        "method": ["normal", "normal", "blocks"], "horizon_years": [1, 1, 5],
        "band": [80.0, 90.0, 90.0], "observed": [0.7, 0.862, 0.88],
    })  # fmt: skip
    folder = _run(tmp_path / "a", "model_check", tables={"coverage": coverage})
    found = _check(answer(folder), folder)
    assert found.en == (
        "The 90% bands should hold 90% of the outcomes; they held 86.2% with normal (1 year) "
        "and 88.0% with blocks (5 years)."
    )
    assert found.it == (
        "Le bande del 90 % dovrebbero contenere il 90 % dei risultati; hanno contenuto l'86,2 % "
        "con «Normale» (1 anno) e l'88,0 % con «Mesi passati riestratti» (5 anni)."
    )
    no_ninety = _run(tmp_path / "b", "model_check", tables={"coverage": coverage.iloc[:1]})
    assert answer(no_ninety) is None


def test_model_check_panel(tmp_path: Path) -> None:
    test = pd.DataFrame({
        "method": ["wide"], "against": ["narrow"], "horizon_years": [10], "band": [90.0],
        "independent_origins": [12], "p_value": [0.012], "observed": [0.862],
        "observed_against": [0.71],
    })  # fmt: skip
    folder = _run(tmp_path / "a", "model_check_panel", tables={"test": test})
    found = _check(answer(folder), folder)
    assert found.en == (
        "At 10 years the 90% bands of wide are better than those of narrow (p 0.012, 12 separate "
        "dates): they held 86.2% of the outcomes, against 71.0%."
    )
    assert found.it == (
        "A 10 anni le bande al 90 % di wide sono migliori di quelle di narrow (p 0,012, 12 date "
        "separate): hanno contenuto l'86,2 % dei risultati, contro il 71,0 %."
    )
    test["p_value"] = 0.3
    found = _check(answer(_run(tmp_path / "b", "model_check_panel", tables={"test": test})),
                   tmp_path / "b")  # fmt: skip
    assert "are not shown to be better than" in found.en
    assert "non risultano migliori di" in found.it
    assert answer(_run(tmp_path / "c", "model_check_panel", {})) is None


def test_shock_lab(tmp_path: Path) -> None:
    shocks = pd.DataFrame({
        "candidate": ["balanced", "balanced", "cautious", "cautious"],
        "shock": ["equity", "all", "equity", "all"],
        "nominal_return": [-0.2, -0.295, -0.1, -0.159],
    })  # fmt: skip
    folder = _run(tmp_path / "a", "shock_lab", tables={"shocks": shocks})
    found = _check(answer(folder), folder)
    assert found.en == "The worst shock is All: -29.5% for Balanced and -15.9% for Cautious."
    assert found.it == "Lo shock peggiore è All: -29,5 % per Balanced e -15,9 % per Cautious."
    shocks.loc[2, "nominal_return"] = -0.2  # cautious now suffers most from "equity"
    folder = _run(tmp_path / "b", "shock_lab", tables={"shocks": shocks})
    found = _check(answer(folder), folder)
    assert (
        found.en == "The worst shock is All for Balanced (-29.5%) and Equity for Cautious (-20.0%)."
    )
    assert found.it == (
        "Lo shock peggiore è All per Balanced (-29,5 %) ed Equity per Cautious (-20,0 %)."
    )  # "ed" before a vowel e


def test_construction_lab(tmp_path: Path) -> None:
    portfolios = pd.DataFrame({
        "portfolio": ["balanced", "cautious", "min_var"],
        "source": ["candidate", "candidate", "optimised"],
        "annual_volatility": [0.092, 0.051, 0.04],
    })  # fmt: skip
    folder = _run(tmp_path / "a", "construction_lab", tables={"portfolios": portfolios})
    found = _check(answer(folder), folder)
    assert found.en == (
        "Cautious is the least volatile candidate: 5.1% a year, against 9.2% for Balanced."
    )
    assert found.it == (
        "Cautious è il candidato meno volatile: 5,1 % l'anno, contro il 9,2 % di Balanced."
    )
    portfolios.loc[0, "annual_volatility"] = 0.051  # a tie: no "least volatile"
    folder = _run(tmp_path / "b", "construction_lab", tables={"portfolios": portfolios})
    found = _check(answer(folder), folder)
    assert found.en == "The annual volatility is 5.1% for Balanced and 5.1% for Cautious."
    assert found.it == "La volatilità annua è del 5,1 % per Balanced e del 5,1 % per Cautious."


def test_backtest(tmp_path: Path) -> None:
    folder = _run(tmp_path / "a", "backtest", {"net_annualised_return": 0.041,
                  "gross_annualised_return": 0.046, "net_max_drawdown": -0.058})  # fmt: skip
    found = _check(answer(folder), folder)
    assert found.en == (
        "After costs, the strategy returned 4.1% a year (4.6% before costs); its largest fall "
        "was -5.8%."
    )
    assert found.it == (
        "Dopo i costi, la strategia ha reso il 4,1 % l'anno (4,6 % prima dei costi); la caduta "
        "massima è stata -5,8 %."
    )


def _strategy(cost: float, gain: float, loss: float, fees: float) -> dict[str, pd.DataFrame]:
    rows = [
        {"basis": "before_fees", "cost": 1.0, "fees": 0.0, "max_gain": 9.0, "max_loss": -9.0,
         "horizon": "2027-04-16"},
        {"basis": "after_fees", "cost": cost, "fees": fees, "max_gain": gain, "max_loss": loss,
         "horizon": "2027-04-16"},
    ]  # fmt: skip
    evens = pd.DataFrame(
        {"basis": ["before_fees", "after_fees", "after_fees"], "spot": [80.0, 91.5, 108.5]}
    )
    return {"summary": pd.DataFrame(rows), "break_evens": evens}


def test_options_lab(tmp_path: Path) -> None:
    money = {"currency": "EUR"}
    tables = _strategy(112.5, math.inf, -112.5, 2.5)
    found = _check(
        answer(_run(tmp_path / "a", "options_lab", tables=tables, parameters=money)),
        tmp_path / "a",
    )
    assert found.en == (
        "You pay 112.50 EUR today, fees included. On 2027-04-16, the first expiry, the worst "
        "result is -112.50 EUR and the best has no limit; it is zero at 91.50 and 108.50."
    )
    assert found.it == (
        "Oggi paghi 112,50 EUR, commissioni comprese. Il 2027-04-16, alla prima scadenza, il "
        "risultato peggiore è -112,50 EUR e il migliore non ha limite; è zero a 91,50 e 108,50."
    )
    tables = _strategy(-40.0, 40.0, -math.inf, 0.0)
    tables["break_evens"] = tables["break_evens"].iloc[:1]
    found = _check(
        answer(_run(tmp_path / "b", "options_lab", tables=tables, parameters=money)),
        tmp_path / "b",
    )
    assert found.en == (
        "You receive 40.00 EUR today. On 2027-04-16, the first expiry, the worst result has no "
        "limit and the best is 40.00 EUR."
    )
    assert found.it.startswith("Oggi ricevi 40,00 EUR. Il 2027-04-16")
    assert answer(_run(tmp_path / "c", "options_lab", tables=tables)) is None
    tables["break_evens"] = pd.DataFrame(
        {"basis": "after_fees", "spot": [60.0, 0.0, 110.0], "until": [math.nan, 50.0, math.inf]}
    )
    folder = _run(tmp_path / "e", "options_lab", tables=tables, parameters=money)
    found = _check(answer(folder), folder)
    assert found.en.endswith("it is zero at 60.00, from 0.00 to 50.00 and from 110.00 up.")
    assert found.it.endswith("è zero a 60,00, da 0,00 a 50,00 e da 110,00 in su.")
    tables["summary"] = tables["summary"].iloc[:1]
    assert answer(_run(tmp_path / "d", "options_lab", tables=tables, parameters=money)) is None


def test_backtest_lab(tmp_path: Path) -> None:
    scalars: dict[str, object] = {
        "best_strategy": "calm", "best_net_return": 0.041, "best_gross_return": 0.046,
        "deflated_probability": 0.62, "benchmark_net_return": 0.05}  # fmt: skip
    folder = _run(tmp_path / "a", "backtest_lab", scalars)
    found = _check(answer(folder), folder)
    assert found.en == (
        "The best for its risk was Calm: 4.1% a year after costs (4.6% before), against 5.0% for "
        "the benchmark. The probability that it beats luck is 62.0%."
    )
    assert found.it == (
        "La migliore per il suo rischio è stata Calm: 4,1 % l'anno dopo i costi (4,6 % prima), "
        "contro il 5,0 % del benchmark. La probabilità che superi la fortuna è del 62,0 %."
    )
    del scalars["benchmark_net_return"]
    scalars["deflated_probability"] = math.nan
    folder = _run(tmp_path / "b", "backtest_lab", scalars)
    found = _check(answer(folder), folder)
    assert found.it.endswith("(4,6 % prima).")
    assert found.en.endswith("(4.6% before).")
    del scalars["best_strategy"]
    assert answer(_run(tmp_path / "c", "backtest_lab", scalars)) is None


def test_portfolio_report(tmp_path: Path) -> None:
    folder = _run(tmp_path / "a", "portfolio_report", {"twr_total": 0.032, "end_value": 15480.0,
                  "critical_findings": 2.0}, parameters={"base_currency": "EUR"})  # fmt: skip
    found = _check(answer(folder), folder)
    assert found.en == (
        "Over the period, the portfolio's time-weighted return was 3.2% and at the end it is "
        "worth 15,480 EUR; the checks found 2 critical problems."
    )
    assert found.it == (
        "Nel periodo, il rendimento ponderato per il tempo del portafoglio è stato del 3,2 % e "
        "alla fine vale 15.480 EUR; i controlli hanno trovato 2 problemi critici."
    )
    one = _run(tmp_path / "b", "portfolio_report", {"twr_total": 0.032, "end_value": 15480.0,
               "critical_findings": 1.0})  # fmt: skip
    assert _check(answer(one), one).en.endswith(
        "worth 15,480; the checks found 1 critical problem."
    )
    assert answer(one).it.endswith("i controlli hanno trovato 1 problema critico.")  # type: ignore[union-attr]
    none = _run(tmp_path / "c", "portfolio_report", {"twr_total": 0.032, "end_value": 15480.0,
                "critical_findings": 0.0})  # fmt: skip
    assert _check(answer(none), none).en.endswith("the checks found no critical problems.")
    assert answer(none).it.endswith("i controlli non hanno trovato problemi critici.")  # type: ignore[union-attr]


def test_portfolio_report_against_a_benchmark(tmp_path: Path) -> None:
    """The months compared can be fewer than the report's: the sentence says so (20.3)."""
    folder = _run(tmp_path / "a", "portfolio_report", {"twr_total": 0.032, "end_value": 15480.0,
                  "critical_findings": 0.0, "compared_total": 0.028,
                  "benchmark_total": 0.081})  # fmt: skip
    found = _check(answer(folder), folder)
    assert found.en.endswith(" Where the two can be compared, it made 2.8% and the benchmark 8.1%.")
    assert found.it.endswith(
        " Dove i due si possono confrontare, ha reso il 2,8 % e il benchmark l'8,1 %."
    )


def test_risk_report(tmp_path: Path) -> None:
    folder = _run(tmp_path / "a", "risk_report", {"volatility_annual": 0.082,
                  "backtest_exceedances": 4.0,
                  "backtest_expected": 3.0000000000000027})  # fmt: skip
    found = _check(answer(folder), folder)
    assert found.en == (
        "The annual volatility is 8.2%; in the backtest, losses went past the VaR 4 times, "
        "against 3 expected."
    )
    assert found.it == (
        "La volatilità annua è dell'8,2 %; nel backtest, le perdite hanno superato il VaR 4 "
        "volte, contro 3 attese."
    )
    garch = _run(tmp_path / "b", "risk_report", {"volatility_annual": 0.104,
                 "garch_next_volatility_annual": 0.083, "backtest_exceedances": 1.0,
                 "backtest_expected": 1.0})  # fmt: skip
    found = _check(answer(garch), garch)
    assert found.en == (
        "The annual volatility is 10.4%, and GARCH puts next period's at 8.3%; in the backtest, "
        "losses went past the VaR 1 time, against 1 expected."
    )
    assert found.it == (
        "La volatilità annua è del 10,4 %, e per GARCH quella del prossimo periodo è dell'8,3 %; "
        "nel backtest, le perdite hanno superato il VaR 1 volta, contro 1 attesa."
    )
    alone = _run(tmp_path / "c", "risk_report", {"volatility_annual": 0.104})
    assert _check(answer(alone), alone).en == "The annual volatility is 10.4%."


def test_scenarios(tmp_path: Path) -> None:
    scenarios = pd.DataFrame({"scenario": ["rates_up", "equity_minus_30"],
                              "portfolio_return": [-0.05, -0.224]})  # fmt: skip
    folder = _run(tmp_path / "a", "scenario_analysis", tables={"scenarios": scenarios})
    found = _check(answer(folder), folder)
    assert (
        found.en
        == "The worst scenario is Equity minus 30: the portfolio's value changes by -22.4%."
    )
    assert found.it == (
        "Lo scenario peggiore è Equity minus 30: il valore del portafoglio varia del -22,4 %."
    )


def test_optimisation(tmp_path: Path) -> None:
    folder = _run(tmp_path / "a", "optimisation", {"method": "minimum_variance",
                  "mean_return_annual": 0.028, "volatility_annual": 0.015,
                  "effective_number_of_bets": 1.37})  # fmt: skip
    found = _check(answer(folder), folder)
    assert found.en == (
        "In sample, the optimised portfolio (minimum_variance) has a mean return of 2.8% a "
        "year, a volatility of 1.5% and 1.37 effective bets."
    )
    assert found.it == (
        "Nel campione, il portafoglio ottimizzato («Minima varianza») ha un rendimento medio "
        "del 2,8 % l'anno, una volatilità dell'1,5 % e 1,37 scommesse effettive."
    )


# ------------------------------------------------------------------------------ the edges
def test_nothing_for_a_failure_a_study_or_a_missing_number(tmp_path: Path) -> None:
    failed = _run(tmp_path / "a", "backtest", {"net_annualised_return": 0.04}, status="failure")
    assert answer(failed) is None
    assert answer(_run(tmp_path / "b", "study_one_over_n", {"x": 1.0})) is None
    assert answer(_run(tmp_path / "c", "backtest", {"net_annualised_return": 0.04})) is None
    for kind in ("backtest", "optimisation", "risk_report", "portfolio_report", "history_lab"):
        assert answer(_run(tmp_path / kind, kind, {})) is None
    assert answer(_run(tmp_path / "s", "shock_lab", {})) is None  # no table
    assert answer(_run(tmp_path / "x", "scenario_analysis", {})) is None
    assert answer(_run(tmp_path / "y", "construction_lab", {})) is None
    assert answer(_run(tmp_path / "z", "model_check", {})) is None
    assert answer(_run(tmp_path / "f", "fama_macbeth", {})) is None


def test_every_kind_with_headlines_has_an_answer() -> None:
    from qrlab.experiments.headlines import HEADLINES

    assert set(ANSWERS) == set(HEADLINES)


def test_tables_without_a_usable_row_and_a_run_without_a_period(tmp_path: Path) -> None:
    shocks = pd.DataFrame({"candidate": ["a"], "shock": ["s"], "nominal_return": [math.nan]})
    assert answer(_run(tmp_path / "a", "shock_lab", tables={"shocks": shocks})) is None
    scenarios = pd.DataFrame({"scenario": ["s"], "portfolio_return": [math.nan]})
    assert (
        answer(_run(tmp_path / "b", "scenario_analysis", tables={"scenarios": scenarios})) is None
    )
    portfolios = pd.DataFrame({"portfolio": ["m"], "source": ["optimised"],
                               "annual_volatility": [0.04]})  # fmt: skip
    assert (
        answer(_run(tmp_path / "c", "construction_lab", tables={"portfolios": portfolios})) is None
    )
    folder = _run(tmp_path / "d", "history_lab", {"net_annualised_return": 0.03,
                  "net_max_drawdown": -0.1})  # fmt: skip
    found = _check(answer(folder), folder)
    assert (
        found.en == "After costs, the portfolio returned 3.0% a year; its largest fall was -10.0%."
    )
    assert found.it == (
        "Dopo i costi, il portafoglio ha reso il 3,0 % l'anno; la caduta massima è stata -10,0 %."
    )


def test_the_command_line_prints_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from datetime import UTC, datetime

    from qrlab.cli import main
    from qrlab.experiments.examples import create_example_workspace
    from qrlab.experiments.kinds import KINDS

    root = Path(__file__).parents[3]
    workspace = tmp_path / "ws"
    create_example_workspace(root, workspace, now=datetime(2026, 11, 19, tzinfo=UTC))
    assert main(["run", str(workspace / "configs" / "example_risk_report.toml")], kinds=KINDS) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1] == (
        "answer: The annual volatility is 8.2%; in the backtest, losses went past the VaR 4 "
        "times, against 3 expected."
    )  # the example's own numbers, as its cards show them


# ------------------------------------------------------------------------- the explain lab (22.19)
_REST = {"portfolio": ["mine"], "r_squared": [0.96], "unexplained": [0.0025], "lower": [-0.0079],
         "upper": [0.0128]}  # fmt: skip
_PARTS = {
    "portfolio": ["mine"] * 4,
    "part": ["weights", "choices", "currency", "total"],
    "segment": ["gold", "equity", "USD", None],
    "effect": [0.638, 0.066, 0.04, 0.744],
}
_SUMMARY = {"portfolio": ["mine", "reference"], "annualised_return": [0.085, 0.074]}


def _luck(**change: list[float]) -> pd.DataFrame:
    rows = {"portfolio": ["mine", "other"], "sharpe": [0.82, 1.4], "reference_sharpe": [0.76, 0.76],
            "pvalue": [0.44, 0.01], "adjusted_pvalue": [0.44, 0.02]}  # fmt: skip
    return pd.DataFrame({**rows, **change})


def test_the_explain_lab_answers_what_was_asked(tmp_path: Path) -> None:
    tables = {"unexplained": pd.DataFrame(_REST), "attribution": pd.DataFrame(_PARTS),
              "summary": pd.DataFrame(_SUMMARY), "difference": _luck()}  # fmt: skip
    folder = _run(tmp_path / "all", "explain_lab", tables=tables, parameters={"confidence": 0.95})
    found = _check(answer(folder), folder)
    assert found.en == (
        "Mine made 8.5% a year, the reference 7.4%; what counted most is how much gold it holds "
        "(63.8% over the whole period). The factors explain 96.0% of the movements of Mine; 0.3% a "
        "year is left unexplained, and it may be zero (interval from -0.8% to 1.3%). Against the "
        "reference (Sharpe ratio 0.76), the difference is larger than luck usually makes for Other "
        "(1.40, p-value 0.020); it cannot be told from luck with these data for Mine (0.82, "
        "p-value 0.440)."
    )
    assert "ha contato di più quanto tiene in oro (63,8 % su tutto il periodo)" in found.it
    assert "I fattori spiegano il 96,0 % dei movimenti di Mine" in found.it
    assert "con questi dati non si distingue dalla fortuna per Mine" in found.it

    # Holm's p-value decides with several portfolios: 0.03 alone, 0.06 for the two
    both = _luck(pvalue=[0.44, 0.03], adjusted_pvalue=[0.44, 0.06])
    folder = _run(tmp_path / "two", "explain_lab", tables={"difference": both},
                  parameters={"confidence": 0.95})  # fmt: skip
    found = _check(answer(folder), folder)
    assert "larger than luck" not in found.en
    assert "for Mine (0.82, p-value 0.440) and Other" in found.en

    clear = pd.DataFrame({**_REST, "lower": [0.001]})
    folder = _run(tmp_path / "clear", "explain_lab", tables={"unexplained": clear})
    assert "may be zero" not in _check(answer(folder), folder).en
    assert answer(_run(tmp_path / "none", "explain_lab")) is None
    lone = _run(tmp_path / "lone", "explain_lab", tables={"attribution": pd.DataFrame(_PARTS)})
    assert answer(lone) is None  # without the returns
    odd = {"attribution": pd.DataFrame(_PARTS), "summary": pd.DataFrame(_SUMMARY).iloc[1:]}
    assert answer(_run(tmp_path / "odd", "explain_lab", tables=odd)) is None


# -------------------------------------------------------------------- a real portfolio (22.19b)
def test_a_real_portfolio_s_answers(tmp_path: Path) -> None:
    views = pd.DataFrame({
        "view": ["as_held", "today"], "r_squared": [0.967, 0.835], "unexplained": [-0.011, 0.03],
        "lower": [-0.029, 0.01], "upper": [0.007, 0.05],
    })  # fmt: skip
    parts = pd.DataFrame({
        "part": ["weights", "funds", "moves", "costs", "total"],
        "segment": ["equity", "IE0000000012", None, None, None],
        "name": [None, "My Fund", None, None, None],
        "effect": [-0.011, -0.05, -0.002, 0.001, -0.062],
    })  # fmt: skip
    test = pd.DataFrame({"sharpe": [0.35], "reference_sharpe": [0.46], "pvalue": [0.353]})
    tables = {"unexplained": views, "attribution": parts, "difference": test}
    sure = {"confidence": 0.95}
    folder = _run(tmp_path / "all", "explain_portfolio", tables=tables, parameters=sure)
    found = _check(answer(folder), folder)
    assert found.en == (
        "The difference in return from the reference is -6.2% over the whole period; what counted "
        "most is what My Fund did against its blocks (-5.0%). The factors explain 96.7% of the "
        "movements of the portfolio as it was held; -1.1% a year is left unexplained, and it may "
        "be zero (interval from -2.9% to 0.7%). The factors explain 83.5% of the movements of "
        "today's funds at today's weights; 3.0% a year is left unexplained (interval from 1.0% to "
        "5.0%). The difference between the Sharpe ratios (0.35, against 0.46 for the reference) "
        "cannot be told from luck with these data: p-value 0.353."
    )
    assert "ha contato di più la distanza di My Fund dai suoi mattoni (-5,0 %)" in found.it
    assert "dei movimenti del portafoglio com'è stato tenuto" in found.it
    assert "dei movimenti dei fondi di oggi ai pesi di oggi" in found.it
    assert "con questi dati non si distingue dalla fortuna" in found.it

    # The largest part is a class, then the trades; the difference is beyond luck.
    bigger = parts.assign(effect=[0.2, -0.05, -0.002, 0.001, 0.149])
    folder = _run(tmp_path / "class", "explain_portfolio", tables={"attribution": bigger})
    assert "ha contato di più quanto tiene in azioni (20,0 %)" in _check(answer(folder), folder).it
    bigger = parts.assign(effect=[0.01, -0.05, -0.2, 0.001, -0.239])
    folder = _run(tmp_path / "moves", "explain_portfolio", tables={"attribution": bigger})
    assert "what was bought and sold (-20.0%)" in _check(answer(folder), folder).en
    rare = {"difference": test.assign(pvalue=[0.01])}
    folder = _run(tmp_path / "rare", "explain_portfolio", tables=rare, parameters=sure)
    found = _check(answer(folder), folder)
    assert "is larger than luck usually makes: p-value 0.010." in found.en
    assert "è più grande di quanto faccia di solito la fortuna" in found.it
    assert answer(_run(tmp_path / "none", "explain_portfolio")) is None

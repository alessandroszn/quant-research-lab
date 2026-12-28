"""Kind ``explain_portfolio`` on its invented portfolio, and its refusals (design note 22.19b)."""

from __future__ import annotations

import csv
import io
import json
import tomllib
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from qrlab.blocks import block_returns
from qrlab.core.errors import ValidationError
from qrlab.experiments import run_experiment, validate_experiment
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds._blocks import load

ROOT = Path(__file__).parents[3]
CONFIG = "example_explain_portfolio.toml"
DATA = ROOT / "examples" / "data" / "explained_portfolio"
BLOCKS = ROOT / "examples" / "data" / "blocks"
WORLD, BONDS, US = "IE0000000012", "IE0000000020", "US0000001000"
FACTORS = """[parameters.factors]
region = "developed"
shares = ["market", "size", "value", "profitability", "investment", "momentum"]
hac_lags = 6
window = 36
"""
ATTRIBUTION = "[parameters.attribution]\n"
DIFFERENCE = "[parameters.difference]\nblock_length = 6\nhac_lags = 6\nresamples = 4999\n"
REFERENCE = """[parameters.reference]
rebalancing = "yearly"

[parameters.reference.weights]
developed_equity = 0.6
euro_gov_10y = 0.4
"""
Rows = list[dict[str, str]]


def _localise(
    tmp: Path, replace: Mapping[str, str] | None = None, files: Mapping[str, bytes] | None = None
) -> Path:
    """Copy the example into ``tmp`` with changes; ``files`` replace its files by their name."""
    text = (ROOT / "configs" / "experiments" / CONFIG).read_text(encoding="utf-8")
    text = text.replace('"../../', f'"{ROOT.as_posix()}/')
    given = tomllib.loads(text)["output"]["directory"]
    text = text.replace(f'"{given}"', f'"{(tmp / "out").as_posix()}"')
    tmp.mkdir(parents=True, exist_ok=True)
    for name, content in (files or {}).items():
        (tmp / name).write_bytes(content)
        place = DATA if (DATA / name).is_file() else BLOCKS
        old = (place / name).as_posix()
        assert old in text, old
        text = text.replace(old, (tmp / name).as_posix())
    for old, new in (replace or {}).items():
        assert old in text, old
        text = text.replace(old, new)
    text = text.replace("resamples = 4999", "resamples = 199")
    path = tmp / CONFIG
    path.write_text(text, encoding="utf-8")
    return path


def _run(
    tmp: Path, replace: Mapping[str, str] | None = None, files: Mapping[str, bytes] | None = None
) -> dict[str, Any]:
    """Run the example; return its tables, read back, its scalars and its notice."""
    result = run_experiment(_localise(tmp, replace, files), kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    out = tmp / "out"
    record = json.loads((out / "record.json").read_text(encoding="utf-8"))
    assert {o["tag"] for n, o in record["outputs"].items() if n.endswith(".csv")} == {"in_sample"}
    tables = {p.stem: pd.read_csv(p, index_col=0, keep_default_na=False) for p in out.glob("*.csv")}
    scalars = {name: item["value"] for name, item in record["scalars"].items()}
    return {**tables, **scalars, "notice": (out / "NOTICE.txt").read_text(encoding="utf-8")}


def _fails(
    tmp: Path, replace: Mapping[str, str] | None = None, files: Mapping[str, bytes] | None = None
) -> str:
    result = run_experiment(_localise(tmp, replace, files), kinds=KINDS, overwrite=False)
    assert not result.succeeded
    return str(result.record["error"])


def _transactions(change: Callable[[Rows], Rows]) -> dict[str, bytes]:
    """Return the example's transactions after a change, as a file to replace them with."""
    text = (DATA / "transactions.csv").read_text(encoding="utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(change([dict(r) for r in rows]), key=lambda r: r["trade_date"]))
    return {"transactions.csv": out.getvalue().encode()}


def _row(day: str, kind: str, **values: str) -> dict[str, str]:
    empty = {"account": "main", "fees": "0", "fees_currency": "EUR", "taxes": "0",
             "taxes_currency": "EUR"}  # fmt: skip
    return {"id": f"n-{day}-{kind}-{values.get('isin', '')}", "trade_date": day, "kind": kind,
            **empty, **values}  # fmt: skip


def _arrived(day: str) -> dict[str, bytes]:
    """Return the transactions of a portfolio typed as a starting position on ``day``."""
    prices = pd.read_csv(DATA / "prices.csv", index_col=0)
    return _transactions(lambda _rows: [
        _row(day, "transfer_in", isin=isin, quantity=units, price=str(prices.loc[day, isin]),
             price_currency="EUR", cost="80", cost_currency="EUR")
        for isin, units in ((WORLD, "60"), (BONDS, "40"))
    ])  # fmt: skip


def _rewritten(name: str, change: Callable[[list[str]], list[str]]) -> dict[str, bytes]:
    """Return a source zip of the example with its lines changed."""
    with zipfile.ZipFile(BLOCKS / name) as archive:
        member = archive.namelist()[0]
        lines = archive.read(member).decode().split("\r\n")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr(member, "\r\n".join(change(lines)))
    return {name: out.getvalue()}


def _questions(run: dict[str, Any]) -> dict[tuple[str, str], str]:
    """Return why each question was left out, empty when it was answered."""
    frame = run["questions"]
    return {(r.question, r.view): r.left_out for r in frame.itertuples()}


# --------------------------------------------------------------------------- the example
def test_the_three_questions(tmp_path: Path) -> None:
    run = _run(tmp_path)
    assert run["months"] == 71.0
    questions = run["questions"].set_index(["question", "view"])
    assert set(questions["left_out"]) == {""}
    assert questions.loc[("factors", "as_held"), "months"] == 71
    assert questions.loc[("factors", "today"), "months"] == 83

    # Ten-year bonds are added because it holds a bond fund; today a quarter is in US shares.
    found = run["exposures"].set_index(["view", "factor"])["sensitivity"]
    assert list(found["as_held"].index) == [*ff.SHARES, "euro_gov_10y"]
    assert found["as_held", "market"] == pytest.approx(0.6, abs=0.05)
    assert found["today", "euro_gov_10y"] == pytest.approx(0.3, abs=0.1)
    rest = run["unexplained"].set_index("view")
    assert (rest["explained"] + rest["unexplained"]).tolist() == pytest.approx(
        rest["excess_return"].tolist()
    )
    assert set(run["rolling"]["view"]) == {"as_held"}
    assert len(run["rolling"]) == 71 - 36 + 1
    today = run["today"].set_index("holding")["weight"]
    assert today.sum() == pytest.approx(1.0)
    assert list(today.index) == [WORLD, BONDS, US, "EUR", "USD"]

    parts = run["attribution"]
    summary = run["summary"].set_index("portfolio")
    total = parts.loc[parts["part"] == "total", "effect"].item()
    assert parts.loc[parts["part"] != "total", "effect"].sum() == pytest.approx(total)
    assert total == pytest.approx(
        summary.loc["portfolio", "total_return"] - summary.loc["reference", "total_return"]
    )
    assert list(dict.fromkeys(parts["part"])) == [
        "weights", "choices", "currency", "funds", "moves", "costs", "total",
    ]  # fmt: skip
    funds = parts[parts["part"] == "funds"].set_index("segment")
    assert funds.loc[WORLD, "name"] == "Invented World Equity UCITS ETF"
    # 0.2 % a year on about 60 %, for six years, and a little noise.
    assert -0.02 < funds.loc[WORLD, "effect"] < -0.004
    assert parts.loc[parts["part"] == "costs", "effect"].item() < -0.03
    assert (run["growth"].iloc[-1] - 1.0).tolist() == pytest.approx(
        summary["total_return"].tolist()
    )

    test = run["difference"].iloc[0]
    assert test["sharpe_difference"] == pytest.approx(test["sharpe"] - test["reference_sharpe"])
    assert test["years"] == pytest.approx(71 / 12)
    assert run["other_block_lengths"]["block_length"].tolist() == [1, 3, 6, 12]
    assert run["mwr"] != run["twr_total"]
    for said in ("time-weighted", "money-weighted", "chosen knowing how they had done",
                 "Newey-West", "Carino", "Ledoit and Wolf", "not investment advice"):  # fmt: skip
        assert said in run["notice"], said


def test_the_script_writes_the_committed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import make_example_portfolio as made

    generated = made.files()
    assert sorted(generated) == sorted(made.FILES) == sorted(p.name for p in DATA.iterdir())
    for name, content in generated.items():
        assert (DATA / name).read_bytes().replace(b"\r\n", b"\n") == content, name
    monkeypatch.setattr(made, "ROOT", tmp_path)
    monkeypatch.setattr(made, "OUTPUT", tmp_path / "made")
    monkeypatch.setattr(made, "files", lambda: generated)
    assert made.main([]) == 0
    assert (tmp_path / "made" / "blocks.toml").read_bytes() == generated["blocks.toml"]
    assert made.main(["extra"]) == 2


def test_a_portfolio_that_never_trades_is_the_lab_s(tmp_path: Path) -> None:
    """Funds equal to their blocks, bought once for nothing: the numbers of ``explain_lab``."""
    sources = {"Developed_3_Factors": "Developed_3_Factors_CSV.zip",
               "eurofxref-hist": "eurofxref-hist.zip", "yc_aaa_spot_9y": "yc_aaa_spot_9y.csv",
               "yc_aaa_spot_10y": "yc_aaa_spot_10y.csv"}  # fmt: skip
    data = {name: load(BLOCKS / file, name) for name, file in sources.items()}
    pair = ["developed_equity", "euro_gov_10y"]
    returns = block_returns(pair, data, currency="EUR", real=False).returns.loc["2016-01":]
    days = pd.DatetimeIndex(
        [d for d in pd.read_csv(DATA / "prices.csv", index_col=0, parse_dates=True).index
         if d.day > 24 and d >= pd.Timestamp("2015-12-01")]
    )  # fmt: skip
    levels = 100.0 * (1.0 + returns).cumprod()
    lines = [f"Date,{WORLD},{BONDS}", f"{days[0]:%Y-%m-%d},100,100"]
    lines += [
        f"{d:%Y-%m-%d},{a:.10f},{c:.10f}"
        for d, (a, c) in zip(days[1:], levels.to_numpy(), strict=True)
    ]
    bought = _transactions(lambda _rows: [
        _row("2015-12-31", "deposit", amount="1000000", amount_currency="EUR"),
        _row("2015-12-31", "buy", isin=WORLD, quantity="7000", price="100", price_currency="EUR"),
        _row("2015-12-31", "buy", isin=BONDS, quantity="3000", price="100", price_currency="EUR"),
    ])  # fmt: skip
    mapping = (DATA / "prices_mapping.toml").read_text("utf-8").replace('"daily"', '"monthly"')
    files = {**bought, "prices.csv": "\n".join(lines).encode()}
    files["prices_mapping.toml"] = mapping.encode()
    text = (ROOT / "configs" / "experiments" / "example_explain_lab.toml").read_text("utf-8")
    text = text.replace('"../../results/example-explain-lab"', f'"{(tmp_path / "lab").as_posix()}"')
    text = text.replace('"../../', f'"{ROOT.as_posix()}/')
    text = text.replace('hypothesis = "descriptive"', 'hypothesis = "descriptive"\nseed = 20261226')
    text = text.replace(
        "developed_equity = 0.5\nus_equity = 0.3\neuro_gov_10y = 0.2",
        "developed_equity = 0.7\neuro_gov_10y = 0.3",
    ).replace('blocks = ["developed_equity", "us_equity", "euro_gov_10y"]',
              'blocks = ["developed_equity", "euro_gov_10y"]\nstart = 2016-01-01')  # fmt: skip
    # The lab gives both the same policy: never, as for a portfolio that never trades.
    text = text.replace('type = "calendar"\nevery = 12', 'type = "buy_and_hold"')
    (tmp_path / "lab.toml").write_text(
        text + f"\n{ATTRIBUTION}\n{DIFFERENCE}".replace("4999", "199"), encoding="utf-8"
    )
    assert run_experiment(tmp_path / "lab.toml", kinds=KINDS, overwrite=False).succeeded
    lab = {p.stem: pd.read_csv(p, index_col=0) for p in (tmp_path / "lab").glob("*.csv")}
    settings = {
        'rebalancing = "yearly"': 'rebalancing = "never"',
        "max_price_age_days = 3": "max_price_age_days = 31",
    }
    never = _run(tmp_path / "never", settings, files)
    ours = never["exposures"][never["exposures"]["view"] == "as_held"]
    for column in ("sensitivity", "standard_error", "contribution"):
        assert ours[column].tolist() == pytest.approx(lab["exposures"][column].tolist(), abs=1e-7)
    parts = never["attribution"].set_index(["part", "segment"])["effect"]
    theirs = lab["attribution"].fillna("").set_index(["part", "segment"])["effect"]
    for label in theirs.index:
        assert parts[label] == pytest.approx(theirs[label], abs=1e-7), label
    assert parts["moves", ""] == pytest.approx(0.0, abs=1e-8)
    assert parts["costs", ""] == 0.0
    for fund in (WORLD, BONDS):
        assert parts.get(("funds", fund), 0.0) == pytest.approx(0.0, abs=1e-8)
    for column in ("sharpe", "reference_sharpe", "standard_error", "lower", "upper", "pvalue"):
        value = lab["difference"][column].item()
        assert never["difference"][column].item() == pytest.approx(value, abs=1e-6), column
    for ours_, theirs_ in (("portfolio", "mostly_shares"), ("reference", "reference")):
        assert never["growth"][ours_].tolist() == pytest.approx(
            lab["growth"][theirs_].tolist(), abs=1e-7
        )


# --------------------------------------------------------------------- not enough history
def test_a_portfolio_typed_a_month_ago(tmp_path: Path) -> None:
    run = _run(tmp_path, files=_arrived("2021-11-30"))
    why = _questions(run)
    assert why["factors", "today"] == ""  # its prices have the years its transactions do not
    assert why["attribution", ""] == ""
    assert why["factors", "as_held"].startswith(
        "whole months of transactions with the factors' data: 1,"
    )
    assert why["difference", ""] == "whole months: 1, at least 36 are needed"
    assert run["summary"]["annualised_return"].tolist() == ["", ""]  # less than a year
    assert "Left out, factors as_held: whole months" in run["notice"]
    parts = run["attribution"].set_index("part")["effect"]
    assert parts["moves"] == pytest.approx(0.0, abs=1e-12)  # it bought nothing
    assert "rolling" not in run


def test_a_portfolio_typed_today(tmp_path: Path) -> None:
    run = _run(tmp_path, files=_arrived("2021-12-31"))
    why = _questions(run)
    assert [k for k, v in why.items() if not v] == [("factors", "today")]
    assert "no whole month yet" in why["attribution", ""]
    assert why["difference", ""] == why["attribution", ""]
    assert run["months"] == 0.0
    assert not {"summary", "growth", "attribution", "difference", "mwr"} & set(run)
    assert "it has no whole month yet" in run["notice"]


def test_nothing_can_be_answered(tmp_path: Path) -> None:
    prices = (DATA / "prices.csv").read_text("utf-8").splitlines()
    short = {"prices.csv": "\n".join([prices[0], *prices[-20:]]).encode()}
    said = _fails(tmp_path, files={**_arrived("2021-12-31"), **short})
    assert "no question can be answered" in said
    assert "prices shared by today's funds and the factors: 9, at least 36" in said
    assert "the shortest history is Invented World Equity UCITS ETF's, from 2021-04" in said


# ------------------------------------------------------------- what the portfolio went through
def test_a_portfolio_sold_for_good(tmp_path: Path) -> None:
    prices = pd.read_csv(DATA / "prices.csv", index_col=0)

    def sold(rows: Rows) -> Rows:
        kept = _still_simple(rows)
        out = []
        for isin in (WORLD, BONDS):
            units = sum(float(r["quantity"]) for r in kept if r["isin"] == isin)
            price = prices.loc["2020-02-17", isin]
            out.append(_row("2020-02-17", "sell", isin=isin, quantity=f"{units:.3f}",
                            price=str(price), price_currency="EUR"))  # fmt: skip
        cash = sum(_cash(r) for r in [*kept, *out])
        return [*kept, *out, _row("2020-02-17", "withdrawal", amount=f"{cash:.7f}",
                                  amount_currency="EUR")]  # fmt: skip

    files = _transactions(sold)
    run = _run(tmp_path / "gone", files=files)
    why = _questions(run)
    assert why["factors", "today"] == "no fund is held on 2021-12-31"
    assert run["questions"].set_index("question").loc["attribution", "last"] == "2020-01"
    assert why["factors", "as_held"] == ""

    def again(rows: Rows) -> Rows:
        return [*sold(rows), _row("2021-01-15", "deposit", amount="500", amount_currency="EUR")]

    said = _fails(tmp_path / "back", files=_transactions(again))
    assert "was emptied on 2020-02-17 and started again later" in said


def _still_simple(rows: Rows) -> Rows:
    """Return the transactions before the dollars came, in 2019."""
    return [r for r in rows if r["trade_date"] < "2019"]


def _cash(row: dict[str, str]) -> float:
    paid = float(row["fees"] or 0) + float(row["taxes"] or 0)
    amount = float(row.get("amount") or 0)
    if row["kind"] in ("buy", "sell"):
        amount = float(row["quantity"]) * float(row["price"])
    sign = -1.0 if row["kind"] in ("buy", "fee") else 1.0
    return sign * amount - paid


def _moved(day: str, new: str) -> dict[str, bytes]:
    """Return the example's price files with a day's prices dated ``new``."""
    out = {}
    for name in ("prices.csv", "prices_usd.csv"):
        text = (DATA / name).read_text("utf-8")
        assert f"\n{day}," in text
        out[name] = text.replace(f"\n{day},", f"\n{new},").encode()
    return out


def _as_held(run: dict[str, Any]) -> dict[str, Any]:
    """Leave out the numbers of today's funds."""
    return {name: item[item["view"] != "today"]
            if isinstance(item, pd.DataFrame) and "view" in item.columns else item
            for name, item in run.items()}  # fmt: skip


def _same_tables(one: dict[str, Any], two: dict[str, Any]) -> None:
    names = {name for name, item in one.items() if isinstance(item, pd.DataFrame)}
    assert names == {name for name, item in two.items() if isinstance(item, pd.DataFrame)}
    for name in names:
        pd.testing.assert_frame_equal(one[name], two[name], rtol=1e-12, atol=1e-13)


def test_a_month_ends_at_its_last_price(tmp_path: Path) -> None:
    """June's last prices, dated 4 days before its end: with 5 days accepted nothing changes."""
    given = {"max_price_age_days = 3": "max_price_age_days = 5"}
    files = _moved("2018-06-29", "2018-06-26")
    run = _run(tmp_path / "early", given, files)
    plain = _run(tmp_path / "plain", given)
    # Today's dollar fund is converted at the rate of its price's day, which is another one.
    _same_tables(_as_held(run), _as_held(plain))
    assert run["questions"]["months"].tolist() == plain["questions"]["months"].tolist()
    assert "the portfolio is valued at the latest prices on 2018-06-30." in run["notice"]
    assert f"{WORLD} has no price in the last 3 days of 2018-06: among today" in run["notice"]


def test_the_months_before_an_end_without_a_price_are_left_out(tmp_path: Path) -> None:
    """The same prices with 3 days accepted: what comes after July 2018 is still explained."""
    run = _run(tmp_path, files=_moved("2018-06-29", "2018-06-26"))
    assert run["months"] == 41.0  # August 2018 to December 2021
    said = "the portfolio's months up to 2018-07 are left out: at the end of 2018-06 its latest"
    assert run["warnings"]["warning"].iloc[0].startswith(said)
    assert set(_questions(run).values()) == {""}
    parts = run["attribution"]
    total = parts.loc[parts["part"] == "total", "effect"].item()
    assert parts.loc[parts["part"] != "total", "effect"].sum() == pytest.approx(total)


def test_a_missing_month_of_prices_leaves_the_months_after_it(tmp_path: Path) -> None:
    def without(name: str) -> bytes:
        lines = (DATA / name).read_text("utf-8").splitlines()
        return "\n".join(x for x in lines if not x.startswith("2018-06")).encode()

    files = _transactions(lambda rows: [r for r in rows if r["trade_date"][:7] != "2018-06"])
    files |= {name: without(name) for name in ("prices.csv", "prices_usd.csv")}
    assert _run(tmp_path, files=files)["months"] == 41.0


def test_the_days_in_a_hole_of_one_fund_are_left_out(tmp_path: Path) -> None:
    """The euro funds have a price on 24 August 2020, the dollar fund only a week before."""
    text = (DATA / "prices.csv").read_text("utf-8")
    line = next(x for x in text.splitlines() if x.startswith("2020-08-31"))
    extra = line.replace("2020-08-31", "2020-08-24")
    files = {"prices.csv": text.replace(line, f"{extra}\n{line}").encode()}
    assert f"{US}: latest price for 2020-08-24 is from 2020-08-17" in _fails(
        tmp_path / "refused", files=files
    )
    with_gap = {"max_price_age_days = 3": "max_price_age_days = 3\nmax_price_gap_days = 14"}
    run = _run(tmp_path / "holed", with_gap, files)
    _same_tables(run, _run(tmp_path / "plain"))
    assert f"{US}: its latest price was more than 3 days old on 2020-08-24" in run["notice"]


# --------------------------------------------------------------- the funds said in blocks
def _mapping(old: str, new: str) -> dict[str, bytes]:
    text = (DATA / "blocks.toml").read_text(encoding="utf-8")
    assert old in text
    return {"blocks.toml": text.replace(old, new).encode()}


def test_a_fund_with_no_blocks(tmp_path: Path) -> None:
    run = _run(tmp_path, files=_mapping(f"[{US}]\nus_equity = 1.0\n", ""))
    why = _questions(run)
    assert why["attribution", ""] == (
        "the blocks file does not say what these are: Invented US Equity UCITS ETF"
    )
    assert [k for k, v in why.items() if v] == [("attribution", "")]
    assert "attribution" not in run


def test_cash_with_no_blocks(tmp_path: Path) -> None:
    run = _run(tmp_path, files=_mapping("USD = { euro_cash = 1.0 }\n", ""))
    assert _questions(run)["attribution", ""].endswith("what these are: cash USD")


def test_a_fund_said_in_an_annual_block(tmp_path: Path) -> None:
    run = _run(tmp_path, files=_mapping("us_equity = 1.0", "jst_equity_usa = 1.0"))
    assert _questions(run)["attribution", ""] == (
        "annual blocks cannot explain months: jst_equity_usa"
    )


def test_a_hedged_fund_in_unhedged_blocks(tmp_path: Path) -> None:
    text = (DATA / "instruments.toml").read_text(encoding="utf-8")
    head, tail = text.split(f"[{WORLD}]")
    tail = tail.replace('hedged_to = "none"', 'hedged_to = "EUR"', 1)
    tail = tail.replace('currency = "EUR"', 'currency = "USD"', 1)
    run = _run(tmp_path, files={"instruments.toml": f"{head}[{WORLD}]{tail}".encode()})
    warnings = run["warnings"].set_index("holding")["warning"]
    assert (
        "it is hedged to EUR and its blocks are not"
        in (warnings["Invented World Equity UCITS ETF"])
    )


def test_a_fund_that_pays_income(tmp_path: Path) -> None:
    text = (DATA / "instruments.toml").read_text(encoding="utf-8")
    text = text.replace('"accumulating"', '"distributing"')
    run = _run(tmp_path / "price", files={"instruments.toml": text.encode()})
    said = run["warnings"].groupby("holding")["warning"].last()
    assert said["Invented US Equity UCITS ETF"].startswith("its prices leave out the income")
    paid = "\n".join(
        f'{isin} = [{{ ex_date = 2018-06-15, per_unit = 1.0, currency = "{currency}" }}]'
        for isin, currency in ((WORLD, "EUR"), (BONDS, "EUR"), (US, "USD"))
    )
    told = _run(tmp_path / "told", {ATTRIBUTION: f"{ATTRIBUTION}\n[parameters.distributions]\n"
                                                 f"{paid}\n"},
                {"instruments.toml": text.encode()})  # fmt: skip
    assert not told["warnings"]["warning"].str.contains("leave out the income").any()
    today = [r["unexplained"].set_index("view")["excess_return"]["today"] for r in (run, told)]
    assert today[1] > today[0]


def test_blocks_that_end_before_the_portfolio(tmp_path: Path) -> None:
    def shorter(lines: list[str]) -> list[str]:
        return [x for x in lines if x[:6] not in ("202111", "202112")]

    world = _rewritten("Developed_3_Factors_CSV.zip", shorter)
    run = _run(tmp_path / "reference", files=world)
    questions = run["questions"].set_index(["question", "view"])["last"]
    assert questions["attribution", ""] == questions["difference", ""] == "2021-10"
    assert questions["factors", "as_held"] == "2021-12"
    said = "The reference's blocks have no return in 2021-11, 2021-12: left out."
    assert said in run["notice"]
    assert run["summary"]["months"].tolist() == [69, 69]

    american = _rewritten("F-F_Research_Data_Factors_CSV.zip", shorter)
    run = _run(tmp_path / "fund", files=american)
    questions = run["questions"].set_index(["question", "view"])["last"]
    assert questions["attribution", ""] == "2021-10"
    assert questions["difference", ""] == "2021-12"
    assert "Better or worse: 2021-11, 2021-12 left out" in run["notice"]


# ------------------------------------------------------------------------------- settings
def test_only_what_it_depends_on(tmp_path: Path) -> None:
    run = _run(tmp_path, {REFERENCE: "", ATTRIBUTION: "", DIFFERENCE: "",
                          "seed = 20261226\n": "",
                          'shares = ["market", "size", "value", "profitability", "investment", '
                          '"momentum"]': 'shares = ["market"]\nblocks = []'})  # fmt: skip
    assert run["summary"]["portfolio"].tolist() == ["portfolio"]
    assert not {"attribution", "difference"} & set(run)
    assert run["warnings"]["warning"].iloc[0].startswith("it holds bonds and no factor stands")


def test_groups_of_one_s_own(tmp_path: Path) -> None:
    run = _run(tmp_path, {ATTRIBUTION: '[parameters.attribution]\nclasses = { us_equity = "US" }\n',
                          FACTORS: ""})  # fmt: skip
    parts = run["attribution"]
    assert "US" in parts.loc[parts["part"] == "weights", "segment"].tolist()


SHARES = 'shares = ["market", "size", "value", "profitability", "investment", "momentum"]'


@pytest.mark.parametrize(
    ("replace", "said"),
    [
        ({FACTORS: "", ATTRIBUTION: "", DIFFERENCE: ""}, "ask at least one question"),
        ({'risk_free = "euro_cash"\n': ""}, "set risk_free to a cash block"),
        ({'risk_free = "euro_cash"': 'risk_free = "euro_gov_10y"'}, "risk_free must be cash"),
        ({REFERENCE: ""}, r"attribution and difference: set \[parameters.reference\]"),
        ({"developed_equity = 0.6": "developed_equity = 0.5"}, "add up to 0.9, not 1"),
        ({"developed_equity = 0.6": "jst_equity_usa = 0.6"}, r"\[parameters.reference\]: jst_eq"),
        ({ATTRIBUTION: '[parameters.attribution]\nclasses = { gold = "x" }\n'}, "not chosen"),
        ({ATTRIBUTION: '[parameters.attribution]\nclasses = { us_equity = " " }\n'}, "non-empty"),
        ({ATTRIBUTION: "[parameters.attribution]\nclasses = 3\n"}, "must be a table"),
        ({SHARES: "shares = []\nblocks = []", 'region = "developed"\n': ""}, "at least one share"),
        ({"confidence = 0.95": "confidence = 1.5"}, "between 0 and 1"),
        ({"fx_max_age_days = 3\n": ""}, "fx_max_age_days is required with an fx input"),
        ({'"native"': '"mapped"'}, "needs a transactions_mapping"),
        ({f'blocks = "{DATA.as_posix()}/blocks.toml"\n': ""}, "attribution needs the blocks"),
        ({"kf_developed = ": "kf_martian = "}, r"does not know \['kf_martian'\]"),
        ({"yc_9y = ": "hicp = "}, r"need \['yc_9y'\]"),
        ({"momentum_developed = ": "momentum_europe = "}, r"need \['momentum_developed'\]"),
        ({"[inputs.extra_prices]\n": f'total_returns = "{DATA.as_posix()}/prices.csv"\n'
                                     "[inputs.extra_prices]\n"}, "go together"),
    ],
)  # fmt: skip
def test_refused(tmp_path: Path, replace: dict[str, str], said: str) -> None:
    with pytest.raises(ValidationError, match=said):
        validate_experiment(_localise(tmp_path, replace), kinds=KINDS)


def test_what_only_the_run_can_know(tmp_path: Path) -> None:
    american = f'kf_us = "{BLOCKS.as_posix()}/F-F_Research_Data_Factors_CSV.zip"\n'
    said = _fails(tmp_path / "blocks", {american: ""})
    assert "[inputs.market_data]: the portfolio's blocks need ['kf_us']" in said

    def shares_only(rows: Rows) -> Rows:
        return [r for r in _still_simple(rows) if r["isin"] != BONDS]

    said = _fails(
        tmp_path / "factors",
        {
            SHARES: "shares = []",
            'region = "developed"\n': "",
            ATTRIBUTION: "",
            DIFFERENCE: "",
            "seed = 20261226\n": "",
        },
        _transactions(shares_only),
    )
    assert "the portfolio holds neither bonds nor gold" in said

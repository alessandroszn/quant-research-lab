"""The Prices tab of My funds and the two buttons that use it (design note 22.20, A and E).

Everything is made up. The portfolio of the first tests is the hand example of the view model's:
100 units at 50 on 2 January 2026, 50 of them sold at 55 on 30 January.
"""

from __future__ import annotations

import csv
import tomllib
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
from PySide6.QtWidgets import QApplication

from qrlab.experiments import run_experiment
from qrlab.experiments.examples import create_example_workspace
from qrlab.experiments.kinds import KINDS
from qrlab_app.portfolio import PortfolioViewModel, Problem
from qrlab_app.portfolio_screen import PortfolioScreen
from qrlab_app.viewmodels import AppError, WorkspaceViewModel
from qrlab_app.widgets import Dialogs
from support.price_files import amundi_prices, euronext_prices, ishares_prices

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 2, 1, 9, 0, tzinfo=UTC)
X, Y = "IE0000000012", "IE0000000020"
JANUARY = {f"{d:%Y-%m-%d}": 50.0 for d in pd.bdate_range("2026-01-02", "2026-01-29")} | {
    "2026-01-30": 55.0
}

BONDS = {
    "trade_date": "2026-01-02", "isin": Y, "quantity": "1", "price": "100", "price_currency": "EUR",
}  # fmt: skip


def _fund(isin: str, name: str) -> dict[str, str]:
    return {"isin": isin, "name": name, "instrument_type": "etf", "asset_class": "equity",
            "currency": "EUR", "as_of": "2026-01-02", "replication": "physical_full",
            "distribution": "accumulating", "source": "synthetic"}  # fmt: skip


def _model(tmp: Path) -> PortfolioViewModel:
    workspace = WorkspaceViewModel()
    workspace.create(tmp / "ws")
    model = PortfolioViewModel(
        workspace, kinds=KINDS, now=lambda: NOW, examples_source=lambda: ROOT
    )
    model.create("mine")
    model.add_instrument_with(_fund(X, "World"))
    model.add_starting_position("2026-01-02")
    model.update_transaction(0, {"amount": "1000"})
    model.update_transaction(1, {"quantity": "100", "price": "50", "cost": "40"})
    model.add_transaction_with("sell", {"trade_date": "2026-01-30", "isin": X, "quantity": "50",
                                        "price": "55", "price_currency": "EUR"})  # fmt: skip
    return model


def _file(tmp: Path, content: bytes, name: str = "World Historical data.xlsx") -> Path:
    path = tmp / name
    path.write_bytes(content)
    return path


def _dirty(model: PortfolioViewModel) -> bool:
    """Read again: a plain second ``assert`` would look unreachable to mypy."""
    return model.dirty


def _config(path: Path) -> dict[str, dict[str, object]]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------- the model
def test_prices_are_chosen_saved_and_read_back(tmp_path: Path) -> None:
    model = _model(tmp_path)
    assert model.save() is None
    source = _file(tmp_path, euronext_prices(JANUARY))
    model.choose_prices(X, source)
    folder = model.folder() / "mine"
    assert model.dirty
    assert not (folder / "prices").exists()  # copied when saved
    assert not model.remove_prices(X)
    model.choose_prices(X, source)
    assert model.save() is None
    assert not _dirty(model)
    copy = folder / "prices" / f"{X}-2026-01-30.xlsx"
    assert copy.read_bytes() == source.read_bytes()
    row = model.price_rows()[0]
    assert (row.days, row.problem, row.paid_gap) == (len(JANUARY), "", 0.0)
    assert model.remove_prices(X)  # a saved one stays in the folder
    model.revert()
    assert set(model.prices) == {X}
    copy.unlink()
    assert model.check() == Problem("prices", None, "prices.problem_missing", {"isin": X})
    model.clear()
    assert (model.prices, model.price_rows()) == ({}, [])


def test_the_report_gets_its_prices_and_the_examples_thresholds(tmp_path: Path) -> None:
    model = _model(tmp_path)
    model.choose_prices(X, _file(tmp_path, euronext_prices(JANUARY)))
    assert model.save() is None
    path = model.create_report("report")
    config = _config(path)
    inputs, parameters = config["inputs"], config["parameters"]
    assert inputs["prices"] == f"../portfolios/mine/prices/{X}-2026-01-30.xlsx"
    assert inputs["prices_mapping"] == f"../portfolios/mine/prices/{X}.toml"
    assert inputs["checks"] == "../portfolios/mine/checks.toml"
    assert not {"extra_prices", "fx"} & set(inputs)
    assert parameters == {"transactions_format": "native", "base_currency": "EUR",
                          "max_price_age_days": 5, "max_price_gap_days": 14}  # fmt: skip
    checks = model.folder() / "mine" / "checks.toml"
    ours = tomllib.loads(checks.read_text(encoding="utf-8"))
    example = tomllib.loads((ROOT / "configs/checks/example.toml").read_text(encoding="utf-8"))
    assert ours["risk"]["volatility"].pop("periods_per_year") == 252  # these are daily prices
    assert example["risk"]["volatility"].pop("periods_per_year") == 12
    assert ours == example
    assert "NOT RECOMMENDATIONS" in checks.read_text(encoding="utf-8")

    text = path.read_text(encoding="utf-8")
    for old, new in {
        "# title = FILL-IN": 'title = "Mine"', "# language = FILL-IN": 'language = "it"',
        "# flow_timing = FILL-IN": 'flow_timing = "start"',
        "# return_frequency = FILL-IN": 'return_frequency = "none"',
        "# generated_at = FILL-IN": "generated_at = 2026-02-01T09:00:00Z",
        "# target_weights = FILL-IN": "target_weights = {}",
    }.items():  # fmt: skip
        assert old in text, old
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]

    checks.write_text("# mine\n", encoding="utf-8")  # the owner's thresholds are never replaced
    model.create_report("again")
    assert checks.read_text(encoding="utf-8") == "# mine\n"


def test_a_held_fund_without_prices_is_left_to_fill_in(tmp_path: Path) -> None:
    model = _model(tmp_path)
    model.add_instrument_with(_fund(Y, "Bonds"))
    model.add_transaction_with("transfer_in", BONDS)
    model.choose_prices(X, _file(tmp_path, euronext_prices(JANUARY)))
    assert model.save() is None
    assert model.short_prices() == ["Bonds"]
    inputs = _config(model.create_report("report"))["inputs"]
    assert inputs["extra_prices"] == inputs["extra_prices_mapping"] == {Y: "../data/FILL-IN"}


def test_a_report_in_another_currency_takes_the_stored_rates(tmp_path: Path) -> None:
    model = _model(tmp_path)
    model.choose_prices(X, _file(tmp_path, euronext_prices(JANUARY)))
    assert model.save() is None
    with pytest.raises(AppError) as caught:
        model.create_report("dollars", currency="USD")
    assert caught.value.key == "portfolio.explain_missing"
    assert not (model.workspace.require() / "configs" / "dollars.toml").exists()


# ------------------------------------------------------------------------- the explanation
def test_the_explanation_runs_with_nothing_to_fill_in(tmp_path: Path) -> None:
    """The example's invented portfolio, its prices written as three issuers' files."""
    data = ROOT / "examples" / "data" / "explained_portfolio"
    root = tmp_path / "ws"
    create_example_workspace(ROOT, root, now=NOW)
    folder = root / "portfolios" / "mine"
    folder.mkdir(parents=True)
    for name in ("transactions.csv", "instruments.toml"):
        (folder / name).write_bytes((data / name).read_bytes())
    workspace = WorkspaceViewModel()
    workspace.open(root)
    model = PortfolioViewModel(
        workspace, kinds=KINDS, now=lambda: NOW, examples_source=lambda: ROOT
    )
    model.select("mine")

    def prices(file: str, isin: str) -> dict[str, float]:
        with (data / file).open(encoding="utf-8", newline="") as handle:
            return {row["Date"]: float(row[isin]) for row in csv.DictReader(handle)}

    world, dollars = prices("prices.csv", X), "US0000001000"
    days = list(world)
    for number, part in enumerate((days[:100], days[90:])):  # two downloads that overlap
        content = euronext_prices({d: world[d] for d in part})
        model.choose_prices(X, _file(tmp_path, content, f"{number}.xlsx"))
    model.choose_prices(Y, _file(tmp_path, amundi_prices(prices("prices.csv", Y), isin=Y)))
    model.choose_prices(
        dollars, _file(tmp_path, ishares_prices(prices("prices_usd.csv", dollars), isin=dollars))
    )
    assert model.save() is None
    assert model.short_prices() == []
    assert all(row.enough_months and not row.far_from_paid for row in model.price_rows())

    path, asked = model.create_explanation("explained")
    assert asked == ("factors",)
    given = [x for x in path.read_text(encoding="utf-8").splitlines() if not x.startswith("#")]
    assert not [line for line in given if "FILL-IN" in line]
    inputs = _config(path)["inputs"]
    assert set(inputs["extra_prices"]) == {f"{X}_2", Y, dollars}  # type: ignore[call-overload]
    assert "fx" in inputs
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    assert f"{X}: its prices come from 2 files of the same source" in str(result.record["notice"])

    # The same portfolio, its prices in the example's own files: the same numbers.
    text = path.read_text(encoding="utf-8")
    config = _config(path)["inputs"]
    text = text.replace(str(config["prices"]), (data / "prices.csv").as_posix())
    text = text.replace(str(config["prices_mapping"]), (data / "prices_mapping.toml").as_posix(), 1)
    own = {
        "extra_prices": f'usd = "{(data / "prices_usd.csv").as_posix()}"',
        "extra_prices_mapping": f'usd = "{(data / "prices_usd_mapping.toml").as_posix()}"',
    }
    for group, line in own.items():
        head = f"[inputs.{group}]\n"
        start = text.index(head) + len(head)
        text = text[:start] + line + text[text.index("\n\n", start) :]
    other = path.with_name("same.toml")
    other.write_text(text.replace("results/explained", "results/same"), encoding="utf-8")
    same = run_experiment(other, kinds=KINDS, overwrite=False)
    assert same.succeeded, same.record["error"]
    tables = sorted(p.name for p in result.output_dir.glob("*.csv"))
    assert len(tables) >= 3
    for table in tables:
        assert (same.output_dir / table).read_bytes() == (result.output_dir / table).read_bytes()


# --------------------------------------------------------------------------------- the tab
def _dialogs(pick: Callable[[str], Path | None], names: list[str]) -> Dialogs:
    return Dialogs(
        pick_folder=lambda t: None, ask_text=lambda p: names.pop(0), ask_choice=lambda p, o: None,
        confirm=lambda q: True, ask_save=lambda q: "discard", inform=lambda m: None,
        open_path=lambda p: None, pick_file=pick, pick_save_file=lambda t, n: None,
    )  # fmt: skip


def test_the_tab(qapp: QApplication, tmp_path: Path) -> None:
    model = _model(tmp_path)
    model.add_instrument_with(_fund(Y, "Bonds"))
    model.add_transaction_with("transfer_in", BONDS)
    asked: list[str] = []
    answers: list[Path | None] = []

    def pick(title: str) -> Path | None:
        asked.append(title)
        return answers.pop(0)

    opened: list[str] = []
    screen = PortfolioScreen(
        model, _dialogs(pick, ["report", "explained"]), "it",
        on_report=lambda path, kind: opened.append(kind),
    )  # fmt: skip
    tab = screen.prices_page
    screen.show()
    assert tab.funds.rowCount() == 0  # drawn when it is opened
    tab.choose()
    assert "Scegli prima un fondo" in screen.message.text()
    screen.tabs.setCurrentWidget(tab)

    def cells(row: int) -> list[str]:
        return [tab.funds.item(row, c).text() for c in range(tab.funds.columnCount())]  # type: ignore[union-attr]

    assert cells(0) == ["World", "nessun file", "", "", "", "", ""]
    days = list(JANUARY)
    old = _file(tmp_path, euronext_prices({d: JANUARY[d] for d in days[:9]}), "old.xlsx")
    new = _file(tmp_path, euronext_prices({d: JANUARY[d] for d in days[8:]}), "new.xlsx")
    split = _file(tmp_path, euronext_prices({d: JANUARY[d] / 2 for d in days[8:]}), "split.xlsx")
    apart = _file(tmp_path, euronext_prices({d: JANUARY[d] for d in days[9:]}), "apart.xlsx")
    dollars = _file(tmp_path, ishares_prices(JANUARY, isin=X), "dollars.xls")
    other = _file(tmp_path, amundi_prices(JANUARY, isin=Y, name="Bonds"), "other.xlsx")
    bad = _file(tmp_path, b"a,b\n", "bad.csv")
    nav = _file(tmp_path, amundi_prices(JANUARY, isin=X), "nav.xlsx")

    def choose(path: Path | None) -> str:
        answers.append(path)
        tab.choose_button.click()
        return screen.message.text()

    choose(None)  # cancelled
    assert asked[-1] == "File dei prezzi di World"
    assert "non è un file di prezzi che so leggere" in choose(bad)
    assert "in USD e tu hai comprato il fondo in EUR" in choose(dollars)
    assert f"altro fondo: Bonds, {Y}" in choose(other)
    assert cells(0)[1] == "nessun file"
    assert "File riconosciuto" in choose(old)
    assert cells(0) == ["World", "Euronext (Borsa Italiana)", "EUR", "02/01/2026", "14/01/2026",
                        "9", "0,00 %"]  # fmt: skip
    assert "Nel file: TESTETFMI" in tab.details.text()
    assert "36" in tab.details.text()  # too few months
    assert "c'è già" in choose(old)
    assert "Il 14/01/2026 i file che hai dicono 50 e questo dice 25" in choose(split)
    assert "dal 15/01/2026 al 30/01/2026, quelli che hai dal 02/01/2026 al 14/01" in choose(apart)
    assert "due fonti non si uniscono" in choose(nav)
    assert "File aggiunto ai vecchi" in choose(new)
    assert cells(0)[3:6] == ["02/01/2026", "30/01/2026", str(len(days))]
    assert "Nel più nuovo dei suoi 2 file" in tab.details.text()

    tab.funds.setCurrentCell(1, 0)
    assert "Hai questo fondo dal 02/01/2026 e non ha prezzi" in tab.details.text()
    screen.remove_button.click()  # nothing to remove
    assert screen._save()
    screen.report_button.click()
    assert "Le soglie dei controlli sono quelle dell'esempio" in screen.message.text()
    assert "I prezzi non coprono i giorni in cui avevi: Bonds" in screen.message.text()
    assert opened == ["portfolio_report"]

    answers.append(_file(tmp_path, euronext_prices(dict.fromkeys(days[:5], 80.0)), "far.xlsx"))
    tab.funds.doubleClicked.emit(tab.funds.model().index(1, 0))
    current = tab.current()
    assert current is not None
    assert current.isin == Y  # the row stays chosen
    assert (current.problem, current.problem_day) == ("old", date(2026, 1, 14))
    assert "è lontano 25,00 % da quello del file" in tab.details.text()
    screen.remove_button.click()
    assert screen.message.text() == ""  # never saved: nothing stays on the disk

    screen.tabs.setCurrentWidget(screen.instruments)
    screen._show_problem(Problem("prices", None, "prices.problem_missing", {"isin": X}))
    assert screen.tabs.currentWidget() is tab
    current = tab.current()
    assert current is not None
    assert current.isin == X
    assert "non è più nella cartella" in screen.message.text()

    model.remove_instrument(0)
    screen._render()
    tab.select(X)
    assert "non è tra i fondi" in tab.details.text()
    assert not tab.choose_button.isEnabled()
    asked.clear()
    tab.choose()
    assert asked == []
    screen.remove_button.click()
    assert "I file restano nella cartella" in screen.message.text()
    assert tab.funds.rowCount() == 1
    screen.close()


def test_enough_months_are_said(qapp: QApplication, tmp_path: Path) -> None:
    model = _model(tmp_path)
    years = {f"{d:%Y-%m-%d}": 50.0 for d in pd.bdate_range("2022-01-03", "2026-01-29")}
    model.choose_prices(X, _file(tmp_path, euronext_prices(years | {"2026-01-30": 55.0})))
    screen = PortfolioScreen(
        model, _dialogs(lambda t: None, []), "en", on_report=lambda path, kind: None
    )
    screen.prices_page.draw()
    assert "Enough for every question" in screen.prices_page.details.text()

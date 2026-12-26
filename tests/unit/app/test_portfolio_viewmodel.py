"""The Portfolio screen's view model, without Qt (design 8.8b), on the 8.8a hand example.

A starting position on 2 January 2026: 1,000 EUR deposited and 100 units of X at a market
price of 50 with an original cost of 40; on 30 January 50 units are sold at 55. The report
built from the saved files runs, and its notice says the cost was declared.
"""

from __future__ import annotations

import csv
import hashlib
import tomllib
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from qrlab.data.provenance import Provenance
from qrlab.data.store import RawStore
from qrlab.experiments import run_experiment
from qrlab.experiments.benchmark_files import BenchmarkTyped
from qrlab.experiments.examples import create_example_workspace
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.kinds.portfolio_report import DECLARED_COST
from qrlab.portfolio import NATIVE_COLUMNS
from qrlab_app.portfolio import INSTRUMENTS_FILE, TRANSACTIONS_FILE, PortfolioViewModel, Problem
from qrlab_app.viewmodels import AppError, DataViewModel, WorkspaceViewModel
from support.issuer_files import ishares_file, vanguard_file

ROOT = Path(__file__).parents[3]
NOW = datetime(2026, 2, 1, 9, 0, tzinfo=UTC)
X = "IE0000000012"
INSTRUMENT = {
    "isin": X,
    "name": "Example World Equity UCITS ETF",
    "instrument_type": "etf",
    "asset_class": "equity",
    "currency": "EUR",
    "as_of": "2026-01-02",
    "replication": "physical_sampling",
    "distribution": "accumulating",
    "ter": "0.0020",
    "source": "synthetic example",
}


def _model(tmp: Path) -> PortfolioViewModel:
    ws = WorkspaceViewModel()
    ws.create(tmp / "ws")
    return PortfolioViewModel(ws, kinds=KINDS, now=lambda: NOW)


def _filled(tmp: Path) -> PortfolioViewModel:
    model = _model(tmp)
    model.create("mine")
    row = model.add_instrument()
    for name, text in INSTRUMENT.items():
        model.set_instrument(row, name, text)
    model.add_starting_position("2026-01-02")
    deposit, transfer = 0, 1
    model.set_transaction(deposit, "amount", "1000")
    for name, text in {"quantity": "100", "price": "50", "cost": "40"}.items():
        model.set_transaction(transfer, name, text)
    sale = model.add_transaction("sell")
    for name, text in {
        "trade_date": "2026-01-30",
        "isin": X,
        "quantity": "50",
        "price": "55",
        "price_currency": "EUR",
    }.items():
        model.set_transaction(sale, name, text)
    return model


def test_a_new_portfolio_is_an_empty_folder(tmp_path: Path) -> None:
    model = _model(tmp_path)
    assert model.refresh() == []
    assert model.create(" mine ") == "mine"
    assert model.names == ["mine"]
    assert model.selected == "mine"
    assert (model.workspace.require() / "portfolios" / "mine").is_dir()
    assert (model.transactions, model.instruments, model.dirty) == ([], [], False)
    with pytest.raises(AppError, match="already exists"):
        model.create("mine")
    with pytest.raises(AppError, match="not a valid file name"):
        model.create("a/b")


def test_the_starting_position_rows(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    ids = [r["id"] for r in model.transactions]
    kinds = [r["kind"] for r in model.transactions]
    assert (ids, kinds) == (["t1", "t2", "t3"], ["deposit", "transfer_in", "sell"])
    transfer = model.transactions[1]
    assert (transfer["trade_date"], transfer["isin"], transfer["cost_currency"]) == (
        "2026-01-02",
        X,
        "EUR",
    )
    assert (transfer["fees"], transfer["fees_currency"]) == ("0", "EUR")
    assert model.editable(1, "cost")
    assert not model.editable(1, "amount")
    assert not model.editable(0, "isin")
    assert model.editable(0, "amount_currency")
    assert model.dirty


def test_a_new_kind_empties_the_cells_it_does_not_use(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    model.set_transaction(1, "kind", "buy")
    assert model.transactions[1]["cost"] == ""
    assert model.transactions[1]["quantity"] == "100"
    model.set_transaction(1, "kind", "nonsense")
    assert model.editable(1, "kind")
    assert not model.editable(1, "quantity")


def test_save_writes_both_files_and_the_report_runs(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    assert model.save() is None
    assert not model.dirty
    folder = model.workspace.require() / "portfolios" / "mine"
    header = (folder / TRANSACTIONS_FILE).read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(NATIVE_COLUMNS)
    assert (folder / INSTRUMENTS_FILE).read_text(encoding="utf-8").startswith(f"[{X}]\n")
    config = model.create_report("mine-report")
    text = config.read_text(encoding="utf-8")
    assert 'transactions = "../portfolios/mine/transactions.csv"' in text
    assert 'transactions_format = "native"' in text
    with pytest.raises(AppError, match="already exists"):
        model.create_report("mine-report")

    _fill_in(model, config, "2026-01-02,50\n2026-01-30,55\n")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record.get("error")
    assert DECLARED_COST in str(result.record["notice"])


def _fill_in(model: PortfolioViewModel, config: Path, prices: str) -> None:
    """Fill in what the user does on the report screen: prices, mapping, checks, parameters."""
    text = config.read_text(encoding="utf-8")
    data = model.workspace.require() / "data"
    (data / "prices.csv").write_text(f"date,IE0000000012\n{prices}", encoding="utf-8")
    (data / "prices.toml").write_text(
        'file_format = "csv"\nskip_rows = 0\nvalue_affixes = []\nmissing_tokens = []\n'
        'date_column = "date"\ndate_format = "%Y-%m-%d"\ndelimiter = ","\n'
        'decimal_separator = "."\nthousands_separator = ""\nencoding = "utf-8"\n'
        'currency = "EUR"\nfrequency = "monthly"\n\n[columns."IE0000000012"]\n'
        'instrument = "IE0000000012"\nprice_type = "nav"\n',
        encoding="utf-8",
    )
    checks = (ROOT / "configs/checks/example.toml").as_posix()
    filled = {
        'prices = "../data/FILL-IN"': 'prices = "../data/prices.csv"',
        'prices_mapping = "../data/FILL-IN"': 'prices_mapping = "../data/prices.toml"',
        'checks = "../data/FILL-IN"': f'checks = "{checks}"',
        "# title = FILL-IN": 'title = "Mine"',
        "# base_currency = FILL-IN": 'base_currency = "EUR"',
        "# language = FILL-IN": 'language = "it"',
        "# flow_timing = FILL-IN": 'flow_timing = "start"',
        "# max_price_age_days = FILL-IN": "max_price_age_days = 0",
        "# return_frequency = FILL-IN": 'return_frequency = "none"',
        "# generated_at = FILL-IN": "generated_at = 2026-02-01T09:00:00Z",
        "# target_weights = FILL-IN": "target_weights = {}",
    }
    for old, new in filled.items():
        assert old in text, old
        text = text.replace(old, new)
    config.write_text(text, encoding="utf-8")


def test_saved_rows_come_back_sorted(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    late = model.add_transaction("deposit")
    for name, text in {"trade_date": "2026-01-10", "amount": "5", "amount_currency": "EUR"}.items():
        model.set_transaction(late, name, text)
    assert model.save() is None
    assert [r["id"] for r in model.transactions] == ["t1", "t2", "t4", "t3"]
    model.select("mine")
    assert [r["trade_date"] for r in model.transactions] == [
        "2026-01-02",
        "2026-01-02",
        "2026-01-10",
        "2026-01-30",
    ]


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (lambda m: m.set_instrument(0, "isin", "IE0000000013"), ("instruments", 0, "library")),
        (
            lambda m: (
                m.add_instrument(),
                [m.set_instrument(1, k, v) for k, v in INSTRUMENT.items()],
            ),
            ("instruments", 1, "duplicate_isin"),
        ),
        (lambda m: m.transactions.clear(), ("transactions", None, "no_transactions")),
        (lambda m: m.set_transaction(2, "quantity", ""), ("transactions", 2, "library")),
        (
            lambda m: m.set_transaction(2, "isin", "US0000000044"),
            ("transactions", 2, "unknown_isin"),
        ),
        (lambda m: m.set_transaction(2, "quantity", "500"), ("transactions", 2, "library")),
        (
            lambda m: m.set_transaction(2, "trade_date", "2026-01-01"),
            ("transactions", 2, "library"),
        ),
        (
            lambda m: (
                m.set_transaction(0, "trade_date", "2026-01-31"),
                m.set_transaction(0, "amount", "abc"),
            ),
            ("transactions", 0, "library"),
        ),
    ],
)
def test_problems_point_at_the_row_and_nothing_is_written(
    tmp_path: Path, edit: object, expected: tuple[str, int | None, str]
) -> None:
    model = _filled(tmp_path)
    edit(model)  # type: ignore[operator]
    problem = model.save()
    assert isinstance(problem, Problem)
    assert (problem.table, problem.row, problem.key) == (
        expected[0],
        expected[1],
        f"portfolio.{expected[2]}",
    )
    folder = model.workspace.require() / "portfolios" / "mine"
    assert not (folder / TRANSACTIONS_FILE).exists()
    assert model.dirty
    with pytest.raises(AppError, match="Validate and save the portfolio first"):
        model.create_report("r")


def test_the_library_message_is_kept(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    model.set_transaction(2, "quantity", "500")
    problem = model.check()
    assert problem is not None
    assert problem.values == {"error": "t3: cannot remove 500 units, more than 100 held"}


def test_revert_unreadable_files_and_guards(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    assert model.save() is None
    model.set_transaction(0, "amount", "2000")
    assert model.dirty
    model.revert()
    assert (model.dirty,) == (False,)  # a tuple: mypy keeps the property unnarrowed
    assert model.transactions[0]["amount"] == "1000"
    folder = model.workspace.require() / "portfolios" / "mine"
    (folder / TRANSACTIONS_FILE).write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(AppError, match="Cannot read mine: the header must be exactly"):
        model.select("mine")
    model.clear()
    assert (model.selected, model.names, model.dirty) == (None, [], False)
    with pytest.raises(AppError, match="No portfolio is selected"):
        model.add_transaction("deposit")
    model.create("other")
    with pytest.raises(AppError, match="Add the instruments first"):
        model.add_starting_position("2026-01-02")
    with pytest.raises(AppError, match="is not a date"):
        model.add_starting_position("02/01/2026")
    model.add_instrument()
    model.remove_instrument(0)
    model.add_transaction("deposit")
    model.remove_transaction(0)
    assert (model.transactions, model.instruments) == ([], [])
    for _ in range(3):
        model.add_transaction("deposit")
    model.remove_transaction(0)  # t2 and t3 are left: the next free id is t4
    assert model.transactions[model.add_transaction("deposit")]["id"] == "t4"


def test_a_file_downloaded_by_hand_is_imported_unchanged(tmp_path: Path) -> None:
    ws = WorkspaceViewModel()
    ws.create(tmp_path / "ws")
    data = DataViewModel(ws, now=lambda: NOW)
    download = tmp_path / "IWDA_holdings.csv"
    download.write_bytes(b"Ticker,Name\nAAPL,APPLE\n")
    stored = data.import_file(download, "holdings-world")
    assert stored.read_bytes() == download.read_bytes()
    (entry,) = data.files
    assert (entry.source, entry.dataset, entry.url) == (
        "user",
        "holdings-world",
        "file:IWDA_holdings.csv",
    )
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(AppError, match="Cannot import empty"):
        data.import_file(empty, "holdings-world")
    with pytest.raises(AppError, match="not a valid file name"):
        data.import_file(download, "../up")


def test_a_cost_typed_after_saving_takes_the_price_currency(tmp_path: Path) -> None:
    """Regression (8.8b): a saved transfer without a cost comes back with no cost currency."""
    model = _filled(tmp_path)
    model.set_transaction(1, "cost", "")
    assert model.save() is None
    assert model.transactions[1]["kind"] == "transfer_in"
    assert model.transactions[1]["cost_currency"] == ""
    model.set_transaction(1, "cost", "40")
    assert model.transactions[1]["cost_currency"] == "EUR"
    assert model.save() is None


# ------------------------------------------------------------------ building blocks (15.2b)
def _dirty(model: PortfolioViewModel) -> bool:
    """Read ``dirty`` afresh (mypy would keep what an earlier assert said about it)."""
    return model.dirty


def test_the_blocks_table_is_saved_read_back_and_given_to_the_report(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    assert model.blocks == []
    assert model.suggestions() == {X: ("none", "no benchmark in the instruments file")}
    row = model.add_block_row(X)
    model.set_block(row, "block", " developed_equity ")
    model.set_block(row, "share", "1")
    cash = model.add_block_row("EUR")
    model.set_block(cash, "block", "euro_cash")
    model.set_block(cash, "share", "1")
    assert model.dirty
    assert model.save() is None
    folder = model.workspace.require() / "portfolios" / "mine"
    assert (folder / "blocks.toml").is_file()
    assert model.blocks == [
        {"holding": X, "block": "developed_equity", "share": "1.0"},
        {"holding": "EUR", "block": "euro_cash", "share": "1.0"},
    ]
    assert not _dirty(model)
    config = model.create_report("report")
    assert 'blocks = "../portfolios/mine/blocks.toml"' in config.read_text(encoding="utf-8")
    model.remove_block_row(1)
    assert _dirty(model)
    model.revert()
    assert len(model.blocks) == 2


def test_a_wrong_blocks_table_is_not_saved(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    row = model.add_block_row(X)
    model.set_block(row, "block", "developed_equity")
    model.set_block(row, "share", "0.9")
    problem = model.save()
    assert problem is not None
    assert (problem.table, problem.row, problem.key) == ("blocks", None, "portfolio.library")
    assert "add up to 0.9" in str(problem.values["error"])
    assert not (model.workspace.require() / "portfolios" / "mine" / "blocks.toml").exists()
    model.set_block(row, "share", "1")
    assert model.save() is None


def test_a_report_without_a_blocks_file_has_no_blocks_input(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    assert model.save() is None
    config = model.create_report("report")
    lines = config.read_text(encoding="utf-8").splitlines()
    assert not [line for line in lines if line.startswith("blocks =")]  # only the template's hint


# ----------------------------------------------------------------------- benchmark (20.3)
def _store(model: PortfolioViewModel, *datasets: tuple[str, str]) -> None:
    store = RawStore(model.workspace.require() / "data")
    for source, dataset in datasets:
        content = f"synthetic {dataset}".encode()
        store.put(content, Provenance(
            source=source, dataset=dataset, url="https://example.invalid", retrieved_at=NOW,
            sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content), terms="none",
        ))  # fmt: skip


def test_the_benchmark_is_saved_read_back_and_given_to_the_report(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    model.set_benchmark(name="Mine, 60/40", rebalancing="quarterly")
    model.set_benchmark_weight("us_equity", " 60 ")
    model.set_benchmark_weight("us_cash", "30")
    assert model.benchmark_total() == 90.0
    problem = model.save()
    assert problem is not None
    assert (problem.table, problem.row) == ("benchmark", None)
    assert "add up to 0.9" in str(problem.values["error"])
    folder = model.workspace.require() / "portfolios" / "mine"
    assert not (folder / "benchmark.toml").exists()
    model.set_benchmark_weight("us_cash", "40")
    assert model.save() is None
    assert not _dirty(model)
    assert model.benchmark == BenchmarkTyped(
        "Mine, 60/40", "quarterly", {"us_equity": "60", "us_cash": "40"}
    )
    with pytest.raises(AppError) as missing:
        model.create_report("report", "it")
    assert missing.value.key == "portfolio.benchmark_missing"
    assert not (model.workspace.require() / "configs" / "report.toml").exists()

    _store(model, ("ken_french", "F-F_Research_Data_Factors"), ("ecb", "eurofxref-hist"))
    config = tomllib.loads(model.create_report("report", "it").read_text(encoding="utf-8"))
    assert config["parameters"]["benchmark"] == {
        "name": "Mine, 60/40", "source": "blocks", "rebalancing": "quarterly",
        "weights": {"us_equity": 0.6, "us_cash": 0.4},
    }  # fmt: skip
    data = config["inputs"]["benchmark_data"]
    assert sorted(data) == ["ecb_fx", "kf_us"]
    assert all((model.workspace.require() / "configs" / p).is_file() for p in data.values())

    model.remove_benchmark_block("us_cash")
    assert _dirty(model)
    model.revert()
    assert len(model.benchmark.weights) == 2
    for block in ("us_cash", "us_equity"):
        model.remove_benchmark_block(block)
    assert model.save() is None
    assert not (folder / "benchmark.toml").exists()


# ------------------------------------------------------------- what the funds hold (20.6)
def _download(tmp: Path, content: bytes, name: str = "Holdings details.xlsx") -> Path:
    path = tmp / name
    path.write_bytes(content)
    return path


def test_a_holdings_file_is_saved_and_given_to_the_report(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    assert model.save() is None
    source = _download(tmp_path, vanguard_file())
    model.choose_holdings(X, source)
    assert model.dirty
    folder = model.workspace.require() / "portfolios" / "mine"
    assert not (folder / "holdings").exists()  # copied when saved
    assert model.save() is None
    assert not _dirty(model)
    copy = folder / "holdings" / f"{X}-2026-10-31.xlsx"
    assert copy.read_bytes() == source.read_bytes()

    config = tomllib.loads(model.create_report("report").read_text(encoding="utf-8"))
    assert config["parameters"]["lookthrough_treatment"] == "as_reported"
    assert config["parameters"]["holdings"][X]["as_of"] == date(2026, 10, 31)
    assert config["parameters"]["holdings"][X]["describes"] == "fund"
    configs = model.workspace.require() / "configs"
    assert (configs / config["inputs"]["holdings"][X]).resolve() == copy.resolve()
    assert (configs / config["inputs"]["holdings_mapping"][X]).is_file()

    assert model.remove_holdings(X) == copy
    assert model.dirty
    model.revert()
    assert set(model.holdings) == {X}
    model.remove_holdings(X)
    assert model.save() is None
    assert copy.is_file()  # out of the report, still on the disk
    assert not (folder / "holdings.toml").exists()
    text = model.create_report("without").read_text(encoding="utf-8")
    assert "[inputs.holdings]" not in [line.strip() for line in text.splitlines()]


def test_the_report_from_the_app_looks_through_the_fund(tmp_path: Path) -> None:
    """The saved portfolio with a file dated before the report: Alpha 70 %, Beta 29.5 % of X.

    After the sale 50 units at 55 are 2,750 and the cash is 1,000 + 2,750 = 3,750: X is
    2,750 / 6,500 of the portfolio.
    """
    model = _filled(tmp_path)
    model.choose_holdings(X, _download(tmp_path, vanguard_file(stated="As at 31 Dec 2025")))
    assert model.save() is None
    config = model.create_report("report")
    _fill_in(model, config, "2026-01-02,50\n2026-01-30,55\n")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.record["status"] == "success", result.record["error"]
    with (result.output_dir / "exposures.csv").open(encoding="utf-8", newline="") as handle:
        rows = {row["name"] or row["kind"]: float(row["weight"]) for row in csv.DictReader(handle)}
    fund = 2750 / 6500
    assert rows["Alpha Corp"] == pytest.approx(0.70 * fund)
    assert rows["Beta KK"] == pytest.approx(0.295 * fund)
    assert rows["unexplained"] == pytest.approx(0.005 * fund)


def test_a_file_that_is_not_recognised_changes_nothing(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    for path in (_download(tmp_path, b"a,b\n1,2\n", "x.csv"), tmp_path / "gone.csv"):
        with pytest.raises(AppError) as refused:
            model.choose_holdings(X, path)
        assert refused.value.key == "holdings.not_recognised"
        assert "Vanguard (Europe)" in refused.value.text("en")
    assert model.holdings == {}


def test_a_swap_fund_marked_later_needs_the_indexs_file(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    model.choose_holdings(X, _download(tmp_path, ishares_file(), "world.csv"))
    model.set_instrument(0, "replication", "synthetic")
    problem = model.save()
    assert problem == Problem("holdings", None, "holdings.problem_swap", {"isin": X})
    model.choose_holdings(X, _download(tmp_path, ishares_file(), "world.csv"))
    assert model.save() is None
    text = model.create_report("report").read_text(encoding="utf-8")
    assert 'describes = "index"' in text
    model.set_instrument(0, "isin", "IE0000000020")
    assert [(r.isin, r.listed) for r in model.holdings_rows()] == [
        ("IE0000000020", True), (X, False),
    ]  # fmt: skip
    assert model.remove_holdings(X) is not None
    model.choose_holdings("IE0000000020", _download(tmp_path, ishares_file(), "world.csv"))
    assert model.remove_holdings("IE0000000020") is None  # never saved: nothing on the disk


def _zip(folder: Path, member: str, text: str) -> bytes:
    path = folder / "synthetic.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(member, text)
    return path.read_bytes()


def test_the_report_with_the_benchmark_runs(tmp_path: Path) -> None:
    """The fund is flat in February and up 10 % in March; the bills make 0.5 % a month."""
    months = "".join(f"{m},    1.00,    0.00,    0.00,    0.50\r\n" for m in range(202601, 202604))
    days = [date(2026, 4, 2) - timedelta(days=n) for n in range(125)]
    model = _filled(tmp_path)
    store = RawStore(model.workspace.require() / "data")
    for source, dataset, member, text in (
        ("ken_french", "F-F_Research_Data_Factors", "F-F_Research_Data_Factors.csv",
         f"Synthetic.\r\n\r\n,Mkt-RF,SMB,HML,RF\r\n{months}"),
        ("ecb", "eurofxref-hist", "eurofxref-hist.csv",
         "Date,USD,\n" + "".join(f"{d},1.25,\n" for d in days if d.weekday() < 5)),
    ):  # fmt: skip
        content = _zip(tmp_path, member, text)
        store.put(content, Provenance(
            source=source, dataset=dataset, url="https://example.invalid", retrieved_at=NOW,
            sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content), terms="none",
        ))  # fmt: skip
    model.set_benchmark(name="Bills", rebalancing="never")
    model.set_benchmark_weight("us_cash", "100")
    assert model.save() is None
    config = model.create_report("mine-report")
    _fill_in(model, config, "2026-01-02,50\n2026-01-30,55\n2026-02-27,55\n2026-03-31,60.5\n")
    result = run_experiment(config, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record.get("error")
    text = (result.output_dir / "benchmark.csv").read_text(encoding="utf-8")
    table = list(csv.DictReader(text.splitlines()))
    assert [float(r["benchmark"]) for r in table] == pytest.approx([0.005, 0.005], abs=1e-10)
    # 50 units left at 55 and 3,750 EUR of cash: 6,500 EUR, then 6,775 EUR.
    own = [float(r["portfolio"]) for r in table]
    assert own == pytest.approx([0.0, 275 / 6500], abs=1e-10)


def test_an_unreadable_blocks_file(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    assert model.save() is None
    folder = model.workspace.require() / "portfolios" / "mine"
    (folder / "blocks.toml").write_text("[IE0000000012]\nworld_equity = 1.0\n", encoding="utf-8")
    with pytest.raises(AppError, match="world_equity"):
        model.select("mine")


# ------------------------------------------------------------------- explain the results (22.19b)
_EXPLAINED = ROOT / "examples" / "data" / "explained_portfolio"


def _invented(tmp: Path, *left: str) -> PortfolioViewModel:
    """Return the invented portfolio of the example, saved in a workspace with made-up data."""
    root = tmp / "ws"
    create_example_workspace(ROOT, root, now=NOW)
    folder = root / "portfolios" / "mine"
    folder.mkdir(parents=True)
    for name in ("transactions.csv", "instruments.toml", "blocks.toml"):
        if name not in left:
            (folder / name).write_bytes((_EXPLAINED / name).read_bytes())
    ws = WorkspaceViewModel()
    ws.open(root)
    model = PortfolioViewModel(ws, kinds=KINDS, now=lambda: NOW)
    model.select("mine")
    return model


def _with_benchmark(model: PortfolioViewModel) -> None:
    model.set_benchmark(name="60/40", rebalancing="yearly")
    model.set_benchmark_weight("developed_equity", "60")
    model.set_benchmark_weight("euro_gov_10y", "40")
    assert model.save() is None


def test_the_explanation_from_the_app_runs(tmp_path: Path) -> None:
    model = _invented(tmp_path)
    _with_benchmark(model)
    path, asked = model.create_explanation("explained")
    assert asked == ("factors", "attribution", "difference")
    text = path.read_text(encoding="utf-8")
    config = tomllib.loads(text)
    assert config["experiment"]["seed"] == 1
    assert config["experiment"]["name"] == "explained"
    assert config["output"]["directory"] == "../results/explained"
    assert config["parameters"]["risk_free"] == "euro_cash"
    assert config["parameters"]["reference"] == {
        "rebalancing": "yearly", "weights": {"developed_equity": 0.6, "euro_gov_10y": 0.4},
    }  # fmt: skip
    assert config["parameters"]["attribution"] == {}
    assert config["parameters"]["factors"]["window"] == 36
    given = {"factors_developed", "momentum_developed", "kf_developed", "kf_us", "ecb_fx", "eonia",
             "estr", "yc_9y", "yc_10y"}  # fmt: skip
    assert set(config["inputs"]["market_data"]) == given  # us_equity is only among its funds
    assert "fx" in config["inputs"]  # it holds dollars

    # Only the prices are left to the owner.
    assert text.count("FILL-IN") - text.count("# ") <= 2
    filled = text.replace('"../data/FILL-IN"', f'"{(_EXPLAINED / "prices.csv").as_posix()}"', 1)
    filled = filled.replace(
        'prices_mapping = "../data/FILL-IN"',
        f'prices_mapping = "{(_EXPLAINED / "prices_mapping.toml").as_posix()}"',
    )
    extra = "".join(
        f'\n[inputs.extra_prices{end}]\nusd = "{(_EXPLAINED / f"prices_usd{file}").as_posix()}"\n'
        for end, file in (("", ".csv"), ("_mapping", "_mapping.toml"))
    )
    filled = filled.replace("\n[parameters]\n", f"{extra}\n[parameters]\n")
    path.write_text(filled.replace("resamples = 4999", "resamples = 199"), encoding="utf-8")
    result = run_experiment(path, kinds=KINDS, overwrite=False)
    assert result.succeeded, result.record["error"]
    with (result.output_dir / "questions.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["left_out"] for r in rows] == ["", "", "", ""]


def test_only_the_questions_that_can_be_asked(tmp_path: Path) -> None:
    model = _invented(tmp_path / "alone", "blocks.toml")
    path, asked = model.create_explanation("alone")
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    assert asked == ("factors",)
    assert "seed" not in config["experiment"]
    assert "blocks" not in config["inputs"]
    assert not {"reference", "attribution", "difference"} & set(config["parameters"])
    assert "yc_10y" in config["inputs"]["market_data"]  # the bond fund, by its master data
    with pytest.raises(AppError, match="already exists"):
        model.create_explanation("alone")
    _with_benchmark(model)
    assert model.create_explanation("two")[1] == ("factors", "difference")
    with pytest.raises(AppError, match="US government yield curve"):  # its bonds are American
        model.create_explanation("dollars", currency="USD")
    with pytest.raises(AppError) as no_cash:
        model.create_explanation("krona", currency="ISK")
    assert "no cash block is in ISK" in str(no_cash.value.values["error"])
    model.add_block_row(X)
    with pytest.raises(AppError) as unsaved:
        model.create_explanation("three")
    assert unsaved.value.key == "portfolio.save_first"


def test_the_explanation_names_the_data_it_lacks(tmp_path: Path) -> None:
    model = _filled(tmp_path)
    assert model.save() is None
    with pytest.raises(AppError) as missing:
        model.create_explanation("explained", "it")
    assert missing.value.key == "portfolio.explain_missing"
    named = str(missing.value.values["datasets"])
    assert named.count(",") >= 3
    assert "Developed_5_Factors" not in named  # by its name, not its code
    assert not (model.workspace.require() / "configs" / "explained.toml").exists()

    dollars = {"id": "t9", "trade_date": "2026-01-05", "kind": "deposit", "account": "main",
               "amount": "5", "amount_currency": "USD"}  # fmt: skip
    model.add_transaction_with("deposit", dollars)
    assert model.save() is None
    with pytest.raises(AppError) as rates:
        model.create_explanation("explained", "en")
    assert "xchange" in str(rates.value.values["datasets"])

"""Qt-free state of the Portfolio screen (phase 8.8b): tables of text, checked by the library.

A portfolio is a folder ``portfolios/<name>/`` of the workspace. Reading, checking and writing
it are :mod:`qrlab.experiments.portfolios`; this module keeps the rows being edited and turns
the library's problems into messages. Nothing here computes a number.

Since 15.2b the folder may hold ``blocks.toml``, the owner's mapping of funds and cash to
building blocks, edited as rows ``holding, block, share`` next to the library's suggestions.
Since 20.3 it may hold ``benchmark.toml``, a benchmark of building blocks
(:mod:`qrlab.experiments.benchmark_files`) that a new report's config takes over. Since 20.6 it
may hold ``holdings.toml``, the issuers' files of what the funds hold
(:mod:`qrlab.experiments.holdings_files`), taken over in the same way, and since 22.20
``prices.toml``, the downloaded price files of the funds (:mod:`qrlab.experiments.price_files`).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path

from qrlab.experiments.benchmark_files import (
    BENCHMARK_FILE,
    BenchmarkTyped,
    benchmark_inputs,
    benchmark_total,
    check_benchmark,
    read_benchmark,
    write_benchmark,
)
from qrlab.experiments.dataset_names import dataset_name
from qrlab.experiments.explain_files import RATES, explain_inputs, needs_rates, newest_rates
from qrlab.experiments.holdings_files import (
    HOLDINGS_FILE,
    FundHoldings,
    HoldingsChoice,
    check_holdings_choices,
    choose_holdings,
    fund_holdings,
    holdings_inputs,
    known_issuers,
    read_holdings_choices,
    write_holdings_choices,
)
from qrlab.experiments.portfolios import (
    BLOCK_COLUMNS,
    BLOCKS_FILE,
    INSTRUMENT_FIELDS,
    INSTRUMENTS_FILE,
    NATIVE_COLUMNS,
    TRANSACTIONS_FILE,
    PortfolioProblem,
    block_suggestions,
    check_block_rows,
    check_portfolio,
    kind_columns,
    read_block_rows,
    read_portfolio,
    write_block_rows,
    write_portfolio,
)
from qrlab.experiments.price_files import (
    MAX_PRICE_AGE_DAYS,
    MAX_PRICE_GAP_DAYS,
    PRICES_FILE,
    FundPrices,
    PriceChoice,
    PriceFileError,
    check_price_choices,
    choose_prices,
    daily_checks,
    fund_prices,
    known_price_sources,
    price_inputs,
    read_price_choices,
    write_price_choices,
)
from qrlab.experiments.registry import ExperimentKind
from qrlab.experiments.workspace import WORKSPACE_FOLDERS, config_template
from qrlab_app.display import cell_text, date_text
from qrlab_app.viewmodels import AppError, WorkspaceViewModel, check_file_name

CHECKS_FILE = "checks.toml"
_FILL_IN = "../data/FILL-IN"
_STRAY = frozenset({*WORKSPACE_FOLDERS, "lab"})  # names of a workspace's own folders

__all__ = ["INSTRUMENTS_FILE", "TRANSACTIONS_FILE", "PortfolioViewModel", "Problem"]

_UNKNOWN_DEFAULTS = {
    "domicile": "unknown",
    "replication": "unknown",
    "distribution": "unknown",
    "ter": "unknown",
    "benchmark": "unknown",
    "hedged_to": "none",
    "inception": "unknown",
    "fund_size": "unknown",
}
_REASON_KEYS = {
    "invalid": ("portfolio.library", "error"),
    "duplicate_isin": ("portfolio.duplicate_isin", "isin"),
    "unknown_isin": ("portfolio.unknown_isin", "isin"),
    "no_transactions": ("portfolio.no_transactions", ""),
}

Row = dict[str, str]


def _relative(files: Mapping[str, Path], config: Path) -> dict[str, str]:
    """Return the files as a config in ``config``'s folder writes them."""
    return {
        key: Path(os.path.relpath(file, config.parent)).as_posix() for key, file in files.items()
    }


def _is_portfolio(path: Path) -> bool:
    """Whether an entry of ``portfolios/`` is a portfolio's folder (see ``refresh``)."""
    files = (TRANSACTIONS_FILE, INSTRUMENTS_FILE, BLOCKS_FILE, BENCHMARK_FILE, HOLDINGS_FILE,
             PRICES_FILE)  # fmt: skip
    return path.is_dir() and (
        path.name not in _STRAY or any((path / name).is_file() for name in files)
    )


@dataclass(frozen=True)
class Problem:
    """Why a portfolio cannot be saved: the table, the row (0-based) and the message key."""

    table: str  # "transactions", "instruments", "blocks", "benchmark", "holdings", "prices"
    row: int | None
    key: str
    values: Mapping[str, object] = field(default_factory=dict)

    @classmethod
    def of(cls, problem: PortfolioProblem) -> Problem:
        """Turn the library's problem into a message key and its values."""
        key, value = _REASON_KEYS[problem.reason]
        return cls(problem.table, problem.row, key, {value: problem.detail} if value else {})


class PortfolioViewModel:
    """The portfolios of the workspace and the tables of the selected one."""

    def __init__(
        self,
        workspace: WorkspaceViewModel,
        *,
        kinds: Mapping[str, ExperimentKind],
        now: Callable[[], datetime],
        examples_source: Callable[[], Path | None] = lambda: None,
    ) -> None:
        """Bind to the workspace; ``kinds`` gives the report template, ``now`` the clock.

        ``examples_source`` finds the shipped examples, whose thresholds a new report starts
        from; without them they are left to be filled in.
        """
        self.workspace = workspace
        self.examples_source = examples_source
        self.report_kind = kinds["portfolio_report"]
        self.explain_kind = kinds["explain_portfolio"]
        self.now = now
        self.names: list[str] = []
        self.selected: str | None = None
        self.transactions: list[Row] = []
        self.instruments: list[Row] = []
        self.blocks: list[Row] = []
        self.benchmark = BenchmarkTyped()
        self._saved: tuple[list[Row], list[Row], list[Row]] = ([], [], [])
        self._saved_benchmark = self.benchmark
        self.holdings: dict[str, HoldingsChoice] = {}
        self._saved_holdings: dict[str, HoldingsChoice] = {}
        self.prices: dict[str, PriceChoice] = {}
        self._saved_prices: dict[str, PriceChoice] = {}

    # ----------------------------------------------------------------------- portfolios
    def folder(self) -> Path:
        """Return the workspace's ``portfolios/`` folder (created when missing)."""
        folder = self.workspace.require() / "portfolios"
        folder.mkdir(exist_ok=True)
        return folder

    def refresh(self) -> list[str]:
        """List the portfolio folders, sorted by name.

        A folder named like a part of a workspace (``configs``, ``data``, …) and without a
        portfolio's file is not one: earlier versions made such folders when ``portfolios/``
        was opened as a workspace by mistake (design note 22.9).
        """
        self.names = sorted(p.name for p in self.folder().iterdir() if _is_portfolio(p))
        return self.names

    def create(self, name: str) -> str:
        """Create an empty portfolio folder and select it; an existing name is refused."""
        clean = check_file_name(name)
        path = self.folder() / clean
        if path.exists():
            raise AppError("error.exists", name=clean)
        path.mkdir()
        self.refresh()
        self.select(clean)
        return clean

    def select(self, name: str) -> None:
        """Load a portfolio's files as rows of text (an unreadable file raises AppError)."""
        try:
            transactions, instruments = read_portfolio(self.folder() / name)
            blocks = read_block_rows(self.folder() / name)
            benchmark = read_benchmark(self.folder() / name)
            holdings = read_holdings_choices(self.folder() / name)
            prices = read_price_choices(self.folder() / name)
        except Exception as exc:  # the readers raise QrlabError, OSError or ValueError
            raise AppError("portfolio.bad_file", name=name, error=str(exc)) from exc
        self.selected = name
        self.transactions, self.instruments, self.blocks = transactions, instruments, blocks
        self._saved = (
            [dict(r) for r in transactions],
            [dict(r) for r in instruments],
            [dict(r) for r in blocks],
        )
        self.benchmark = self._saved_benchmark = benchmark
        self.holdings, self._saved_holdings = holdings, dict(holdings)
        self.prices, self._saved_prices = prices, dict(prices)

    def clear(self) -> None:
        """Forget the selection (another workspace was opened)."""
        self.names = []
        self.selected = None
        self.transactions, self.instruments, self.blocks = [], [], []
        self._saved = ([], [], [])
        self.benchmark = self._saved_benchmark = BenchmarkTyped()
        self.holdings, self._saved_holdings = {}, {}
        self.prices, self._saved_prices = {}, {}

    @property
    def dirty(self) -> bool:
        """Whether the tables differ from the files last loaded or saved."""
        tables = (self.transactions, self.instruments, self.blocks)
        return self.selected is not None and (
            tables != self._saved
            or self.benchmark != self._saved_benchmark
            or self.holdings != self._saved_holdings
            or self.prices != self._saved_prices
        )

    def revert(self) -> None:
        """Drop unsaved edits."""
        self.transactions = [dict(r) for r in self._saved[0]]
        self.instruments = [dict(r) for r in self._saved[1]]
        self.blocks = [dict(r) for r in self._saved[2]]
        self.benchmark = self._saved_benchmark
        self.holdings = dict(self._saved_holdings)
        self.prices = dict(self._saved_prices)

    # -------------------------------------------------------------------------- editing
    def draft_transaction(self, kind: str) -> Row:
        """Return the row a new transaction of ``kind`` starts from (not added yet)."""
        self._require()
        currency = self.instruments[0]["currency"] if self.instruments else ""
        row = dict.fromkeys(NATIVE_COLUMNS, "")
        row |= {"id": self._next_id(), "kind": kind, "account": "main"}
        row |= {"fees": "0", "fees_currency": currency, "taxes": "0", "taxes_currency": currency}
        return row

    def add_transaction(self, kind: str) -> int:
        """Append a transaction of ``kind`` with a new id; return its row."""
        self.transactions.append(self.draft_transaction(kind))
        return len(self.transactions) - 1

    def add_transaction_with(self, kind: str, values: Mapping[str, str]) -> int:
        """Append a transaction of ``kind`` with the values of its form; return its row."""
        row = self.add_transaction(kind)
        self.update_transaction(row, values)
        return row

    def update_transaction(self, row: int, values: Mapping[str, str]) -> None:
        """Set a transaction's cells from its form, as if typed one by one."""
        for column, text in values.items():
            self.set_transaction(row, column, text)

    def editable(self, row: int, column: str) -> bool:
        """Whether a cell can be edited: only the columns its kind uses."""
        return column in kind_columns(self.transactions[row]["kind"])

    def set_transaction(self, row: int, column: str, text: str) -> None:
        """Set a cell; a new kind empties the cells it does not use.

        A cost typed without its currency takes the price currency, the only one the library
        accepts for it.
        """
        cells = self.transactions[row]
        cells[column] = text.strip()
        if column == "cost" and cells["cost"] and not cells["cost_currency"]:
            cells["cost_currency"] = cells["price_currency"]
        if column == "kind":
            for name in NATIVE_COLUMNS:
                if not self.editable(row, name):
                    cells[name] = ""

    def remove_transaction(self, row: int) -> None:
        """Delete a transaction row."""
        del self.transactions[row]

    def draft_instrument(self) -> Row:
        """Return the row a new instrument starts from: "unknown" where the file allows it."""
        self._require()
        return dict.fromkeys(INSTRUMENT_FIELDS, "") | _UNKNOWN_DEFAULTS

    def add_instrument(self) -> int:
        """Append an instrument row ("unknown" where the file allows it); return its row."""
        self.instruments.append(self.draft_instrument())
        return len(self.instruments) - 1

    def add_instrument_with(self, values: Mapping[str, str]) -> int:
        """Append an instrument with the values of its form; return its row."""
        row = self.add_instrument()
        self.update_instrument(row, values)
        return row

    def update_instrument(self, row: int, values: Mapping[str, str]) -> None:
        """Set an instrument's fields from its form."""
        for name, text in values.items():
            self.set_instrument(row, name, text)

    def set_instrument(self, row: int, name: str, text: str) -> None:
        """Set an instrument field."""
        self.instruments[row][name] = text.strip()

    def remove_instrument(self, row: int) -> None:
        """Delete an instrument row."""
        del self.instruments[row]

    def add_block_row(self, holding: str = "") -> int:
        """Append a row of the blocks table (a holding, a block, a share); return its row."""
        self._require()
        self.blocks.append(dict.fromkeys(BLOCK_COLUMNS, "") | {"holding": holding})
        return len(self.blocks) - 1

    def set_block(self, row: int, column: str, text: str) -> None:
        """Set a cell of the blocks table."""
        self.blocks[row][column] = text.strip()

    def remove_block_row(self, row: int) -> None:
        """Delete a row of the blocks table."""
        del self.blocks[row]

    def set_benchmark(self, *, name: str | None = None, rebalancing: str | None = None) -> None:
        """Set the benchmark's name or its rebalancing rule."""
        if name is not None:
            self.benchmark = replace(self.benchmark, name=name)
        if rebalancing is not None:
            self.benchmark = replace(self.benchmark, rebalancing=rebalancing)

    def set_benchmark_weight(self, block: str, text: str) -> None:
        """Set a block's weight in per cent, as typed; a block not there yet is added."""
        self._require()
        weights = {**self.benchmark.weights, block: text.strip()}
        self.benchmark = replace(self.benchmark, weights=weights)

    def remove_benchmark_block(self, block: str) -> None:
        """Take a block out of the benchmark."""
        weights = {k: v for k, v in self.benchmark.weights.items() if k != block}
        self.benchmark = replace(self.benchmark, weights=weights)

    def benchmark_total(self) -> float | None:
        """Return the sum of the benchmark's weights in per cent (``None``: one is no number)."""
        return benchmark_total(self.benchmark)

    def holdings_rows(self) -> list[FundHoldings]:
        """Return the funds with the files that list their holdings."""
        return fund_holdings(self.instruments, self.holdings)

    def choose_holdings(self, isin: str, path: Path) -> None:
        """Take a downloaded file as ``isin``'s holdings; it is copied when the user saves."""
        self._require()
        fund = next(row for row in self.instruments if row["isin"] == isin)
        try:
            self.holdings[isin] = choose_holdings(path, fund)
        except Exception as exc:  # QrlabError or OSError
            raise AppError(
                "holdings.not_recognised", issuers=", ".join(known_issuers()), error=str(exc)
            ) from exc

    def remove_holdings(self, isin: str) -> Path | None:
        """Forget a fund's file; return where a saved one stays, ``None`` if never saved."""
        choice = self.holdings.pop(isin)
        return None if choice.content is not None else self.folder() / self._require() / choice.file

    def price_rows(self) -> list[FundPrices]:
        """Return the funds with their price files, and whether these are enough."""
        if self.selected is None:
            return []
        folder = self.folder() / self.selected
        return fund_prices(folder, self.transactions, self.instruments, self.prices, now=self.now)

    def choose_prices(self, isin: str, path: Path, language: str = "en") -> None:
        """Take a downloaded file as ``isin``'s prices, next to those it continues.

        It is copied when the user saves. The message of an error has its dates and numbers in
        ``language``.
        """
        folder = self.folder() / self._require()
        fund = next(row for row in self.instruments if row["isin"] == isin)
        try:
            self.prices[isin] = choose_prices(
                path, fund, self.transactions, folder=folder, chosen=self.prices.get(isin)
            )
        except PriceFileError as exc:
            facts = {
                key: date_text(value, language) if isinstance(value, date)
                else cell_text(value, language)
                for key, value in exc.facts.items()
            }  # fmt: skip
            sources = ", ".join(known_price_sources())
            raise AppError(f"prices.error_{exc.reason}", sources=sources, **facts) from exc
        except Exception as exc:  # QrlabError or OSError
            raise AppError("portfolio.library", error=str(exc)) from exc

    def remove_prices(self, isin: str) -> bool:
        """Forget a fund's price files; say whether a saved one stays in the folder."""
        choice = self.prices.pop(isin)
        return any(item.content is None for item in choice.files)

    def short_prices(self) -> list[str]:
        """Return the names of the funds whose prices do not cover the days they were held."""
        return [row.name or row.isin for row in self.price_rows() if row.problem]

    def suggestions(self) -> dict[str, tuple[str, str]]:
        """Return each fund's suggested blocks and the reason, from the library."""
        return block_suggestions(self.instruments)

    def add_starting_position(self, day: str) -> None:
        """Add a deposit and one transfer in per instrument on ``day``, to be filled in.

        Units, the market price on that day, the original cost per unit and the cash are left
        empty: they are the user's to state.
        """
        self._require()
        start = day.strip()
        try:
            date.fromisoformat(start)
        except ValueError:
            raise AppError("portfolio.bad_date", text=day) from None
        if not self.instruments:
            raise AppError("portfolio.no_instruments")
        row = self.add_transaction("deposit")
        self.transactions[row] |= {
            "trade_date": start,
            "amount_currency": self.instruments[0]["currency"],
        }
        for instrument in self.instruments:
            row = self.add_transaction("transfer_in")
            currency = instrument["currency"]
            self.transactions[row] |= {
                "trade_date": start,
                "isin": instrument["isin"],
                "price_currency": currency,
                "cost_currency": currency,
            }

    # ---------------------------------------------------------------------- validation
    def check(self) -> Problem | None:
        """Check the tables with the library; ``None`` when the portfolio can be saved."""
        problem = check_portfolio(self.transactions, self.instruments, now=self.now)
        if problem is not None:
            return Problem.of(problem)
        blocks = check_block_rows(self.blocks)
        if blocks is not None:
            return Problem("blocks", None, "portfolio.library", {"error": blocks})
        benchmark = check_benchmark(self.benchmark)
        if benchmark is not None:
            return Problem("benchmark", None, "portfolio.library", {"error": benchmark})
        if self.holdings:
            folder = self.folder() / self._require()
            holdings = check_holdings_choices(folder, self.instruments, self.holdings)
            if holdings is not None:
                key = f"holdings.problem_{holdings.reason}"
                return Problem("holdings", None, key, {"isin": holdings.isin})
        if self.prices:
            folder = self.folder() / self._require()
            prices = check_price_choices(folder, self.instruments, self.prices)
            if prices is not None:
                key = f"prices.problem_{prices.reason}"
                return Problem("prices", None, key, {"isin": prices.isin})
        return None

    def row_problem(self, table: str, row: int) -> Problem | None:
        """Return the library's problem with one row, if the first problem found is there."""
        problem = self.check()
        if problem is None or problem.table != table or problem.row != row:
            return None
        return problem

    def save(self) -> Problem | None:
        """Check, then write both files through the library and reload them (rows sorted).

        Nothing is written when there is a problem; the edits stay in the tables.
        """
        name = self._require()
        problem = self.check()
        if problem is not None:
            return problem
        write_portfolio(self.folder() / name, self.transactions, self.instruments, now=self.now)
        write_block_rows(self.folder() / name, self.blocks)
        write_benchmark(self.folder() / name, self.benchmark)
        write_holdings_choices(self.folder() / name, self.holdings)
        write_price_choices(self.folder() / name, self.prices)
        self.select(name)
        return None

    def create_report(self, file_name: str, language: str = "en", *, currency: str = "EUR") -> Path:
        """Write ``configs/<file_name>.toml``, a report config with this portfolio's files.

        The portfolio must be saved and valid. With price files the report is in ``currency``
        and takes the newest stored exchange rates when something is in another one; a held fund
        without a file is left to be filled in. The thresholds are then a copy of the shipped
        example's, in the portfolio's folder. The other parameters stay to be filled in, as in
        any new config. A benchmark is written with the
        newest stored file of each of its sources; when one is missing nothing is created, and
        the message names it in ``language``. The funds with a holdings file are looked through.
        """
        name, path = self._new_config(file_name)
        parameters = {"transactions_format": '"native"'}
        groups: dict[str, dict[str, str]] = {}
        if self.benchmark.weights:
            found = benchmark_inputs(self.benchmark, self.workspace.require())
            if found.missing:
                names = ", ".join(dataset_name(d, language) for d in found.missing)
                raise AppError("portfolio.benchmark_missing", datasets=names)
            parameters["benchmark"] = found.parameter
            groups["benchmark_data"] = _relative(found.files, path)
        if self.holdings:
            given = holdings_inputs(self.folder() / name, self.holdings)
            parameters["holdings"] = given.parameter
            parameters["lookthrough_treatment"] = '"as_reported"'
            for group, files in (("holdings", given.files), ("holdings_mapping", given.mappings)):
                groups[group] = _relative(files, path)
        inputs = self._own_files(name)
        if self.prices:
            given_prices, by_fund = self._price_files(name, path)
            inputs |= given_prices
            groups |= by_fund
            parameters["base_currency"] = json.dumps(currency)
            parameters["max_price_age_days"] = str(MAX_PRICE_AGE_DAYS)
            parameters["max_price_gap_days"] = str(MAX_PRICE_GAP_DAYS)
            if needs_rates(self.transactions, self.instruments, currency):
                rates = newest_rates(self.workspace.require())
                if rates is None:
                    raise AppError(
                        "portfolio.explain_missing", datasets=dataset_name(RATES, language)
                    )
                inputs |= _relative({"fx": rates}, path)
                parameters["fx_max_age_days"] = str(MAX_PRICE_AGE_DAYS)
            checks = self._example_checks(name)
            if checks is not None:
                inputs |= _relative({"checks": checks}, path)
        text = config_template(
            self.report_kind,
            inputs=inputs,
            parameters=parameters,
            groups=groups,
            name=path.stem,
        )
        path.write_text(text, encoding="utf-8", newline="\n")
        return path

    def create_explanation(
        self, file_name: str, language: str = "en", *, currency: str = "EUR"
    ) -> tuple[Path, tuple[str, ...]]:
        """Write ``configs/<file_name>.toml``, which explains this portfolio's results (22.19b).

        As :meth:`create_report`, with the settings filled in and the newest stored files of the
        blocks and the factors, and the portfolio's price files: only a fund without one is left
        to be filled in (22.20). Returns the file and the questions it asks: without a benchmark
        only what the portfolio depends on, without blocks not why it did better or worse.
        """
        name, path = self._new_config(file_name)
        try:
            found = explain_inputs(self.folder() / name, self.workspace.require(),
                                   currency=currency)  # fmt: skip
        except Exception as exc:  # QrlabError or OSError
            raise AppError("portfolio.library", error=str(exc)) from exc
        if found.missing:
            names = ", ".join(dataset_name(d, language) for d in found.missing)
            raise AppError("portfolio.explain_missing", datasets=names)
        fx = {} if found.fx is None else _relative({"fx": found.fx}, path)
        prices, by_fund = self._price_files(name, path)
        text = config_template(
            self.explain_kind,
            inputs={**self._own_files(name), **prices, **fx},
            parameters=found.parameters,
            groups={"market_data": _relative(found.market_data, path), **by_fund},
            seed=found.seed,
            name=path.stem,
        )
        path.write_text(text, encoding="utf-8", newline="\n")
        return path, found.questions

    # ------------------------------------------------------------------------- helpers
    def _new_config(self, file_name: str) -> tuple[str, Path]:
        """Return the saved portfolio's name and the place of a new config for it."""
        name = self._require()
        if self.dirty or self.check() is not None:
            raise AppError("portfolio.save_first")
        path = self.workspace.require() / "configs" / f"{check_file_name(file_name)}.toml"
        if path.exists():
            raise AppError("error.exists", name=path.name)
        return name, path

    def _price_files(
        self, name: str, config: Path
    ) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
        """Return the inputs of the saved price files and the groups of the second and later ones.

        A fund that was held and has no file is left to be filled in; without any file nothing
        is given, and the config asks for all of them.
        """
        if not self.prices:
            return {}, {}
        given = price_inputs(self.folder() / name, self.prices)
        assert given.main is not None  # there is a file
        left = dict.fromkeys((r.isin for r in self.price_rows() if r.problem == "none"), _FILL_IN)
        groups = {
            "extra_prices": _relative(given.files, config) | left,
            "extra_prices_mapping": _relative(given.mappings, config) | left,
        }
        main = dict(zip(("prices", "prices_mapping"), given.main, strict=True))
        return _relative(main, config), {key: files for key, files in groups.items() if files}

    def _example_checks(self, name: str) -> Path | None:
        """Return the portfolio's thresholds, a copy of the example's made the first time."""
        own = self.folder() / name / CHECKS_FILE
        if not own.is_file():
            source = self.examples_source()
            if source is None:
                return None
            text = (source / "configs" / "checks" / "example.toml").read_text(encoding="utf-8")
            own.write_text(daily_checks(text), encoding="utf-8", newline="\n")
        return own

    def _own_files(self, name: str) -> dict[str, str]:
        """Return the portfolio's files, relative to ``configs``."""
        files = {"transactions": TRANSACTIONS_FILE, "instruments": INSTRUMENTS_FILE}
        if (self.folder() / name / BLOCKS_FILE).is_file():
            files["blocks"] = BLOCKS_FILE
        return {key: f"../portfolios/{name}/{file}" for key, file in files.items()}

    def _require(self) -> str:
        if self.selected is None:
            raise AppError("portfolio.no_selection")
        return self.selected

    def _next_id(self) -> str:
        used = {r["id"] for r in self.transactions}
        number = len(self.transactions) + 1
        while f"t{number}" in used:
            number += 1
        return f"t{number}"

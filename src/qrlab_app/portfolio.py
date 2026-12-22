"""Qt-free state of the Portfolio screen (phase 8.8b): tables of text, checked by the library.

A portfolio is a folder ``portfolios/<name>/`` of the workspace. Reading, checking and writing
it are :mod:`qrlab.experiments.portfolios`; this module keeps the rows being edited and turns
the library's problems into messages. Nothing here computes a number.

Since 15.2b the folder may hold ``blocks.toml``, the owner's mapping of funds and cash to
building blocks, edited as rows ``holding, block, share`` next to the library's suggestions.
Since 20.3 it may hold ``benchmark.toml``, a benchmark of building blocks
(:mod:`qrlab.experiments.benchmark_files`) that a new report's config takes over.
"""

from __future__ import annotations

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
from qrlab.experiments.registry import ExperimentKind
from qrlab.experiments.workspace import WORKSPACE_FOLDERS, config_template
from qrlab_app.viewmodels import AppError, WorkspaceViewModel, check_file_name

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


def _is_portfolio(path: Path) -> bool:
    """Whether an entry of ``portfolios/`` is a portfolio's folder (see ``refresh``)."""
    files = (TRANSACTIONS_FILE, INSTRUMENTS_FILE, BLOCKS_FILE, BENCHMARK_FILE)
    return path.is_dir() and (
        path.name not in _STRAY or any((path / name).is_file() for name in files)
    )


@dataclass(frozen=True)
class Problem:
    """Why a portfolio cannot be saved: the table, the row (0-based) and the message key."""

    table: str  # "transactions", "instruments", "blocks" or "benchmark"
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
    ) -> None:
        """Bind to the workspace; ``kinds`` gives the report template, ``now`` the clock."""
        self.workspace = workspace
        self.report_kind = kinds["portfolio_report"]
        self.now = now
        self.names: list[str] = []
        self.selected: str | None = None
        self.transactions: list[Row] = []
        self.instruments: list[Row] = []
        self.blocks: list[Row] = []
        self.benchmark = BenchmarkTyped()
        self._saved: tuple[list[Row], list[Row], list[Row]] = ([], [], [])
        self._saved_benchmark = self.benchmark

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

    def clear(self) -> None:
        """Forget the selection (another workspace was opened)."""
        self.names = []
        self.selected = None
        self.transactions, self.instruments, self.blocks = [], [], []
        self._saved = ([], [], [])
        self.benchmark = self._saved_benchmark = BenchmarkTyped()

    @property
    def dirty(self) -> bool:
        """Whether the tables differ from the files last loaded or saved."""
        tables = (self.transactions, self.instruments, self.blocks)
        return self.selected is not None and (
            tables != self._saved or self.benchmark != self._saved_benchmark
        )

    def revert(self) -> None:
        """Drop unsaved edits."""
        self.transactions = [dict(r) for r in self._saved[0]]
        self.instruments = [dict(r) for r in self._saved[1]]
        self.blocks = [dict(r) for r in self._saved[2]]
        self.benchmark = self._saved_benchmark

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
        self.select(name)
        return None

    def create_report(self, file_name: str, language: str = "en") -> Path:
        """Write ``configs/<file_name>.toml``, a report config with this portfolio's files.

        The portfolio must be saved and valid. The price file, its mapping, the checks and the
        parameters stay to be filled in, as in any new config. A benchmark is written with the
        newest stored file of each of its sources; when one is missing nothing is created, and
        the message names it in ``language``.
        """
        name = self._require()
        if self.dirty or self.check() is not None:
            raise AppError("portfolio.save_first")
        path = self.workspace.require() / "configs" / f"{check_file_name(file_name)}.toml"
        if path.exists():
            raise AppError("error.exists", name=path.name)
        parameters = {"transactions_format": '"native"'}
        groups: dict[str, dict[str, str]] = {}
        if self.benchmark.weights:
            found = benchmark_inputs(self.benchmark, self.workspace.require())
            if found.missing:
                names = ", ".join(dataset_name(d, language) for d in found.missing)
                raise AppError("portfolio.benchmark_missing", datasets=names)
            parameters["benchmark"] = found.parameter
            groups["benchmark_data"] = {
                key: Path(os.path.relpath(file, path.parent)).as_posix()
                for key, file in found.files.items()
            }
        text = config_template(
            self.report_kind,
            inputs={
                "transactions": f"../portfolios/{name}/{TRANSACTIONS_FILE}",
                "instruments": f"../portfolios/{name}/{INSTRUMENTS_FILE}",
                **(
                    {"blocks": f"../portfolios/{name}/{BLOCKS_FILE}"}
                    if (self.folder() / name / BLOCKS_FILE).is_file()
                    else {}
                ),
            },
            parameters=parameters,
            groups=groups,
        )
        path.write_text(text, encoding="utf-8", newline="\n")
        return path

    # ------------------------------------------------------------------------- helpers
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

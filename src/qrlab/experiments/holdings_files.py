"""The issuers' holdings files of a portfolio's folder (design note 20.6, E).

``portfolios/<name>/holdings.toml`` says, for each fund, which file lists its holdings, which
shipped layout reads it and what the file says of itself: its date, how many holdings, their
total weight and the five largest. The files are copied unchanged into
``portfolios/<name>/holdings/``, next to the mapping that reads each of them. Nothing there is
ever overwritten or deleted, so an older report keeps its files.

A swap fund takes the holdings of its index, from another fund's file: its own list collateral.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import tomli_w

from qrlab.core.errors import ValidationError
from qrlab.instruments.holdings import HoldingsOf
from qrlab.instruments.identifiers import Isin
from qrlab.instruments.layouts import holdings_layouts, recognise_holdings
from qrlab.instruments.master import FUND_TYPES, Replication

__all__ = [
    "HOLDINGS_FILE",
    "HOLDINGS_FOLDER",
    "FundHoldings",
    "HoldingsChoice",
    "HoldingsInputs",
    "HoldingsProblem",
    "check_holdings_choices",
    "choose_holdings",
    "fund_holdings",
    "holdings_inputs",
    "known_issuers",
    "read_holdings_choices",
    "write_holdings_choices",
]

HOLDINGS_FILE = "holdings.toml"
HOLDINGS_FOLDER = "holdings"
_LARGEST = 5
_SUFFIX = re.compile(r"^\.[a-z0-9]{1,8}$")
_FUND_TYPES = frozenset(t.value for t in FUND_TYPES)
_KEYS = {"file", "layout", "sha256", "as_of", "describes", "holdings", "total_weight", "largest"}


@dataclass(frozen=True)
class HoldingsChoice:
    """The holdings file chosen for a fund, and what the file says of itself.

    ``file`` is its path in the portfolio's folder and ``layout`` the key of the shipped mapping
    that reads it. ``total_weight`` and the weights of ``largest`` are fractions. ``content``
    holds the file until it is saved, and is ``None`` for one read back from the folder.
    """

    file: str
    layout: str
    sha256: str
    as_of: date
    describes: HoldingsOf
    holdings: int
    total_weight: float
    largest: tuple[tuple[str, float], ...]
    content: bytes | None = field(default=None, compare=False, repr=False)

    @property
    def issuer(self) -> str:
        """The name of the issuer whose layout reads the file."""
        return _issuers().get(self.layout, self.layout)


@dataclass(frozen=True)
class FundHoldings:
    """One fund of a portfolio, and its file if it has one.

    ``swap`` says that the fund is synthetic; ``listed`` is false for a file whose fund is no
    longer in the instruments.
    """

    isin: str
    name: str
    swap: bool
    listed: bool
    choice: HoldingsChoice | None


@dataclass(frozen=True)
class HoldingsProblem:
    """Why a fund's file cannot be used.

    ``reason`` is ``"missing"`` or ``"changed"`` (the file in the folder), ``"layout"`` (this
    version does not read it), ``"swap"`` (a swap fund with its own holdings) or ``"no_fund"``
    (the fund is not in the instruments).
    """

    isin: str
    reason: str


@dataclass(frozen=True)
class HoldingsInputs:
    """What a report config needs: the two input groups, by ISIN, and the parameter's TOML."""

    files: Mapping[str, Path]
    mappings: Mapping[str, Path]
    parameter: str


def _issuers() -> dict[str, str]:
    return {layout.key: layout.issuer for layout in holdings_layouts()}


def known_issuers() -> tuple[str, ...]:
    """Return the issuers whose holdings files are recognised, sorted by name."""
    return tuple(sorted(set(_issuers().values()), key=str.casefold))


def _is_swap(fund: Mapping[str, str]) -> bool:
    return fund.get("replication", "") == Replication.SYNTHETIC.value


def choose_holdings(path: Path, fund: Mapping[str, str]) -> HoldingsChoice:
    """Recognise a downloaded file for ``fund`` (a row of the instruments); nothing is written.

    For a swap fund the file is taken as its index's (``describes``).

    Raises
    ------
    ParseError
        When no shipped layout, or more than one, reads the whole file.
    ValidationError
        When the fund's ISIN is not valid.
    """
    source = Path(path)
    isin = Isin(fund["isin"]).code
    content = source.read_bytes()
    found = recognise_holdings(content)
    swap = _is_swap(fund)
    suffix = source.suffix.lower()
    name = f"{isin}-{found.as_of.isoformat()}{'-index' if swap else ''}"
    largest = found.holdings.sort_values("weight", ascending=False, kind="stable").head(_LARGEST)
    return HoldingsChoice(
        file=f"{HOLDINGS_FOLDER}/{name}{suffix if _SUFFIX.match(suffix) else ''}",
        layout=found.layout.key,
        sha256=hashlib.sha256(content).hexdigest(),
        as_of=found.as_of,
        describes=HoldingsOf.INDEX if swap else HoldingsOf.FUND,
        holdings=len(found.holdings),
        total_weight=float(found.holdings["weight"].sum()),
        largest=tuple(
            (str(n), float(w)) for n, w in zip(largest["name"], largest["weight"], strict=True)
        ),
        content=content,
    )


def read_holdings_choices(folder: Path) -> dict[str, HoldingsChoice]:
    """Return the folder's choices by ISIN (none without the file).

    Raises
    ------
    ValidationError
        For a file that :func:`write_holdings_choices` would not write.
    """
    path = Path(folder) / HOLDINGS_FILE
    if not path.is_file():
        return {}
    out = {}
    for code, raw in tomllib.loads(path.read_text(encoding="utf-8")).items():
        if not isinstance(raw, dict) or set(raw) != _KEYS:
            raise ValidationError(f"{HOLDINGS_FILE}: [{code}] needs exactly {sorted(_KEYS)}")
        file = str(raw["file"])
        parts = file.split("/")
        if len(parts) != 2 or parts[0] != HOLDINGS_FOLDER or parts[1] != Path(parts[1]).name:
            raise ValidationError(f"{HOLDINGS_FILE}: [{code}] file must be in {HOLDINGS_FOLDER}/")
        if type(raw["as_of"]) is not date:
            raise ValidationError(f"{HOLDINGS_FILE}: [{code}] as_of must be a date")
        try:
            out[Isin(code).code] = HoldingsChoice(
                file=file,
                layout=str(raw["layout"]),
                sha256=str(raw["sha256"]),
                as_of=raw["as_of"],
                describes=HoldingsOf(raw["describes"]),
                holdings=int(raw["holdings"]),
                total_weight=float(raw["total_weight"]),
                largest=tuple((str(n), float(w)) for n, w in raw["largest"]),
            )
        except (TypeError, ValueError) as exc:
            raise ValidationError(f"{HOLDINGS_FILE}: [{code}] {exc}") from exc
    return out


def fund_holdings(
    instruments: Sequence[Mapping[str, str]], choices: Mapping[str, HoldingsChoice]
) -> list[FundHoldings]:
    """Return the portfolio's funds with their files, then the files left without a fund."""
    funds = [f for f in instruments if f["isin"] and f["instrument_type"] in _FUND_TYPES]
    rows = [FundHoldings(f["isin"], f["name"], _is_swap(f), True, choices.get(f["isin"]))
            for f in funds]  # fmt: skip
    known = {row.isin for row in rows}
    rows += [FundHoldings(isin, "", False, False, choice)
             for isin, choice in sorted(choices.items()) if isin not in known]  # fmt: skip
    return rows


def check_holdings_choices(
    folder: Path,
    instruments: Sequence[Mapping[str, str]],
    choices: Mapping[str, HoldingsChoice],
) -> HoldingsProblem | None:
    """Return the first reason why the files cannot be used, or ``None``."""
    layouts = _issuers()
    for row in fund_holdings(instruments, choices):
        if row.choice is None:
            continue
        if not row.listed:
            return HoldingsProblem(row.isin, "no_fund")
        if row.swap and row.choice.describes is not HoldingsOf.INDEX:
            return HoldingsProblem(row.isin, "swap")
        if row.choice.layout not in layouts:
            return HoldingsProblem(row.isin, "layout")
        if row.choice.content is None:
            path = Path(folder) / row.choice.file
            if not path.is_file():
                return HoldingsProblem(row.isin, "missing")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row.choice.sha256:
                return HoldingsProblem(row.isin, "changed")
    return None


def _store(folder: Path, name: str, content: bytes) -> Path:
    """Write ``content`` as ``name``, or beside it when that name holds something else."""
    path = folder / name
    if path.is_file() and path.read_bytes() != content:
        digest = hashlib.sha256(content).hexdigest()[:8]
        path = folder / f"{Path(name).stem}-{digest}{Path(name).suffix}"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path


def write_holdings_choices(folder: Path, choices: Mapping[str, HoldingsChoice]) -> None:
    """Copy the new files into the folder, unchanged, then write the choices.

    Without choices ``holdings.toml`` is removed; the holdings files stay.
    """
    base = Path(folder)
    path = base / HOLDINGS_FILE
    if not choices:
        path.unlink(missing_ok=True)
        return
    base.mkdir(parents=True, exist_ok=True)
    table = {}
    for isin, choice in sorted(choices.items()):
        file = choice.file
        if choice.content is not None:
            stored = _store(base / HOLDINGS_FOLDER, Path(file).name, choice.content)
            file = f"{HOLDINGS_FOLDER}/{stored.name}"
        table[isin] = {
            "file": file,
            "layout": choice.layout,
            "sha256": choice.sha256,
            "as_of": choice.as_of,
            "describes": choice.describes.value,
            "holdings": choice.holdings,
            "total_weight": choice.total_weight,
            "largest": [[name, weight] for name, weight in choice.largest],
        }
    path.write_text(tomli_w.dumps(table), encoding="utf-8", newline="\n")


def holdings_inputs(folder: Path, choices: Mapping[str, HoldingsChoice]) -> HoldingsInputs:
    """Return what a report config needs for the saved ``choices``.

    The mapping of each layout is copied next to the files, so that a later version of the
    program does not change how an existing report reads them. The weights and the sectors are
    described with the issuer's own words.
    """
    base = Path(folder)
    layouts = {layout.key: layout for layout in holdings_layouts()}
    files, mappings, tables = {}, {}, []
    for isin, choice in sorted(choices.items()):
        layout = layouts[choice.layout]
        files[isin] = base / choice.file
        mappings[isin] = _store(
            base / HOLDINGS_FOLDER, f"{layout.key}.toml", layout.text.encode("utf-8")
        )
        columns = layout.mapping.columns
        sectors = f"as reported by {layout.issuer}" if "sector" in columns else "none"
        tables.append(
            f"{isin} = {{ as_of = {choice.as_of.isoformat()}, "
            f"weight_basis = {json.dumps(columns['weight'], ensure_ascii=False)}, "
            f"sector_taxonomy = {json.dumps(sectors, ensure_ascii=False)}, "
            f'describes = "{choice.describes.value}" }}'
        )
    return HoldingsInputs(files, mappings, "{ " + ", ".join(tables) + " }")

"""What *Explain the results* needs for a portfolio of the workspace (design note 22.19b, F).

The app's button in My funds writes an ``explain_portfolio`` config from a saved portfolio
folder. The reference is the folder's benchmark. A question is written only when it can be asked:
the second and the third need a benchmark, the second also the funds' blocks. The settings are the
shipped example's, written where the owner sees and can change them, and the files are the
workspace's newest of each source. Nothing is computed here, and nothing is downloaded.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from qrlab.blocks import CATALOGUE
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.ecb import FX_DATASET
from qrlab.data.errors import DataNotFoundError
from qrlab.data.store import RawStore
from qrlab.experiments.benchmark_files import read_benchmark
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds._portfolio_blocks import held_classes, read_block_mapping
from qrlab.experiments.kinds.explain_portfolio import market_inputs
from qrlab.experiments.portfolios import BLOCKS_FILE, NATIVE_COLUMNS, Rows, read_portfolio
from qrlab.experiments.price_files import MAX_PRICE_AGE_DAYS, MAX_PRICE_GAP_DAYS
from qrlab.experiments.starting_values import turned_on
from qrlab.instruments import instrument_from_fields

__all__ = ["RATES", "ExplainInputs", "explain_inputs", "needs_rates", "newest_rates"]

RATES = FX_DATASET
"""The dataset of the exchange rates, as :func:`explain_inputs` names it when it is missing."""
_KIND = "explain_portfolio"
_WINDOW = 36  # months of a moving window
_CURRENCY_COLUMNS = tuple(name for name in NATIVE_COLUMNS if name.endswith("_currency"))


@dataclass(frozen=True)
class ExplainInputs:
    """What the config of a portfolio's explanation needs.

    ``parameters`` are TOML values by name, ``market_data`` the newest stored file of each source
    by its input's name, ``fx`` the exchange rates when something is in another currency, ``seed``
    the seed when the third question is asked. ``missing`` are the datasets the workspace has not
    stored, and ``questions`` the ones asked.
    """

    parameters: Mapping[str, str]
    market_data: Mapping[str, Path]
    fx: Path | None
    seed: int | None
    missing: tuple[str, ...]
    questions: tuple[str, ...]


def _inline(value: object) -> str:
    """Return a value as TOML on one line."""
    if isinstance(value, Mapping):
        inside = ", ".join(f"{k} = {_inline(v)}" for k, v in value.items())
        return f"{{ {inside} }}" if inside else "{}"
    if isinstance(value, list | tuple):
        return f"[{', '.join(_inline(v) for v in value)}]"
    return json.dumps(value, ensure_ascii=False)


def _cash_block(currency: str) -> str:
    """Return the monthly cash block of a currency."""
    for name, item in CATALOGUE.items():
        monthly = item.frequency is Frequency.MONTHLY
        if item.asset_class == "cash" and item.currency == currency and monthly:
            return name
    raise ValidationError(f"no cash block is in {currency}: choose another currency")


def needs_rates(transactions: Rows, instruments: Rows, currency: str) -> bool:
    """Whether a fund traded or an amount is in another currency than the analysis."""
    traded = {row["isin"] for row in transactions if row["isin"]}
    used = {fund["currency"] for fund in instruments if fund["isin"] in traded}
    used |= {row[column] for row in transactions for column in _CURRENCY_COLUMNS}
    return bool(used - {"", currency})


def newest_rates(workspace: Path) -> Path | None:
    """Return the newest stored file of the exchange rates, ``None`` without one."""
    return _newest(RawStore(Path(workspace) / "data"), FX_DATASET)


def explain_inputs(folder: Path, workspace: Path, *, currency: str) -> ExplainInputs:
    """Return the settings and the files to explain the portfolio saved in ``folder``.

    Parameters
    ----------
    folder
        The portfolio's folder, with its transactions and instruments, and the blocks and the
        benchmark when there are any.
    workspace
        The workspace whose stored files are used.
    currency
        The currency of the analysis.

    Raises
    ------
    ValidationError
        For a currency without a cash block, or a file of the folder that cannot be read.
    """
    folder = Path(folder)
    transactions, rows = read_portfolio(folder)
    path = folder / BLOCKS_FILE
    mapping = read_block_mapping(path) if path.is_file() else None
    benchmark = read_benchmark(folder)
    asked = ["factors"]
    parameters: dict[str, object] = {
        "transactions_format": "native",
        "base_currency": currency,
        "flow_timing": "start",
        "max_price_age_days": MAX_PRICE_AGE_DAYS,
        "max_price_gap_days": MAX_PRICE_GAP_DAYS,
        "confidence": 0.95,
        "risk_free": _cash_block(currency),
        "factors": {**_starting("factors"), "window": _WINDOW},
    }
    if benchmark.weights:
        weights = {k: float(v.replace(",", ".")) / 100 for k, v in benchmark.weights.items()}
        parameters["reference"] = {"rebalancing": benchmark.rebalancing, "weights": weights}
        if mapping is not None:
            parameters["attribution"] = {}
            asked.append("attribution")
        parameters["difference"] = _starting("difference")
        asked.append("difference")
    instruments = {i.isin.code: i for i in map(instrument_from_fields, rows)}
    traded = {row["isin"] for row in transactions if row["isin"]}
    funds: list[str] = list(ff.default_blocks(held_classes(traded, instruments, mapping), currency))
    if mapping is not None and "attribution" in parameters:
        for shares in (*mapping.funds.values(), *mapping.cash.values()):
            funds += shares
    store = RawStore(Path(workspace) / "data")
    of = {**b.INPUTS, **ff.INPUTS}
    found: dict[str, Path] = {}
    missing: list[str] = []
    for name in market_inputs(parameters, funds):
        file = _newest(store, of[name])
        if file is None:
            missing.append(of[name])
        else:
            found[name] = file
    fx = None
    if needs_rates(transactions, rows, currency):
        parameters["fx_max_age_days"] = MAX_PRICE_AGE_DAYS
        fx = newest_rates(workspace)
        if fx is None and FX_DATASET not in missing:
            missing.append(FX_DATASET)
    return ExplainInputs(
        parameters={name: _inline(value) for name, value in parameters.items()},
        market_data=found,
        fx=fx,
        seed=1 if "difference" in asked else None,
        missing=tuple(missing),
        questions=tuple(asked),
    )


def _starting(question: str) -> dict[str, object]:
    """Return what a form writes when it turns a question on."""
    value = turned_on(_KIND, ("parameters", question))["parameters", question]
    assert isinstance(value, dict)  # TURNED_ON holds tables here
    return value


def _newest(store: RawStore, dataset: str) -> Path | None:
    """Return the newest stored file of a dataset, from the source the analyses read it from."""
    try:
        return store.latest(b.source_of(dataset), dataset).path
    except DataNotFoundError:
        return None

"""Guided inputs: each kind's few questions, and its data from the raw store (14.6b, step R4).

The full form of a config (design 12.1b) shows every key of a kind's schema. Most analyses are
decided by a handful of them: the blocks and their weights, the horizon, the saving, the goal.
This module declares, per kind, those **questions**: a path into ``[parameters]``, a label in
plain words in Italian and English, a one-line help, and how it is asked:

- ``FIELD``: the full form's own widget for that key, under the plain label;
- ``PERCENT``: a fraction typed as a percentage (``26`` for ``0.26``);
- ``BLOCKS``: building blocks picked from the catalogue by name;
- ``WEIGHTS``: one weight per chosen block, typed as percentages, with their sum shown;
- ``CANDIDATES``: named allocations, each a weight per block.

Nothing here fills a value in: a question only points at a key the config already has or
the user types. The kinds' schemas stay the single description of what a config may hold;
:func:`field_at` resolves a question's path in it, and the tests check every question.

:func:`stored_inputs` answers the other half of a guided form: which of the workspace's stored
files an analysis on building blocks reads, and which datasets are missing. The Portfolio Lab's
projects use the same function, so a project and a single analysis read the same files.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from qrlab.blocks import CATALOGUE, Hedge, needed_datasets
from qrlab.core.errors import ValidationError
from qrlab.data import jkp
from qrlab.data.errors import DataNotFoundError
from qrlab.data.store import RawStore
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _economy_files as ef
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds import _swaps as sw
from qrlab.experiments.kinds import factor_premia as fp
from qrlab.experiments.schema import Field, FieldKind, KindSchema

__all__ = [
    "BLOCK_KINDS",
    "GUIDED",
    "BlockFact",
    "Control",
    "Question",
    "StoredInputs",
    "block_facts",
    "block_names",
    "blocks_reading",
    "field_at",
    "questions",
    "stored_inputs",
    "workspace_inputs",
]


class Control(Enum):
    """How a question is asked."""

    FIELD = "field"
    PERCENT = "percent"
    BLOCKS = "blocks"
    WEIGHTS = "weights"
    CANDIDATES = "candidates"


@dataclass(frozen=True)
class Question:
    """One question of a guided form: a key of ``[parameters]`` in plain words."""

    path: tuple[str, ...]
    control: Control
    en: str
    it: str
    help_en: str = ""
    help_it: str = ""

    def text(self, language: str) -> str:
        """Return the label in ``language`` (``it`` or ``en``)."""
        return self.it if language == "it" else self.en

    def help(self, language: str) -> str:
        """Return the one-line help in ``language``; empty when the label says enough."""
        return self.help_it if language == "it" else self.help_en


def _q(
    path: str, control: Control, en: str, it: str, help_en: str = "", help_it: str = ""
) -> Question:
    return Question(tuple(path.split(".")), control, en, it, help_en, help_it)


F, PCT = Control.FIELD, Control.PERCENT

_BLOCKS = _q(
    "blocks",
    Control.BLOCKS,
    "Building blocks",
    "Mattoni",
    "The asset classes to use, from the catalogue.",
    "Le classi di attivo da usare, dal catalogo.",
)
_WEIGHTS = _q(
    "weights",
    Control.WEIGHTS,
    "Weights",
    "Pesi",
    "The share of each block; together 100 %.",
    "La quota di ogni mattone; insieme 100 %.",
)
_CANDIDATES = _q(
    "candidates",
    Control.CANDIDATES,
    "Portfolios to compare",
    "Portafogli da confrontare",
    "Each a name and a weight per block; each adds up to 100 %.",
    "Ognuno un nome e un peso per mattone; ognuno somma a 100 %.",
)
_CURRENCY = _q(
    "currency",
    F,
    "Currency",
    "Valuta",
    "The currency of the results; native keeps each block's own.",
    "La valuta dei risultati; native tiene quella di ogni mattone.",
)
_REAL = _q(
    "real",
    F,
    "After inflation",
    "Al netto dell'inflazione",
    "true: returns in today's money.",
    "true: rendimenti a prezzi di oggi.",
)
_TAX = _q("capital_gains_tax", PCT, "Tax on capital gains", "Tassa sulle plusvalenze")


GUIDED: Mapping[str, tuple[Question, ...]] = {
    "asset_history": (
        _BLOCKS,
        _CURRENCY,
        _REAL,
        _q(
            "start",
            F,
            "From",
            "Dal",
            "Empty: as far back as the data go.",
            "Vuoto: fin dove arrivano i dati.",
        ),
        _q(
            "end",
            F,
            "To",
            "Al",
            "Empty: up to the latest data.",
            "Vuoto: fino ai dati più recenti.",
        ),
    ),
    "history_lab": (
        _BLOCKS,
        _WEIGHTS,
        _CURRENCY,
        _REAL,
        _q("initial_value", F, "Starting amount", "Capitale iniziale"),
        _q(
            "plan",
            F,
            "Saving or withdrawing every year",
            "Versamenti o prelievi ogni anno",
            "A negative amount is a withdrawal.",
            "Un importo negativo è un prelievo.",
        ),
        _q("policy", F, "Rebalancing", "Ribilanciamento"),
        _q(
            "costs.proportional",
            PCT,
            "Trading costs",
            "Costi di negoziazione",
            "A share of every amount traded.",
            "Una quota di ogni importo scambiato.",
        ),
        _TAX,
    ),
    "future_lab": (
        _BLOCKS,
        _CANDIDATES,
        _CURRENCY,
        _q("plan.initial_wealth", F, "Starting amount", "Capitale iniziale"),
        _q(
            "flows",
            F,
            "Monthly saving and withdrawals",
            "Versamenti e prelievi mensili",
            "first and last are months from the start (0 is the first).",
            "first e last sono mesi dall'inizio (0 è il primo).",
        ),
        _q("plan.horizon_years", F, "Horizon (years)", "Orizzonte (anni)"),
        _q("goal_real", F, "Goal, in today's money", "Obiettivo, a prezzi di oggi"),
        _q("plan.annual_cost", PCT, "Fund costs a year", "Costi dei fondi all'anno"),
        _q("plan.capital_gains_tax", PCT, "Tax on capital gains", "Tassa sulle plusvalenze"),
        _q("plan.wealth_tax", PCT, "Stamp duty a year", "Imposta di bollo all'anno"),
        _q(
            "assumptions",
            F,
            "What the future is assumed to be like",
            "Come si assume che sia il futuro",
            "From a window of history (estimated) or typed in (typed).",
            "Da una finestra di storia (estimated) o scritto a mano (typed).",
        ),
        _q("paths", F, "Simulated futures", "Futuri simulati"),
    ),
    "model_check": (
        _BLOCKS,
        _WEIGHTS,
        _CURRENCY,
        _REAL,
        _q(
            "window_years",
            F,
            "Years of history each forecast learns from",
            "Anni di storia da cui impara ogni previsione",
        ),
        _q("horizons_years", F, "Horizons checked (years)", "Orizzonti controllati (anni)"),
        _q("paths", F, "Simulated futures per forecast", "Futuri simulati per previsione"),
    ),
    "model_check_panel": (
        _q("countries", F, "Countries whose history is used", "Paesi di cui si usa la storia"),
        _WEIGHTS,
        _REAL,
        _q(
            "window_years",
            F,
            "Years of history each forecast learns from",
            "Anni di storia da cui impara ogni previsione",
        ),
        _q("compare", F, "The two methods to compare", "I due metodi da confrontare"),
    ),
    "construction_lab": (
        _BLOCKS,
        _CURRENCY,
        _REAL,
        _q("window_start", F, "History from", "Storia dal"),
        _q("window_end", F, "History to", "Storia al"),
        _q("methods", F, "Methods", "Metodi"),
        _q(
            "candidates",
            Control.CANDIDATES,
            "Your portfolios, for comparison",
            "I tuoi portafogli, per confronto",
        ),
        _q(
            "es_confidence",
            PCT,
            "Confidence of the expected shortfall",
            "Confidenza dell'expected shortfall",
        ),
    ),
    "explain_lab": (
        _BLOCKS,
        _CANDIDATES,
        _q(
            "reference",
            Control.WEIGHTS,
            "Compared with",
            "Confrontati con",
            "The reference's share of each block; together 100 %.",
            "La quota di ogni mattone nel riferimento; insieme 100 %.",
        ),
        _CURRENCY,
        _q("policy", F, "Rebalancing", "Ribilanciamento"),
        _q("factors", F, "What do they depend on?", "Da cosa dipendono?"),
        _q(
            "attribution",
            F,
            "Why did they do better or worse?",
            "Perché sono andati meglio o peggio?",
        ),
        _q("difference", F, "Is the difference luck?", "La differenza è fortuna?"),
    ),
    "economy": (
        _q("series", F, "What to look at", "Cosa guardare"),
        _q("start", F, "From", "Dal"),
        _BLOCKS,
        _WEIGHTS,
        _CURRENCY,
        _q("falls", F, "Falls to mark", "Cadute da segnare"),
    ),
    "factor_premia": (
        _q("areas", F, "Countries and regions", "Paesi e regioni"),
        _q("factors", F, "Factors", "Fattori"),
        _q("split", F, "Compare before and from this month", "Confronta prima e da questo mese"),
    ),
    "shock_lab": (
        _BLOCKS,
        _CANDIDATES,
        _CURRENCY,
        _q("value", F, "Value of the portfolio", "Valore del portafoglio"),
        _q(
            "shocks",
            F,
            "Shocks",
            "Shock",
            "equity and inflation as fractions, rates_bp in basis points.",
            "equity e inflation come frazioni, rates_bp in punti base.",
        ),
    ),
    "option_pricing": (
        _q("model", F, "Model", "Modello"),
        _q("spot", F, "Price of the underlying", "Prezzo del sottostante"),
        _q("volatility", PCT, "Volatility a year", "Volatilità annua"),
        _q("valuation_date", F, "Date of the values", "Data dei valori"),
        _q("contracts", F, "Options to value", "Opzioni da valutare"),
    ),
    "fama_macbeth": (
        _q("test_assets", F, "Test portfolios", "Portafogli di prova"),
        _q("model", F, "Factor model", "Modello a fattori"),
        _q("weighting", F, "Value or equal weights", "Pesi per capitalizzazione o uguali"),
        _q("start", F, "From", "Dal"),
        _q("end", F, "To", "Al"),
        _q(
            "intercept",
            F,
            "With a zero-beta rate",
            "Con un tasso a beta zero",
            "true: each month's regression has an intercept.",
            "true: la regressione di ogni mese ha un'intercetta.",
        ),
        _q(
            "hac_lags",
            F,
            "Newey-West lags",
            "Ritardi di Newey-West",
            "0: the classic Fama-MacBeth errors.",
            "0: gli errori Fama-MacBeth classici.",
        ),
    ),
    "fama_macbeth_characteristics": (
        _q("test_assets", F, "Test portfolios", "Portafogli di prova"),
        _q("characteristics", F, "Characteristics", "Caratteristiche"),
        _q(
            "lag",
            F,
            "Months the characteristic comes first",
            "Mesi di anticipo della caratteristica",
            "1: each return is explained by the size of the month before.",
            "1: ogni rendimento è spiegato dalla dimensione del mese prima.",
        ),
        _q("weighting", F, "Value or equal weights", "Pesi per capitalizzazione o uguali"),
        _q("start", F, "From", "Dal"),
        _q("end", F, "To", "Al"),
        _q(
            "min_assets",
            F,
            "Fewest portfolios in a month",
            "Minimo di portafogli in un mese",
            "Months with fewer are left out and listed.",
            "I mesi con meno portafogli sono esclusi ed elencati.",
        ),
        _q("intercept", F, "With an intercept", "Con un'intercetta"),
        _q("hac_lags", F, "Newey-West lags", "Ritardi di Newey-West"),
    ),
    "vol_surface": (
        _q("valuation_date", F, "Date of the quotes", "Data delle quotazioni"),
        _q("spot", F, "Price of the underlying", "Prezzo del sottostante"),
        _q("quotes", F, "Quotes: synthetic or a file", "Quotazioni: sintetiche o da file"),
        _q("fit", F, "Fit: SVI per expiry or SSVI", "Adattamento: SVI per scadenza o SSVI"),
        _q("contracts", F, "Options to value", "Opzioni da valutare"),
        _q(
            "stochastic_local",
            F,
            "Between local volatility and Heston",
            "Tra volatilità locale e Heston",
        ),
    ),
    "hedging_lab": (
        _q("implied_volatility", PCT, "Volatility of the premium", "Volatilità del premio"),
        _q("hedge_volatilities", F, "Volatilities of the hedge", "Volatilità della copertura"),
        _q("rebalance_every", F, "Days between rebalancing", "Giorni tra i ribilanciamenti"),
        _q("proportional_cost", PCT, "Trading cost of each trade", "Costo di ogni operazione"),
        _q("compare", F, "Other ways to hedge", "Altri modi di coprire"),
        _q("world", F, "How the spot moves", "Come si muove lo spot"),
    ),
    "projection": (
        _q("plan.initial_wealth", F, "Starting amount", "Capitale iniziale"),
        _q("plan.currency", F, "Currency", "Valuta"),
        _q("flows", F, "Saving and withdrawals", "Versamenti e prelievi"),
        _q("periods", F, "Periods simulated", "Periodi simulati"),
        _q("goal_real", F, "Goal, in today's money", "Obiettivo, a prezzi di oggi"),
        _q("plan.annual_cost", PCT, "Costs a year", "Costi all'anno"),
        _q("plan.inflation", PCT, "Inflation a year", "Inflazione all'anno"),
        _q("paths", F, "Simulated futures", "Futuri simulati"),
    ),
    "risk_report": (
        _q(
            "weights",
            F,
            "Weight of each asset",
            "Peso di ogni attivo",
            "As fractions: 0.4 is 40 %.",
            "Come frazioni: 0,4 è il 40 %.",
        ),
        _q("confidence", PCT, "Confidence of VaR and ES", "Confidenza di VaR ed ES"),
        _q("covariance", F, "Covariance estimate", "Stima della covarianza"),
        _q("backtest", F, "VaR backtest", "Verifica del VaR"),
    ),
    "optimisation": (
        _q("method", F, "Method", "Metodo"),
        _q("bounds", F, "Limits on each weight", "Limiti di ogni peso"),
        _q("covariance", F, "Covariance estimate", "Stima della covarianza"),
    ),
    "backtest": (
        _q("strategy", F, "Strategy", "Strategia"),
        _q("policy", F, "Rebalancing", "Ribilanciamento"),
        _q("initial_value", F, "Starting amount", "Capitale iniziale"),
        _q("costs.proportional", PCT, "Trading costs", "Costi di negoziazione"),
        _TAX,
        _q(
            "execution_lag",
            F,
            "Periods between signal and trade",
            "Periodi tra segnale e operazione",
        ),
    ),
    "scenario_analysis": (
        _q("as_of", F, "Holdings as of", "Posizioni al"),
        _q("value", F, "Value of the portfolio", "Valore del portafoglio"),
        _q("currency", F, "Currency", "Valuta"),
    ),
    "explain_portfolio": (
        _q("base_currency", F, "Currency", "Valuta"),
        _q("reference", F, "Compared with", "Confrontato con"),
        _q("factors", F, "What does it depend on?", "Da cosa dipende?"),
        _q("attribution", F, "Why did it do better or worse?", "Perché è andato meglio o peggio?"),
        _q("difference", F, "Is the difference luck?", "La differenza è fortuna?"),
    ),
    "portfolio_report": (
        _q("title", F, "Title of the report", "Titolo del report"),
        _q("base_currency", F, "Currency of the report", "Valuta del report"),
        _q("language", F, "Language of the report", "Lingua del report"),
        _q(
            "target_weights",
            F,
            "Target weights",
            "Pesi obiettivo",
            "As fractions: 0.4 is 40 %.",
            "Come frazioni: 0,4 è il 40 %.",
        ),
    ),
}
"""Kind -> its questions; the four studies have none and open in the full form."""


@dataclass(frozen=True)
class BlockFact:
    """A catalogue block as a picker shows it (design note 14.6b, R7)."""

    id: str
    name_en: str
    name_it: str
    asset_class: str
    currency: str
    first_month: str

    def name(self, language: str) -> str:
        """Return the block's name in ``language``."""
        return self.name_it if language == "it" else self.name_en


def block_facts() -> list[BlockFact]:
    """Return every catalogue block with its name, class, currency and first month, in order."""
    return [
        BlockFact(k, v.name_en, v.name_it, v.asset_class, v.currency, v.first_month)
        for k, v in CATALOGUE.items()
    ]


def blocks_reading(dataset: str) -> tuple[BlockFact, ...]:
    """Return the catalogue blocks whose history is built from a stored dataset, in order."""
    return tuple(f for f in block_facts() if dataset in CATALOGUE[f.id].datasets)


def block_names(language: str) -> list[tuple[str, str]]:
    """Return every catalogue block as (id, name in ``language``), in catalogue order."""
    return [(k, v.name_it if language == "it" else v.name_en) for k, v in CATALOGUE.items()]


def questions(kind: str) -> tuple[Question, ...]:
    """Return a kind's questions; empty for a kind asked only in the full form."""
    return GUIDED.get(kind, ())


def field_at(schema: KindSchema, path: tuple[str, ...]) -> Field:
    """Return the schema field a question's path points at (through tables only).

    Raises
    ------
    ValidationError
        When the path names no field, or passes through something other than a table.
    """
    fields: tuple[Field, ...] = schema.parameters
    found: Field | None = None
    for step in path:
        match = next((f for f in fields if f.key == step), None)
        if match is None:
            raise ValidationError(f"no field {'.'.join(path)}")
        found = match
        fields = match.fields if match.kind is FieldKind.TABLE else ()
    assert found is not None  # a path has at least one step
    return found


# ---------------------------------------------------------------------------- the data
BLOCK_KINDS = frozenset(
    {
        "asset_history",
        "backtest_lab",
        "construction_lab",
        "economy",
        "explain_lab",
        "factor_premia",
        "future_lab",
        "history_lab",
        "model_check",
        "model_check_panel",
        "shock_lab",
    }
)
"""Kinds that read datasets of the raw store: their building blocks' (the shock lab only with
``[parameters.history]``, since 16.5), or an indicator's and a factor's (22.22)."""


@dataclass(frozen=True)
class StoredInputs:
    """The workspace's newest stored file for each dataset an analysis needs."""

    found: Mapping[str, Path] = field(default_factory=dict)  # input name -> stored file
    missing: tuple[str, ...] = ()  # datasets not in the store
    problem: str = ""  # why the needs could not be told (e.g. an unknown block)


def stored_inputs(kind: str, parameters: Mapping[str, object], store: RawStore) -> StoredInputs:
    """Return the stored files an analysis on building blocks reads, and what is missing.

    The needs follow the kind's own rules: the blocks' datasets, the FX rates when a block is in
    another currency, the currency's price index for real results (always, for the future lab).
    A future lab with typed assumptions reads no data, nor does a shock lab without a history
    window (it reads them in nominal terms); kinds not on building blocks read none here. A
    history lab sleeve priced at the euro cash rate (17.7b) reads the euro cash block's data,
    EONIA and €STR, even when the block is not among the blocks (design note 17.7c); a table the
    kind would refuse adds nothing here, and the kind says what is wrong. A hedged block reads
    the cash blocks of both currencies, and a shock lab's swaps their curve's files (EIOPA's
    with the ECB's, for the check), even without a history window (design note 22.8). The
    explain lab reads the cash and factor blocks too, and Kenneth French's files (22.19).
    """
    if kind not in BLOCK_KINDS:
        return StoredInputs()
    if kind == "factor_premia":
        return _factor_premia(parameters, store)
    if kind == "economy":
        return _economy(parameters, store)
    curves = sw.loose_datasets(parameters.get(sw.KEY)) if kind == "shock_lab" else []
    if kind == "shock_lab" and "history" not in parameters:
        return _found({}, curves, store)
    real = parameters.get("real", False)
    if kind == "future_lab":
        assumptions = parameters.get("assumptions")
        if isinstance(assumptions, Mapping) and assumptions.get("method") == "typed":
            return StoredInputs()
        real = True  # the future lab always needs inflation for its real results
    blocks = parameters.get("blocks")
    currency = parameters.get("currency")
    if not isinstance(blocks, list) or not all(isinstance(x, str) for x in blocks):
        return StoredInputs(problem="blocks must be a list of block names")
    if not isinstance(currency, str):
        return StoredInputs(problem="currency must be given")
    hedged = _hedged(parameters.get("hedging"), blocks) if kind != "shock_lab" else {}
    try:
        datasets = needed_datasets(
            blocks,
            currency=currency,
            real=real is True,
            hedged=hedged,
            euro_before_1999=str(parameters.get("euro_before_1999", "none")),
        )
    except ValidationError as exc:
        return StoredInputs(problem=str(exc))
    files: tuple[str, ...] = ()
    if kind == "explain_lab":
        try:
            needs = ff.needs(parameters)
        except ValidationError as exc:  # a factor or cash block typed by hand
            return StoredInputs(problem=str(exc))
        datasets, files = sorted({*datasets, *needs.datasets}), needs.files
    if kind == "history_lab" and _cash_rate(parameters.get("protection")):
        cash = needed_datasets((_CASH_BLOCK,), currency="EUR", real=False)
        datasets = sorted({*datasets, *cash})
    found: dict[str, Path] = {}
    missing = []
    for dataset in datasets:
        try:  # the blocks' loaders accept a file only under its own source
            found[b.INPUT_OF[dataset]] = store.latest(b.source_of(dataset), dataset).path
        except DataNotFoundError:
            missing.append(dataset)
    for dataset in files:
        try:
            found[ff.INPUT_OF[dataset]] = store.latest(b.source_of(dataset), dataset).path
        except DataNotFoundError:
            missing.append(dataset)
    if curves:
        more = _found(found, curves, store)
        return StoredInputs(more.found, tuple(sorted({*missing, *more.missing})))
    return StoredInputs(found, tuple(missing))


def _names(value: object, known: Iterable[str]) -> tuple[str, ...]:
    """Return the names of a list as typed that are known; the kind says what is wrong."""
    return tuple(x for x in value if x in set(known)) if isinstance(value, list) else ()


def _factor_premia(parameters: Mapping[str, object], store: RawStore) -> StoredInputs:
    areas = _names(parameters.get("areas"), jkp.JKP_AREAS)
    wanted = fp.datasets_of(areas, _names(parameters.get("factors"), fp.FACTORS))
    return _newest(((name, name) for name in wanted), store)


def _economy(parameters: Mapping[str, object], store: RawStore) -> StoredInputs:
    """Return the indicator's file and, with a portfolio, its blocks'."""
    series = parameters.get("series")
    name = series.get("indicator") if isinstance(series, Mapping) else None
    spec = ef.INDICATORS.get(str(name))
    wanted = [] if spec is None else [(ef.INPUT_OF[spec.dataset], spec.dataset)]
    blocks, currency = parameters.get("blocks"), parameters.get("currency")
    if isinstance(blocks, list) and blocks and isinstance(currency, str):
        euro = str(parameters.get("euro_before_1999", "none"))
        try:
            needed = needed_datasets(
                [str(x) for x in blocks], currency=currency, real=False, euro_before_1999=euro
            )
        except ValidationError as exc:
            return StoredInputs(problem=str(exc))
        wanted += [(b.INPUT_OF[dataset], dataset) for dataset in needed]
    return _newest(wanted, store)


def _newest(wanted: Iterable[tuple[str, str]], store: RawStore) -> StoredInputs:
    """Return the newest stored file of each (input name, dataset), and what is missing."""
    found, missing = {}, []
    for name, dataset in wanted:
        try:
            found[name] = store.latest(b.source_of(dataset), dataset).path
        except DataNotFoundError:
            missing.append(dataset)
    return StoredInputs(found, tuple(missing))


def _found(found: Mapping[str, Path], curves: list[str], store: RawStore) -> StoredInputs:
    """Add the swaps' curve files to ``found`` (design note 22.8)."""
    out = dict(found)
    missing = []
    for dataset in curves:
        try:
            out[sw.input_of(dataset)] = store.latest(sw.source_of(dataset), dataset).path
        except DataNotFoundError:
            missing.append(dataset)
    return StoredInputs(out, tuple(missing))


def _hedged(raw: object, blocks: list[str]) -> dict[str, Hedge]:
    """Return the hedged blocks of a hedging table as typed, for the data they need."""
    if not isinstance(raw, Mapping) or not isinstance(raw.get("blocks"), list):
        return {}
    return {str(n): Hedge(1.0, 0.0) for n in raw["blocks"] if n in blocks}


_CASH_BLOCK = "euro_cash"
"""The block whose return prices a sleeve at the euro cash rate (``rate.source``)."""


def _cash_rate(protection: object) -> bool:
    """Whether some sleeve of a ``protection`` table takes its rate from the euro cash block."""
    if not isinstance(protection, Mapping):
        return False
    for sleeve in protection.values():
        rate = sleeve.get("rate") if isinstance(sleeve, Mapping) else None
        if isinstance(rate, Mapping) and rate.get("source") == _CASH_BLOCK:
            return True
    return False


def workspace_inputs(kind: str, parameters: Mapping[str, object], workspace: Path) -> StoredInputs:
    """Return :func:`stored_inputs` from a workspace's raw store (its ``data`` folder)."""
    return stored_inputs(kind, parameters, RawStore(Path(workspace) / "data"))

"""What the building-block kinds share: inputs, own series, terms and notices (14.1, 14.2).

``asset_history`` and ``history_lab`` read the same source files, accept the same own series
and follow the same rules for currency and real terms; this module holds them once.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from qrlab.blocks import (
    BOND_MATURITIES,
    CATALOGUE,
    MAX_TER,
    NATIVE,
    OWN_ASSET_CLASSES,
    BlockHistory,
    BuildingBlock,
    Splice,
    block,
    block_returns,
    check_own_key,
    check_shares,
    mix_returns,
    needed_datasets,
    own_block,
    price_returns,
    splice,
)
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.data.bundesbank import SOURCE as BUNDESBANK_SOURCE
from qrlab.data.bundesbank import TERMS as BUNDESBANK_TERMS
from qrlab.data.bundesbank import parse_bundesbank_curve
from qrlab.data.ecb import (
    FX_DATASET,
    parse_ecb_fx,
    parse_eonia,
    parse_estr,
    parse_hicp,
    parse_yield_curve,
)
from qrlab.data.ecb import SOURCE as ECB_SOURCE
from qrlab.data.ecb import TERMS as ECB_TERMS
from qrlab.data.jst import DATASET as JST_DATASET
from qrlab.data.jst import SOURCE as JST_SOURCE
from qrlab.data.jst import TERMS as JST_TERMS
from qrlab.data.jst import parse_jst
from qrlab.data.ken_french import SOURCE as KEN_FRENCH_SOURCE
from qrlab.data.ken_french import parse_ken_french
from qrlab.data.provenance import Dataset, Provenance
from qrlab.data.user_csv import PriceType, load_csv_mapping, parse_price_csv
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import choice, local_provenance, number, text
from qrlab.experiments.kinds._studies import ken_french_provenance, raw_provenance
from qrlab.experiments.registry import RunContext
from qrlab.experiments.schema import Field, FieldKind, Help, InputSpec
from qrlab.lab import check_weights

__all__ = [
    "GROUPS",
    "INPUTS",
    "INPUT_OF",
    "MAX_CANDIDATES",
    "Own",
    "against_datasets",
    "block_notices",
    "check_inputs",
    "check_native",
    "check_terms",
    "input_specs",
    "interpolated_years",
    "load",
    "missing_inputs",
    "own_blocks",
    "parse_candidates",
    "parse_own",
    "source_of",
    "splice_datasets",
    "splice_own",
]

_CURVE = sorted({m for years in BOND_MATURITIES for m in (years - 1, years)})
INPUTS: Mapping[str, str] = {
    "kf_us": "F-F_Research_Data_Factors",
    "kf_developed": "Developed_3_Factors",
    "kf_europe": "Europe_3_Factors",
    "kf_emerging": "Emerging_5_Factors",
    "ecb_fx": FX_DATASET,
    "eonia": "eonia",
    "estr": "estr",
    "hicp": "hicp_euro_area",
    **{f"yc_{years}y": f"yc_aaa_spot_{years}y" for years in _CURVE},
    **{f"bund_{years}y": f"bund_spot_{years}y" for years in _CURVE},
    "jst": JST_DATASET,
}
"""Input name -> source dataset."""
INPUT_OF = {dataset: name for name, dataset in INPUTS.items()}
GROUPS = ("own_series", "own_series_mapping")
MAX_CANDIDATES = 6
"""The most candidate allocations a lab compares."""
_OWN_KEYS = {"column", "name_en", "name_it", "asset_class", "returns"}
_COMPARED_KEYS = {"against", "ter", "hedged_to"}  # asset_history only (15.4a)
_SPLICED_KEYS = {"against", "before"}  # a series continued by its blocks (15.4b)
_HICP_LAG_DAYS = 17  # the HICP's availability is recorded but not used: a history is not a backtest

_NOTICE = (
    "Building blocks are index proxies or models, not funds: no fund costs, taxes or tracking "
    "error are included."
)
_BOND_NOTICE = (
    "Euro government bond blocks are a model: a constant-maturity zero-coupon bond on the ECB "
    "AAA curve, rolled monthly; a zero is more sensitive to rates than a coupon-bond index of "
    "the same maturity."
)
_GERMAN_BOND_NOTICE = (
    "German government bond blocks are a model: a constant-maturity zero-coupon bond on the "
    "Bundesbank's curve of listed Federal securities, rolled from month end to month end, in "
    "Deutsche Mark before 1999; a zero is more sensitive to rates than a coupon-bond index of "
    "the same maturity."
)
_OWN_NOTICE = (
    "Own series are the owner's files, downloaded by hand: qrlab neither checks nor "
    "redistributes them."
)
_AGAINST_NOTICE = (
    "Block difference and block tracking error compare an own series with the blocks it is "
    "mapped to, rebalanced monthly to the stated shares, on nominal returns in the run's "
    "currency over the months both have: they include the fund's tracking of its index and the "
    "index's difference from the blocks (another provider and universe, net or gross dividends, "
    "drifting shares), so they are not a tracking difference."
)
_SPLICE_NOTE = (
    "{key} is the owner's fund from {own_from:%Y-%m} and its blocks ({blocks}) before, to "
    "{blocks_to:%Y-%m}: the blocks' months carry no fund costs and no measured difference."
)
_BUNDESBANK_NOTICE = "Source: Deutsche Bundesbank (German curve)."
_JST_NOTICE = (
    "JST blocks: Jorda-Schularick-Taylor Macrohistory Database, release 6, CC BY-NC-SA 4.0 "
    "(non-commercial; share only under the same licence); cite Jorda, Schularick and Taylor "
    "(2017) and Jorda, Knoll, Kuvshinov, Schularick and Taylor (2019). Annual nominal returns "
    "in each country's currency of the time; real terms use the same country's CPI."
)
_JST_FLAGS = ("eq_tr_interp", "eq_capgain_interp", "eq_dp_interp")


@dataclass(frozen=True)
class Own:
    """One own series as the config states it."""

    key: str
    column: str
    name_en: str
    name_it: str
    asset_class: str
    total: bool
    against: Mapping[str, float] | None = None
    ter: float | None = None
    hedged_to: str | None = None
    before: bool = False

    @property
    def against_text(self) -> str:
        """The blocks and shares as one line, ``developed_equity 0.9 + emerging_equity 0.1``."""
        return " + ".join(f"{k} {v:g}" for k, v in (self.against or {}).items())


def parse_own(
    parameters: Mapping[str, object], *, compared: bool = False, spliced: bool = False
) -> tuple[Own, ...]:
    """Read ``[parameters.own_series.<key>]`` (absent: none).

    With ``compared`` (``asset_history``), an own series may also give ``against`` (its blocks
    and shares), ``ter`` and ``hedged_to`` (15.4a). With ``spliced``, it may give ``before =
    "blocks"`` with ``against``, to be continued backwards by those blocks (15.4b); without
    ``compared``, ``against`` is read only for that, so it needs ``before``.
    """
    if "own_series" not in parameters:
        return ()
    value = parameters["own_series"]
    if not isinstance(value, dict) or not value:
        raise ValidationError("[parameters.own_series] must hold one table per own series")
    out = []
    for key, spec in value.items():
        where = f"[parameters.own_series.{key}]"
        check_own_key(key)
        if not isinstance(spec, dict):
            raise ValidationError(f"{where} must be a table")
        optional = (_COMPARED_KEYS if compared else set()) | (_SPLICED_KEYS if spliced else set())
        require_keys(spec, required=_OWN_KEYS, optional=optional, where=where)
        total = choice(spec, "returns", {"total", "price"}) == "total"
        against, ter, hedged_to = _comparison(spec, where, total)
        before = "before" in spec
        if before:
            choice(spec, "before", {"blocks"})
            if against is None:
                raise ValidationError(
                    f'{where} before = "blocks" continues the series by the blocks of against: '
                    "give against"
                )
        elif against is not None and not compared:
            raise ValidationError(
                f'{where} against continues the series by its blocks here: give before = "blocks"'
            )
        out.append(
            Own(
                key=key,
                column=text(spec, "column"),
                name_en=text(spec, "name_en"),
                name_it=text(spec, "name_it"),
                asset_class=choice(spec, "asset_class", set(OWN_ASSET_CLASSES)),
                total=total,
                against=against,
                ter=ter,
                hedged_to=hedged_to,
                before=before,
            )
        )
    return tuple(out)


def _comparison(
    spec: Mapping[str, object], where: str, total: bool
) -> tuple[dict[str, float] | None, float | None, str | None]:
    """Read and check ``against``, ``ter`` and ``hedged_to`` (design note 15.4)."""
    hedged_to = None
    if "hedged_to" in spec:
        hedged_to = text(spec, "hedged_to")
        if len(hedged_to) != 3 or not hedged_to.isalpha() or not hedged_to.isupper():
            raise ValidationError(f"{where} hedged_to must be a currency code like EUR")
    if "against" not in spec:
        if "ter" in spec:
            raise ValidationError(f"{where} ter is shown beside the comparison: give against")
        return None, None, hedged_to
    against = check_shares(spec["against"], f"{where} against")
    if not total:
        raise ValidationError(
            f'{where} against needs returns = "total": price returns leave the dividends out, '
            "and they would read as a difference"
        )
    if hedged_to is not None:
        raise ValidationError(
            f"{where} is hedged to {hedged_to} and the blocks are not: the hedge would read as "
            "a difference, so it is not compared with them"
        )
    ter = None
    if "ter" in spec:
        ter = number(spec, "ter")
        if not 0.0 <= ter < MAX_TER:
            raise ValidationError(
                f"{where} ter must be a fraction a year in [0, {MAX_TER}), got {ter}"
            )
    return against, ter, hedged_to


def parse_candidates(value: object, names: list[str]) -> dict[str, dict[str, float]]:
    """Read ``candidates``: up to six tables ``name = { block = weight }`` adding up to 1."""
    if not isinstance(value, dict) or not value:
        raise ValidationError("candidates must be a table: name = { block = weight }")
    if len(value) > MAX_CANDIDATES:
        raise ValidationError(f"at most {MAX_CANDIDATES} candidates, got {len(value)}")
    out = {}
    for name, weights in value.items():
        if not isinstance(weights, dict) or not weights:
            raise ValidationError(f"candidate {name}: weights must be a table block = weight")
        values = {str(k): number(weights, k) for k in weights}
        try:  # every weight's block must be chosen; the candidate's blocks are those it names
            check_weights(values, [n for n in names if n in values])
        except ValidationError as exc:
            raise ValidationError(f"candidate {name}: {exc}") from None
        out[str(name)] = values
    return out


def check_terms(
    raw: object, currency: str, real: bool, own: tuple[Own, ...]
) -> list[BuildingBlock]:
    """Check the blocks, the currency and real terms of a config; return the chosen blocks."""
    if not isinstance(raw, list) or not all(isinstance(b, str) for b in raw) or not (raw or own):
        raise ValidationError(
            "blocks must be a list of building blocks, non-empty unless own_series are given"
        )
    for name in raw:
        block(name)
    if len(set(raw)) != len(raw):
        raise ValidationError("blocks: a building block is listed twice")
    if currency != NATIVE and (len(currency) != 3 or not currency.isupper()):
        raise ValidationError(f"currency must be an ISO code or {NATIVE!r}, got {currency!r}")
    chosen = [block(b) for b in raw]
    annual = [b for b in chosen if b.frequency is Frequency.ANNUAL]
    if annual and (len(annual) != len(chosen) or own):
        raise ValidationError("annual JST blocks and monthly blocks cannot share a table")
    if annual and currency != NATIVE:
        raise ValidationError('annual JST blocks stay in their own currency: currency = "native"')
    hicp = [b for b in chosen if b.deflator is None]
    in_euros = currency == "EUR" or (
        currency == NATIVE and all(b.currency == "EUR" for b in hicp) and not own
    )
    if real and not in_euros:
        raise ValidationError('real terms use the euro-area HICP: set currency = "EUR"')
    return chosen


def missing_inputs(
    needed: list[str], given: frozenset[str] | set[str], who: str, kind: str
) -> None:
    """Refuse a run whose ``needed`` datasets have no input among ``given``."""
    missing = sorted(INPUT_OF[d] for d in needed if INPUT_OF[d] not in given)
    if missing:
        raise ValidationError(f"[inputs] for {kind}: {who} need {missing}")


def check_inputs(needed: list[str], given: frozenset[str], own: tuple[Own, ...], kind: str) -> None:
    """Check the inputs the chosen blocks need and that the own series' keys agree.

    An own series' currency is known only from its mapping: whether it needs the FX rates is
    checked when the run reads it.
    """
    missing_inputs(needed, given, "the chosen blocks", kind)

    def keys(group: str) -> set[str]:
        return {n.split(".", 1)[1] for n in given if n.startswith(f"{group}.")}

    files, mappings = keys("own_series"), keys("own_series_mapping")
    specs = {o.key for o in own}
    if not files == mappings == specs:
        raise ValidationError(
            "own_series, own_series_mapping and [parameters.own_series] need the same keys: "
            f"got {[sorted(files), sorted(mappings), sorted(specs)]}"
        )


def _parser(dataset: str) -> Callable[[bytes, Provenance], Dataset]:
    if dataset in ("F-F_Research_Data_Factors", "Developed_3_Factors", "Europe_3_Factors",
                   "Emerging_5_Factors"):  # fmt: skip
        return lambda content, p: parse_ken_french(content, p, frequency=Frequency.MONTHLY)
    parsers: dict[str, Callable[[bytes, Provenance], Dataset]] = {
        FX_DATASET: parse_ecb_fx,
        "eonia": parse_eonia,
        "estr": parse_estr,
        "hicp_euro_area": lambda c, p: parse_hicp(c, p, publication_lag_days=_HICP_LAG_DAYS),
    }
    return parsers.get(dataset, parse_yield_curve)


def source_of(dataset: str) -> str:
    """Return the source (raw-store folder) of one of the blocks' datasets."""
    if dataset.startswith(("F-F_", "Developed", "Europe", "Emerging")):
        return KEN_FRENCH_SOURCE
    if dataset == JST_DATASET:
        return JST_SOURCE
    if dataset.startswith("bund_spot_"):
        return BUNDESBANK_SOURCE
    return ECB_SOURCE


def load(path: Path, dataset: str) -> Dataset:
    """Read and parse one source file, with its provenance."""
    source = source_of(dataset)
    if source == KEN_FRENCH_SOURCE:
        provenance = ken_french_provenance(path, dataset)
    elif source == JST_SOURCE:
        provenance = raw_provenance(path, source=JST_SOURCE, dataset=dataset, terms=JST_TERMS)
        return parse_jst(path.read_bytes(), provenance)
    elif source == BUNDESBANK_SOURCE:
        provenance = raw_provenance(
            path, source=BUNDESBANK_SOURCE, dataset=dataset, terms=BUNDESBANK_TERMS
        )
        return parse_bundesbank_curve(path.read_bytes(), provenance)
    else:
        provenance = raw_provenance(path, source=ECB_SOURCE, dataset=dataset, terms=ECB_TERMS)
    return _parser(dataset)(path.read_bytes(), provenance)


def own_blocks(context: RunContext, own: tuple[Own, ...]) -> tuple[list[BuildingBlock], list[str]]:
    """Build each own series' block; return them and the notes on cut months."""
    files, mappings = context.group("own_series"), context.group("own_series_mapping")
    blocks, notes = [], []
    for spec in own:
        path = files[spec.key]
        mapping = load_csv_mapping(mappings[spec.key])
        provenance = local_provenance(path, dataset=f"own_series_{spec.key}", source=mapping.source)
        data = parse_price_csv(path.read_bytes(), provenance, mapping)
        if spec.column not in data.dataset.data.columns:
            raise ValidationError(
                f"own series {spec.key}: column {spec.column!r} is not in the mapping's "
                f"{sorted(data.dataset.data.columns)}"
            )
        price_type = data.price_types[spec.column]
        if price_type is PriceType.TOTAL_RETURN and not spec.total:
            raise ValidationError(
                f'own series {spec.key}: the mapping says total return, so returns = "total"'
            )
        prices = data.dataset.data[spec.column].rename(spec.key)
        returns, cut = price_returns(prices)
        if cut:
            notes.append(f"{spec.key}: the file's last month is incomplete and left out.")
        kind = "total" if spec.total else "price"
        method = (
            f"The owner's file {path.name}: month-end {kind} returns of {spec.column} "
            f"({price_type.value} in the mapping)"
        )
        if spec.against:
            method += f"; compared with {spec.against_text}"
        if spec.hedged_to:
            method += f"; hedged to {spec.hedged_to}"
        currency = data.dataset.currency
        assert currency is not None  # a price mapping always declares its currency
        blocks.append(
            own_block(
                spec.key,
                returns,
                name_en=spec.name_en,
                name_it=spec.name_it,
                asset_class=spec.asset_class,
                currency=currency.code,
                method=method,
            )
        )
    return blocks, notes


def check_native(spec: Own, fund: BuildingBlock, currency: str) -> None:
    """Refuse, in native currency, an own series whose blocks are in another currency."""
    if currency != NATIVE:
        return
    others = sorted({block(b).currency for b in spec.against or {}} - {fund.currency})
    if others:
        raise ValidationError(
            f"own series {spec.key} is in {fund.currency} and its blocks in {others}: "
            "compare them in one currency (set currency)"
        )


def against_datasets(own: tuple[Own, ...]) -> list[str]:
    """Return the source datasets of the blocks that continue an own series."""
    names = {
        d for spec in own if spec.before for b in spec.against or {} for d in block(b).datasets
    }
    return sorted(names)


def splice_datasets(own: tuple[Own, ...], blocks: list[BuildingBlock]) -> list[str]:
    """Return what the blocks continuing an own series need, in the series' own currency."""
    names: set[str] = set()
    for spec, fund in zip(own, blocks, strict=True):
        if spec.before:
            names |= set(
                needed_datasets(list(spec.against or {}), currency=fund.currency, real=False)
            )
    return sorted(names)


def splice_own(
    own: tuple[Own, ...],
    blocks: list[BuildingBlock],
    datasets: Mapping[str, Dataset],
    currency: str,
) -> tuple[list[BuildingBlock], dict[str, Splice], list[str]]:
    """Continue each own series with ``before`` by its blocks (design note 15.4, step 15.4b).

    The blocks' mix is built in the series' own currency, nominal, so the continued series is
    then converted and deflated like any own series. Return the blocks to use, the splices by
    key and their notices; a series without ``before`` is returned unchanged.
    """
    out, splices, notes = [], {}, []
    for spec, fund in zip(own, blocks, strict=True):
        if not spec.before:
            out.append(fund)
            continue
        assert spec.against is not None  # parse_own requires it
        check_native(spec, fund, currency)
        history = block_returns([*spec.against], datasets, currency=fund.currency, real=False)
        mix = mix_returns(history.returns, spec.against)
        result = splice(fund.returns(datasets), mix)
        splices[spec.key] = result
        out.append(
            own_block(
                spec.key,
                result.returns,
                name_en=spec.name_en,
                name_it=spec.name_it,
                asset_class=spec.asset_class,
                currency=fund.currency,
                method=f"{fund.method}; continued by its blocks: blocks to "
                f"{result.blocks_to:%Y-%m}, the fund from {result.own_from:%Y-%m}",
            )
        )
        notes.append(
            _SPLICE_NOTE.format(
                key=spec.key,
                own_from=result.own_from,
                blocks=spec.against_text,
                blocks_to=result.blocks_to,
            )
        )
    return out, splices, notes


def interpolated_years(
    history: BlockHistory, datasets: Mapping[str, Dataset]
) -> dict[str, list[int]]:
    """Per JST equity block, the years in the window that JST flags as interpolated."""
    if JST_DATASET not in datasets:
        return {}
    status = datasets[JST_DATASET].status
    assert status is not None  # parse_jst always records it
    window = status.loc[history.returns.index[0] : history.returns.index[-1]]
    out = {}
    for b in history.blocks:
        if b.id.startswith("jst_equity_"):
            iso = b.id.rsplit("_", 1)[1].upper()
            flags = {f"{iso}.{flag}" for flag in _JST_FLAGS}
            out[b.id] = [
                day.year
                for day, text in zip(pd.DatetimeIndex(window.index), window, strict=True)
                if flags & set(str(text).split())
            ]
    return out


def block_notices(
    history: BlockHistory,
    datasets: Mapping[str, Dataset],
    interpolated: Mapping[str, list[int]],
    *,
    own: bool,
    cut_notes: list[str],
    compared: bool = False,
    splice_notes: list[str] | None = None,
) -> list[str]:
    """Return the notices every building-block run carries (the advice line is the caller's)."""
    notice = [_NOTICE]
    if any(b.id.startswith("euro_gov_") for b in history.blocks):
        notice.append(_BOND_NOTICE)
    if any(b.id.startswith("german_gov_") for b in history.blocks):
        notice.extend((_GERMAN_BOND_NOTICE, _BUNDESBANK_NOTICE))
    if JST_DATASET in datasets:
        notice.append(_JST_NOTICE)
        notice.extend(
            f"{name}: years interpolated by JST in the window: {' '.join(map(str, years))}."
            for name, years in interpolated.items()
            if years
        )
    if own:
        notice.append(_OWN_NOTICE)
        notice.extend(cut_notes)
        notice.extend(splice_notes or [])
    if compared:
        notice.append(_AGAINST_NOTICE)
    return notice


def _file(name: str, dataset: str) -> InputSpec:
    return s.file(
        name,
        f"Source file of {dataset}, from the raw store (qrlab fetch) or downloaded by hand.",
        f"File sorgente di {dataset}, dall'archivio dei dati grezzi (qrlab fetch) o scaricato "
        "a mano.",
        required=False,
    )


def input_specs() -> tuple[InputSpec, ...]:
    """Return the source files and the own-series groups, for a kind's schema."""
    return (
        *(_file(name, dataset) for name, dataset in INPUTS.items()),
        s.group(
            "own_series",
            "Your own price files (CSV or xlsx) downloaded by hand, one per key: each becomes "
            "a block.",
            "I tuoi file prezzi (CSV o xlsx) scaricati a mano, uno per chiave: ognuno diventa "
            "un blocco.",
        ),
        s.group(
            "own_series_mapping",
            "The price mapping (TOML) of each own series, with the same keys.",
            "La mappatura dei prezzi (TOML) di ogni serie tua, con le stesse chiavi.",
        ),
    )


BLOCKS_FIELD = s.listing(
    "blocks",
    "The building blocks, in the order of the output columns (may be empty with own series).",
    "I blocchi, nell'ordine delle colonne dei risultati (può essere vuoto con serie tue).",
    s.choice("block", "A building block.", "Un blocco.", tuple(sorted(CATALOGUE))),
    allow_empty=True,
)
CURRENCY_FIELD = Field(
    "currency",
    FieldKind.CURRENCY,
    Help(
        'The currency of the returns (with ECB reference rates), or "native" to keep each block '
        "in its own.",
        'La valuta dei rendimenti (con i cambi di riferimento BCE), o "native" per lasciare ogni '
        "blocco nella sua.",
    ),
    also=(NATIVE,),
)
START_FIELD = s.day(
    "start",
    "Optional first month; absent: the first month all blocks share.",
    "Primo mese facoltativo; se assente, il primo mese comune a tutti i blocchi.",
    required=False,
)
END_FIELD = s.day(
    "end",
    "Optional last month; absent: the last month all blocks share.",
    "Ultimo mese facoltativo; se assente, l'ultimo mese comune a tutti i blocchi.",
    required=False,
)
CANDIDATES_FIELD = s.mapping(
    "candidates",
    "Up to six candidates by name, each a table block = weight adding up to 1.",
    "Fino a sei candidati per nome, ognuno una tabella blocco = peso con somma 1.",
    FieldKind.TEXT,
    s.mapping(
        "weights",
        "The candidate's weight of each block.",
        "Il peso di ogni blocco nel candidato.",
        FieldKind.TEXT,
        s.number("weight", "A block's weight.", "Il peso di un blocco.", unit="fraction"),
    ),
)
_OWN_FIELDS = (
    s.text(
        "column",
        "The instrument column of the mapping to use.",
        "La colonna (strumento) della mappatura da usare.",
    ),
    s.text("name_en", "Name in English.", "Nome in inglese."),
    s.text("name_it", "Name in Italian.", "Nome in italiano."),
    s.choice(
        "asset_class",
        "The asset class it stands for.",
        "La classe di attivo che rappresenta.",
        OWN_ASSET_CLASSES,
    ),
    s.choice(
        "returns",
        '"total" if the prices include reinvested income (an accumulating fund, gold), '
        'else "price".',
        '"total" se i prezzi includono i proventi reinvestiti (un fondo ad '
        'accumulazione, l\'oro), altrimenti "price".',
        ("price", "total"),
    ),
)
_SHARE = s.number(
    "share", "A block's share.", "La quota di un mattone.", minimum=0.0, open_minimum=True,
    maximum=1.0, unit="fraction",
)  # fmt: skip
_BEFORE_FIELD = s.choice(
    "before",
    'Optional, with against: "blocks" continues the series before the fund\'s first month by '
    "those blocks, with no costs; it needs 36 months of the fund's own.",
    'Facoltativo, con against: "blocks" continua la serie prima del primo mese del fondo con '
    "quei mattoni, senza costi; servono 36 mesi del fondo.",
    ("blocks",),
    required=False,
)
_COMPARED_FIELDS = (
    s.mapping(
        "against",
        "Optional: the blocks the fund is mapped to, block = share adding up to 1, to compare "
        "its returns with theirs (block difference and block tracking error).",
        "Facoltativo: i mattoni a cui è mappato il fondo, mattone = quota con somma 1, per "
        "confrontarne i rendimenti (differenza e tracking error rispetto ai mattoni).",
        FieldKind.TEXT,
        _SHARE,
        required=False,
    ),
    s.number(
        "ter",
        "Optional, with against: the fund's TER, a fraction a year, shown beside the difference.",
        "Facoltativo, con against: il TER del fondo, una frazione l'anno, accanto alla "
        "differenza.",
        minimum=0.0, maximum=MAX_TER, open_maximum=True, unit="fraction", required=False,
    ),
    s.currency(
        "hedged_to",
        "Optional: the currency a hedged share class is hedged to; it is then not compared.",
        "Facoltativo: la valuta di copertura di una classe coperta; allora non è confrontata.",
        required=False,
    ),
)  # fmt: skip


def _own_series_field(fields: tuple[Field, ...], en: str, it: str) -> Field:
    return s.mapping(
        "own_series",
        en,
        it,
        FieldKind.TEXT,
        s.table("series", "One own series.", "Una serie tua.", fields),
        required=False,
    )


OWN_SERIES_COMPARED_FIELD = _own_series_field(
    (*_OWN_FIELDS, *_COMPARED_FIELDS, _BEFORE_FIELD),
    "Per own series key: its column, names, asset class, kind of returns and, optionally, "
    "the blocks to compare it with and to continue it by.",
    "Per chiave di serie tua: colonna, nomi, classe di attivo, tipo di rendimenti e, "
    "facoltativi, i mattoni con cui confrontarla e continuarla.",
)
OWN_SERIES_SPLICED_FIELD = _own_series_field(
    (
        *_OWN_FIELDS,
        s.mapping(
            "against",
            "Optional, with before: the blocks the fund is mapped to, block = share adding up "
            "to 1, that continue it before its first month.",
            "Facoltativo, con before: i mattoni a cui è mappato il fondo, mattone = quota con "
            "somma 1, che lo continuano prima del suo primo mese.",
            FieldKind.TEXT,
            _SHARE,
            required=False,
        ),
        _BEFORE_FIELD,
    ),
    "Per own series key: its column, names, asset class, kind of returns and, optionally, "
    "the blocks that continue it before the fund.",
    "Per chiave di serie tua: colonna, nomi, classe di attivo, tipo di rendimenti e, "
    "facoltativi, i mattoni che la continuano prima del fondo.",
)

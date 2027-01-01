"""The answer in a sentence: each kind's result said in words (design note 14.6b, step R9).

A finished run's results page opens with one sentence above the headline numbers, and the
command line prints it after a run. The sentence is a template per kind, in English and
Italian, filled only with values the run already wrote: its scalars, its parameters and the
cells of its tables. Where a template picks a row (the worst shock, the least volatile
candidate) or orders rows (the best chance of the goal first), the value shown is that row's
own cell. Nothing is computed, so the sentence always agrees with the cards and the tables.

Every value goes into the sentence through one writer, which formats it in its unit and
language and keeps it in :attr:`Answer.quotes`; the templates themselves hold no number. The
tests check both rules on every kind.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qrlab.experiments.labels import Unit, cell_words, format_value, is_known_cell
from qrlab.experiments.labels._economy import AREAS, INDICATORS

__all__ = ["ANSWERS", "Answer", "SentenceWriter", "answer", "italian_article"]


@dataclass(frozen=True)
class Answer:
    """One run's result in a sentence, in both languages, and the values it quotes."""

    en: str
    it: str
    quotes: tuple[tuple[object, Unit], ...]  # every value in the sentence, as the run wrote it

    def text(self, language: str) -> str:
        """Return the sentence in ``language``."""
        return self.it if language == "it" else self.en


# ------------------------------------------------------------------------- Italian articles
_ARTICLES = {
    "": ("il", "lo", "l'"),
    "a": ("al", "allo", "all'"),
    "da": ("dal", "dallo", "dall'"),
    "di": ("del", "dello", "dell'"),
    "in": ("nel", "nello", "nell'"),
    "su": ("sul", "sullo", "sull'"),
}


def italian_article(preposition: str, word: str) -> str:
    """Return ``word``, a number as written in Italian, after its article and ``preposition``.

    The article follows how the number is read: *lo* before zero, *l'* before a number read
    from a vowel (*uno*, *otto*, *ottanta*, *undici*, *undicimila*), *il* otherwise, and *il*
    before a negative number (*meno*). ``preposition`` is ``""``, ``"a"``, ``"da"``, ``"di"``,
    ``"in"`` or ``"su"``, joined with the article as Italian writes it (*nel*, *dell'*).

    Raises
    ------
    ValueError
        For any other preposition.
    """
    if preposition not in _ARTICLES:
        raise ValueError(f"unknown preposition {preposition!r}")
    plain, before_zero, before_vowel = _ARTICLES[preposition]
    digits = ""
    for character in word.replace(".", ""):  # the thousands separator
        if not character.isdigit():
            break
        digits += character
    if digits and set(digits) == {"0"}:
        article = before_zero
    elif digits == "1" or digits.startswith("8") or (digits[:2] == "11" and len(digits) in (2, 5)):
        article = before_vowel
    else:
        article = plain
    return f"{article}{word}" if article.endswith("'") else f"{article} {word}"


def _series(items: Sequence[str], language: str) -> str:
    """Join ``a``, ``a and b``, ``a, b and c`` (Italian *e*, and *ed* before an *e*)."""
    if len(items) == 1:
        return items[0]
    last = items[-1]
    word = "and" if language == "en" else ("ed" if last[:1].lower() == "e" else "e")
    return f"{', '.join(items[:-1])} {word} {last}"


# ------------------------------------------------------------------------------ the writer
_Record = Mapping[str, Any]


@dataclass
class SentenceWriter:
    """Writes the run's values in one language and keeps every value it wrote."""

    language: str
    quotes: list[tuple[object, Unit]] = field(default_factory=list)

    def __call__(self, value: object, unit: Unit) -> str:
        """Write ``value`` in its unit and keep it in :attr:`quotes`."""
        self.quotes.append((value, unit))
        text = format_value(value, unit, self.language)
        if unit is Unit.BLOCK and any(mark in text for mark in ",:"):
            # "German government bonds, 10 years" would run into the sentence around it.
            return f"“{text}”" if self.en else f"«{text}»"
        return text

    def words(self, kind: str, column: str, value: object) -> str:
        """Write a recorded text: in Italian its words, set off by quotation marks (22.17).

        The English sentence, which the command line prints too, keeps the text as recorded.
        """
        if self.en or not is_known_cell(kind, "", column, str(value)):
            return self(value, Unit.TEXT)
        self.quotes.append((value, Unit.TEXT))
        return f"«{cell_words(kind, '', column, str(value), self.language)}»"

    def article(self, preposition: str, value: object, unit: Unit) -> str:
        """Write a value after its Italian article (*nel 37,2 %*)."""
        return italian_article(preposition, self(value, unit))

    @property
    def en(self) -> bool:
        """Whether the writer writes English."""
        return self.language == "en"


_Template = Callable[[_Record, Path, SentenceWriter], str | None]


def _scalar(record: _Record, name: str) -> object:
    """Return a scalar's value, or ``None`` when the run has none or it is missing (NaN)."""
    item = record["scalars"].get(name)
    if item is None:
        return None
    value = item["value"]
    return None if isinstance(value, float) and math.isnan(value) else value


def _parameter(record: _Record, name: str) -> object:
    return record.get("config", {}).get("content", {}).get("parameters", {}).get(name)


def _table(record: _Record, folder: Path, table: str, *columns: str) -> pd.DataFrame | None:
    """Return a table the run wrote, or ``None`` without it or without one of ``columns``."""
    if f"{table}.csv" not in record["outputs"]:
        return None
    frame = pd.read_csv(folder / f"{table}.csv", keep_default_na=False, na_values=[""])
    return frame if set(columns) <= set(frame.columns) else None


def _plain(value: object) -> object:
    """Return a cell as a plain Python value (NumPy scalars become floats, ints or text)."""
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def _period(record: _Record, w: SentenceWriter) -> str:
    """Write *from 2015-01 to 2021-12, * (or years), or nothing when the run has no period."""
    for first, last in (("first_month", "last_month"), ("first_year", "last_year")):
        start, end = _scalar(record, first), _scalar(record, last)
        if start is not None and end is not None:
            if w.en:
                return f"from {w(start, Unit.TEXT)} to {w(end, Unit.TEXT)}, "
            return f"{w.article('da', start, Unit.TEXT)} {w.article('a', end, Unit.TEXT)}, "
    return ""


# ------------------------------------------------------------------------------ the kinds
NM = Unit.NAME
P, M, K, N, R, T, B = (Unit.PERCENT, Unit.MONEY, Unit.COUNT, Unit.NUMBER, Unit.RATIO, Unit.TEXT,
                       Unit.BLOCK)  # fmt: skip
PV = Unit.PVALUE


def _future_lab(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    found = []
    for name in record["scalars"]:
        value = _scalar(record, name)
        if name.endswith("_p_goal") and value is not None:
            found.append((name.removesuffix("_p_goal"), float(value)))  # type: ignore[arg-type]
    if not found:
        return None
    found.sort(key=lambda item: (-item[1], item[0]))  # the best chance first
    (first, best), rest = found[0], found[1:]
    if w.en:
        lead = f"{w(first, NM)} reaches the goal in {w(best, P)} of the simulated futures"
        return _series([lead, *(f"{w(c, NM)} in {w(p, P)}" for c, p in rest)], "en") + "."
    lead = f"{w(first, NM)} raggiunge l'obiettivo {w.article('in', best, P)} dei futuri simulati"
    return _series([lead, *(f"{w(c, NM)} {w.article('in', p, P)}" for c, p in rest)], "it") + "."


def _projection(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    p_goal, goal = _scalar(record, "p_goal"), _parameter(record, "goal_real")
    mean, p_depleted = _scalar(record, "terminal_mean_real"), _scalar(record, "p_depleted")
    paths = _parameter(record, "paths")
    if paths is not None:
        lead = (
            f"Across {w(paths, K)} simulated futures, "
            if w.en
            else f"Su {w(paths, K)} futuri simulati, "
        )
    else:
        lead = "In the simulated futures, " if w.en else "Nei futuri simulati, "
    if p_goal is not None and goal is not None:
        if w.en:
            text = f"the goal of {w(goal, M)} in today's money is reached in {w(p_goal, P)}"
        else:
            text = (f"l'obiettivo di {w(goal, M)} a prezzi di oggi è raggiunto "
                    f"{w.article('in', p_goal, P)}")  # fmt: skip
    elif mean is not None:
        if w.en:
            text = f"the mean final wealth is {w(mean, M)} in today's money"
        else:
            text = f"il patrimonio finale medio è di {w(mean, M)} a prezzi di oggi"
    else:
        return None
    if p_depleted is not None:
        if w.en:
            text += f"; the money runs out in {w(p_depleted, P)}"
        else:
            text += f"; il patrimonio si esaurisce {w.article('in', p_depleted, P)}"
    return f"{lead}{text}."


def _history_lab(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    net, fall = _scalar(record, "net_annualised_return"), _scalar(record, "net_max_drawdown")
    if net is None or fall is None:
        return None
    real, money = (
        _scalar(record, "net_real_annualised_return"),
        _scalar(record, "money_weighted_return"),
    )
    out = _period(record, w)
    if w.en:
        out += f"after costs, the portfolio returned {w(net, P)} a year"
        out += " time-weighted" if money is not None else ""
        out += f" ({w(real, P)} after inflation)" if real is not None else ""
        out += f" and {w(money, P)} money-weighted" if money is not None else ""
        out += f"; its largest fall was {w(fall, P)}."
    else:
        out += f"dopo i costi, il portafoglio ha reso {w.article('', net, P)} l'anno"
        out += " ponderato per il tempo" if money is not None else ""
        out += f" ({w(real, P)} al netto dell'inflazione)" if real is not None else ""
        out += f" e {w.article('', money, P)} ponderato per il denaro" if money is not None else ""
        out += f"; la caduta massima è stata {w(fall, P)}."
    depleted = _scalar(record, "depleted_on")
    if depleted is not None:
        if w.en:
            out += f" The money ran out in {w(depleted, T)}."
        else:
            out += f" Il patrimonio si è esaurito {w.article('in', depleted, T)}."
    return out[0].upper() + out[1:]


def _asset_history(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "summary", "block", "annualised_return")
    if frame is None:
        return None
    rows = [
        (_plain(b), _plain(r))
        for b, r in zip(frame["block"], frame["annualised_return"], strict=True)
    ]
    out = _period(record, w)
    if len(rows) == 1:
        ((block, value),) = rows
        if w.en:
            out += f"the annualised return of {w(block, B)} was {w(value, P)}."
        else:
            out += (f"il rendimento annualizzato di {w(block, B)} è stato "
                    f"{w.article('di', value, P)}.")  # fmt: skip
        return out[0].upper() + out[1:]
    top = max(rows, key=lambda row: float(row[1]))  # type: ignore[arg-type]
    bottom = min(rows, key=lambda row: float(row[1]))  # type: ignore[arg-type]
    real = _parameter(record, "real") is True
    if w.en:
        out += "after inflation, " if real else ""
        out += (f"{w(top[0], B)} had the highest annualised return ({w(top[1], P)}) and "
                f"{w(bottom[0], B)} the lowest ({w(bottom[1], P)}).")  # fmt: skip
    else:
        out += "al netto dell'inflazione, " if real else ""
        out += (f"il rendimento annualizzato più alto è stato quello di {w(top[0], B)} "
                f"({w(top[1], P)}), il più basso quello di {w(bottom[0], B)} "
                f"({w(bottom[1], P)}).")  # fmt: skip
    return out[0].upper() + out[1:]


def _model_check(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "coverage", "method", "horizon_years", "band", "observed")
    if frame is None:
        return None
    rows = frame[pd.to_numeric(frame["band"], errors="coerce") == 90]
    if rows.empty:
        return None
    band = _plain(rows["band"].iloc[0])
    held = []
    for _, row in rows.iterrows():
        years = _plain(row["horizon_years"])
        if w.en:
            span = f"{w(years, K)} year{'' if float(years) == 1 else 's'}"  # type: ignore[arg-type]
            held.append(
                f"{w(_plain(row['observed']), P)} with {w(_plain(row['method']), T)} ({span})"
            )
        else:
            span = f"{w(years, K)} ann{'o' if float(years) == 1 else 'i'}"  # type: ignore[arg-type]
            method = w.words("model_check", "method", _plain(row["method"]))
            held.append(f"{w.article('', _plain(row['observed']), P)} con {method} ({span})")
    if w.en:
        return (f"The {w(band, K)}% bands should hold {w(band, K)}% of the outcomes; they held "
                f"{_series(held, 'en')}.")  # fmt: skip
    return (
        f"Le bande {w.article('di', band, K)} % dovrebbero contenere "
        f"{w.article('', band, K)} % dei risultati; hanno contenuto {_series(held, 'it')}."
    )


def _model_check_panel(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "test", "method", "against", "horizon_years", "band",
                   "independent_origins", "p_value", "observed", "observed_against")  # fmt: skip
    if frame is None or frame.empty:
        return None
    row = {str(k): _plain(v) for k, v in frame.iloc[0].items()}
    better = float(row["p_value"]) <= 0.05  # type: ignore[arg-type]
    band, years, dates = (w(row[k], K) for k in ("band", "horizon_years", "independent_origins"))
    method, against = (
        w.words("model_check_panel", "method", row[k]) for k in ("method", "against")
    )
    held, other = w(row["observed"], P), w(row["observed_against"], P)
    p_value = w(row["p_value"], PV)
    if w.en:
        verdict = "are better than" if better else "are not shown to be better than"
        return (f"At {years} years the {band}% bands of {method} {verdict} those of {against} "
                f"(p {p_value}, {dates} separate dates): they held {held} of the outcomes, "
                f"against {other}.")  # fmt: skip
    verdict = "sono migliori di" if better else "non risultano migliori di"
    return (f"A {years} anni le bande al {band} % di {method} {verdict} quelle di {against} "
            f"(p {p_value}, {dates} date separate): hanno contenuto "
            f"{w.article('', row['observed'], P)} dei risultati, contro "
            f"{w.article('', row['observed_against'], P)}.")  # fmt: skip


def _worst_rows(frame: pd.DataFrame, value: str, by: str | None) -> list[pd.Series]:
    """Return the row with the lowest ``value``, per ``by`` group in table order when given."""
    numbers = pd.to_numeric(frame[value], errors="coerce")
    frame = frame.assign(_value=numbers)[numbers.notna()]
    groups = [frame] if by is None else [g for _, g in frame.groupby(by, sort=False)]
    return [g.iloc[int(np.argmin(g["_value"].to_numpy(dtype=float)))] for g in groups if len(g)]


def _option_pricing(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    contracts = _scalar(record, "contracts")
    passed, failed = _scalar(record, "checks_passed"), _scalar(record, "checks_failed")
    if contracts is None or passed is None or failed is None:
        return None
    if w.en:
        lead = f"{w(contracts, K)} contracts valued; "
        if failed == 0:
            return f"{lead}all {w(passed, K)} checks are within their tolerance."
        return (f"{lead}{w(failed, K)} checks are outside their tolerance and "
                f"{w(passed, K)} within it.")  # fmt: skip
    lead = f"{w(contracts, K)} contratti valutati; "
    if failed == 0:
        return f"{lead}tutti i {w(passed, K)} controlli sono entro la tolleranza."
    return (f"{lead}{w(failed, K)} controlli sono fuori tolleranza e {w(passed, K)} "
            "entro.")  # fmt: skip


def _options_lab(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    """Say the cost, the range of results at the first expiry and the break-evens, after fees."""
    summary = _table(
        record, folder, "summary", "basis", "cost", "fees", "max_gain", "max_loss", "horizon"
    )
    evens = _table(record, folder, "break_evens", "basis", "spot")
    currency = _parameter(record, "currency")
    if summary is None or evens is None or currency is None:
        return None
    rows = summary[summary["basis"] == "after_fees"]
    if rows.empty:
        return None
    row = {str(k): _plain(v) for k, v in rows.iloc[0].items()}

    def money(value: object) -> str:
        return f"{w(value, M)} {w(currency, T)}"

    cost, worst, best = (float(row[k]) for k in ("cost", "max_loss", "max_gain"))  # type: ignore[arg-type]
    zero = _zero_at(evens[evens["basis"] == "after_fees"], w)
    paid = money(cost).lstrip("-\N{MINUS SIGN}")
    fees = bool(float(row["fees"]))  # type: ignore[arg-type]
    if w.en:
        fee = ", fees included" if fees else ""
        lead = f"You {'pay' if cost >= 0 else 'receive'} {paid} today{fee}."
        low = "has no limit" if math.isinf(worst) else f"is {money(worst)}"
        high = "has no limit" if math.isinf(best) else f"is {money(best)}"
        text = (f"{lead} On {w(row['horizon'], T)}, the first expiry, the worst result {low} and "
                f"the best {high}")  # fmt: skip
        return text + (f"; it is zero {zero}." if zero else ".")
    fee = ", commissioni comprese" if fees else ""
    lead = f"Oggi {'paghi' if cost >= 0 else 'ricevi'} {paid}{fee}."
    low = "non ha limite" if math.isinf(worst) else f"è {money(worst)}"
    high = "non ha limite" if math.isinf(best) else f"è {money(best)}"
    text = (f"{lead} Il {w(row['horizon'], T)}, alla prima scadenza, il risultato peggiore {low} "
            f"e il migliore {high}")  # fmt: skip
    return text + (f"; è zero {zero}." if zero else ".")


def _zero_at(rows: pd.DataFrame, w: SentenceWriter) -> str:
    """Return where a result is zero: at some prices, and along some stretches of them."""
    points, parts = [], []
    until = rows["until"] if "until" in rows.columns else pd.Series(math.nan, index=rows.index)
    for spot, end in zip(rows["spot"], until, strict=True):
        if math.isnan(end):
            points.append(w(_plain(spot), M))
        elif math.isinf(end):
            parts.append(f"from {w(_plain(spot), M)} up" if w.en
                         else f"da {w(_plain(spot), M)} in su")  # fmt: skip
        else:
            low, high = w(_plain(spot), M), w(_plain(end), M)
            parts.append(f"from {low} to {high}" if w.en else f"da {low} a {high}")
    if points:
        parts.insert(0, f"{'at' if w.en else 'a'} {_series(points, w.language)}")
    return _series(parts, w.language) if parts else ""


def _vol_surface(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    used, expiries = _scalar(record, "quotes_used"), _scalar(record, "expiries")
    failed, refused = _scalar(record, "checks_failed"), _scalar(record, "local_volatility_refused")
    if used is None or expiries is None or failed is None or refused is None:
        return None
    if w.en:
        lead = f"{w(used, K)} quotes fitted over {w(expiries, K)} expiries; "
        if failed == 0:
            text = f"{lead}the surface passes every check, and local volatility is defined."
        else:
            text = (f"{lead}{w(failed, K)} checks fail, so the surface has static arbitrage, "
                    f"and local volatility is refused at {w(refused, K)} grid points.")  # fmt: skip
    else:
        lead = f"{w(used, K)} quotazioni adattate su {w(expiries, K)} scadenze; "
        if failed == 0:
            text = f"{lead}la superficie supera ogni controllo e la volatilità locale è definita."
        else:
            text = (f"{lead}{w(failed, K)} controlli falliscono, quindi la superficie ha "
                    f"arbitraggio statico, e la volatilità locale è rifiutata in {w(refused, K)} "
                    "punti della griglia.")  # fmt: skip
    return text + _heston_sentence(record, w) + _mixing_sentence(record, folder, w)


def _heston_sentence(record: _Record, w: SentenceWriter) -> str:
    """Heston on the same quotes (17.6c): its error, and the largest gap between the models."""
    error, gap = _scalar(record, "heston_rmse_points"), _scalar(record, "heston_largest_gap")
    if error is None:
        return ""
    if w.en:
        text = f" Heston fits the same quotes with an error of {w(error, N)} volatility points"
        if gap is None:
            return f"{text}."
        return f"{text}; on the contracts, the two models differ by up to {w(gap, M)}."
    text = (f" Heston si adatta alle stesse quotazioni con un errore di {w(error, N)} punti di "
            "volatilità")  # fmt: skip
    if gap is None:
        return f"{text}."
    return f"{text}; sui contratti i due modelli differiscono fino a {w(gap, M)}."


def _mixing_sentence(record: _Record, folder: Path, w: SentenceWriter) -> str:
    """Between the two models (21.6): the contract that moves most, and what gave no value."""
    tried, refused = _scalar(record, "mixing_weights"), _scalar(record, "mixing_refused")
    error = _scalar(record, "mixing_largest_error")
    error = None if error is None else round(float(error), 2)  # type: ignore[arg-type]
    if tried is None or refused is None or (refused == 0 and error is None):
        return ""  # not asked for, or no contract inside the surface
    text = ""
    frame = _table(record, folder, "mixing_prices", "contract", "value")
    if frame is not None:
        ranges = frame.dropna(subset=["value"]).groupby("contract")["value"].agg(["min", "max"])
        ranges = ranges[ranges["max"] > ranges["min"]]
        if not ranges.empty:
            name = str((ranges["max"] - ranges["min"]).idxmax())
            low, high = w(ranges["min"][name], M), w(ranges["max"][name], M)
            text = (f" Between local volatility and Heston, {name} is worth from {low} to {high}: "
                    "the quotes do not say where." if w.en
                    else f" Tra volatilità locale e Heston, "
                    f"{w.words('vol_surface', 'contract', name)} vale da {low} a {high}: le "
                    "quotazioni non dicono dove.")  # fmt: skip
    if refused == 0:
        return text + (f" On the surface's own options these models are off by at most "
                       f"{w(error, N)} volatility points." if w.en
                       else f" Sulle opzioni della superficie questi modelli sbagliano al massimo "
                       f"di {w(error, N)} punti di volatilità.")  # fmt: skip
    if w.en:
        return (f"{text} {w(refused, K)} of {w(tried, K)} mixing weights give no value: they miss "
                "the surface.")  # fmt: skip
    return (f"{text} {w(refused, K)} pesi su {w(tried, K)} non danno valori: mancano la "
            "superficie.")  # fmt: skip


_HEDGERS = {  # the hedgers table's names (21.5), as they read inside a sentence
    "Leland's volatility": ("dates at Leland's volatility", "date alla volatilità di Leland"),
    "Band by risk aversion": ("a band set by risk aversion",
                              "una banda fissata dall'avversione al rischio"),
    "Band of fixed width": ("a band of fixed width", "una banda di larghezza fissa"),
    "Heston's delta": ("Heston's delta", "il delta di Heston"),
    "Minimum-variance delta": ("the minimum-variance delta", "il delta a varianza minima"),
    "With a second option": ("a second option", "una seconda opzione"),
}  # fmt: skip


def _narrowest_hedge(record: _Record, w: SentenceWriter) -> str:
    """Return the narrowest hedge at the cost of weekly dates, or nothing without a comparison."""
    name, every = _scalar(record, "narrowest_hedger"), _scalar(record, "reference_every_days")
    best, fixed = _scalar(record, "narrowest_sd_pnl"), _scalar(record, "reference_sd_pnl")
    if name is None or every is None or best is None or fixed is None:
        return ""
    days = int(float(every))  # type: ignore[arg-type]
    if w.en:
        span = "every day" if days == 1 else f"every {w(every, K)} days"
        if name not in _HEDGERS:
            return f"; no other hedge is narrower at the cost of trading {span}"
        return (f"; at no more than the cost of trading {span}, the narrowest hedge is "
                f"{_HEDGERS[str(name)][0]}, at {w(best, M)} against {w(fixed, M)}")  # fmt: skip
    span = "ogni giorno" if days == 1 else f"ogni {w(every, K)} giorni"
    named = _HEDGERS.get(str(name))
    if named is None:
        return f"; nessun'altra copertura è più stretta al costo di operare {span}"
    return (f"; senza spendere più che operando {span}, la copertura più stretta è "
            f"{named[1]}, a {w(best, M)} contro {w(fixed, M)}")  # fmt: skip


def _hedging_lab(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    premium, every = _scalar(record, "premium"), _scalar(record, "finest_every_days")
    width, cost = _scalar(record, "finest_sd_pnl"), _scalar(record, "finest_mean_cost")
    failed = _scalar(record, "checks_failed")
    if premium is None or every is None or width is None or cost is None or failed is None:
        return None
    days = int(float(every))  # type: ignore[arg-type]
    if w.en:
        span = "every day" if days == 1 else f"every {w(every, K)} days"
        text = (f"Sold for {w(premium, M)} and hedged {span}, the P&L has a standard deviation "
                f"of {w(width, M)}")  # fmt: skip
        if cost != 0:
            text += f", and costs take {w(cost, M)} on average"
        text += _narrowest_hedge(record, w)
        if failed == 0:
            return f"{text}; every check passes."
        return f"{text}; {w(failed, K)} checks fail."
    span = "ogni giorno" if days == 1 else f"ogni {w(every, K)} giorni"
    text = (f"Venduta a {w(premium, M)} e coperta {span}, il P&L ha una deviazione standard "
            f"{w.article('di', width, M)}")  # fmt: skip
    if cost != 0:
        text += f", e i costi tolgono in media {w(cost, M)}"
    text += _narrowest_hedge(record, w)
    if failed == 0:
        return f"{text}; ogni controllo passa."
    return f"{text}; {w(failed, K)} controlli falliscono."


def _shock_lab(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "shocks", "candidate", "shock", "nominal_return")
    if frame is None:
        return None
    worst = _worst_rows(frame, "nominal_return", "candidate")
    if not worst:
        return None
    lead = "The worst shock is " if w.en else "Lo shock peggiore è "
    on = " for " if w.en else " per "
    shocks = {str(row["shock"]) for row in worst}
    if len(shocks) == 1:
        parts = [
            f"{w(_plain(r['nominal_return']), P)}{on}{w(_plain(r['candidate']), NM)}" for r in worst
        ]
        return f"{lead}{w(_plain(worst[0]['shock']), NM)}: {_series(parts, w.language)}."
    parts = [f"{w(_plain(r['shock']), NM)}{on}{w(_plain(r['candidate']), NM)} "
             f"({w(_plain(r['nominal_return']), P)})" for r in worst]  # fmt: skip
    return f"{lead}{_series(parts, w.language)}."


def _construction_lab(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "portfolios", "portfolio", "source", "annual_volatility")
    if frame is None:
        return None
    rows = sorted(
        ((_plain(p), _plain(v)) for p, s, v in
         zip(frame["portfolio"], frame["source"], frame["annual_volatility"], strict=True)
         if s == "candidate"),
        key=lambda row: float(row[1]),  # type: ignore[arg-type]
    )  # fmt: skip
    if not rows:
        return None
    if len(rows) > 1 and float(rows[0][1]) < float(rows[1][1]):  # type: ignore[arg-type]
        (name, value), rest = rows[0], rows[1:]
        if w.en:
            others = _series([f"{w(v, P)} for {w(p, NM)}" for p, v in rest], "en")
            lead = f"{w(name, NM)} is the least volatile candidate: {w(value, P)} a year"
            return f"{lead}, against {others}."
        others = _series([f"{w.article('', v, P)} di {w(p, NM)}" for p, v in rest], "it")
        return f"{w(name, NM)} è il candidato meno volatile: {w(value, P)} l'anno, contro {others}."
    if w.en:
        parts = [f"{w(v, P)} for {w(p, NM)}" for p, v in rows]
        return f"The annual volatility is {_series(parts, 'en')}."
    parts = [f"{w.article('di', v, P)} per {w(p, NM)}" for p, v in rows]
    return f"La volatilità annua è {_series(parts, 'it')}."


def _backtest(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    net, gross = (
        _scalar(record, "net_annualised_return"),
        _scalar(record, "gross_annualised_return"),
    )
    fall = _scalar(record, "net_max_drawdown")
    if net is None or gross is None or fall is None:
        return None
    if w.en:
        return (f"After costs, the strategy returned {w(net, P)} a year ({w(gross, P)} before "
                f"costs); its largest fall was {w(fall, P)}.")  # fmt: skip
    return (f"Dopo i costi, la strategia ha reso {w.article('', net, P)} l'anno ({w(gross, P)} "
            f"prima dei costi); la caduta massima è stata {w(fall, P)}.")  # fmt: skip


_PARTS: Mapping[str, tuple[str, str]] = {
    "weights": ("how much {of} it holds", "quanto tiene in {of}"),
    "choices": ("which {of} it holds", "quali {of} tiene"),
    "currency": ("the exchange rate of the {of}", "il cambio ({of})"),
    "costs": ("the costs", "i costi"),
    "funds": ("what {of} did against its blocks", "la distanza di {of} dai suoi mattoni"),
    "moves": ("what was bought and sold", "cosa è stato comprato e venduto"),
}
"""A part of the attribution inside the sentence (22.19)."""


def _explain_lab(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    """Answer each question asked: the first two for the first portfolio, luck for them all."""
    said = [
        x
        for x in (_why(record, folder, w), _depends(record, folder, w), _luck(record, folder, w))
        if x is not None
    ]
    return " ".join(said) or None


def _depends(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "unexplained", "portfolio", "r_squared", "unexplained",
                   "lower", "upper")  # fmt: skip
    if frame is None:
        return None
    return _explained(frame.iloc[0], w, w(_plain(frame["portfolio"].iloc[0]), NM))


def _explained(found: pd.Series, w: SentenceWriter, name: str) -> str:
    """Say how much the factors explain of ``name`` and what they leave."""
    row = {str(k): _plain(v) for k, v in found.items()}
    low, high = float(row["lower"]), float(row["upper"])  # type: ignore[arg-type]
    share, rest = row["r_squared"], w(row["unexplained"], P)
    edges = w(row["lower"], P), w(row["upper"], P)
    zero = low <= 0.0 <= high
    if w.en:
        text = (f"The factors explain {w(share, P)} of the movements of {name}; {rest} a year is "
                f"left unexplained")  # fmt: skip
        return text + (f", and it may be zero (interval from {edges[0]} to {edges[1]})." if zero
                       else f" (interval from {edges[0]} to {edges[1]}).")  # fmt: skip
    of = name if name.startswith(("del ", "dei ")) else f"di {name}"
    text = (f"I fattori spiegano {w.article('', share, P)} dei movimenti {of}; resta senza "
            f"spiegazione {rest} l'anno")  # fmt: skip
    return text + (f", che può essere zero (intervallo da {edges[0]} a {edges[1]})." if zero
                   else f" (intervallo da {edges[0]} a {edges[1]}).")  # fmt: skip


def _why(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "attribution", "portfolio", "part", "segment", "effect")
    returns = _table(record, folder, "summary", "portfolio", "annualised_return")
    if frame is None or returns is None:
        return None
    name = str(frame["portfolio"].iloc[0])
    rows = frame[(frame["portfolio"] == name) & (frame["part"] != "total")]
    made = {str(k): _plain(v) for k, v in
            zip(returns["portfolio"], returns["annualised_return"], strict=True)}  # fmt: skip
    if rows.empty or not {name, "reference"} <= set(made):
        return None
    top = max((r for _, r in rows.iterrows()), key=lambda r: abs(float(r["effect"])))
    segment = top["segment"]
    of = "" if pd.isna(segment) else _segment(w, str(segment))
    part = _PARTS[str(top["part"])][not w.en].format(of=of)
    own, other = w(made[name], P), w(made["reference"], P)
    effect = w(_plain(top["effect"]), P)
    if w.en:
        return (f"{w(name, NM)} made {own} a year, the reference {other}; what counted most is "
                f"{part} ({effect} over the whole period).")  # fmt: skip
    return (f"{w(name, NM)} ha reso {own} l'anno, il riferimento {other}; ha contato di più "
            f"{part} ({effect} su tutto il periodo).")  # fmt: skip


def _segment(w: SentenceWriter, segment: str) -> str:
    """Write a class, a currency or a group of the owner's inside the sentence."""
    if is_known_cell("explain_lab", "attribution", "segment", segment):
        w.quotes.append((segment, T))
        said = cell_words("explain_lab", "attribution", "segment", segment, w.language)
        return said[0].lower() + said[1:]
    return w(segment, T)


def _luck(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "difference", "portfolio", "sharpe", "reference_sharpe",
                   "pvalue", "adjusted_pvalue")  # fmt: skip
    confidence = _parameter(record, "confidence")
    if frame is None or not isinstance(confidence, int | float):
        return None
    several = len(frame) > 1
    column = "adjusted_pvalue" if several else "pvalue"
    said = []
    for real in (True, False):
        rows = frame[(frame[column] <= 1.0 - confidence) == real]
        if rows.empty:
            continue
        found = [
            f"{w(_plain(r['portfolio']), NM)} ({w(_plain(r['sharpe']), R)}, p-value "
            f"{w(_plain(r[column]), PV)})"
            for _, r in rows.iterrows()
        ]
        names = _series(found, w.language)
        if w.en:
            said.append(f"is larger than luck usually makes for {names}" if real
                        else f"cannot be told from luck with these data for {names}")  # fmt: skip
        else:
            said.append(
                f"è più grande di quanto faccia di solito la fortuna per {names}"
                if real
                else f"con questi dati non si distingue dalla fortuna per {names}"
            )
    base = w(_plain(frame["reference_sharpe"].iloc[0]), R)
    if w.en:
        return (f"Against the reference (Sharpe ratio {base}), the difference "
                f"{'; it '.join(said)}.")  # fmt: skip
    return f"Rispetto al riferimento (indice di Sharpe {base}), la differenza {'; '.join(said)}."


def _explain_portfolio(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    """Answer the questions a real portfolio had enough history for (22.19b)."""
    said = [_why_real(record, folder, w)]
    frame = _table(record, folder, "unexplained", "view", "r_squared", "unexplained", "lower",
                   "upper")  # fmt: skip
    names = {
        "as_held": ("the portfolio as it was held", "del portafoglio com'è stato tenuto"),
        "today": ("today's funds at today's weights", "dei fondi di oggi ai pesi di oggi"),
    }
    for _, row in frame.iterrows() if frame is not None else ():
        said.append(_explained(row, w, names[str(row["view"])][not w.en]))
    test = _table(record, folder, "difference", "sharpe", "reference_sharpe", "pvalue")
    confidence = _parameter(record, "confidence")
    if test is not None and isinstance(confidence, int | float):
        row = test.iloc[0]
        real = float(row["pvalue"]) <= 1.0 - confidence
        own, base = w(_plain(row["sharpe"]), R), w(_plain(row["reference_sharpe"]), R)
        chance = w(_plain(row["pvalue"]), PV)
        if w.en:
            luck = ("is larger than luck usually makes" if real
                    else "cannot be told from luck with these data")  # fmt: skip
            said.append(f"The difference between the Sharpe ratios ({own}, against {base} for the "
                        f"reference) {luck}: p-value {chance}.")  # fmt: skip
        else:
            luck = ("è più grande di quanto faccia di solito la fortuna" if real
                    else "con questi dati non si distingue dalla fortuna")  # fmt: skip
            said.append(f"La differenza fra gli indici di Sharpe ({own}, contro {base} del "
                        f"riferimento) {luck}: p-value {chance}.")  # fmt: skip
    return " ".join(x for x in said if x is not None) or None


def _why_real(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    """Say what counted most in the months the attribution covers."""
    frame = _table(record, folder, "attribution", "part", "segment", "name", "effect")
    if frame is None:
        return None
    rows = frame[frame["part"] != "total"]
    total = _plain(frame.loc[frame["part"] == "total", "effect"].iloc[0])
    top = max((r for _, r in rows.iterrows()), key=lambda r: abs(float(r["effect"])))
    of = ""
    if not pd.isna(top["segment"]):
        named = top["part"] == "funds" and not pd.isna(top["name"])
        of = w(str(top["name"]), T) if named else _segment(w, str(top["segment"]))
    part = _PARTS[str(top["part"])][not w.en].format(of=of)
    whole, effect = w(total, P), w(_plain(top["effect"]), P)
    if w.en:
        return (f"The difference in return from the reference is {whole} over the whole period; "
                f"what counted most is {part} ({effect}).")  # fmt: skip
    return (f"La differenza di rendimento dal riferimento è {whole} su tutto il periodo; ha "
            f"contato di più {part} ({effect}).")  # fmt: skip


def _backtest_lab(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    net, gross = _scalar(record, "best_net_return"), _scalar(record, "best_gross_return")
    chance, name = _scalar(record, "deflated_probability"), _scalar(record, "best_strategy")
    if net is None or gross is None or name is None:
        return None
    other = _scalar(record, "benchmark_net_return")
    if w.en:
        text = (
            f"The best for its risk was {w(name, NM)}: {w(net, P)} a year after costs "
            f"({w(gross, P)} before)"
        )
        text += "" if other is None else f", against {w(other, P)} for the benchmark"
        if not isinstance(chance, int | float) or not math.isfinite(chance):
            return f"{text}."
        return f"{text}. The probability that it beats luck is {w(chance, P)}."
    text = (
        f"La migliore per il suo rischio è stata {w(name, NM)}: {w(net, P)} l'anno dopo i costi "
        f"({w(gross, P)} prima)"
    )
    text += "" if other is None else f", contro {w.article('', other, P)} del benchmark"
    if not isinstance(chance, int | float) or not math.isfinite(chance):
        return f"{text}."
    return f"{text}. La probabilità che superi la fortuna è {w.article('di', chance, P)}."


def _portfolio_report(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    twr, end = _scalar(record, "twr_total"), _scalar(record, "end_value")
    critical = _scalar(record, "critical_findings")
    if twr is None or end is None or critical is None:
        return None
    own, other = _scalar(record, "compared_total"), _scalar(record, "benchmark_total")
    compared = own is not None and other is not None
    currency = _parameter(record, "base_currency")
    worth = w(end, M) + ("" if currency is None else f" {w(currency, T)}")
    count = float(critical)  # type: ignore[arg-type]
    if w.en:
        found = ("found no critical problems" if count == 0 else
                 f"found {w(critical, K)} critical problem{'' if count == 1 else 's'}")  # fmt: skip
        text = (f"Over the period, the portfolio's time-weighted return was {w(twr, P)} and at "
                f"the end it is worth {worth}; the checks {found}.")  # fmt: skip
        if compared:
            text += (f" Where the two can be compared, it made {w(own, P)} and the benchmark "
                     f"{w(other, P)}.")  # fmt: skip
        return text
    found = (
        "non hanno trovato problemi critici"
        if count == 0
        else f"hanno trovato {w(critical, K)} problem{'a critico' if count == 1 else 'i critici'}"
    )
    text = (
        f"Nel periodo, il rendimento ponderato per il tempo del portafoglio è stato "
        f"{w.article('di', twr, P)} e alla fine vale {worth}; i controlli {found}."
    )
    if compared:
        text += (
            f" Dove i due si possono confrontare, ha reso {w.article('', own, P)} e il benchmark "
            f"{w.article('', other, P)}."
        )
    return text


def _risk_report(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    volatility = _scalar(record, "volatility_annual")
    if volatility is None:
        return None
    garch = _scalar(record, "garch_next_volatility_annual")
    hits, expected = _scalar(record, "backtest_exceedances"), _scalar(record, "backtest_expected")
    if w.en:
        out = f"The annual volatility is {w(volatility, P)}"
        out += f", and GARCH puts next period's at {w(garch, P)}" if garch is not None else ""
        if hits is not None and expected is not None:
            times = "time" if float(hits) == 1 else "times"  # type: ignore[arg-type]
            out += (f"; in the backtest, losses went past the VaR {w(hits, K)} {times}, against "
                    f"{w(expected, N)} expected")  # fmt: skip
        return out + "."
    out = f"La volatilità annua è {w.article('di', volatility, P)}"
    if garch is not None:
        out += f", e per GARCH quella del prossimo periodo è {w.article('di', garch, P)}"
    if hits is not None and expected is not None:
        times = "volta" if float(hits) == 1 else "volte"  # type: ignore[arg-type]
        due = "attesa" if float(expected) == 1 else "attese"  # type: ignore[arg-type]
        out += (f"; nel backtest, le perdite hanno superato il VaR {w(hits, K)} {times}, contro "
                f"{w(expected, N)} {due}")  # fmt: skip
    return out + "."


def _scenario_analysis(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "scenarios", "scenario", "portfolio_return")
    if frame is None:
        return None
    worst = _worst_rows(frame, "portfolio_return", None)
    if not worst:
        return None
    name, value = _plain(worst[0]["scenario"]), _plain(worst[0]["portfolio_return"])
    if w.en:
        return (
            f"The worst scenario is {w(name, NM)}: the portfolio's value changes by {w(value, P)}."
        )
    return (f"Lo scenario peggiore è {w(name, NM)}: il valore del portafoglio varia "
            f"{w.article('di', value, P)}.")  # fmt: skip


def _optimisation(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    method, mean = _scalar(record, "method"), _scalar(record, "mean_return_annual")
    volatility, bets = (
        _scalar(record, "volatility_annual"),
        _scalar(record, "effective_number_of_bets"),
    )
    if method is None or mean is None or volatility is None or bets is None:
        return None
    if w.en:
        return (f"In sample, the optimised portfolio ({w(method, T)}) has a mean return of "
                f"{w(mean, P)} a year, a volatility of {w(volatility, P)} and {w(bets, R)} "
                f"effective bets.")  # fmt: skip
    said = w.words("optimisation", "method", method)
    return (f"Nel campione, il portafoglio ottimizzato ({said}) ha un rendimento medio "
            f"{w.article('di', mean, P)} l'anno, una volatilità "
            f"{w.article('di', volatility, P)} e {w(bets, R)} scommesse effettive.")  # fmt: skip


def _fama_macbeth(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    months, portfolios = _scalar(record, "months"), _scalar(record, "test_portfolios")
    r_squared = _scalar(record, "cross_sectional_r_squared")
    error = _scalar(record, "mean_absolute_pricing_error")
    if months is None or portfolios is None or r_squared is None or error is None:
        return None
    grs = _scalar(record, "grs_pvalue")  # 19.2: None in older records, or when not computed
    if w.en:
        tail = "" if grs is None else (
            f" GRS's test that every alpha is zero has a p-value of {w(grs, PV)}.")  # fmt: skip
        return (f"Over {w(months, K)} months and {w(portfolios, K)} portfolios, the factors' betas "
                f"explain {w(r_squared, P)} of the spread in mean excess returns, in sample; the "
                f"pricing errors average {w(error, P)} a month in absolute value."
                f"{tail}")  # fmt: skip
    tail = "" if grs is None else (
        f" Il test GRS che tutti gli alfa siano zero ha un p-value di {w(grs, PV)}.")  # fmt: skip
    return (f"Su {w(months, K)} mesi e {w(portfolios, K)} portafogli, le beta dei fattori spiegano "
            f"{w.article('', r_squared, P)} delle differenze tra i rendimenti medi in eccesso, in "
            f"campione; gli errori di prezzo valgono in media {w(error, P)} al mese in valore "
            f"assoluto.{tail}")  # fmt: skip


def _fama_macbeth_characteristics(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    premium, tvalue = _scalar(record, "log_size_premium"), _scalar(record, "log_size_tvalue")
    months, portfolios = _scalar(record, "months"), _scalar(record, "mean_portfolios")
    if premium is None or tvalue is None or months is None or portfolios is None:
        return None
    points = 1e4 * float(str(premium))  # a basis point is 0.0001: 0.0% would hide the premium
    if w.en:
        return (f"Over {w(months, K)} months and {w(portfolios, N)} portfolios a month on average, "
                f"one unit more of log size went with {w(points, N)} basis points of return a "
                f"month, in sample, with a t of {w(tvalue, R)}.")  # fmt: skip
    return (f"Su {w(months, K)} mesi e in media {w(portfolios, N)} portafogli al mese, un'unità in "
            f"più di logaritmo della dimensione è andata con {w(points, N)} punti base di "
            f"rendimento al mese, in campione, con un t di {w(tvalue, R)}.")  # fmt: skip


def _economy(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    """Say each line's last year, or its last value, and how the first stood at the worst fall."""
    frame = _table(record, folder, "summary", "line")
    series = _parameter(record, "series")
    indicator = INDICATORS.get(str(series.get("indicator") if isinstance(series, dict) else ""))
    if frame is None or indicator is None:
        return None
    column = "change_1y" if "change_1y" in frame else "latest_share"
    rows = [r for _, r in frame.iterrows() if column in frame and not pd.isna(r[column])]
    if not rows:
        return None
    parts = [f"{_line(w, str(r['line']))} {w(_plain(r[column]), P)}" for r in rows]
    if column == "change_1y":
        when = "change in the last year" if w.en else "variazione nell'ultimo anno"
    else:
        when = "last value" if w.en else "ultimo valore"
    text = f"{indicator[not w.en]}, {when}: {_series(parts, w.language)}."
    falls = _table(record, folder, "falls", "depth", "began")
    around = _table(record, folder, "around_falls", "line", "higher_than")
    if falls is None or around is None or pd.isna(around["higher_than"].iloc[0]):
        return text
    fall, first = falls.iloc[0], around.iloc[0]
    depth, month = w(_plain(fall["depth"]), P), w(_plain(fall["began"]), T)
    line = _line(w, str(first["line"]))
    share = first["higher_than"]
    if w.en:
        return (f"{text} When the portfolio's worst fall began ({depth}, after {month}), the line "
                f"of {line} stood higher than in {w(_plain(share), P)} of its past.")  # fmt: skip
    return (f"{text} Quando è iniziata la caduta peggiore del portafoglio ({depth}, dopo {month}), "
            f"la linea {line} era più in alto che {w.article('in', _plain(share), P)} "
            "del suo passato.")  # fmt: skip


def _line(w: SentenceWriter, line: str) -> str:
    """Write a country or a part of an indicator inside the sentence."""
    w.quotes.append((line, T))
    said = cell_words("economy", "summary", "line", line, w.language)
    return said if line in AREAS else said[0].lower() + said[1:]


_PREMIA_SAID = 3  # the most averages named in the sentence


def _factor_premia(record: _Record, folder: Path, w: SentenceWriter) -> str | None:
    frame = _table(record, folder, "premia", "area", "factor", "premium", "significant",
                   "adjusted_pvalue")  # fmt: skip
    tested, clear = _scalar(record, "averages"), _scalar(record, "significant_averages")
    if frame is None or tested is None or clear is None:
        return None
    rows = frame[frame["significant"].astype(str) == "True"].sort_values(
        "adjusted_pvalue", kind="stable"
    )
    if rows.empty:
        if w.en:
            return (f"None of the {w(tested, K)} averages can be told from luck, once corrected "
                    "for how many are tried.")  # fmt: skip
        return (f"Nessuna delle {w(tested, K)} medie si distingue dalla fortuna, una volta "
                "corretto per quante se ne provano.")  # fmt: skip
    names = []
    for _, row in rows.head(_PREMIA_SAID).iterrows():
        words = []
        for column in ("factor", "area"):
            w.quotes.append((row[column], T))
            words.append(
                cell_words("factor_premia", "premia", column, str(row[column]), w.language)
            )
        factor = words[0][0].lower() + words[0][1:]
        names.append(f"{factor}, {words[1]} ({w(_plain(row['premium']), P)})")
    listed = "; ".join(names)
    several = len(rows) > len(names)
    if w.en:
        lead = "the clearest are" if several else "they are" if len(rows) > 1 else "it is"
        return (f"Of {w(tested, K)} averages a year, {w(clear, K)} "
                f"{'are' if len(rows) > 1 else 'is'} more than luck: {lead} {listed}.")  # fmt: skip
    lead = "le più chiare sono" if several else "sono" if len(rows) > 1 else "è"
    return (f"Su {w(tested, K)} medie annue, {w(clear, K)} "
            f"{'sono' if len(rows) > 1 else 'è'} più che fortuna: {lead} {listed}.")  # fmt: skip


ANSWERS: Mapping[str, _Template] = {
    "economy": _economy,
    "factor_premia": _factor_premia,
    "future_lab": _future_lab,
    "projection": _projection,
    "history_lab": _history_lab,
    "asset_history": _asset_history,
    "model_check": _model_check,
    "model_check_panel": _model_check_panel,
    "shock_lab": _shock_lab,
    "option_pricing": _option_pricing,
    "options_lab": _options_lab,
    "vol_surface": _vol_surface,
    "hedging_lab": _hedging_lab,
    "fama_macbeth": _fama_macbeth,
    "fama_macbeth_characteristics": _fama_macbeth_characteristics,
    "construction_lab": _construction_lab,
    "backtest": _backtest,
    "backtest_lab": _backtest_lab,
    "explain_lab": _explain_lab,
    "explain_portfolio": _explain_portfolio,
    "portfolio_report": _portfolio_report,
    "risk_report": _risk_report,
    "scenario_analysis": _scenario_analysis,
    "optimisation": _optimisation,
}
"""Kind -> its sentence; the same kinds as the headline numbers (studies have none)."""


def answer(output_dir: Path) -> Answer | None:
    """Return a finished run's result in a sentence, or ``None``.

    ``None`` for a failed run, a kind without a sentence, or a run that lacks a value the
    sentence needs.
    """
    record = json.loads((Path(output_dir) / "record.json").read_text(encoding="utf-8"))
    template = ANSWERS.get(str(record.get("experiment", {}).get("kind", "")))
    if record.get("status") != "success" or template is None:
        return None
    english, italian = SentenceWriter("en"), SentenceWriter("it")
    en = template(record, Path(output_dir), english)
    it = template(record, Path(output_dir), italian)
    if en is None or it is None:
        return None
    quotes: list[tuple[object, Unit]] = []
    for quote in english.quotes + italian.quotes:
        if quote not in quotes:
            quotes.append(quote)
    return Answer(en, it, tuple(quotes))

"""The four questions of the quick pages, answered from the runs' outputs (design note 22.9).

For one portfolio of a lab project, :func:`simple_answers` returns, per question, a few numbers,
a sentence, a chart and what to keep in mind:

- **How did it do?** the history's net return, deepest fall and worst 12 months, and its path;
- **How much could I lose?** the worst period of each length, how many ended below the start,
  and the deepest falls with the months they took to recover;
- **And if markets crash?** each what-if case;
- **Will I reach my goal?** the chance, a poor, a middle and a good outcome, the fan of the
  simulated futures, and the chance with lower returns.

Every value is a cell the run wrote, copied: nothing is computed here. A run whose portfolio
changed since keeps its numbers and the status ``stale`` (``newer data`` when only newer
downloads arrived since); one that failed has none.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pandas as pd

from qrlab.experiments.answers import SentenceWriter
from qrlab.experiments.headlines import ChartPlan, chart_plan
from qrlab.experiments.lab_projects import LAB_FOLDER, LabProject, lab_statuses
from qrlab.experiments.labels import Unit, format_value
from qrlab.experiments.runner import RECORD
from qrlab.experiments.simple import STANDARD_SHOCKS
from qrlab.experiments.trust import trust
from qrlab.reporting.formatting import readable_name

__all__ = [
    "QUESTIONS",
    "SimpleAnswer",
    "SimpleBar",
    "SimpleComparison",
    "SimpleNumber",
    "SimpleRow",
    "month_text",
    "side_by_side",
    "simple_answers",
]

QUESTIONS = ("past", "loss", "crash", "goal")
"""The four questions, in the order they are asked."""
MAX_FALLS = 5
"""Falls drawn under *How much could I lose?*, the deepest first."""

P, M, K = Unit.PERCENT, Unit.MONEY, Unit.COUNT


@dataclass(frozen=True)
class SimpleNumber:
    """One number of an answer: its words, its value as the run wrote it, what it means."""

    en: str
    it: str
    value: float
    unit: Unit
    note_en: str
    note_it: str
    currency: str = ""  # of an amount of money

    def shown(self, language: str) -> str:
        """Return the value as text, in its unit and ``language``."""
        writer = SentenceWriter("it" if language == "it" else "en")
        if self.unit is M:
            return _amount(self.value, self.currency, writer)
        return writer(self.value, self.unit)

    def text(self, language: str) -> str:
        """Return the number's words in ``language``."""
        return self.it if language == "it" else self.en

    def note(self, language: str) -> str:
        """Return what the number means, in ``language``."""
        return self.note_it if language == "it" else self.note_en


@dataclass(frozen=True)
class SimpleBar:
    """One bar of an answer's chart: its label and its value (a share), as the run wrote it."""

    en: str
    it: str
    value: float

    def shown(self, language: str) -> str:
        """Return the value as text in ``language``."""
        return format_value(self.value, P, language)

    def text(self, language: str) -> str:
        """Return the label in ``language``."""
        return self.it if language == "it" else self.en


@dataclass(frozen=True)
class SimpleAnswer:
    """One question answered for one portfolio.

    ``status`` is its run's: ``current``, ``newer data`` (only newer downloads since),
    ``stale`` (a setting changed since), ``failed``, ``not run``, or ``not applicable`` when the
    analysis leaves the portfolio out. Only the first three have numbers. The chart is a dated
    ``frame`` (with its ``plan`` when it has bands) or ``bars``.
    """

    question: str
    status: str
    run: str
    numbers: tuple[SimpleNumber, ...] = ()
    en: str = ""
    it: str = ""
    caution_en: str = ""
    caution_it: str = ""
    chart_en: str = ""
    chart_it: str = ""
    frame: pd.DataFrame | None = None
    plan: ChartPlan | None = None
    bars: tuple[SimpleBar, ...] = ()

    def text(self, language: str) -> str:
        """Return the sentence in ``language``."""
        return self.it if language == "it" else self.en

    def caution(self, language: str) -> str:
        """Return what to keep in mind, in ``language``."""
        return self.caution_it if language == "it" else self.caution_en

    def chart_title(self, language: str) -> str:
        """Return the chart's title in ``language``."""
        return self.chart_it if language == "it" else self.chart_en


# ------------------------------------------------------------------------------ words
_MONTHS = {
    "en": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    "it": ("gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"),
}


def month_text(value: object, language: str) -> str:
    """Write a month as recorded (``2007-10`` or ``2007-10-31``) in words: ``Oct 2007``.

    The run's *start of the data* is translated; any other text, such as a year, is returned
    as it is.
    """
    if value == "start of the data" and language == "it":
        return "inizio dei dati"
    year, _, rest = str(value).partition("-")
    number = rest[:2]
    if not number.isdigit() or not 1 <= int(number) <= 12:
        return str(value)
    return f"{_MONTHS['it' if language == 'it' else 'en'][int(number) - 1]} {year}"


def _cell(row: pd.Series | pd.DataFrame, column: str) -> float:
    """Return one numeric cell of a row."""
    value: Any = row[column]
    return float(value)


def _amount(value: object, currency: str, w: SentenceWriter) -> str:
    """Write money with its currency: ``€10,000`` in English, ``10.000 €`` in Italian.

    Always in whole units: the cents of a hypothetical loss would pretend a precision that the
    number does not have.
    """
    sign = {"EUR": "\N{EURO SIGN}", "USD": "$", "GBP": "\N{POUND SIGN}"}.get(currency)
    text = w(round(float(str(value))), Unit.COUNT)
    if not w.en or sign is None:
        return f"{text} {sign or currency}"
    return f"-{sign}{text[1:]}" if text.startswith("-") else f"{sign}{text}"


def _in_sentence(text: str) -> str:
    return text[:1].lower() + text[1:]


@dataclass(frozen=True)
class _Run:
    """One finished run: its record, and its tables read when asked."""

    folder: Path
    record: Mapping[str, Any]
    status: str

    def table(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.folder / f"{name}.csv")

    @property
    def parameters(self) -> Mapping[str, Any]:
        found: Mapping[str, Any] = self.record["config"]["content"]["parameters"]
        return found

    @property
    def real(self) -> bool:
        return bool(self.parameters.get("real", False))


# ------------------------------------------------------------------------------ the answers
def _past(run: _Run, candidate: str) -> SimpleAnswer:
    column = "net_real" if run.real else "net"
    row = run.table("summary").set_index("ledger").loc["net_real" if run.real else "net_nominal"]
    terms = (
        ("after inflation", "oltre l'inflazione")
        if run.real
        else ("inflation not taken off", "senza togliere l'inflazione")
    )
    numbers = [
        SimpleNumber(
            "It returned", "Ha reso", _cell(row, "annualised_return"), P,
            f"a year, {terms[0]}, after costs and taxes", f"l'anno {terms[1]}, tolti costi e tasse",
        ),
        SimpleNumber(
            "Deepest fall", "Caduta peggiore", _cell(row, "max_drawdown"), P,
            "from the highest point to the lowest", "dal punto più alto al più basso",
        ),
    ]  # fmt: skip
    for years, one in _horizons(run):
        if years == 1:
            dates = (one["worst_from"], one["worst_to"])
            numbers.append(
                SimpleNumber(
                    "Worst 12 months", "I 12 mesi peggiori", _cell(one, "worst"), P,
                    f"from {month_text(dates[0], 'en')} to {month_text(dates[1], 'en')}",
                    f"da {month_text(dates[0], 'it')} a {month_text(dates[1], 'it')}",
                )
            )  # fmt: skip
    line = run.table("path").set_index("date")[[column]]
    first, last = str(line.index[0]), str(line.index[-1])
    start, end = run.parameters["initial_value"], _cell(row, "final_value")
    currency = str(run.parameters["currency"])
    en, it = SentenceWriter("en"), SentenceWriter("it")
    start_en, start_it = _amount(start, currency, en), _amount(start, currency, it)
    since_en, since_it = month_text(first, "en"), month_text(first, "it")
    prices = (f" in {since_en} money", f" ai prezzi di {since_it}") if run.real else ("", "")
    return SimpleAnswer(
        "past",
        run.status,
        run.folder.name,
        tuple(numbers),
        f"From {since_en} to {month_text(last, 'en')}, {start_en} would have become "
        f"{_amount(end, currency, en)}{prices[0]}, after trading costs and the taxes paid on the "
        "way.",
        f"Da {since_it} a {month_text(last, 'it')}, {start_it} sarebbero diventati "
        f"{_amount(end, currency, it)}{prices[1]}, tolti i costi e le tasse pagate lungo la "
        "strada.",
        "This is one history only: the future can be different.",
        "È una storia sola: il futuro può essere diverso.",
        f"{start_en} invested in {since_en}, {terms[0]}",
        f"{start_it} investiti a {since_it}, {terms[1]}",
        frame=line,
    )


def _horizons(run: _Run) -> list[tuple[int, pd.Series]]:
    """Return the rolling table's rows with enough history, by their years."""
    table = run.table("rolling")
    return [(int(r["horizon_years"]), r) for _, r in table.iterrows() if r["windows"] > 0]


def _loss(run: _Run, candidate: str) -> SimpleAnswer:
    en, it = SentenceWriter("en"), SentenceWriter("it")
    horizons = _horizons(run)
    numbers = []
    for years, row in horizons:
        below = _cell(row, "share_below_zero")
        short = years == 1
        if below == 0:
            share = ("none of these periods lost money", "nessuno di questi periodi in perdita")
        else:
            share = (
                f"{en(below, P)} of these periods lost money",
                f"in perdita {it.article('', below, P)} di questi periodi",
            )
        numbers.append(
            SimpleNumber(
                "Worst 12 months" if short else f"Worst {years} years",
                "I 12 mesi peggiori" if short else f"I {years} anni peggiori",
                _cell(row, "worst"),
                P,
                ("" if short else "a year; ") + share[0],
                ("" if short else "l'anno; ") + share[1],
            )
        )
    bars = _falls(run.table("drawdowns"))
    text_en = "It never fell by more than 10%."
    text_it = "Non è mai sceso di oltre il 10 %."
    if bars:
        depth = bars[0].value
        text_en = f"The deepest fall was {en(depth, P)} ({bars[0].en})."
        text_it = f"La caduta più profonda è stata di {it(depth, P)} ({bars[0].it})."
    if len(horizons) > 1:
        shares = [_cell(row, "share_below_zero") for _, row in (horizons[0], horizons[-1])]
        if shares[1] < shares[0]:
            years = horizons[-1][0]
            text_en += f" Over {years} years losses were rarer than over one, not impossible."
            text_it += (
                f" Su {years} anni le perdite sono state più rare che su uno, non impossibili."
            )
    return SimpleAnswer(
        "loss",
        run.status,
        run.folder.name,
        tuple(numbers),
        text_en,
        text_it,
        "These are overlapping periods of the past, not probabilities. Worse can happen.",
        "Sono periodi sovrapposti del passato, non probabilità. Può andare anche peggio.",
        "The deepest falls",
        "Le cadute più profonde",
        bars=tuple(bars),
    )


def _falls(table: pd.DataFrame) -> list[SimpleBar]:
    """Return the deepest falls, deepest first (the run lists them by date).

    The months are the run's own, counted from the high before the fall.
    """
    bars = []
    for _, fall in table.sort_values("depth", kind="stable").head(MAX_FALLS).iterrows():
        months = fall["periods_to_recovery"]
        back = (
            ("not back to its high yet", "non ancora tornato ai massimi")
            if pd.isna(months)
            else (
                f"back to its high after {int(months)} months",
                f"tornato ai massimi dopo {int(months)} mesi",
            )
        )
        ends = (fall["peak"], fall["trough"])
        bars.append(
            SimpleBar(
                f"{month_text(ends[0], 'en')} to {month_text(ends[1], 'en')}: {back[0]}",
                f"{month_text(ends[0], 'it')} - {month_text(ends[1], 'it')}: {back[1]}",
                _cell(fall, "depth"),
            )
        )
    return bars


def _crash(run: _Run, candidate: str) -> SimpleAnswer | None:
    table = run.table("shocks")
    rows = table[table["candidate"] == candidate]
    if rows.empty:  # it holds a protected sleeve: the shock lab leaves it out
        return None
    declared, amount = run.parameters["shocks"], run.parameters["value"]
    currency = str(run.parameters["currency"])
    en, it = SentenceWriter("en"), SentenceWriter("it")
    numbers = []
    for _, row in rows.iterrows():
        name = str(row["shock"])
        words = (readable_name(name),) * 2
        standard = STANDARD_SHOCKS.get(name)
        if standard is not None and declared.get(name) == standard.table:
            words = (standard.en, standard.it)
        change = _cell(row, "value_change")
        numbers.append(
            SimpleNumber(
                *words,
                _cell(row, "nominal_return"),
                P,
                f"{_amount(change, currency, en)} on {_amount(amount, currency, en)}",
                f"{_amount(change, currency, it)} su {_amount(amount, currency, it)}",
            )
        )
    worst = min(numbers, key=lambda n: n.value)
    return SimpleAnswer(
        "crash",
        run.status,
        run.folder.name,
        tuple(numbers),
        f"The worst of these cases is {en(worst.value, P)}: {_in_sentence(worst.en)}.",
        f"Il peggiore di questi casi vale {it(worst.value, P)}: {_in_sentence(worst.it)}.",
        "These are what-if cases, not forecasts: they hit at once, with no recovery, and the loss "
        "of buying power comes on top.",
        "Sono ipotesi, non previsioni: un colpo solo, senza recupero, e la perdita di potere "
        "d'acquisto si aggiunge.",
        "What each case does to the portfolio",
        "Cosa fa ogni caso al portafoglio",
        bars=tuple(SimpleBar(n.en, n.it, n.value) for n in numbers),
    )


_OUTCOMES = (
    ("real_p5", "If it goes badly", "Se va male", "one future in 20 ends lower",
     "un futuro su 20 finisce più in basso"),
    ("real_p50", "In the middle", "A metà strada", "half of the futures end lower",
     "metà dei futuri finisce più in basso"),
    ("real_p95", "If it goes well", "Se va bene", "one future in 20 ends higher",
     "un futuro su 20 finisce più in alto"),
)  # fmt: skip


def _goal(run: _Run, candidate: str) -> SimpleAnswer | None:
    table = run.table("candidates").set_index("candidate")
    if candidate not in table.index:
        return None
    row, parameters = table.loc[candidate], run.parameters
    currency = str(parameters["currency"])
    years, paths = parameters["plan"]["horizon_years"], parameters["paths"]
    goal, chance = parameters["goal_real"], _cell(row, "p_goal")
    numbers = [
        SimpleNumber(
            "Chance of reaching it", "Probabilità di arrivarci", chance, P,
            "of the simulated futures", "dei futuri simulati",
        )
    ]  # fmt: skip
    for column, words_en, words_it, note_en, note_it in _OUTCOMES:
        if column in row.index:
            numbers.append(
                SimpleNumber(
                    words_en, words_it, _cell(row, column), M,
                    f"in today's money; {note_en}", f"a prezzi di oggi; {note_it}", currency,
                )
            )  # fmt: skip
    en, it = SentenceWriter("en"), SentenceWriter("it")
    text_en = (
        f"{en(chance, P)} of {en(paths, K)} simulated futures reach "
        f"{_amount(goal, currency, en)} in today's money after {en(years, K)} years."
    )
    text_it = (
        f"{it.article('', chance, P).capitalize()} dei {it(paths, K)} futuri simulati arriva a "
        f"{_amount(goal, currency, it)}, a prezzi di oggi, dopo {it(years, K)} anni."
    )
    lower = _with_lower_returns(run, candidate)
    if lower is not None:
        text_en += f" With returns 1 point a year lower, it is {en(lower, P)}."
        text_it += f" Con rendimenti più bassi di 1 punto l'anno, {it.article('', lower, P)}."
    fan = run.table("fan_real").set_index("date")
    own = fan[[c for c in fan.columns if str(c).rsplit("_p", 1)[0] == candidate]]
    return SimpleAnswer(
        "goal",
        run.status,
        run.folder.name,
        tuple(numbers),
        text_en,
        text_it,
        *_model_caution(parameters["assumptions"]),
        "Your money over time, in today's prices: the middle future and the range around it",
        "I tuoi soldi nel tempo, a prezzi di oggi: il futuro a metà e la fascia intorno",
        frame=own,
        plan=chart_plan("future_lab", own, run.record),
    )


def _with_lower_returns(run: _Run, candidate: str) -> float | None:
    """Return the chance of the goal with every mean 1 point lower, if the run wrote it."""
    if "sensitivity.csv" not in run.record["outputs"]:
        return None
    table = run.table("sensitivity")
    row = table[(table["candidate"] == candidate) & (table["change"] == "mean_down")]
    if row.empty or pd.isna(row["p_goal"].iloc[0]):
        return None
    return float(row["p_goal"].iloc[0])


def _model_caution(assumed: Mapping[str, Any]) -> tuple[str, str]:
    """Say what the simulated futures are made of."""
    if "window_start" not in assumed:
        return (
            "A model on typed assumptions, not a forecast.",
            "È un modello su ipotesi scritte a mano, non una previsione.",
        )
    first, last = assumed["window_start"], assumed["window_end"]
    years_en = f"from {month_text(first, 'en')} to {month_text(last, 'en')}"
    years_it = f"da {month_text(first, 'it')} a {month_text(last, 'it')}"
    if assumed["method"] == "bootstrap":
        return (
            f"A model, not a forecast: it reshuffles pieces of the past {years_en}. It holds no "
            "month worse than those; real life can.",
            f"È un modello, non una previsione: rimescola pezzi del passato {years_it}. Non "
            "contiene mesi peggiori di quelli; la vita vera può.",
        )
    return (
        f"A model, not a forecast: its assumptions come from the past {years_en}.",
        f"È un modello, non una previsione: le ipotesi vengono dal passato {years_it}.",
    )


_MAKERS: Mapping[str, Callable[[_Run, str], SimpleAnswer | None]] = {
    "past": _past,
    "loss": _loss,
    "crash": _crash,
    "goal": _goal,
}


def simple_answers(
    project: LabProject, workspace: Path, candidate: str
) -> tuple[SimpleAnswer, ...]:
    """Return the four questions answered for one portfolio of the project, in order."""
    statuses = lab_statuses(project, workspace)
    results = Path(workspace).resolve() / "results" / LAB_FOLDER / project.id
    history = f"history-{candidate}"
    out = []
    for question, run in zip(QUESTIONS, (history, history, "shocks", "future"), strict=True):
        status = statuses.get(run, "not run")
        if status not in ("current", "newer data", "stale"):
            out.append(SimpleAnswer(question, status, run))
            continue
        record = json.loads((results / run / RECORD).read_text(encoding="utf-8"))
        answer = _MAKERS[question](_Run(results / run, record, status), candidate)
        if question == "goal" and answer is not None:  # 22.14: how far to trust the bands
            en, it = trust(project, workspace, [candidate])
            answer = replace(
                answer,
                caution_en=f"{answer.caution_en} {en}",
                caution_it=f"{answer.caution_it} {it}",
            )
        out.append(SimpleAnswer(question, "not applicable", run) if answer is None else answer)
    return tuple(out)


# ------------------------------------------------------------------------------ side by side
@dataclass(frozen=True)
class SimpleRow:
    """One number of several portfolios: its words and each portfolio's cell.

    A cell is ``None`` for a portfolio without that number (not run, or left out).
    """

    question: str
    number: int  # its place among the question's numbers
    cells: tuple[SimpleNumber | None, ...]

    @property
    def label(self) -> SimpleNumber:
        """Return a cell that carries the row's words."""
        return next(c for c in self.cells if c is not None)


@dataclass(frozen=True)
class SimpleComparison:
    """Portfolios side by side: the rows, their histories together, and what is out of date."""

    names: tuple[str, ...]
    rows: tuple[SimpleRow, ...]
    frame: pd.DataFrame | None  # the histories over their shared dates; None without a chart
    to_run: tuple[str, ...]  # the portfolios with a number missing or out of date
    same_dates: bool = True  # False when a history has dates another one does not
    chart_en: str = ""  # what the chart shows, when every history says the same
    chart_it: str = ""

    def chart_title(self, language: str) -> str:
        """Return the chart's title in ``language``; empty when the histories do not share one."""
        return self.chart_it if language == "it" else self.chart_en

    @property
    def goal_tells_apart(self) -> bool:
        """Whether the chance of the goal differs between the portfolios, as it is shown.

        True as well when fewer than two of them have a chance: there is nothing to tell apart.
        """
        chances = self._goal_cells(0)
        return len(chances) < 2 or len({c.shown("en") for c in chances}) > 1

    @property
    def goal_that_would(self) -> float | None:
        """Return a goal that can tell the portfolios apart; ``None`` without a clear one.

        When every simulated future of every portfolio reaches the goal, it is the lowest of
        their middle outcomes: that portfolio reaches it in half of its futures. When none
        does, it is the highest. It is rounded to two digits: an amount to try, not an advice.
        """
        chances, middle = self._goal_cells(0), self._goal_cells(_MIDDLE)
        if self.goal_tells_apart or len(middle) != len(chances):
            return None
        shown = chances[0].shown("en")
        amounts = [float(c.value) for c in middle]
        if not all(a > 0 for a in amounts):  # a missing one (NaN) is not above zero either
            return None
        if shown == format_value(1.0, P, "en"):
            return float(f"{min(amounts):.2g}")
        if shown == format_value(0.0, P, "en"):
            return float(f"{max(amounts):.2g}")
        return None

    def _goal_cells(self, number: int) -> list[SimpleNumber]:
        rows = [r for r in self.rows if r.question == "goal" and r.number == number]
        return [cell for row in rows for cell in row.cells if cell is not None]


_MIDDLE = 2  # the place of the middle outcome among the goal's numbers
_PLACES = (
    *(("past", i) for i in range(3)),
    *(("crash", i) for i in range(4)),
    *(("goal", i) for i in range(4)),
)


def side_by_side(project: LabProject, workspace: Path, names: Sequence[str]) -> SimpleComparison:
    """Return the same few numbers of several portfolios, one column each, in ``names``' order.

    The rows are the answers' own numbers: nothing new is computed, and no portfolio is called
    the best. The histories share a chart when they start on the same date, from the same sum:
    it is drawn over the dates they all have, and ``same_dates`` says when one goes further (cash
    often has a month more). The numbers in the rows are each history's own, to its last date.
    """
    answers = [{a.question: a for a in simple_answers(project, workspace, name)} for name in names]
    rows = []
    for question, number in _PLACES:
        cells = tuple(
            a[question].numbers[number] if number < len(a[question].numbers) else None
            for a in answers
        )
        if any(c is not None for c in cells):
            rows.append(SimpleRow(question, number, cells))
    to_run = tuple(
        name
        for name, a in zip(names, answers, strict=True)
        if any(x.status not in ("current", "not applicable") for x in a.values())
    )
    frames = [a["past"].frame for a in answers]
    together = None
    drawn = [f for f in frames if f is not None]
    same = all(f.index.equals(drawn[0].index) for f in drawn)
    if drawn and len(drawn) == len(frames) and len({str(f.index[0]) for f in drawn}) == 1:
        together = pd.concat([f.iloc[:, 0] for f in drawn], axis=1, keys=list(names), join="inner")
    titles = {(a["past"].chart_en, a["past"].chart_it) for a in answers}
    en, it = titles.pop() if len(titles) == 1 else ("", "")
    return SimpleComparison(tuple(names), tuple(rows), together, to_run, same, en, it)

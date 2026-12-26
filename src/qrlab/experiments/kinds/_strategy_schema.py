"""The settings of ``backtest_lab``, described as data (design notes 12.1 and 22.10b)."""

from __future__ import annotations

from dataclasses import replace

from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds import _financing as fi
from qrlab.experiments.kinds import _hedging as hd
from qrlab.experiments.kinds._limits import LIMIT_FIELDS
from qrlab.experiments.schema import Field, FieldKind, KindSchema
from qrlab.lab.strategies import COVARIANCES, TREND_SIGNALS

__all__ = ["POLICIES", "RULES", "SCHEMA"]

_WEIGHT = s.number(
    "weight", "A block's weight.", "Il peso di un blocco.", minimum=0.0, maximum=1.0,
    unit="fraction",
)  # fmt: skip
_WEIGHTS = s.mapping(
    "weights",
    "Block = weight, adding up to 1.",
    "Blocco = peso, con somma 1.",
    FieldKind.TEXT,
    _WEIGHT,
)
_MIX = replace(_WEIGHTS, required=True)
_UNIVERSE = s.listing(
    "blocks",
    "The blocks the strategy chooses among.",
    "I blocchi tra cui la strategia sceglie.",
    s.text("block", "A chosen block.", "Un blocco scelto."),
)
_DEFENSIVE = s.text(
    "defensive",
    "The block held when out of the market, e.g. cash.",
    "Il blocco tenuto quando si esce dal mercato, ad esempio la liquidità.",
)


def _lookback(en: str, it: str, minimum: int) -> Field:
    return s.integer("lookback", en, it, minimum=minimum, unit="months")


POLICIES: dict[str, tuple[Field, ...]] = {
    "trade_on_signal": (),
    "calendar": (
        s.integer(
            "every",
            "Months between two rebalancings.",
            "Mesi tra due ribilanciamenti.",
            minimum=1,
            unit="months",
        ),
    ),
    "threshold": (
        s.number(
            "band",
            "Drift of a weight from its target that triggers a trade.",
            "Scostamento di un peso dal suo obiettivo che fa scattare un'operazione.",
            minimum=0.0, open_minimum=True, unit="fraction",
        ),
        s.choice(
            "to",
            "Where a trade goes: back to the target, or to the edge of the band.",
            "Dove porta un'operazione: di nuovo all'obiettivo o al bordo della banda.",
            ("target", "band"),
        ),
        s.boolean(
            "relative",
            "Whether the band is a share of each target (25 % of a 10 % target is 2.5 points) "
            "instead of points of weight. Absent: points.",
            "Se la banda è una quota di ogni obiettivo (il 25 % di un obiettivo del 10 % sono 2,5 "
            "punti) invece che punti di peso. Assente: punti.",
            required=False,
        ),
    ),
    "buy_and_hold": (),
}  # fmt: skip
"""When a portfolio trades: the type and its settings."""


def _policy(en: str, it: str, *, required: bool) -> Field:
    return s.variant("policy", en, it, "type", POLICIES, required=required)


_OWN_POLICY = _policy(
    "When this strategy alone trades. Absent: as the others.",
    "Quando opera questa sola strategia. Assente: come le altre.",
    required=False,
)

_SIGNED_MIX = s.mapping(
    "weights",
    "Block = weight, adding up to 1. With a financing table a weight may be negative (a short) "
    "and the sum is free: the rest is the account's cash.",
    "Blocco = peso, con somma 1. Con una tabella financing un peso può essere negativo (una "
    "vendita allo scoperto) e la somma è libera: il resto è la liquidità del conto.",
    FieldKind.TEXT,
    s.number("weight", "A block's weight.", "Il peso di un blocco.", unit="fraction"),
)

RULES: dict[str, tuple[Field, ...]] = {
    "fixed": (_SIGNED_MIX,),
    "volatility_target": (
        _MIX,
        s.number(
            "target",
            "The yearly volatility aimed at.",
            "La volatilità annua a cui si punta.",
            minimum=0.0, open_minimum=True, unit="fraction per year",
        ),
        _lookback("Months the volatility is measured on.", "Mesi su cui si misura la volatilità.",
                  2),
        s.number(
            "maximum",
            "The most the mix may take; up to 1, because nothing is borrowed.",
            "Il massimo che il mix può occupare; fino a 1, perché non si prende a prestito.",
            minimum=0.0, maximum=1.0, open_minimum=True, unit="fraction",
        ),
        _DEFENSIVE,
    ),
    "trend": (
        _MIX,
        s.choice(
            "signal",
            "When a block's trend is up: its level is above the average of its last month-end "
            "levels, or its return over those months is positive.",
            "Quando il trend di un blocco è al rialzo: il livello supera la media degli ultimi "
            "livelli di fine mese, o il rendimento in quei mesi è positivo.",
            TREND_SIGNALS,
        ),
        _lookback("Months the trend is read on.", "Mesi su cui si legge il trend.", 1),
        _DEFENSIVE,
    ),
    "momentum": (
        _UNIVERSE,
        _lookback("Months the return is measured on.", "Mesi su cui si misura il rendimento.", 1),
        s.integer(
            "skip",
            "Latest months left out of that return (1 with 12 is the classic 12-1).",
            "Ultimi mesi lasciati fuori da quel rendimento (1 con 12 è il classico 12-1).",
            minimum=0, unit="months",
        ),
        s.integer(
            "hold",
            "How many of the best blocks to hold, equally weighted.",
            "Quanti dei blocchi migliori tenere, a pesi uguali.",
            minimum=1,
        ),
    ),
    "inverse_volatility": (_UNIVERSE,),
    "risk_budget": (
        s.mapping(
            "budgets",
            "Block = share of the risk it must bring, adding up to 1; equal shares are risk "
            "parity.",
            "Blocco = quota del rischio che deve portare, con somma 1; quote uguali sono la "
            "risk parity.",
            FieldKind.TEXT,
            s.number(
                "budget", "A block's share of the risk.", "La quota di rischio di un blocco.",
                minimum=0.0, maximum=1.0, open_minimum=True, unit="fraction",
            ),
        ),
    ),
    "minimum_variance": (_UNIVERSE,),
    "maximum_diversification": (_UNIVERSE,),
    "hrp": (_UNIVERSE,),
    "maximum_sharpe": (
        _UNIVERSE,
        s.number(
            "shrinkage",
            "How far the past mean returns are pulled towards their average: 0 keeps them, 1 "
            "makes them equal.",
            "Quanto i rendimenti medi passati sono avvicinati alla loro media: 0 li lascia, 1 li "
            "rende uguali.",
            minimum=0.0, maximum=1.0, unit="fraction",
        ),
    ),
}  # fmt: skip
RULES["dual_momentum"] = (*RULES["momentum"], _DEFENSIVE)
"""Rule name -> its settings."""


def _values(key: str, en: str, it: str, *, whole: bool, unit: str | None = None) -> Field:
    item = (
        s.integer("value", "A value.", "Un valore.", minimum=0, unit=unit)
        if whole
        else s.number("value", "A value.", "Un valore.", minimum=0.0, unit=unit)
    )
    return s.listing(key, en, it, item, required=False)


_GRID = s.table(
    "grid",
    "Every combination of several values of one strategy's settings. Absent: no grid.",
    "Tutte le combinazioni di più valori delle impostazioni di una strategia. Assente: nessuna "
    "griglia.",
    (
        s.text("strategy", "The strategy to vary, by name.", "La strategia da variare, per nome."),
        _values("lookback", "Months looked back.", "Mesi guardati indietro.", whole=True,
                unit="months"),
        _values("skip", "Latest months left out.", "Ultimi mesi lasciati fuori.", whole=True,
                unit="months"),
        _values("hold", "How many blocks to hold.", "Quanti blocchi tenere.", whole=True),
        _values("target", "Yearly volatilities aimed at.", "Volatilità annue a cui puntare.",
                whole=False, unit="fraction per year"),
        _values("maximum", "The most the mix may take.", "Il massimo che il mix può occupare.",
                whole=False, unit="fraction"),
        _values("shrinkage", "How far the means are pulled together.",
                "Quanto le medie sono avvicinate.", whole=False, unit="fraction"),
        _values("decide_every", "Months between two decisions.", "Mesi tra due decisioni.",
                whole=True, unit="months"),
        _values("estimation_months", "Months of the estimation window.",
                "Mesi della finestra di stima.", whole=True, unit="months"),
        s.day(
            "choose_until",
            "The best combination up to this day is judged on the months after it. Absent: the "
            "grid is only described.",
            "La combinazione migliore fino a questo giorno è giudicata sui mesi dopo. Assente: la "
            "griglia è solo descritta.",
            required=False,
        ),
    ),
    required=False,
)  # fmt: skip

SCHEMA = KindSchema(
    inputs=b.input_specs(),
    parameters=(
        b.BLOCKS_FIELD,
        b.CURRENCY_FIELD,
        b.EURO_BEFORE_1999_FIELD,
        s.boolean(
            "real",
            "Report real values too, deflated by the inflation of the currency (euro, dollar or "
            "pound).",
            "Riporta anche i valori reali, deflazionati per l'inflazione della valuta (euro, "
            "dollaro o sterlina).",
        ),
        s.mapping(
            "strategies",
            "One to six strategies by name, each with its rule.",
            "Da una a sei strategie per nome, ognuna con la sua regola.",
            FieldKind.TEXT,
            s.variant(
                "strategy",
                "One strategy, by rule.",
                "Una strategia, per regola.",
                "rule",
                {name: (*fields, _OWN_POLICY) for name, fields in RULES.items()},
            ),
        ),
        s.integer(
            "decide_every",
            "Months between two decisions of every strategy.",
            "Mesi tra due decisioni di ogni strategia.",
            minimum=1, unit="months",
        ),
        s.integer(
            "execution_lag",
            "Months between a decision and its trade.",
            "Mesi tra una decisione e la sua esecuzione.",
            minimum=1, unit="months",
        ),
        _policy(
            "When the portfolios trade towards their strategies' weights.",
            "Quando i portafogli si spostano verso i pesi delle strategie.",
            required=True,
        ),
        s.table(
            "costs",
            "Transaction costs of each trade.",
            "Costi di transazione di ogni operazione.",
            (
                s.number(
                    "proportional",
                    "Cost as a fraction of the traded value.",
                    "Costo come frazione del controvalore scambiato.",
                    minimum=0.0, unit="fraction",
                ),
                s.number(
                    "fixed",
                    "Fixed cost of each order.",
                    "Costo fisso di ogni ordine.",
                    minimum=0.0, unit="currency units",
                ),
                s.mapping(
                    "by_block",
                    "Another fraction for the blocks named, e.g. dearer to trade.",
                    "Un'altra frazione per i blocchi indicati, ad esempio più cari da scambiare.",
                    FieldKind.TEXT,
                    s.number("cost", "The block's cost.", "Il costo del blocco.", minimum=0.0,
                             unit="fraction"),
                    allow_empty=True, required=False,
                ),
            ),
        ),
        s.number(
            "capital_gains_tax",
            "Tax rate on realised gains; 0 means no tax.",
            "Aliquota sulle plusvalenze realizzate; 0 significa nessuna imposta.",
            minimum=0.0, maximum=1.0, open_maximum=True, unit="fraction",
        ),
        s.number(
            "initial_value",
            "Starting value of each portfolio.",
            "Valore iniziale di ogni portafoglio.",
            minimum=0.0, open_minimum=True, unit="currency units",
        ),
        s.day(
            "start",
            "First month tested; the months before it are still read by the rules. Absent: as "
            "soon as every strategy can decide.",
            "Primo mese del test; i mesi precedenti sono comunque letti dalle regole. Assente: "
            "appena ogni strategia può decidere.",
            required=False,
        ),
        b.END_FIELD,
        b.OWN_SERIES_SPLICED_FIELD,
        s.table(
            "benchmark",
            "Typed weights to measure every strategy against, with the same costs and taxes. "
            "Absent: no comparison.",
            "Pesi scritti da te con cui misurare ogni strategia, con gli stessi costi e imposte. "
            "Assente: nessun confronto.",
            (_WEIGHTS, _policy("When the benchmark trades. Absent: as the strategies.",
                               "Quando opera il benchmark. Assente: come le strategie.",
                               required=False)),
            required=False,
        ),
        s.text(
            "risk_free",
            "The chosen block that stands for the risk-free rate in Sharpe ratios. Absent: the "
            "rate counts as zero.",
            "Il blocco scelto che fa da tasso privo di rischio negli indici di Sharpe. Assente: "
            "il tasso vale zero.",
            required=False,
        ),
        s.table(
            "estimation",
            "How the rules that estimate a covariance do it. Needed by those only.",
            "Come stimano la covarianza le regole che ne usano una. Serve solo a quelle.",
            (
                s.choice(
                    "window",
                    "Growing: all the months so far. Rolling: only the latest ones.",
                    "Growing: tutti i mesi fino a quel momento. Rolling: solo gli ultimi.",
                    ("growing", "rolling"),
                ),
                s.integer(
                    "months",
                    "The rolling window's months, or the fewest a growing one starts with.",
                    "I mesi della finestra mobile, o il minimo con cui inizia quella crescente.",
                    minimum=2, unit="months",
                ),
                s.choice("covariance", "The covariance estimator.",
                         "Lo stimatore della covarianza.", COVARIANCES),
                s.number(
                    "decay",
                    "With ewma only: the weight of each older month, between 0 and 1.",
                    "Solo con ewma: il peso di ogni mese più vecchio, tra 0 e 1.",
                    minimum=0.0, maximum=1.0, open_minimum=True, open_maximum=True,
                    required=False,
                ),
            ),
            required=False,
        ),
        s.table(
            "limits",
            "Limits on the weights the rules choose; the weights you type are left as typed.",
            "Limiti ai pesi scelti dalle regole; i pesi che scrivi tu restano come li scrivi.",
            (
                s.number(
                    "max_weight",
                    "The most one block may weigh; a strategy's defensive block is exempt.",
                    "Il peso massimo di un blocco; il blocco difensivo di una strategia è escluso.",
                    minimum=0.0, maximum=1.0, open_minimum=True, unit="fraction", required=False,
                ),
                *LIMIT_FIELDS,
            ),
            allow_empty=True,
            required=False,
        ),
        s.table(
            "trading",
            "How much of a due trade is made. Absent: all of it.",
            "Quanto di un'operazione dovuta si esegue. Assente: tutta.",
            (
                s.number(
                    "max_turnover",
                    "The most bought plus sold at one rebalancing, as a share of the portfolio.",
                    "Il massimo tra comprato e venduto in un ribilanciamento, come quota del "
                    "portafoglio.",
                    minimum=0.0, open_minimum=True, unit="fraction", required=False,
                ),
                s.number(
                    "min_trade",
                    "Moves of a block below this share of the portfolio are not made.",
                    "I movimenti di un blocco sotto questa quota del portafoglio non si fanno.",
                    minimum=0.0, maximum=1.0, open_maximum=True, unit="fraction", required=False,
                ),
            ),
            allow_empty=True,
            required=False,
        ),
        s.table(
            "fees",
            "Yearly costs of holding, taken every month. Absent: none.",
            "Costi annui di detenzione, tolti ogni mese. Assente: nessuno.",
            (
                s.mapping(
                    "by_block",
                    "Block = yearly fee, e.g. the TER of the fund that follows it.",
                    "Blocco = costo annuo, ad esempio il TER del fondo che lo segue.",
                    FieldKind.TEXT,
                    s.number("fee", "The yearly fee.", "Il costo annuo.", minimum=0.0,
                             maximum=1.0, open_maximum=True, unit="fraction per year"),
                    allow_empty=True, required=False,
                ),
                s.number(
                    "cash",
                    "What an account keeps of the market rate, a year, on every cash block.",
                    "Quanto un conto trattiene del tasso di mercato, all'anno, su ogni blocco di "
                    "liquidità.",
                    minimum=0.0, maximum=1.0, open_maximum=True, unit="fraction per year",
                    required=False,
                ),
            ),
            allow_empty=True,
            required=False,
        ),
        s.table(
            "losses",
            "Italian loss rules for the capital-gains tax. Absent: no loss rules.",
            "Regole italiane sulle minusvalenze per l'imposta sulle plusvalenze. Assente: "
            "nessuna regola sulle minusvalenze.",
            (
                s.integer(
                    "carry_years",
                    "Years in which a realised loss can offset later gains.",
                    "Anni in cui una minusvalenza realizzata può compensare plusvalenze "
                    "successive.",
                    minimum=0, unit="years",
                ),
                s.listing(
                    "fund_assets",
                    "Blocks held through funds, whose gains cannot absorb losses.",
                    "Blocchi detenuti tramite fondi, le cui plusvalenze non assorbono "
                    "minusvalenze.",
                    s.text("block", "A chosen block.", "Un blocco scelto."),
                    allow_empty=True,
                ),
            ),
            required=False,
        ),
        fi.FIELD,
        hd.FIELD,
        s.table(
            "plan",
            "The same amount every month, paid in (above 0) or taken out (below 0). Absent: none.",
            "La stessa somma ogni mese, versata (sopra 0) o prelevata (sotto 0). Assente: nessuna.",
            (
                s.number("flow", "The monthly amount.", "La somma mensile.",
                         unit="currency units"),
                s.boolean(
                    "indexed",
                    "Grow the amount with inflation (needs real = true).",
                    "Fai crescere la somma con l'inflazione (richiede real = true).",
                ),
            ),
            required=False,
        ),
        s.table(
            "validation",
            "How far to trust the result.",
            "Quanto fidarsi del risultato.",
            (
                s.integer(
                    "subperiods",
                    "Equal parts the period is cut into, each with its own figures. Absent: none.",
                    "Parti uguali in cui dividere il periodo, ognuna con i suoi numeri. Assente: "
                    "nessuna.",
                    minimum=2, maximum=10, required=False,
                ),
                s.listing(
                    "vary_by",
                    "Multiply every number of every strategy by these, one at a time, then the "
                    "costs, then add a month of delay. Absent: no sensitivity.",
                    "Moltiplica ogni numero di ogni strategia per questi, uno alla volta, poi i "
                    "costi, poi aggiungi un mese di ritardo. Assente: nessuna sensibilità.",
                    s.number("factor", "A factor.", "Un fattore.", minimum=0.0, open_minimum=True),
                    required=False,
                ),
                s.integer(
                    "earlier_trials",
                    "Other settings you tried before on this history: they raise the bar for the "
                    "best result.",
                    "Altre impostazioni che hai già provato su questa storia: alzano l'asticella "
                    "per il risultato migliore.",
                    minimum=0, required=False,
                ),
                _GRID,
            ),
            allow_empty=True,
            required=False,
        ),
    ),
)  # fmt: skip
"""What ``backtest_lab`` accepts."""

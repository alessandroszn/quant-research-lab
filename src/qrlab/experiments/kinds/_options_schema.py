"""What ``options_lab`` accepts, described as data (design note 22.10c)."""

from __future__ import annotations

from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds import _option_market as option_market
from qrlab.experiments.schema import KindSchema

__all__ = ["LEG", "MAX_LEGS", "SCHEMA"]

MAX_LEGS = 12
"""The most options a strategy may hold: the panel redraws all of them at every change."""

_VOLATILITY = s.number(
    "volatility",
    "The volatility a year, for every leg that does not say its own.",
    "La volatilità annua, per ogni gamba che non indica la sua.",
    minimum=0.0,
    open_minimum=True,
    unit="fraction",
)
_HESTON = (
    s.number(
        "v0",
        "Today's variance: the square of today's volatility (0.04 for 20 %).",
        "La varianza di oggi: il quadrato della volatilità di oggi (0,04 per il 20 %).",
        minimum=0.0,
        open_minimum=True,
        unit="fraction",
    ),
    s.number(
        "kappa",
        "How fast the variance goes back to its long-run level, a year.",
        "Quanto in fretta la varianza torna al livello di lungo periodo, all'anno.",
        minimum=0.0,
        open_minimum=True,
    ),
    s.number(
        "theta",
        "The long-run variance.",
        "La varianza di lungo periodo.",
        minimum=0.0,
        open_minimum=True,
        unit="fraction",
    ),
    s.number(
        "sigma",
        "How much the variance itself moves: more of it bends the smile.",
        "Quanto si muove la varianza stessa: più è alta, più lo smile si curva.",
        minimum=0.0,
    ),
    s.number(
        "rho",
        "The correlation of price and variance; below 0, falls come with more volatility.",
        "La correlazione tra prezzo e varianza; sotto 0, i ribassi portano più volatilità.",
        minimum=-1.0,
        maximum=1.0,
        open_minimum=True,
        open_maximum=True,
    ),
)

LEG = (
    s.choice(
        "side",
        "Bought, or sold (written).",
        "Comprata, o venduta (scritta).",
        ("buy", "sell"),
    ),
    s.number(
        "quantity",
        "How many options of this kind.",
        "Quante opzioni di questo tipo.",
        minimum=0.0,
        open_minimum=True,
        unit="options",
    ),
    s.choice(
        "type",
        "A call gains when the price rises, a put when it falls.",
        "Una call guadagna se il prezzo sale, una put se scende.",
        ("call", "put"),
    ),
    s.variant(
        "strike",
        "The price at which the option can be exercised.",
        "Il prezzo a cui l'opzione si può esercitare.",
        "as",
        {
            "price": (
                s.number(
                    "value",
                    "The strike, as a price.",
                    "Lo strike, come prezzo.",
                    minimum=0.0,
                    open_minimum=True,
                    unit="currency units",
                ),
            ),
            "percent": (
                s.number(
                    "value",
                    "The strike as a share of today's price: 105 % is 5 % above it.",
                    "Lo strike come quota del prezzo di oggi: 105 % è il 5 % sopra.",
                    minimum=0.0,
                    open_minimum=True,
                    unit="fraction",
                ),
            ),
            "delta": (
                s.number(
                    "value",
                    "The option's delta without its sign: 0.50 is about at the money, 0.25 "
                    "farther away.",
                    "Il delta dell'opzione senza segno: 0,50 è circa alla pari, 0,25 più lontano.",
                    minimum=0.0,
                    maximum=1.0,
                    open_minimum=True,
                    open_maximum=True,
                    unit="delta",
                ),
            ),
        },
    ),
    s.variant(
        "expiry",
        "The day the option ends.",
        "Il giorno in cui l'opzione finisce.",
        "as",
        {
            "days": (
                s.integer(
                    "days",
                    "Calendar days from the date of the values.",
                    "Giorni di calendario dalla data dei valori.",
                    minimum=1,
                    unit="days",
                ),
            ),
            "date": (s.day("date", "The expiry date.", "La data di scadenza."),),
        },
    ),
    s.variant(
        "volatility",
        "Optional: this leg's own volatility, typed or taken from a price. Without it, the "
        "model's.",
        "Facoltativo: la volatilità di questa gamba, scritta o ricavata da un prezzo. Se manca, "
        "quella del modello.",
        "as",
        {
            "typed": (
                s.number(
                    "value",
                    "This leg's volatility a year.",
                    "La volatilità annua di questa gamba.",
                    minimum=0.0,
                    open_minimum=True,
                    unit="fraction",
                ),
            ),
            "price": (
                s.number(
                    "value",
                    "What one option costs per unit of the underlying: its volatility is found.",
                    "Quanto costa un'opzione per unità di sottostante: si trova la volatilità.",
                    minimum=0.0,
                    open_minimum=True,
                    unit="currency units",
                ),
            ),
        },
        required=False,
    ),
    s.choice(
        "style",
        "Optional: european (only at expiry, the default) or american (any time, with a tree or a "
        "grid).",
        "Facoltativo: european (solo a scadenza, predefinito) o american (in ogni momento, con un "
        "albero o una griglia).",
        ("european", "american"),
        required=False,
    ),
)
"""One option of a strategy."""

_STEPS = s.integer(
    "steps",
    "How many steps the tree takes to expiry: more is finer and slower.",
    "Quanti passi fa l'albero fino alla scadenza: di più è più fine e più lento.",
    minimum=2,
    maximum=1000,
    unit="steps",
)

SCHEMA = KindSchema(
    inputs=(),
    parameters=(
        s.text("underlying", "The underlying's name.", "Il nome del sottostante."),
        s.currency(
            "currency",
            "The currency of the strikes and the values.",
            "La valuta degli strike e dei valori.",
        ),
        s.day(
            "valuation_date",
            "The date of the values: days to expiry are counted from here.",
            "La data dei valori: da qui si contano i giorni alla scadenza.",
        ),
        s.number(
            "spot",
            "The underlying's price that day (the futures price with black76).",
            "Il prezzo del sottostante quel giorno (il prezzo futures con black76).",
            minimum=0.0,
            open_minimum=True,
            unit="currency units",
        ),
        s.variant(
            "model",
            "How prices are assumed to move.",
            "Come si assume che si muovano i prezzi.",
            "name",
            {
                "black_scholes": (_VOLATILITY,),
                "black76": (_VOLATILITY,),
                "heston": _HESTON,
            },
        ),
        option_market.RATES,
        option_market.DIVIDENDS,
        s.choice(
            "day_count",
            "How dates become years.",
            "Come le date diventano anni.",
            tuple(sorted(option_market.DAY_COUNTS)),
        ),
        s.records(
            "legs",
            "The options held together, one per line.",
            "Le opzioni tenute insieme, una per riga.",
            LEG,
        ),
        s.number(
            "contract_size",
            "Units of the underlying behind one option: often 100 on shares, 1 for a plain "
            "example.",
            "Unità di sottostante dietro un'opzione: spesso 100 sulle azioni, 1 per un esempio "
            "semplice.",
            minimum=0.0,
            open_minimum=True,
            unit="units",
        ),
        s.number(
            "units_held",
            "Units of the underlying held with the options: 0 for none, below 0 if owed.",
            "Unità di sottostante tenute con le opzioni: 0 per nessuna, sotto 0 se dovute.",
            unit="units",
        ),
        s.number(
            "fee",
            "Optional: what the broker takes for each option, paid once at the start.",
            "Facoltativo: quanto prende il broker per ogni opzione, una volta all'inizio.",
            minimum=0.0,
            unit="currency units",
            required=False,
        ),
        s.variant(
            "method",
            "How the options are valued. American exercise needs a tree or the grid.",
            "Come si valutano le opzioni. L'esercizio americano richiede un albero o la griglia.",
            "name",
            {
                "closed_form": (),
                "binomial": (_STEPS,),
                "trinomial": (_STEPS,),
                "crank_nicolson": (
                    s.integer(
                        "spot_steps",
                        "Steps of the grid in the price.",
                        "Passi della griglia nel prezzo.",
                        minimum=4,
                        maximum=500,
                        unit="steps",
                    ),
                    s.integer(
                        "time_steps",
                        "Steps of the grid in time.",
                        "Passi della griglia nel tempo.",
                        minimum=2,
                        maximum=500,
                        unit="steps",
                    ),
                ),
            },
        ),
        s.table(
            "what_if",
            "Other prices, volatilities and days to try.",
            "Altri prezzi, volatilità e giorni da provare.",
            (
                s.listing(
                    "spot_moves",
                    "Moves of the price, as shares of today's: -10 % and 10 %.",
                    "Movimenti del prezzo, come quote di quello di oggi: -10 % e 10 %.",
                    s.number(
                        "move",
                        "A move.",
                        "Un movimento.",
                        minimum=-1.0,
                        open_minimum=True,
                        unit="fraction",
                    ),
                ),
                s.listing(
                    "volatility_moves",
                    "Points added to every volatility: 5 % turns 20 % into 25 %.",
                    "Punti aggiunti a ogni volatilità: 5 % porta il 20 % al 25 %.",
                    s.number("move", "A move.", "Un movimento.", unit="fraction"),
                ),
                s.integer(
                    "dates",
                    "How many days to look at, from today to the first expiry.",
                    "Quanti giorni guardare, da oggi alla prima scadenza.",
                    minimum=2,
                    maximum=12,
                    unit="dates",
                ),
                s.number(
                    "chart_range",
                    "How far the charts go on each side of today's price.",
                    "Quanto vanno lontano i grafici, da ogni lato del prezzo di oggi.",
                    minimum=0.0,
                    maximum=1.0,
                    open_minimum=True,
                    open_maximum=True,
                    unit="fraction",
                ),
            ),
        ),
        s.table(
            "simulation",
            "Optional: value the strategy on random paths too, as a second opinion. Needs a seed.",
            "Facoltativo: valuta la strategia anche su percorsi casuali, come secondo parere. "
            "Serve un seme.",
            (
                s.integer(
                    "paths",
                    "How many paths: four times as many halve the error.",
                    "Quanti percorsi: il quadruplo dimezza l'errore.",
                    minimum=1024,
                    unit="paths",
                ),
                s.boolean(
                    "antithetic",
                    "Pair every path with its mirror image.",
                    "Accoppia ogni percorso al suo speculare.",
                ),
            ),
            required=False,
        ),
    ),
)
"""The settings of ``options_lab``."""

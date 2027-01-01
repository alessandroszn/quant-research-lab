"""The points of each kind's notice, in both languages."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Note:
    """One point of a kind's notice, in both languages."""

    en: str
    it: str


ADVICE_NOTE = Note(
    "Research analytics, not investment advice.",
    "Analisi a scopo di ricerca, non consulenza finanziaria.",
)

_BLOCKS = Note(
    "Building blocks are index proxies or models, not funds: no fund costs, taxes or tracking "
    "error.",
    "I mattoni sono indici o modelli, non fondi: niente costi dei fondi, tasse o errore di "
    "replica.",
)
_SURVIVORS = Note(
    "The histories are those of markets that survived and kept records.",
    "Le storie sono quelle dei mercati sopravvissuti e documentati.",
)
_STUDY = Note(
    "A published study reproduced on public data; each table says whether it is in-sample or "
    "out-of-sample.",
    "Uno studio pubblicato riprodotto su dati pubblici; ogni tabella dice se è in campione o "
    "fuori campione.",
)

KIND_NOTES: Mapping[str, tuple[Note, ...]] = {
    "portfolio_report": (
        Note(
            "Your portfolio as recorded: returns, costs, composition and health checks.",
            "Il tuo portafoglio come registrato: rendimenti, costi, composizione e controlli.",
        ),
        Note(
            "Time-weighted and money-weighted returns are shown apart, never mixed.",
            "I rendimenti ponderati per il tempo e per il denaro sono separati, mai mescolati.",
        ),
    ),
    "risk_report": (
        Note(
            "Risk estimated from past returns under the stated model.",
            "Rischio stimato dai rendimenti passati con il modello dichiarato.",
        ),
        Note(
            "Future losses can be larger than any of these numbers.",
            "Le perdite future possono essere maggiori di questi numeri.",
        ),
    ),
    "scenario_analysis": (
        Note(
            "What-if stress tests on today's weights.", 'Prove di stress "e se" sui pesi di oggi.'
        ),
        Note(
            "They are not forecasts, and not probabilities of loss.",
            "Non sono previsioni, né probabilità di perdita.",
        ),
    ),
    "projection": (
        Note(
            "Scenarios from the stated assumptions, not a forecast.",
            "Scenari dalle ipotesi dichiarate, non una previsione.",
        ),
        Note(
            "The outcome is a distribution: no single path is expected.",
            "L'esito è una distribuzione: nessun percorso singolo è quello atteso.",
        ),
    ),
    "optimisation": (
        Note(
            "In-sample weights: what this method does with these estimates.",
            "Pesi in campione: cosa fa questo metodo con queste stime.",
        ),
        Note(
            "Not a forecast and not a recommendation.",
            "Non è una previsione né una raccomandazione.",
        ),
    ),
    "backtest": (
        Note(
            "One historical path, with the stated costs, lag and taxes.",
            "Un solo percorso storico, con i costi, il ritardo e le tasse dichiarati.",
        ),
        Note("Past results are not a forecast.", "I risultati passati non sono una previsione."),
    ),
    "backtest_lab": (
        Note(
            "One historical path per strategy, with the stated costs, fees, lag and taxes.",
            "Un solo percorso storico per strategia, con i costi, le commissioni, il ritardo e le "
            "tasse dichiarati.",
        ),
        Note(
            "The best of several looks better than it is: the luck table says by how much.",
            "La migliore tra tante sembra migliore di quanto sia: la tabella della fortuna dice "
            "di quanto.",
        ),
        Note(
            "Numbers typed by you may have been chosen after seeing the same history: in sample.",
            "I numeri scritti da te possono essere stati scelti dopo aver visto la stessa storia: "
            "in campione.",
        ),
        Note("Past results are not a forecast.", "I risultati passati non sono una previsione."),
    ),
    "asset_history": (
        Note(
            "How each building block behaved in the data, in your currency.",
            "Come si è comportato ogni mattone nei dati, nella tua valuta.",
        ),
        _BLOCKS,
    ),
    "history_lab": (
        Note(
            "One historical path of a fixed allocation, before and after costs and taxes.",
            "Un solo percorso storico di un'allocazione fissa, prima e dopo costi e tasse.",
        ),
        Note(
            "Rolling windows, episodes and start dates overlap: they describe the past and are "
            "not probabilities.",
            "Finestre, episodi e date di inizio si sovrappongono: descrivono il passato, non "
            "sono probabilità.",
        ),
        _BLOCKS,
        _SURVIVORS,
    ),
    "future_lab": (
        Note(
            "A distribution under the stated assumptions, not a forecast.",
            "Una distribuzione sotto le ipotesi dichiarate, non una previsione.",
        ),
        Note(
            "Every candidate runs on the same simulated paths: differences come from the weights.",
            "Tutti i candidati sugli stessi percorsi simulati: le differenze vengono dai pesi.",
        ),
        Note(
            "Probabilities carry their Monte Carlo standard errors.",
            "Le probabilità hanno il loro errore standard Monte Carlo.",
        ),
    ),
    "model_check": (
        Note(
            "Each method was calibrated only on data before each origin and compared with what "
            "came next.",
            "Ogni metodo è stato calibrato solo sui dati prima di ogni origine e confrontato con "
            "ciò che è venuto dopo.",
        ),
        Note(
            "Tests use the non-overlapping origins only: few origins mean little power, and "
            "'not rejected' is not 'well calibrated'.",
            "I test usano solo le origini che non si sovrappongono: poche origini, poca forza; "
            "'non respinto' non vuol dire 'ben calibrato'.",
        ),
        _SURVIVORS,
    ),
    "model_check_panel": (
        Note(
            "Each method learned only from years before each origin and was compared with what "
            "came next.",
            "Ogni metodo ha imparato solo dagli anni prima di ogni origine ed è stato "
            "confrontato con ciò che è venuto dopo.",
        ),
        Note(
            "One test, on dates whose horizons do not overlap; everything else is described, "
            "not tested.",
            "Un solo test, su date i cui orizzonti non si sovrappongono; tutto il resto è "
            "descritto, non testato.",
        ),
        _SURVIVORS,
    ),
    "option_pricing": (
        Note(
            "Model values of options on stated inputs: not quotes, not forecasts.",
            "Valori di modello di opzioni su dati indicati: non quotazioni, non previsioni.",
        ),
        Note(
            "Values are checked a second way where one exists; the checks table shows each "
            "difference, and which values have no second way.",
            "I valori sono controllati in un secondo modo dove esiste; la tabella dei controlli "
            "mostra ogni differenza e quali valori non ne hanno uno.",
        ),
    ),
    "options_lab": (
        Note(
            "Model values on the inputs you typed: not quotes, not forecasts.",
            "Valori di modello sui dati che hai scritto: non quotazioni, non previsioni.",
        ),
        Note(
            "Results are read on the first expiry: the value then less the cost today. Interest "
            "on the cost, the underlying's dividends, spreads, margins and taxes are left out.",
            "I risultati si leggono alla prima scadenza: il valore di allora meno il costo di "
            "oggi. Restano fuori gli interessi sul costo, i dividendi del sottostante, gli "
            "spread, i margini e le tasse.",
        ),
        Note(
            "Every result is checked a second way; the checks table shows each difference.",
            "Ogni risultato è controllato in un secondo modo; la tabella dei controlli mostra "
            "ogni differenza.",
        ),
    ),
    "hedging_lab": (
        Note(
            "Delta hedging simulated in a stated world: a model, not a trading result.",
            "Copertura delta simulata in un mondo indicato: un modello, non un risultato di "
            "trading.",
        ),
        Note(
            "With the drift equal to the rate, the mean P&L without costs must be the premium "
            "less the world's value: the checks table tests it in every hedge.",
            "Con la deriva uguale al tasso, il P&L medio senza costi deve essere il premio meno "
            "il valore nel mondo: la tabella dei controlli lo verifica in ogni copertura.",
        ),
        Note(
            "A hedge that uses Heston's model knows the world's true parameters and each day's "
            "variance: a best case, since a real hedger estimates both.",
            "Una copertura che usa il modello di Heston conosce i parametri veri del mondo e la "
            "varianza di ogni giorno: è il caso migliore, perché nella realtà si stimano.",
        ),
    ),
    "vol_surface": (
        Note(
            "A surface fitted to quotes and the model values under it: synthetic quotes are "
            "labelled so, imported ones stay local; not quotes, not forecasts.",
            "Una superficie adattata alle quotazioni e i valori di modello che ne derivano: le "
            "quotazioni sintetiche sono indicate come tali, quelle importate restano locali; non "
            "quotazioni, non previsioni.",
        ),
        Note(
            "A surface with static arbitrage is reported, not repaired: local volatility is "
            "refused where it is not defined, with the reason.",
            "Una superficie con arbitraggio statico è segnalata, non riparata: la volatilità "
            "locale è rifiutata dove non è definita, con il motivo.",
        ),
        Note(
            "Between local volatility and Heston, the quotes do not say which mixing weight is "
            "right: only quoted barriers would. Read the range of values, not one of them.",
            "Tra volatilità locale e Heston, le quotazioni non dicono quale peso del miscuglio "
            "sia giusto: lo direbbero solo barriere quotate. Leggi l'intervallo dei valori, non "
            "uno solo.",
        ),
    ),
    "shock_lab": (
        Note(
            "Stated what-ifs, applied at once with the weights held: not probabilities, not "
            "forecasts.",
            "Ipotesi dichiarate, applicate in un colpo con i pesi fermi: non probabilità, non "
            "previsioni.",
        ),
        Note(
            "Every block a shock does not touch is listed as unshocked.",
            "Ogni mattone che uno shock non tocca è elencato come non colpito.",
        ),
    ),
    "construction_lab": (
        Note(
            "Every number is estimated on the stated window: in-sample.",
            "Ogni numero è stimato sulla finestra dichiarata: in campione.",
        ),
        Note(
            "A constructed portfolio is a starting point, not a recommendation: optimisers "
            "magnify estimation error.",
            "Un portafoglio costruito è un punto di partenza, non una raccomandazione: gli "
            "ottimizzatori ingigantiscono l'errore di stima.",
        ),
        Note(
            "The stability table shows how much of each weight is the window's noise.",
            "La tabella di stabilità mostra quanto di ogni peso è rumore della finestra.",
        ),
    ),
    "economy": (
        Note(
            "It describes: nothing is tested, and a handful of falls proves nothing. The series "
            "were chosen knowing how history went.",
            "Descrive: non prova nulla, e poche cadute non dimostrano niente. Le serie sono state "
            "scelte sapendo com'è andata.",
        ),
        Note(
            "The values are today's: they came out months after their date and were revised since, "
            "so nobody could have read them that day.",
            "I valori sono quelli di oggi: sono usciti mesi dopo la loro data e poi corretti, "
            "quindi quel giorno nessuno poteva leggerli.",
        ),
        Note(
            "None of these is something you could have held: they are not building blocks.",
            "Nessuna di queste è una cosa che si poteva comprare: non sono mattoni.",
        ),
    ),
    "factor_premia": (
        Note(
            "On paper: no trading costs, no fee to borrow shares, no taxes. A fund earns less.",
            "Sulla carta: senza costi di negoziazione, senza prestito delle azioni, senza tasse. "
            "Un fondo rende meno.",
        ),
        Note(
            "The factors were found by looking at the past, mostly the American one: their past "
            "average flatters them.",
            "I fattori sono stati trovati guardando il passato, soprattutto americano: la media "
            "passata li abbellisce.",
        ),
        Note(
            "A small country has few companies: in Italy, a few dozen in 1986.",
            "Un Paese piccolo ha poche imprese: in Italia, qualche decina nel 1986.",
        ),
    ),
    "explain_lab": (
        Note(
            "It describes past months: a sensitivity is not a forecast, and an unexplained return "
            "is not skill.",
            "Descrive mesi passati: una sensibilità non è una previsione, e un rendimento non "
            "spiegato non è bravura.",
        ),
        Note(
            "A difference that may be luck is not a proof that the two are equal.",
            "Una differenza che può essere fortuna non prova che i due siano uguali.",
        ),
        Note(
            "The factors are Kenneth French's, or Global Factor Data's for a single country, "
            "turned from dollars into your currency and before "
            "costs; bonds and gold are blocks above cash.",
            "I fattori sono di Kenneth French, o di Global Factor Data per un solo Paese, "
            "convertiti dai dollari nella tua valuta e prima dei "
            "costi; obbligazioni e oro sono mattoni oltre la liquidità.",
        ),
        Note(
            "The currency part follows the currency an index is published in, not the countries "
            "of its companies.",
            "La parte del cambio segue la valuta in cui è pubblicato un indice, non i Paesi delle "
            "sue imprese.",
        ),
        Note(
            "Trading costs and taxes are not modelled.",
            "I costi di negoziazione e le tasse non ci sono.",
        ),
        _BLOCKS,
    ),
    "explain_portfolio": (
        Note(
            "It describes past months: a sensitivity is not a forecast, and an unexplained return "
            "is not skill.",
            "Descrive mesi passati: una sensibilità non è una previsione, e un rendimento non "
            "spiegato non è bravura.",
        ),
        Note(
            "The returns compared are time-weighted, after the costs and taxes you paid; the "
            "reference pays none.",
            "I rendimenti confrontati sono ponderati per il tempo (TWR), dopo i costi e le tasse "
            "che hai pagato; il riferimento non ne paga.",
        ),
        Note(
            "Today's funds were chosen knowing how they had done: a good past there proves "
            "nothing.",
            "I fondi di oggi sono stati scelti sapendo com'erano andati: un buon passato lì non "
            "prova niente.",
        ),
        Note(
            "The funds part depends on the blocks you chose for each fund: a wrong block looks "
            "like a good or a bad fund.",
            "La parte dei fondi dipende dai mattoni che hai scelto per ognuno: un mattone "
            "sbagliato sembra un fondo buono o cattivo.",
        ),
        Note(
            "A difference that may be luck is not a proof that the two are equal.",
            "Una differenza che può essere fortuna non prova che i due siano uguali.",
        ),
        Note(
            "Taxes not yet due on unsold gains are not counted.",
            "Le tasse non ancora dovute sui guadagni non venduti non ci sono.",
        ),
        _BLOCKS,
    ),
    "fama_macbeth_characteristics": (
        Note(
            "One regression a month on the portfolios present that month, on characteristics "
            "known the stated lag before: every number is in sample, per month.",
            "Una regressione al mese sui portafogli presenti quel mese, su caratteristiche note "
            "al ritardo indicato: ogni numero è in campione, al mese.",
        ),
        Note(
            "The characteristics are observed, not estimated: no Shanken correction applies.",
            "Le caratteristiche sono osservate, non stimate: la correzione di Shanken non si "
            "applica.",
        ),
        Note(
            "Firm size moves with past returns, so its premium mixes size with reversal.",
            "La dimensione si muove con i rendimenti passati, quindi il suo premio mescola "
            "dimensione e inversione.",
        ),
    ),
    "fama_macbeth": (
        Note(
            "Full-sample betas and premia: every number is in sample, per month, not annualised.",
            "Beta e premi sull'intero campione: ogni numero è in campione, al mese, non "
            "annualizzato.",
        ),
        Note(
            "Shanken's errors allow for the estimated betas but assume iid errors; neither set "
            "corrects the pull of the premia towards zero.",
            "Gli errori di Shanken tengono conto delle beta stimate ma presuppongono errori iid; "
            "nessuno dei due corregge lo spostamento dei premi verso zero.",
        ),
        Note(
            "A factor whose betas barely differ can look priced by accident.",
            "Un fattore le cui beta quasi non differiscono può sembrare remunerato per caso.",
        ),
        Note(
            "The joint tests reject when the pricing errors are not all zero, not when they are "
            "large; GRS's F is exact only for normal errors.",
            "I test congiunti rifiutano quando gli errori di prezzo non sono tutti zero, non "
            "quando sono grandi; la F di GRS è esatta solo con errori normali.",
        ),
    ),
    "study_volatility_managed": (_STUDY,),
    "study_one_over_n": (_STUDY,),
    "study_factor_zoo": (_STUDY,),
    "study_rebalancing": (_STUDY,),
    "study_protection": (
        _STUDY,
        Note(
            "The options are hypothetical, priced by a stated rule, not by quotes.",
            "Le opzioni sono ipotetiche, prezzate con una regola dichiarata, non con quotazioni.",
        ),
    ),
}
"""Kind -> the points of its notice that hold for every run; the run's full notice stays too."""

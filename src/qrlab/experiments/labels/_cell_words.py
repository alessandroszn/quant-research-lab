"""The words of the texts the runs write in their cells, in English and Italian (22.17).

Data only: :mod:`qrlab.experiments.labels._cells` says how they are looked up. A key of
:data:`CODES` and :data:`NAME_COLUMNS` is a column (``method``), a column of one kind
(``risk_report.method``) or of one table (``risk_report.var_es.method``); the most precise wins.
"""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.experiments.labels._economy import ALL_FACTORS, LINES, REGIONS
from qrlab.experiments.labels._explain import FACTORS
from qrlab.reporting.check_labels import CHECK_LABELS
from qrlab.reporting.formatting import Language
from qrlab.reporting.labels import LABELS

__all__ = [
    "CODES",
    "ENGLISH",
    "NAMED",
    "NAME_COLUMNS",
    "PHRASES",
    "SHARED",
]

_Words = tuple[str, str]  # English, Italian


def _report(prefix: str, *codes: str) -> dict[str, _Words]:
    """Return the words the portfolio report has for ``codes``: one translation, not two."""
    en, it = LABELS[Language.EN], LABELS[Language.IT]
    return {code: (en[prefix + code], it[prefix + code]) for code in codes}


_METHODS: Mapping[str, _Words] = {
    "equal_weights": ("Equal weights", "Pesi uguali"),
    "equal_risk_contribution": ("Equal risk (risk parity)", "Rischio uguale (risk parity)"),
    "hierarchical_risk_parity": ("Hierarchical risk parity", "Risk parity gerarchico"),
    "hrp": ("Hierarchical risk parity", "Risk parity gerarchico"),
    "maximum_diversification": ("Maximum diversification", "Massima diversificazione"),
    "maximum_sharpe": ("Maximum Sharpe", "Massimo Sharpe"),
    "mean_variance": ("Mean-variance", "Media-varianza"),
    "minimum_variance": ("Minimum variance", "Minima varianza"),
    "risk_budgeting": ("Risk shares you choose", "Quote di rischio scelte da te"),
    "risk_parity": ("Equal risk (risk parity)", "Rischio uguale (risk parity)"),
}
_PROJECTIONS: Mapping[str, _Words] = {
    "blocks": ("Past months drawn again", "Mesi passati riestratti"),
    "blocks_uncertain": (
        "Past months drawn again, with the estimate's error",
        "Mesi passati riestratti, con l'errore di stima",
    ),
    "bootstrap": ("Past months drawn again", "Mesi passati riestratti"),
    "copula": ("Joint crashes (copula)", "Crolli congiunti (copula)"),
    "estimated": ("Estimated on the window", "Stimate sulla finestra"),
    "normal": ("Normal", "Normale"),
    "regimes": ("Calm and turbulent periods", "Periodi calmi e turbolenti"),
    "typed": ("Typed by you", "Scritte da te"),
}
_TAILS: Mapping[str, _Words] = {
    "cornish_fisher": ("Cornish-Fisher", "Cornish-Fisher"),
    "Cornish-Fisher": ("Cornish-Fisher", "Cornish-Fisher"),
    "evt": ("Extreme values", "Valori estremi"),
    "evt_filtered": ("Extreme values, filtered", "Valori estremi, filtrati"),
    "evt_garch": ("GARCH with extreme values", "GARCH con valori estremi"),
    "filtered_historical": (
        "Filtered historical simulation",
        "Simulazione storica filtrata",
    ),
    "garch": ("GARCH", "GARCH"),
    "garch_filtered_historical": (
        "GARCH with filtered historical simulation",
        "GARCH con simulazione storica filtrata",
    ),
    "historical": ("Historical simulation", "Simulazione storica"),
    "normal": ("Normal", "Normale"),
}
_CHANGES: Mapping[str, _Words] = {
    "base": ("As assumed", "Come ipotizzato"),
    "cost_up": ("Higher costs", "Costi più alti"),
    "costs_up": ("Higher costs", "Costi più alti"),
    "inflation_down": ("Lower inflation", "Inflazione più bassa"),
    "inflation_up": ("Higher inflation", "Inflazione più alta"),
    "mean_down": ("Lower returns", "Rendimenti più bassi"),
    "mean_up": ("Higher returns", "Rendimenti più alti"),
    "no_skew": ("No skew", "Senza skew"),
    "ratio_down": ("Lower volatility ratio", "Rapporto di volatilità più basso"),
    "ratio_up": ("Higher volatility ratio", "Rapporto di volatilità più alto"),
    "vol_down": ("Lower volatility", "Volatilità più bassa"),
    "vol_up": ("Higher volatility", "Volatilità più alta"),
}
_EPISODES: Mapping[str, _Words] = {
    "covid_2020": ("Covid, 2020", "Covid, 2020"),
    "crash_1929": ("Crash of 1929", "Crollo del 1929"),
    "crash_1987": ("Crash of 1987", "Crollo del 1987"),
    "dotcom_2000": ("Dot-com, 2000", "Bolla di Internet, 2000"),
    "euro_2011": ("Euro crisis, 2011", "Crisi dell'euro, 2011"),
    "gfc_2007": ("Financial crisis, 2007", "Crisi finanziaria, 2007"),
    "inflation_1973": ("Inflation, 1973", "Inflazione, 1973"),
    "japan_1990": ("Japan, 1990", "Giappone, 1990"),
    "oil_1973": ("Oil shock, 1973", "Crisi petrolifera, 1973"),
    "rates_2022": ("Rates, 2022", "Tassi, 2022"),
    "war_1914": ("First World War", "Prima guerra mondiale"),
    "war_1939": ("Second World War", "Seconda guerra mondiale"),
}
_ONE_OVER_N: Mapping[str, _Words] = {
    "ew": ("Equal weights (1/N)", "Pesi uguali (1/N)"),
    "hrp": ("Hierarchical risk parity", "Risk parity gerarchico"),
    "maxsharpe_bl": ("Maximum Sharpe, Black-Litterman", "Massimo Sharpe, Black-Litterman"),
    "maxsharpe_sample": ("Maximum Sharpe", "Massimo Sharpe"),
    "minvar_lw": ("Minimum variance, Ledoit-Wolf", "Minima varianza, Ledoit-Wolf"),
    "minvar_sample": ("Minimum variance", "Minima varianza"),
    "risk_parity": ("Equal risk (risk parity)", "Rischio uguale (risk parity)"),
    "vw": ("Market weights", "Pesi di mercato"),
}
_CLASSES: Mapping[str, _Words] = {
    "cash": ("Cash", "Liquidità"),
    "commodities": ("Commodities", "Materie prime"),
    "credit": ("Corporate bonds", "Obbligazioni societarie"),
    "equity": ("Equities", "Azioni"),
    "gold": ("Gold", "Oro"),
    "government_bond": ("Government bonds", "Titoli di Stato"),
    "inflation": ("Inflation", "Inflazione"),
    "inflation_linked": ("Inflation-linked bonds", "Obbligazioni indicizzate all'inflazione"),
    "other": ("Other", "Altro"),
}
_CONSTRUCTIONS: Mapping[str, _Words] = {
    "model": ("Modelled", "Da un modello"),
    "owner's file": ("Your file", "Il tuo file"),
    "published": ("Published", "Pubblicato"),
    "approximate": ("Approximate", "Approssimato"),
    "splice": ("Your file, continued with blocks", "Il tuo file, continuato con i mattoni"),
}
_PRICE_TYPES: Mapping[str, _Words] = {
    "nav": ("NAV", "NAV"),
    "price": ("price", "prezzo"),
    "total_return": ("total return", "rendimento totale"),
    "typed": ("typed by you", "scritto da te"),
}
_CHECKS: Mapping[str, _Words] = {
    "Asian parity": ("Asian parity", "Parità delle asiatiche"),
    "BGK": ("BGK", "BGK"),
    "against the geometric": ("Against the geometric", "Contro la geometrica"),
    "approximation": ("Approximation", "Approssimazione"),
    "asset - strike x cash": ("Asset - strike x cash", "Titolo - strike x denaro"),
    "average": ("Average", "Media"),
    "break-even": ("Break-even", "Pareggio"),
    "butterfly": ("Butterfly arbitrage", "Arbitraggio butterfly"),
    "calendar": ("Calendar arbitrage", "Arbitraggio calendar"),
    "closed form": ("Closed form", "Formula chiusa"),
    "compound bound": ("Compound bound", "Limite della composta"),
    "compound parity": ("Compound parity", "Parità delle composte"),
    "control": ("Control", "Variabile di controllo"),
    "cos against lewis": ("COS against Lewis", "COS contro Lewis"),
    "delta": ("Delta", "Delta"),
    "digital parity": ("Digital parity", "Parità delle digitali"),
    "early exercise": ("Early exercise", "Esercizio anticipato"),
    "formula and integral": ("Formula and integral", "Formula e integrale"),
    "forward": ("Forward", "Forward"),
    "gamma": ("Gamma", "Gamma"),
    "grid against cos": ("Grid against COS", "Griglia contro COS"),
    "range against the grid": ("Range against the grid", "Intervallo contro griglia"),
    "grid on dates against paths": (
        "Grid on dates against paths",
        "Griglia a date contro percorsi",
    ),
    "heston": ("Heston", "Heston"),
    "images and sines": ("Images and sines", "Immagini e seni"),
    "implied volatility": ("Implied volatility", "Volatilità implicita"),
    "in + out": ("In + out", "Knock-in + knock-out"),
    "lookback bound": ("Lookback bound", "Limite della lookback"),
    "max gain": ("Largest gain", "Guadagno massimo"),
    "max loss": ("Largest loss", "Perdita massima"),
    "not below the european": ("Not below the European", "Non sotto l'europea"),
    "other method": ("Other method", "Altro metodo"),
    "parity": ("Parity", "Parità"),
    "paths against cos": ("Paths against COS", "Percorsi contro COS"),
    "paths against the grid": ("Paths against the grid", "Percorsi contro griglia"),
    "position": ("Position", "Posizione"),
    "price": ("Price", "Prezzo"),
    "bump": ("bump", "variazione"),
    "likelihood ratio": ("likelihood ratio", "rapporto di verosimiglianza"),
    "mixed": ("mixed", "misto"),
    "pathwise": ("pathwise", "lungo i percorsi"),
    "result": ("Result", "Esito"),
    "rho": ("Rho", "Rho"),
    "simulation": ("Simulation", "Simulazione"),
    "strike by delta": ("Strike by delta", "Strike dal delta"),
    "theta": ("Theta", "Theta"),
    "vega": ("Vega", "Vega"),
    "watched on dates": ("Watched on dates", "Osservata a date"),
}
_LEGS: Mapping[str, _Words] = {
    "strategy": ("The whole strategy", "Tutta la strategia"),
    "total": ("Total", "Totale"),
    "underlying": ("The underlying", "Il sottostante"),
    **{f"leg_{n}": (f"Leg {n}", f"Opzione {n}") for n in range(1, 13)},
}

_TYPES: Mapping[str, _Words] = {"call": ("Call", "Call"), "put": ("Put", "Put")}
_BARRIERS: Mapping[str, _Words] = {
    "double_knock_in": ("Double knock-in", "Doppia knock-in"),
    "double_knock_out": ("Double knock-out", "Doppia knock-out"),
    "down_and_in": ("Down-and-in", "Down-and-in"),
    "down_and_out": ("Down-and-out", "Down-and-out"),
    "up_and_in": ("Up-and-in", "Up-and-in"),
    "up_and_out": ("Up-and-out", "Up-and-out"),
}

NAMED: Mapping[str, _Words] = {
    **_EPISODES,
    "inflation": ("Inflation", "Inflazione"),
    "portfolio": ("Portfolio", "Portafoglio"),
}
"""The names the library gives: the only ones translated in a column of names, with the blocks."""

SHARED: Mapping[str, _Words] = {
    **_BARRIERS,
    **NAMED,
    "(unmapped)": ("(unmapped)", "(non mappato)"),
    "american": ("American", "Americana"),
    "arithmetic": ("arithmetic", "aritmetica"),
    "bp": ("bp", "pb"),
    "c - p = D (F - K)": ("c - p = D (F - K)", "c - p = D (F - K)"),
    "cash": ("cash", "liquidità"),
    "euler": ("Euler", "Eulero"),
    "european": ("European", "Europea"),
    "fixed": ("fixed", "fisso"),
    "floating": ("floating", "variabile"),
    "geometric": ("geometric", "geometrica"),
    "continuous": ("continuous", "continua"),
    "martingale": ("the martingale", "la martingala"),
    "never": ("never", "mai"),
    "no": ("no", "no"),
    "none": ("none", "nessuno"),
    "yes": ("yes", "sì"),
    "qe": ("QE", "QE"),
    "qe_m": ("QE, corrected", "QE, corretto"),
    "terminal": ("terminal price", "prezzo finale"),
    "vanilla": ("vanilla option", "opzione vanilla"),
}
"""Codes with one meaning wherever they are written."""

_VIEWS = {
    "as_held": ("The portfolio as held", "Il portafoglio com'è stato"),
    "today": ("Today's funds", "I fondi di oggi"),
}
"""The two views of the first question on a real portfolio (22.19b)."""

CODES: Mapping[str, Mapping[str, _Words]] = {
    # ------------------------------------------------------------------------ blocks, history
    "asset_class": _CLASSES,
    "construction": _CONSTRUCTIONS,
    "sources": {"the owner's file": ("your file", "il tuo file")},
    "history_lab.recovery": {"not recovered": ("not recovered", "non recuperata")},
    "history_lab.recovered": {
        "never below its start": ("never below its start", "mai sotto il valore iniziale"),
        "not recovered by the end of the data": (
            "not recovered by the end of the data",
            "non recuperato entro la fine dei dati",
        ),
    },
    "history_lab.episodes.source": {
        "fund": ("the fund", "il fondo"),
        "blocks": ("the blocks", "i mattoni"),
        "fund and blocks": ("the fund and the blocks", "il fondo e i mattoni"),
    },
    "ledger": {
        "gross_nominal": ("Before costs", "Prima dei costi"),
        "gross_real": ("Before costs, real", "Prima dei costi, reale"),
        "net_nominal": ("After costs", "Dopo i costi"),
        "net_real": ("After costs, real", "Dopo i costi, reale"),
    },
    "history_lab.measure": {
        "final_value": ("Final value", "Valore finale"),
        "annualised_return": ("Return a year", "Rendimento annuo"),
        "annualised_volatility": ("Volatility a year", "Volatilità annua"),
        "final_real_value": ("Final real value", "Valore finale reale"),
        "max_drawdown": ("Deepest fall", "Caduta massima"),
        "worst_10y": ("Worst 10 years", "Peggiori 10 anni"),
        "worst_1y": ("Worst year", "Anno peggiore"),
        "worst_5y": ("Worst 5 years", "Peggiori 5 anni"),
    },
    "history_lab.protection.group": {
        "cost": ("Cost", "Costo"),
        "episode": ("Episode", "Episodio"),
        "portfolio": ("Portfolio", "Portafoglio"),
    },
    "change": _CHANGES,
    "key": _CHANGES,
    # ------------------------------------------------------------------------------ backtests
    "backtest_lab.best": {
        "grid cell": ("A cell of the grid", "Una cella della griglia"),
        "strategy": ("A strategy", "Una strategia"),
    },
    "sample": {
        "in_sample": ("In sample", "Nel campione"),
        "out_of_sample": ("Out of sample", "Fuori campione"),
    },
    "strategy": {"benchmark": ("Benchmark", "Benchmark")},
    # --------------------------------------------------------------------------- construction
    "construction_lab.method": _METHODS,
    "construction_lab.portfolio": _METHODS,
    "optimisation.method": _METHODS,
    "optimisation.scalars.method": _METHODS,
    "construction_lab.expected_source": {
        "black-litterman": ("Black-Litterman", "Black-Litterman"),
        "typed": ("typed by you", "scritti da te"),
        "window mean": ("mean of the window", "media della finestra"),
    },
    "construction_lab.source": {
        "candidate": ("Your candidate", "Tuo candidato"),
        "method": ("Method", "Metodo"),
    },
    "construction_lab.constraints": {
        "none stated": ("none stated", "nessuno indicato"),
        "a candidate: checked, not imposed": (
            "checked, not imposed: it is a candidate",
            "controllati, non imposti: è un candidato",
        ),
        "imposed": ("imposed", "imposti"),
        "imposed, turnover checked only": (
            "imposed; the turnover only checked",
            "imposti; la rotazione solo controllata",
        ),
        "none": ("none", "nessuno"),
        "not taken by this method": ("not taken by this method", "non accettati da questo metodo"),
    },
    # --------------------------------------------------------------------- future and checks
    "future_lab.method": _PROJECTIONS,
    "future_lab.scalars.method": _PROJECTIONS,
    "model_check.method": _PROJECTIONS,
    "model_check_panel.method": _PROJECTIONS,
    "model_check_panel.against": _PROJECTIONS,
    "country": {
        "all": ("All", "Tutti"),
        "aus": ("Australia", "Australia"),
        "bel": ("Belgium", "Belgio"),
        "che": ("Switzerland", "Svizzera"),
        "deu": ("Germany", "Germania"),
        "dnk": ("Denmark", "Danimarca"),
        "esp": ("Spain", "Spagna"),
        "fin": ("Finland", "Finlandia"),
        "fra": ("France", "Francia"),
        "gbr": ("United Kingdom", "Regno Unito"),
        "ita": ("Italy", "Italia"),
        "jpn": ("Japan", "Giappone"),
        "nld": ("Netherlands", "Paesi Bassi"),
        "nor": ("Norway", "Norvegia"),
        "prt": ("Portugal", "Portogallo"),
        "swe": ("Sweden", "Svezia"),
        "usa": ("United States", "Stati Uniti"),
    },
    # ---------------------------------------------------- the economy, the factors by area
    "economy.line": LINES,
    "economy.recovered": {"not yet": ("not yet", "non ancora")},
    "factor_premia.area": REGIONS,
    "factor_premia.factor": ALL_FACTORS,
    # ----------------------------------------------------------------------- the explain lab
    "explain_lab.portfolio": {"reference": ("Reference", "Riferimento")},
    "explain_lab.factor": FACTORS,
    "explain_lab.warning": FACTORS,
    "explain_lab.segment": _CLASSES,
    "explain_lab.part": {
        "weights": ("How much of each class", "Quanto di ogni classe"),
        "choices": ("Which ones inside the class", "Quali dentro la classe"),
        "currency": ("Exchange rate", "Cambio"),
        "costs": ("Yearly costs", "Costi annui"),
        "total": ("The whole difference", "Tutta la differenza"),
    },
    "explain_portfolio.portfolio": {
        "portfolio": ("Your portfolio", "Il tuo portafoglio"),
        "reference": ("Reference", "Riferimento"),
    },
    "explain_portfolio.question": {
        "factors": ("What does it depend on?", "Da cosa dipende?"),
        "attribution": ("Why did it do better or worse?", "Perché è andato meglio o peggio?"),
        "difference": ("Is the difference luck?", "La differenza è fortuna?"),
    },
    "explain_portfolio.view": _VIEWS,
    "explain_portfolio.holding": _VIEWS,
    "explain_portfolio.factor": FACTORS,
    "explain_portfolio.warning": FACTORS,
    "explain_portfolio.segment": _CLASSES,
    "explain_portfolio.part": {
        "weights": ("How much of each class", "Quanto di ogni classe"),
        "choices": ("Which ones inside the class", "Quali dentro la classe"),
        "currency": ("Exchange rate", "Cambio"),
        "funds": ("Your funds against their blocks", "I tuoi fondi rispetto ai mattoni"),
        "moves": ("What you bought and sold in the month", "Cosa hai comprato e venduto nel mese"),
        "costs": ("Costs and taxes paid", "Costi e tasse pagati"),
        "total": ("The whole difference in return", "Tutta la differenza di rendimento"),
    },
    # --------------------------------------------------------------------------- the studies
    "phase": {
        "in_sample": ("In sample", "Nel campione"),
        "post_publication": ("After publication", "Dopo la pubblicazione"),
        "post_sample": ("After the sample", "Dopo il campione"),
    },
    "study_factor_zoo.group": {
        "Accounting": ("Accounting", "Bilanci"),
        "Analyst": ("Analysts", "Analisti"),
        "Event": ("Events", "Eventi"),
        "Options": ("Options", "Opzioni"),
        "Other": ("Other", "Altro"),
        "Price": ("Prices", "Prezzi"),
        "Trading": ("Trading", "Scambi"),
        "13F": ("Institutional holdings (13F)", "Posizioni degli istituzionali (13F)"),
    },
    "specification": {
        "month effects": ("Month effects", "Effetti dei mesi"),
        "predictor effects": ("Predictor effects", "Effetti dei predittori"),
        "trend": ("Trend", "Trend"),
    },
    "rule": {
        "Benjamini-Hochberg": ("Benjamini-Hochberg", "Benjamini-Hochberg"),
        "Benjamini-Yekutieli": ("Benjamini-Yekutieli", "Benjamini-Yekutieli"),
        "Holm": ("Holm", "Holm"),
        "Romano-Wolf": ("Romano-Wolf", "Romano-Wolf"),
    },
    "dataset": {
        "industries_10": ("10 industries", "10 settori"),
        "industries_49": ("49 industries", "49 settori"),
        "size_bm_25": ("25 by size and value", "25 per dimensione e valore"),
    },
    "study_one_over_n.strategy": _ONE_OVER_N,
    "study_one_over_n.robust": _ONE_OVER_N,
    "study_one_over_n.sample": _ONE_OVER_N,
    "study_one_over_n.dsr_best_variant": _ONE_OVER_N,
    "policy": {
        "band_10_target": ("10-point band, back to target", "Banda di 10 punti, all'obiettivo"),
        "band_5_edge": ("5-point band, back to its edge", "Banda di 5 punti, al bordo"),
        "band_5_target": ("5-point band, back to target", "Banda di 5 punti, all'obiettivo"),
        "buy_and_hold": ("Buy and hold", "Compra e tieni"),
        "calendar_annual": ("Every year", "Ogni anno"),
        "calendar_monthly": ("Every month", "Ogni mese"),
        "calendar_quarterly": ("Every quarter", "Ogni trimestre"),
    },
    "suggestion": {"none": ("none", "nessuno")},
    "active_constraints": {"none": ("none", "nessuno")},
    "study_protection.series": {"unprotected": ("Unprotected", "Senza protezione")},
    "study_protection.side": {"above": ("above", "sopra"), "below": ("below", "sotto")},
    "study_protection.change": {
        "call_strike": ("Strike of the call", "Strike della call"),
        "put_strike": ("Strike of the put", "Strike della put"),
        "ratio": ("Volatility ratio", "Rapporto di volatilità"),
        "roll_every": ("Months between renewals", "Mesi fra i rinnovi"),
        "skew": ("Skew", "Skew"),
        "spread_points": ("Bid-ask spread", "Scarto denaro-lettera"),
    },
    # ------------------------------------------------------------------------------------ risk
    "risk_report.method": _TAILS,
    "portfolio_report.method": _TAILS,
    "price_type": _PRICE_TYPES,
    "family": {
        "clayton": ("Clayton", "Clayton"),
        "gaussian": ("Gaussian", "Gaussiana"),
        "t": ("Student t", "t di Student"),
    },
    "distribution": {
        "F": ("F", "F"),
        "chi2": ("chi-squared", "chi quadrato"),
    },
    "regime": {"regimes": ("Regimes", "Regimi")},
    "model": {"dcc": ("DCC", "DCC"), "one regime": ("one regime", "un regime")},
    "risk_report.garch_diagnostics.series": {
        "returns": ("Returns", "Rendimenti"),
        "standardised residuals": ("Standardised residuals", "Residui standardizzati"),
    },
    "test": {
        "z1": ("Z1", "Z1"),
        "z2": ("Z2", "Z2"),
        "ARCH-LM": ("ARCH-LM", "ARCH-LM"),
        "Ljung-Box": ("Ljung-Box", "Ljung-Box"),
        "Ljung-Box on squares": ("Ljung-Box on squares", "Ljung-Box sui quadrati"),
        "fm_chi2": ("Fama-MacBeth, chi-squared", "Fama-MacBeth, chi quadrato"),
        "fm_chi2_shanken": (
            "Fama-MacBeth, chi-squared, Shanken",
            "Fama-MacBeth, chi quadrato, Shanken",
        ),
        "grs": ("GRS", "GRS"),
    },
    "coefficient": {
        "const": ("Constant", "Costante"),
        "log_size": ("Log of size", "Logaritmo della dimensione"),
    },
    "zone": {
        "amber": ("amber", "gialla"),
        "green": ("green", "verde"),
        "red": ("red", "rossa"),
    },
    "period": {
        "all": ("All", "Tutto"),
        "latest_250": ("Latest 250 days", "Ultimi 250 giorni"),
    },
    # ------------------------------------------------------------------- the owner's portfolio
    "portfolio_report.kind": {
        "direct": ("Held directly", "Posseduto direttamente"),
        "historical": ("Historical", "Storico"),
        "hypothetical": ("Hypothetical", "Ipotetico"),
        "cash": ("Cash", "Liquidità"),
        "fund": ("Fund", "Fondo"),
        "holding": ("Holding", "Titolo"),
        "not_looked_through": ("Not looked through", "Non analizzato"),
        "stock": ("Stock", "Azione"),
        "unexplained": ("Unexplained", "Non spiegato"),
    },
    "portfolio_report.exposures.source": {"cash": ("Cash", "Liquidità")},
    "portfolio_report.exposures.sector": {
        "Communication Services": ("Communication services", "Servizi di comunicazione"),
        "Consumer Discretionary": ("Consumer discretionary", "Beni voluttuari"),
        "Consumer Staples": ("Consumer staples", "Beni di prima necessità"),
        "Energy": ("Energy", "Energia"),
        "Financials": ("Financials", "Finanza"),
        "Health Care": ("Health care", "Sanità"),
        "Industrials": ("Industrials", "Industria"),
        "Information Technology": ("Information technology", "Tecnologia informatica"),
        "Materials": ("Materials", "Materiali"),
        "Real Estate": ("Real estate", "Immobiliare"),
        "Technology": ("Technology", "Tecnologia"),
        "Utilities": ("Utilities", "Servizi di pubblica utilità"),
    },
    "portfolio_report.item": {
        "asset_class": ("Asset class", "Classe di attivo"),
        "costs": ("Costs", "Costi"),
        "currency": ("Currency", "Valuta"),
        "distributions": ("Distributions", "Distribuzioni"),
        "hedging": ("Hedging", "Copertura"),
        "index": ("Index", "Indice"),
        "master_data": ("Master data", "Anagrafica"),
        "single_security": ("Single security", "Titolo singolo"),
        "tracking": ("Tracking", "Replica dell'indice"),
    },
    "portfolio_report.detail": {
        **{code: (en.lower(), it.lower()) for code, (en, it) in _CLASSES.items()},
        "approximate": ("approximate", "approssimata"),
        "model": ("a model", "un modello"),
        "owner's file": ("your file", "il tuo file"),
        "published": ("published", "pubblicata"),
        "splice": ("your file, continued with blocks", "il tuo file, continuato con i mattoni"),
    },
    "asset_history.method": _PRICE_TYPES,
    "portfolio_report.agrees": {"no": ("No", "No"), "yes": ("Yes", "Sì")},
    "portfolio_report.status": {
        "not_held": ("Mapped, not held", "Mappata, non posseduta"),
        "not_mapped": ("Held, not mapped", "Posseduta, non mappata"),
    },
    "portfolio_report.return_sources.source": {
        "distributions": ("Prices and distributions", "Prezzi e distribuzioni"),
        "total_return_file": ("Total-return file", "File a rendimento totale"),
        "accumulating": ("Accumulating fund", "Fondo ad accumulazione"),
        "bond": ("Bond, without its income", "Obbligazione, senza i proventi"),
        "distributing": (
            "Distributing fund, without its income",
            "Fondo a distribuzione, senza i proventi",
        ),
        "other": ("No income series", "Nessuna serie dei proventi"),
        "policy_unknown": ("Distribution policy unknown", "Politica di distribuzione ignota"),
        "stock": ("Stock, without its dividends", "Azione, senza i dividendi"),
        "total_return": ("Total-return series", "Serie a rendimento totale"),
    },
    "severity": {
        "critical": ("critical", "critica"),
        "info": ("information", "informazione"),
        "warning": ("warning", "avviso"),
    },
    "subject": {"portfolio": ("Portfolio", "Portafoglio")},
    "portfolio_report.check": {
        check: (words[0], CHECK_LABELS[Language.IT][check][0])
        for check, words in CHECK_LABELS[Language.EN].items()
    },
    "portfolio_report.ch_income.kind": _report(
        "ch_income_", "dividend", "interest", "reported_income"
    ),
    "portfolio_report.ch_safe_haven.criterion": _report(
        "ch_criterion_", "holding", "volume", "gains", "debt", "derivatives"
    ),
    "portfolio_report.ch_safe_haven.result": _report("ch_result_", "met", "not_met", "not_checked"),
    "portfolio_report.ch_years.safe_haven": _report(
        "ch_conclusion_", "met", "not_excluded", "incomplete"
    ),
    "portfolio_report.category": _report(
        "tax_cat_", "redditi_di_capitale", "redditi_diversi", "not_computed"
    ),
    "portfolio_report.wealth_tax_items.tax": {
        "ivafe": ("IVAFE", "IVAFE"),
        "stamp_duty": ("Stamp duty", "Imposta di bollo"),
    },
    # -------------------------------------------------------------------- scenarios and shocks
    "scenario_analysis.method": {
        "cash": ("cash", "liquidità"),
        "currency only": ("currency only", "solo la valuta"),
        "direct": ("its own prices", "i suoi prezzi"),
        "not covered": ("not covered", "non coperta"),
        "proxy": ("through the factors", "attraverso i fattori"),
    },
    "scenario_analysis.kind": {
        "historical": ("Historical", "Storico"),
        "hypothetical": ("Hypothetical", "Ipotetico"),
    },
    "rules": {
        "block": ("typed for the block", "scritto per il mattone"),
        "currency": ("currency", "valuta"),
        "equity": ("equities", "azioni"),
        "propagated": ("propagated", "propagato"),
        "rates": ("rates", "tassi"),
    },
    # --------------------------------------------------------------------------------- options
    "check": _CHECKS,
    "id": _CHECKS,
    "binding": _CLASSES,
    "breaks": _CLASSES,
    "leg": _LEGS,
    "options_lab.contract": _LEGS,
    "what": _LEGS,
    "shock_lab.swaps.side": {
        "payer": ("Pays fixed (payer)", "Paga il fisso (payer)"),
        "receiver": ("Receives fixed (receiver)", "Riceve il fisso (receiver)"),
    },
    "shock_lab.swaps.curve": {
        "eiopa_euro": ("EIOPA, euro risk-free rate", "EIOPA, tasso privo di rischio in euro"),
        "euro_aaa": ("ECB, AAA government bonds", "BCE, titoli di Stato AAA"),
        "german": ("Bundesbank, German bonds", "Bundesbank, titoli tedeschi"),
        "uk": ("Bank of England, gilts", "Bank of England, gilt"),
        "us": ("Federal Reserve, Treasuries", "Federal Reserve, Treasury"),
    },
    "payoff": _TYPES,
    "side": {
        "buy": ("buy", "compri"),
        "hold": ("hold", "possiedi"),
        "owe": ("owe", "devi"),
        "sell": ("sell", "vendi"),
    },
    "type": {**_TYPES, **_LEGS},
    "style": {
        "american": ("American", "Americana"),
        "european": ("European", "Europea"),
    },
    "basis": {
        "after_fees": ("After fees", "Dopo le commissioni"),
        "before_fees": ("Before fees", "Prima delle commissioni"),
    },
    "estimator": {
        "likelihood ratio": ("likelihood ratio", "rapporto di verosimiglianza"),
        "likelihood_ratio": ("likelihood ratio", "rapporto di verosimiglianza"),
        "mixed": ("mixed", "misto"),
        "pathwise": ("pathwise", "lungo i percorsi"),
    },
    "greek": {
        g: (g.capitalize(), g.capitalize()) for g in ("delta", "gamma", "vega", "theta", "rho")
    },
    "option_pricing.measure": {
        "cost": ("Cost today", "Costo oggi"),
        "delta": ("Delta", "Delta"),
        "gamma": ("Gamma", "Gamma"),
        "max_gain": ("Largest gain", "Guadagno massimo"),
        "max_loss": ("Largest loss", "Perdita massima"),
        "theta": ("Theta (a year)", "Theta (all'anno)"),
        "theta_per_day": ("Theta (a day)", "Theta (al giorno)"),
        "vega": ("Vega", "Vega"),
    },
    "option_pricing.method": {
        "binomial": ("Binomial tree", "Albero binomiale"),
        "closed_form": ("Formula", "Formula"),
        "crank_nicolson": ("Finite differences", "Differenze finite"),
        "monte_carlo": ("Monte Carlo", "Monte Carlo"),
        "trinomial": ("Trinomial tree", "Albero trinomiale"),
    },
    "option_pricing.greeks": {
        "bump": ("Bumps", "Variazioni finite"),
        "likelihood_ratio": ("Likelihood ratio", "Rapporto di verosimiglianza"),
        "pathwise": ("Pathwise", "Lungo i percorsi"),
    },
    "closed_form_kind": {
        "BGK approximation": ("BGK approximation", "Approssimazione BGK"),
        "exact": ("exact", "esatta"),
        "none": ("none", "nessuna"),
    },
    "generator": {
        "pseudo": ("Random", "Casuali"),
        "sobol": ("Sobol points", "Punti di Sobol"),
    },
    "adi_scheme": {
        "craig_sneyd": ("Craig-Sneyd", "Craig-Sneyd"),
        "douglas": ("Douglas", "Douglas"),
        "hundsdorfer_verwer": ("Hundsdorfer-Verwer", "Hundsdorfer-Verwer"),
    },
    "vol_surface.source": {
        "parity": ("put-call parity", "parità put-call"),
        "stated rate and yield": (
            "the rate and yield you typed",
            "il tasso e il rendimento che hai scritto",
        ),
    },
    "part": {
        "redraw": ("Noise drawn again", "Rumore riestratto"),
        "redraws": ("All the redraws", "Tutte le riestrazioni"),
        "start": ("Another starting point", "Altro punto di partenza"),
    },
    "row": {
        "redraws": ("all the redraws", "tutte le riestrazioni"),
        "fit": ("the fit", "la calibrazione"),
    },
}
"""A column's codes and their words."""

NAME_COLUMNS: frozenset[str] = frozenset(
    {
        "active_constraints",
        "asset",
        "beta_from",
        "block",
        "candidate",
        "candidates",
        "contract",
        "explain_lab.warning",
        "explain_portfolio.warning",
        "factor",
        "holding",
        "index",
        "name",
        "portfolio",
        "reference",
        "row",
        "scenario",
        "series",
        "shock",
        "sleeve",
        "strategy",
        "suggestion",
        "swap",
    }
)
"""Columns that hold names: blocks by their name, the owner's own as words, never translated."""

_ZERO_BOND = (
    "a zero has a longer duration than a coupon-bond index of the same maturity",
    "un titolo senza cedola ha una durata finanziaria più lunga di un indice di titoli con cedola "
    "della stessa scadenza",
)

PHRASES: tuple[_Words, ...] = (
    # ------------------------------------------------------------- names joined, checks' ids
    ("{w}: strategy, {n}", "{0}: tutta la strategia, {1}"),
    ("{w}: strategy", "{0}: tutta la strategia"),
    ("strategy, {n}", "tutta la strategia, {0}"),
    ("{w}: leg_{n}", "{0}: opzione {1}"),
    ("leg_{n}", "opzione {0}"),
    ("{w}: value over the profiles' spots", "{0}: valore sui prezzi dei profili"),
    ("value over the profiles' spots", "valore sui prezzi dei profili"),
    ("{w}: {name} over the profiles' spots", "{0}: {1} sui prezzi dei profili"),
    ("{name} over the profiles' spots", "{0} sui prezzi dei profili"),
    ("{w}: {name}", "{0}: {1}"),
    ("{w}: {name} + {name}", "{0}: {1} + {2}"),
    ("{w}: {name} - {name}", "{0}: {1} - {2}"),
    ("{name} (variance {n})", "{0} (varianza {1})"),
    ("{name} (euler)", "{0} (Eulero)"),
    ("{name} (qe_m)", "{0} (QE, corretto)"),
    ("{w} ({w})", "{0} ({1})"),
    ("{name} ({w})", "{0} ({1})"),
    ("{name} + {name}", "{0} + {1}"),
    ("{name} - {name}", "{0} - {1}"),
    ("{name} / {name}", "{0} / {1}"),
    ("{name} {n} + {name} {n} + {name} {n} + {name} {n}", "{0} {1} + {2} {3} + {4} {5} + {6} {7}"),
    ("{name} {n} + {name} {n} + {name} {n}", "{0} {1} + {2} {3} + {4} {5}"),
    ("{name} {n} + {name} {n}", "{0} {1} + {2} {3}"),
    ("{w}: value of {name} - {name}", "{0}: valore di {1} - {2}"),
    ("{w}: {name} of {name} - {name}", "{0}: {1} di {2} - {3}"),
    ("value of {name} - {name}", "valore di {0} - {1}"),
    ("{name} of {name} - {name}", "{0} di {1} - {2}"),
    # -------------------------------------------------------------------------- explain lab
    (
        "the factor files run from {d} to {d}: the portfolios' other months are left out",
        "i file dei fattori vanno da {0} a {1}: gli altri mesi dei portafogli restano fuori",
    ),
    (
        "{n} months for {n} coefficients: fewer than ten for each",
        "{0} mesi per {1} coefficienti: meno di dieci per ognuno",
    ),
    (
        "the moving windows have {n} months for {n} coefficients: fewer than ten for each",
        "le finestre mobili hanno {0} mesi per {1} coefficienti: meno di dieci per ognuno",
    ),
    (
        "no moving windows: they need more than {n} months, there are {n}",
        "niente finestre mobili: servono più di {0} mesi, ce ne sono {1}",
    ),
    (
        "{w} and {w} move almost together (correlation {n}): their two sensitivities are hard to "
        "tell apart",
        "«{0}» e «{1}» si muovono quasi insieme (correlazione {2}): le loro due sensibilità sono "
        "difficili da distinguere",
    ),
    (
        "it holds bonds and no factor stands for them: their return ends up in the unexplained "
        "part",
        "contiene obbligazioni e nessun fattore le rappresenta: il loro rendimento finisce nella "
        "parte non spiegata",
    ),
    (
        "it holds gold and no factor stands for it: its return ends up in the unexplained part",
        "contiene oro e nessun fattore lo rappresenta: il suo rendimento finisce nella parte non "
        "spiegata",
    ),
    (
        "it holds only blocks used as factors: its sensitivities are its weights by construction",
        "contiene solo mattoni usati come fattori: le sue sensibilità sono i suoi pesi, per "
        "costruzione",
    ),
    # -------------------------------------------------------------------- explain a portfolio
    (
        "whole months of transactions with the factors' data: {n}, at least {n} are needed",
        "mesi interi di operazioni con i dati dei fattori: {0}, ne servono almeno {1}",
    ),
    ("whole months: {n}, at least {n} are needed", "mesi interi: {0}, ne servono almeno {1}"),
    (
        "the portfolio's months up to {d} are left out: at the end of {d} its latest prices are "
        "too old",
        "i mesi del portafoglio fino a {0} sono esclusi: alla fine di {1} i suoi ultimi prezzi "
        "sono troppo vecchi",
    ),
    ("no fund is held on {d}", "nessun fondo in portafoglio il {0}"),
    (
        "months of prices shared by today's funds and the factors: {n}, at least {n} are needed; "
        "the shortest history is {any}'s, from {d}",
        "mesi di prezzi in comune fra i fondi di oggi e i fattori: {0}, ne servono almeno {1}; la "
        "storia più corta è quella di {2}, da {3}",
    ),
    (
        "months of prices shared by today's funds and the factors: {n}, at least {n} are needed; "
        "the shortest history is {any}'s, without a whole month",
        "mesi di prezzi in comune fra i fondi di oggi e i fattori: {0}, ne servono almeno {1}; la "
        "storia più corta è quella di {2}, senza un mese intero",
    ),
    (
        "the portfolio has no whole month yet, from one month's end to the next one's",
        "il portafoglio non ha ancora un mese intero, dalla fine di un mese a quella del seguente",
    ),
    (
        "the reference's blocks have no return in the portfolio's months",
        "i mattoni del riferimento non hanno rendimenti nei mesi del portafoglio",
    ),
    (
        "the funds' blocks have no return in its months",
        "i mattoni dei fondi non hanno rendimenti nei suoi mesi",
    ),
    (
        "the blocks file does not say what these are: {any}",
        "il file dei mattoni non dice cosa sono questi: {0}",
    ),
    (
        "annual blocks cannot explain months: {any}",
        "i mattoni annuali non possono spiegare i mesi: {0}",
    ),
    (
        "the reference's blocks have no return in {any}: left out",
        "i mattoni del riferimento non hanno rendimenti in {0}: mesi rimasti fuori",
    ),
    (
        "better or worse: {any} left out, the funds' blocks have no return",
        "meglio o peggio: {0} fuori, i mattoni dei fondi non hanno rendimenti",
    ),
    (
        "its prices leave out the income it pays: its return among today's funds is too low",
        "i suoi prezzi non contano i proventi che paga: il suo rendimento fra i fondi di oggi è "
        "troppo basso",
    ),
    (
        "it is hedged to {any} and its blocks are not: the currency part shows a risk it does not "
        "have, and the funds part takes it back",
        "è coperto in {0} e i suoi mattoni no: la parte del cambio mostra un rischio che non ha, "
        "e la parte dei fondi lo toglie",
    ),
    # ------------------------------------------------------------------------------- history
    ("not enough data: 1 periods, {n} needed", "dati insufficienti: 1 periodo, ne servono {0}"),
    ("not enough data: {n} periods, {n} needed", "dati insufficienti: {0} periodi, ne servono {1}"),
    (
        "overlapping windows: a description of the past, not a probability",
        "finestre sovrapposte: una descrizione del passato, non una probabilità",
    ),
    (
        "overlapping cohorts: a description of the past, not a probability",
        "partenze sovrapposte: una descrizione del passato, non una probabilità",
    ),
    (
        "no cohort: the horizon is longer than the data",
        "nessuna partenza: l'orizzonte è più lungo dei dati",
    ),
    (
        "not covered: the data run from {d} to {d}",
        "non coperto: i dati vanno da {0} a {1}",
    ),
    ("start of the data", "inizio dei dati"),
    ("{d} to {d}", "dal {0} al {1}"),
    ("not by {d}", "non entro il {0}"),
    ("not recovered by the end of the data", "non recuperato entro la fine dei dati"),
    ("{w}_return", "{0}: rendimento"),
    ("{w}_worst_drawdown", "{0}: caduta massima"),
    ("{name}_premiums_a_year", "{0}: premi all'anno"),
    ("{name}_payoffs_a_year", "{0}: incassi all'anno"),
    ("{name}_spread_a_year", "{0}: scarto denaro-lettera all'anno"),
    ("{name}_share_paid_off", "{0}: quota che ha pagato"),
    ("worst_{n}y", "Peggiori {0} anni"),
    ("The Great Crash", "Il grande crollo"),
    ("Oil shock and stagflation", "Crisi petrolifera e stagflazione"),
    ("Black Monday", "Il lunedì nero"),
    ("The dot-com bust", "Lo scoppio della bolla di Internet"),
    ("The global financial crisis", "La crisi finanziaria globale"),
    ("The euro-area debt crisis", "La crisi del debito dell'area euro"),
    ("The pandemic crash", "Il crollo della pandemia"),
    ("Equities and bonds down together", "Azioni e obbligazioni giù insieme"),
    ("The First World War", "La prima guerra mondiale"),
    ("The Second World War", "La seconda guerra mondiale"),
    (
        "The 1970s inflation, to its peak and the peak of rates",
        "L'inflazione degli anni '70, fino al suo massimo e a quello dei tassi",
    ),
    ("Japan after the bubble", "Il Giappone dopo la bolla"),
    (
        "{any}: closing high {d}, closing low {d}",
        "{0}: massimo di chiusura {1}, minimo di chiusura {2}",
    ),
    ("{any}: closing high {d}, low {d}", "{0}: massimo di chiusura {1}, minimo {2}"),
    ("{any}: record close {d}, low {d}", "{0}: chiusura record {1}, minimo {2}"),
    ("{any}: high {d}, low {d}", "{0}: massimo {1}, minimo {2}"),
    (
        "{any}: {d} closing high {d}, closing low {d}",
        "{0}: {1}, massimo di chiusura {2}, minimo di chiusura {3}",
    ),
    ("calendar years of the war", "anni solari della guerra"),
    ("calendar years", "anni solari"),
    ("as stated", "come indicato"),
    (
        "the volatility ratio {n} lower (a constant volatility counts as a ratio of {n})",
        "il rapporto di volatilità più basso di {0} (una volatilità costante vale come un rapporto "
        "di {1})",
    ),
    (
        "the volatility ratio {n} higher (a constant volatility counts as a ratio of {n})",
        "il rapporto di volatilità più alto di {0} (una volatilità costante vale come un rapporto "
        "di {1})",
    ),
    (
        "no skew: every strike at the at-the-money volatility",
        "senza skew: ogni strike alla volatilità at-the-money",
    ),
    (
        "above this ratio the put cost return on average; below it, it paid",
        "sopra questo rapporto la put è costata rendimento in media; sotto, ha reso",
    ),
    # ------------------------------------------------------------------------------ backtests
    ("lookback {n}", "mesi guardati indietro: {0}"),
    ("hold {n}", "mattoni tenuti: {0}"),
    ("skip {n}", "ultimi mesi saltati: {0}"),
    ("decide_every {n}", "mesi tra le decisioni: {0}"),
    ("estimation_months {n}", "mesi di stima: {0}"),
    ("maximum {n}", "massimo nel mix: {0}"),
    ("target {n}", "volatilità a cui punta: {0}"),
    ("{name} | cap inf | cost {n} bp", "{0} | senza tetto | costo {1} pb"),
    ("{name} | cap {n} | cost {n} bp", "{0} | tetto {1} | costo {2} pb"),
    # --------------------------------------------------------------------------- construction
    ("turnover at its max {n}%", "rotazione al suo massimo del {0} %"),
    ("turnover {n}% above {n}%", "rotazione del {0} %, sopra il {1} %"),
    ("{w} (class) at its max {n}%", "{0} (classe) al massimo del {1} %"),
    ("{w} (class) at its min {n}%", "{0} (classe) al minimo del {1} %"),
    ("{name} at its max {n}%", "{0} al suo massimo del {1} %"),
    ("{name} at its min {n}%", "{0} al suo minimo del {1} %"),
    ("{w} (class) {n}% outside [{n}%, {n}%]", "{0} (classe) al {1} %, fuori da [{2} %, {3} %]"),
    ("{name} {n}% outside [{n}%, {n}%]", "{0} al {1} %, fuori da [{2} %, {3} %]"),
    # ------------------------------------------------------------------------------- the future
    ("typed by the owner", "scritto da te"),
    (
        "typed by the owner (a constant yearly rate, not a log return)",
        "scritto da te (un tasso annuo costante, non un rendimento logaritmico)",
    ),
    ("estimated from {d} to {d}", "stimato da {0} a {1}"),
    (
        "estimated from {d} to {d}, with its estimation error",
        "stimato da {0} a {1}, con il suo errore di stima",
    ),
    (
        "resampled from {d} to {d} in blocks of {n} periods on average",
        "riestratto da {0} a {1} in blocchi di {2} periodi in media",
    ),
    (
        "resampled from {d} to {d} in blocks of {n} periods on average, with its estimation error",
        "riestratto da {0} a {1} in blocchi di {2} periodi in media, con il suo errore di stima",
    ),
    (
        "the window's own values from {d} to {d}, tied by a t copula",
        "i valori della finestra da {0} a {1}, legati da una copula t",
    ),
    (
        "the window's own values from {d} to {d}, tied by a gaussian copula",
        "i valori della finestra da {0} a {1}, legati da una copula gaussiana",
    ),
    (
        "the window's own values from {d} to {d}, tied by a clayton copula",
        "i valori della finestra da {0} a {1}, legati da una copula di Clayton",
    ),
    (
        "fitted with {n} regimes from {d} to {d}; the paths start from its last month's regimes",
        "stimato con {0} regimi da {1} a {2}; i percorsi partono dai regimi del suo ultimo mese",
    ),
    ("as assumed", "come ipotizzato"),
    (
        "every block's mean 1 point a year lower",
        "media di ogni mattone più bassa di 1 punto l'anno",
    ),
    ("inflation 1 point a year higher", "inflazione più alta di 1 punto l'anno"),
    ("costs 1 point a year higher", "costi più alti di 1 punto l'anno"),
    ("mean return +1 pp", "rendimento medio +1 punto"),
    ("mean return -1 pp", "rendimento medio -1 punto"),
    ("inflation +1 pp", "inflazione +1 punto"),
    ("inflation -1 pp", "inflazione -1 punto"),
    ("costs +1 pp", "costi +1 punto"),
    (
        "every block's mean {n} point a year lower",
        "media di ogni mattone più bassa di {0} punti l'anno",
    ),
    ("every block's volatility {n} % higher", "volatilità di ogni mattone più alta del {0} %"),
    ("inflation {n} point a year higher", "inflazione più alta di {0} punti l'anno"),
    ("costs {n} point a year higher", "costi più alti di {0} punti l'anno"),
    ("mean return {n} pp", "rendimento medio {0} punti"),
    ("inflation {n} pp", "inflazione {0} punti"),
    ("costs {n} pp", "costi {0} punti"),
    ("volatility x{n}", "volatilità x{0}"),
    (
        "not enough independent origins for a test",
        "troppo poche partenze indipendenti per un test",
    ),
    # ------------------------------------------------------------------------- risk: the fits
    ("regime {n}", "regime {0}"),
    ("{n} regimes", "{0} regimi"),
    (
        "nu is hard to pin down below about {n} observations (here {n})",
        "nu è difficile da stimare sotto circa {0} osservazioni (qui {1})",
    ),
    (
        "{any} is at its bound ({n}): no standard error",
        "{0} è al suo limite ({1}): nessun errore standard",
    ),
    (
        "nu is {n}: the t copula is then effectively Gaussian",
        "nu è {0}: la copula t è allora di fatto gaussiana",
    ),
    (
        "the matrix from Kendall's tau was not positive definite: it was mended to the nearest "
        "positive definite correlation matrix",
        "la matrice dal tau di Kendall non era definita positiva: è stata corretta nella matrice "
        "di "
        "correlazione definita positiva più vicina",
    ),
    (
        "the standard errors could not be computed (the information matrix is not invertible)",
        "gli errori standard non si possono calcolare (la matrice di informazione non è "
        "invertibile)",
    ),
    (
        "some standard errors could not be computed (the information matrix is not positive "
        "definite)",
        "alcuni errori standard non si possono calcolare (la matrice di informazione non è "
        "definita "
        "positiva)",
    ),
    (
        "the fit's information matrix is not positive definite",
        "la matrice di informazione della stima non è definita positiva",
    ),
    (
        "{name}: {n}% of its observations are ties, which flatten its ranks",
        "{0}: il {1} % delle sue osservazioni sono valori ripetuti, che appiattiscono i ranghi",
    ),
    (
        "the Clayton copula describes positive dependence only, and {name} / {name} has a negative "
        "Kendall's tau ({n}): it is not fitted",
        "la copula di Clayton descrive solo la dipendenza positiva, e {0} / {1} ha un tau di "
        "Kendall "
        "negativo ({2}): non è stimata",
    ),
    (
        "{n} observations; a copula fit needs at least {n}",
        "{0} osservazioni; per stimare una copula ne servono almeno {1}",
    ),
    (
        "{name} does not move: all its ranks are tied, so there is no dependence to fit",
        "{0} non si muove: tutti i suoi ranghi sono uguali, e non c'è dipendenza da stimare",
    ),
    (
        "{n} returns; a GARCH fit needs at least {n} (monthly histories are rarely long enough)",
        "{0} rendimenti; per stimare un GARCH ne servono almeno {1} (le storie mensili sono di "
        "rado "
        "abbastanza lunghe)",
    ),
    (
        "returns have zero variance: no volatility to model",
        "i rendimenti hanno varianza nulla: non c'è volatilità da modellare",
    ),
    (
        "the GARCH fit did not converge: {any}",
        "la stima del GARCH non è arrivata a convergenza: {0}",
    ),
    (
        "volatility is close to integrated (persistence {n}): its long-run level and half-life are "
        "not meaningful",
        "la volatilità è quasi integrata (persistenza {0}): il suo livello di lungo periodo e la "
        "sua "
        "emivita non hanno significato",
    ),
    (
        "the Student-t is close to normal (nu {n} > {n})",
        "la t di Student è quasi normale (nu {0} > {1})",
    ),
    (
        "a + b is {n}: correlations are close to integrated, their long-run level is barely pulled "
        "back",
        "a + b è {0}: le correlazioni sono quasi integrate, e tornano appena verso il livello di "
        "lungo periodo",
    ),
    (
        "{n} exceedances above the {n} quantile of {n} losses; need {n}: about {n} returns "
        "(monthly "
        "histories are rarely long enough for a tail fit)",
        "{0} superamenti oltre il quantile {1} di {2} perdite; ne servono {3}: circa {4} "
        "rendimenti "
        "(le storie mensili sono di rado abbastanza lunghe per stimare una coda)",
    ),
    (
        "a tail fit needs at least {n} exceedances, got {n}",
        "per stimare una coda servono almeno {0} superamenti, qui sono {1}",
    ),
    (
        "the exceedances are all equal: no tail to fit",
        "i superamenti sono tutti uguali: non c'è una coda da stimare",
    ),
    (
        "the tail fit did not converge: {any}",
        "la stima della coda non è arrivata a convergenza: {0}",
    ),
    (
        "ES does not exist: the fitted shape is {n} >= {n} (the tail is too heavy)",
        "l'ES non esiste: la forma stimata è {0} >= {1} (la coda è troppo pesante)",
    ),
    (
        "beyond the data: a loss this rare is {n} in {n}, the history has {n}",
        "oltre i dati: una perdita così rara è {0} su {1}, la storia ne ha {2}",
    ),
    (
        "confidence {n} is not beyond the threshold: only {n} of losses lie above it at that "
        "confidence, {n} above the threshold; raise the confidence or the threshold_quantile",
        "la confidenza {0} non è oltre la soglia: solo {1} delle perdite la supera a quella "
        "confidenza, {2} supera la soglia; alza la confidenza o il quantile della soglia",
    ),
    (
        "{n} periods; {n} regimes on {n} series have {n} parameters, which needs at least {n} ({n} "
        "per parameter)",
        "{0} periodi; {1} regimi su {2} serie hanno {3} parametri, e ne servono almeno {4} ({5} "
        "per "
        "parametro)",
    ),
    (
        "{name} does not move: a regime fit needs it to vary",
        "{0} non si muove: per stimare i regimi deve variare",
    ),
    (
        "no start converged in {n} EM iterations",
        "nessun punto di partenza è arrivato a convergenza in {0} iterazioni EM",
    ),
    (
        "{n} of {n} starts did not converge in {n} EM iterations and were not used",
        "{0} punti di partenza su {1} non sono arrivati a convergenza in {2} iterazioni EM e non "
        "sono "
        "stati usati",
    ),
    (
        "regime {n}'s covariance sits at its floor ({n}% of the sample correlations' smallest "
        "eigenvalue): it would otherwise collapse onto a few periods",
        "la covarianza del regime {0} è al suo minimo ({1} % del più piccolo autovalore delle "
        "correlazioni del campione): altrimenti si chiuderebbe su pochi periodi",
    ),
    (
        "regime {n} is visited about {n} periods: too few to estimate it well",
        "il regime {0} dura in tutto circa {1} periodi: troppo pochi per stimarlo bene",
    ),
    (
        "regime {n} lasts about {n} periods on average, as long as half the data: its switches are "
        "barely seen",
        "il regime {0} dura in media circa {1} periodi, quanto metà dei dati: i suoi cambi si "
        "vedono "
        "appena",
    ),
    (
        "regime {n} lasts about {n} periods on average: it switches almost every period, more "
        "noise "
        "than a regime",
        "il regime {0} dura in media circa {1} periodi: cambia quasi a ogni periodo, più rumore "
        "che "
        "un regime",
    ),
    (
        "Basel sets these zones at confidence {n}, not {n}",
        "Basilea fissa queste zone alla confidenza {0}, non {1}",
    ),
    ("not reliable: {n} returns in the tail", "non affidabile: {0} rendimenti nella coda"),
    ("no exceedance: Z1 is not defined", "nessun superamento: Z1 non è definito"),
    (
        "no simulated path has an exceedance: Z1 has no p-value",
        "nessun percorso simulato ha un superamento: Z1 non ha un valore p",
    ),
    (
        "no transitions out of one of the states: independence is not testable",
        "nessun passaggio fuori da uno dei due stati: l'indipendenza non si può verificare",
    ),
    # ------------------------------------------------------------------------------- factors
    ("chi2({n})", "chi quadrato({0})"),
    (
        "not computed: {n} periods for {n} assets and {n} factors: GRS needs more periods than "
        "assets plus factors",
        "non calcolato: {0} periodi per {1} attivi e {2} fattori: GRS vuole più periodi che attivi "
        "più fattori",
    ),
    (
        "not computed: the pricing errors' covariance (Fama-MacBeth) is singular: two assets, or a "
        "combination of assets, have the same returns after the factors",
        "non calcolato: la covarianza degli errori di prezzo (Fama-MacBeth) è singolare: due "
        "attivi, "
        "o una combinazione di attivi, hanno gli stessi rendimenti tolti i fattori",
    ),
    (
        "not computed: the pricing errors' covariance (Shanken) is singular: two assets, or a "
        "combination of assets, have the same returns after the factors",
        "non calcolato: la covarianza degli errori di prezzo (Shanken) è singolare: due attivi, o "
        "una "
        "combinazione di attivi, hanno gli stessi rendimenti tolti i fattori",
    ),
    (
        "not computed: the residual covariance is singular: an asset is a combination of the "
        "factors "
        "or of other assets",
        "non calcolato: la covarianza dei residui è singolare: un attivo è una combinazione dei "
        "fattori o di altri attivi",
    ),
    (
        "{n} assets, fewer than min_assets {n}",
        "{0} attivi, meno del minimo di {1}",
    ),
    ("single test, p <= {n}", "test singolo, p <= {0}"),
    ("t > {n} (HLZ)", "t > {0} (HLZ)"),
    ("industries_{n} | M={n} | {n} bp | {w}", "{0} settori | M={1} | {2} pb | {3}"),
    ("size_bm_25 | M={n} | {n} bp | {w}", "25 per dimensione e valore | M={0} | {1} pb | {2}"),
    (
        "the difference does not change sign on [{n}, {n}]: no break-even there",
        "la differenza non cambia segno in [{0}; {1}]: lì non c'è pareggio",
    ),
    (
        "call_strike ({n}) must be at least put_strike ({n})",
        "lo strike della call ({0}) deve essere almeno quello della put ({1})",
    ),
    (
        "the collar costs less return than the put (collar - put > 0)",
        "il collar costa meno rendimento della put (collar - put > 0)",
    ),
    (
        "the put lowers the Sharpe ratio (put - unprotected < 0)",
        "la put abbassa l'indice di Sharpe (put - senza protezione < 0)",
    ),
    (
        "the put lowers the mean quarterly return (put - unprotected < 0)",
        "la put abbassa il rendimento trimestrale medio (put - senza protezione < 0)",
    ),
    (
        "the put lowers the monthly volatility (put / unprotected < 1)",
        "la put abbassa la volatilità mensile (put / senza protezione < 1)",
    ),
    (
        "the put makes the deepest fall shallower (put - unprotected > 0)",
        "la put rende meno profonda la caduta massima (put - senza protezione > 0)",
    ),
    (
        "buy-and-hold ends with more after-tax wealth",
        "comprare e tenere finisce con più patrimonio dopo le tasse",
    ),
    (
        "monthly ends with less after-tax wealth",
        "ribilanciare ogni mese finisce con meno patrimonio dopo le tasse",
    ),
    ("costs and taxes lower", "costi e tasse più bassi"),
    ("deeper maximum drawdown", "caduta massima più profonda"),
    ("deviation not larger", "scostamento non più grande"),
    ("higher final equity weight", "peso finale delle azioni più alto"),
    ("higher volatility", "volatilità più alta"),
    ("F({n}, {n})", "F({0}; {1})"),
    (
        "Fama-MacBeth's covariance with {n} Newey-West lags; betas taken as known",
        "covarianza di Fama-MacBeth con {0} ritardi di Newey-West; beta presi per noti",
    ),
    (
        "Shanken's covariance, for estimated betas; errors iid over time",
        "covarianza di Shanken, per beta stimati; errori iid nel tempo",
    ),
    (
        "time-series intercepts; normal errors independent over time; traded factors",
        "intercette delle serie storiche; errori normali indipendenti nel tempo; fattori negoziati",
    ),
    # ------------------------------------------------------------------- the owner's portfolio
    ("cash {name}", "liquidità in {0}"),
    ("redraw {n}", "riestrazione {0}"),
    ("start {n}", "partenza {0}"),
    ("{name} {n}", "{0} {1}"),
    ("money market or cash in euro", "mercato monetario o liquidità in euro"),
    (
        "no rule for cash in {any}: no block",
        "nessuna regola per la liquidità in {0}: nessun mattone",
    ),
    (
        "no benchmark in the instruments file",
        "nessun benchmark nel file degli strumenti",
    ),
    (
        "an index ex a region has no block of its own",
        "un indice che esclude una regione non ha un mattone suo",
    ),
    (
        "a size or factor tilt has no block of its own",
        "un indice orientato per dimensione o fattore non ha un mattone suo",
    ),
    ("the benchmark is of the US market", "il benchmark è del mercato USA"),
    ("the benchmark is of developed markets", "il benchmark è dei mercati sviluppati"),
    (
        "the benchmark is of euro government bonds; pick the maturity nearest the fund's duration, "
        "read on its factsheet",
        "il benchmark è di titoli di Stato in euro; scegli la scadenza più vicina alla durata "
        "finanziaria del fondo, scritta nella sua scheda",
    ),
    (
        "no rule applies to this asset class and benchmark",
        "nessuna regola vale per questa classe di attivo e questo benchmark",
    ),
    ("not in the instruments file", "non è nel file degli strumenti"),
    (
        "not in the instruments file: what its blocks leave out is not known",
        "non è nel file degli strumenti: non si sa che cosa i suoi mattoni non vedono",
    ),
    (
        "a single security is much riskier than the block it is mapped to",
        "un titolo singolo è molto più rischioso del mattone a cui è abbinato",
    ),
    (
        "TER not in the instruments file; the blocks have no fund costs",
        "TER assente dal file degli strumenti; i mattoni non hanno i costi del fondo",
    ),
    (
        "TER {n} % a year; the blocks have no fund costs",
        "TER {0} % l'anno; i mattoni non hanno i costi del fondo",
    ),
    (
        "hedged to {any}; the lab converts each block unhedged",
        "coperto in {0}; il laboratorio converte ogni mattone senza copertura",
    ),
    (
        "the fund's tracking difference against its index is not modelled (15.4)",
        "lo scarto del fondo dal suo indice non è modellato",
    ),
    (
        "{name}: {any}, built from its source ({w}), not the fund's index ({any})",
        "{0}: costruito dalla sua fonte ({2}), non dall'indice del fondo ({3})",
    ),
    (
        "distributions are taxed when paid; the blocks reinvest them gross",
        "le distribuzioni sono tassate quando sono pagate; i mattoni le reinvestono lorde",
    ),
    (
        "{any} cash mapped to {name}, a block in {any}: the currency risk of the cash is lost",
        "liquidità in {0} abbinata a {1}, un mattone in {2}: il rischio di cambio della liquidità "
        "si "
        "perde",
    ),
    ("cash mapped to {name}, a block of {w}", "liquidità abbinata a {0}, un mattone di {1}"),
    # -------------------------------------------------------------------- scenarios and shocks
    (
        "Global financial crisis: S&P 500 peak to trough",
        "Crisi finanziaria globale: S&P 500 dal massimo al minimo",
    ),
    ("Covid crash: S&P 500 peak to trough", "Crollo del Covid: S&P 500 dal massimo al minimo"),
    (
        "{n} rate shock: from the {n} year-end to the S&P 500 low",
        "Rialzo dei tassi del {0}: da fine {1} al minimo dell'S&P 500",
    ),
    ("Equity market falls {n} % in one step", "Le azioni scendono del {0} % in un colpo"),
    (
        "US dollar falls {n} % against the base currency",
        "Il dollaro USA scende del {0} % contro la valuta di base",
    ),
    ("propagated from {name} over {d} to {d}", "propagato da {0} sul periodo da {1} a {2}"),
    ("through its blocks: {w}", "attraverso i suoi mattoni: {0}"),
    ("not propagated: {w}", "non propagato: {0}"),
    (
        "it touches no block: nothing to propagate from",
        "non tocca nessun mattone: non c'è da dove propagare",
    ),
    (
        "it touches every block: nothing to propagate to",
        "tocca tutti i mattoni: non c'è dove propagare",
    ),
    (
        "rates not applied: the block's maturity is not known",
        "tassi non applicati: la scadenza del mattone non è nota",
    ),
    (
        "rates not applied: a nominal rate move is not a real-rate move",
        "tassi non applicati: una mossa dei tassi nominali non è una mossa dei tassi reali",
    ),
    (
        "rates applied; the yield above government bonds is held as it is",
        "tassi applicati; il rendimento oltre i titoli di Stato resta com'è",
    ),
    ("currency hedged at {n}%", "valuta coperta al {0} %"),
    ("a swap moves with rates_bp only", "uno swap si muove solo con i tassi"),
    ("{name}: {w}", "{0}: {1}"),
    (
        "the shocked blocks {any} move together almost exactly: solved by least squares, and their "
        "betas are not separately identified",
        "i mattoni colpiti {0} si muovono insieme quasi esattamente: risolto con i minimi "
        "quadrati, e "
        "i loro beta non si distinguono uno dall'altro",
    ),
    (
        "not shocked: without against, only a typed or a propagated move reaches an own series",
        "non colpito: senza mattoni di confronto, solo una mossa scritta o propagata raggiunge una "
        "tua serie",
    ),
    # --------------------------------------------------------------------------- hedging a sale
    ("Fixed dates", "Date fisse"),
    ("Leland's volatility", "Volatilità di Leland"),
    ("Band by risk aversion", "Banda secondo l'avversione al rischio"),
    ("Band of fixed width", "Banda di ampiezza fissa"),
    ("Heston's delta", "Delta di Heston"),
    ("Minimum-variance delta", "Delta a varianza minima"),
    ("With a second option", "Con una seconda opzione"),
    ("every 1 day", "ogni giorno"),
    ("every {n} days", "ogni {0} giorni"),
    ("risk aversion {n}", "avversione al rischio {0}"),
    ("{n} shares either way", "{0} azioni in più o in meno"),
    ("hedged at {n} %", "coperta al {0} %"),
    (
        "mean P&L without costs against the premium less the world's value",
        "guadagno medio senza costi contro il premio meno il valore del mondo simulato",
    ),
    (
        "P&L without costs less P&L with costs against each path's costs",
        "guadagno senza costi meno guadagno con i costi, contro i costi di ogni percorso",
    ),
    (
        "the world's value by COS against Lewis's integral",
        "il valore del mondo simulato con COS contro l'integrale di Lewis",
    ),
    (
        "the second option's value today on the grid against Lewis's integral",
        "il valore di oggi della seconda opzione sulla griglia contro l'integrale di Lewis",
    ),
    ("the largest gap over the paths", "lo scarto maggiore fra i percorsi"),
    (
        "not checked: the drift differs from the rate, and the identity needs them equal",
        "non verificato: la deriva è diversa dal tasso, e l'identità li vuole uguali",
    ),
    # ------------------------------------------------------------------------ options: payoffs
    ("digital, asset", "digitale, titolo"),
    ("digital, cash {n}", "digitale, denaro {0}"),
    ("Asian, {w}, {n} fixings", "asiatica, {0}, {1} rilevazioni"),
    ("lookback, {w} strike, continuous", "lookback, strike {0}, continua"),
    ("lookback, {w} strike, {n} dates", "lookback, strike {0}, {1} date"),
    ("compound, on a {w} struck at {n} to {d}", "composta, su una {0} con strike {1} al {2}"),
    (
        "double barrier, knock-out at {n} and {n}, continuous",
        "doppia barriera, knock-out a {0} e {1}, continua",
    ),
    (
        "double barrier, knock-in at {n} and {n}, continuous",
        "doppia barriera, knock-in a {0} e {1}, continua",
    ),
    (
        "double barrier, knock-out at {n} and {n}, {n} dates",
        "doppia barriera, knock-out a {0} e {1}, {2} date",
    ),
    (
        "double barrier, knock-in at {n} and {n}, {n} dates",
        "doppia barriera, knock-in a {0} e {1}, {2} date",
    ),
    ("barrier, {w} at {n}, {w}, rebate {n}", "barriera, {0} a {1}, {2}, rimborso {3}"),
    ("barrier, {w} at {n}, {w}", "barriera, {0} a {1}, {2}"),
    ("{n} dates", "{0} date"),
    ("until {d}", "fino al {0}"),
    ("from {d}, beyond knocks", "dal {0}, oltre il livello conta subito"),
    ("from {d}, crossing only", "dal {0}, conta solo il passaggio"),
    ("pseudo-random", "casuali"),
    ("pseudo-random, antithetic", "casuali, antitetici"),
    ("pseudo-random, control", "casuali, con controllo"),
    ("pseudo-random, control (terminal price)", "casuali, con controllo (prezzo finale)"),
    ("pseudo-random, antithetic and control", "casuali, antitetici e con controllo"),
    ("Sobol", "Sobol"),
    ("Sobol, control", "Sobol, con controllo"),
    # ------------------------------------------------------------------- options: a position
    ("break_even_{n}", "Pareggio {0}"),
    ("after_fees_{n}", "Dopo le commissioni, {0}"),
    ("before_fees_{n}", "Prima delle commissioni, {0}"),
    (
        "the position's value today, at the run's spot",
        "il valore della posizione oggi, al prezzo di partenza",
    ),
    ("at the run's spot", "al prezzo di partenza"),
    (
        "per {n} of volatility, at the run's spot",
        "per {0} di volatilità, al prezzo di partenza",
    ),
    ("per year, at the run's spot", "all'anno, al prezzo di partenza"),
    ("per calendar day of the day count", "per giorno solare della convenzione dei giorni"),
    (
        "over every price at expiry, at face value: the payoff at expiry less the cost today",
        "su ogni prezzo a scadenza, al valore nominale: il payoff a scadenza meno il costo di oggi",
    ),
    (
        "the profit is zero here, at face value: the payoff at expiry less the cost today",
        "qui il guadagno è zero, al valore nominale: il payoff a scadenza meno il costo di oggi",
    ),
    (
        "the profit is zero from {n} on, at face value: the payoff at expiry less the cost today",
        "il guadagno è zero da {0} in poi, al valore nominale: il payoff a scadenza meno il costo "
        "di "
        "oggi",
    ),
    (
        "the profit is zero from {n} to {n}, at face value: the payoff at expiry less the cost "
        "today",
        "il guadagno è zero da {0} a {1}, al valore nominale: il payoff a scadenza meno il costo "
        "di "
        "oggi",
    ),
    (
        "the gain is unbounded: the payoff rises without limit beyond the last strike",
        "il guadagno è illimitato: il payoff sale senza limite oltre l'ultimo strike",
    ),
    (
        "the loss is unbounded: the payoff falls without limit beyond the last strike",
        "la perdita è illimitata: il payoff scende senza limite oltre l'ultimo strike",
    ),
    # ------------------------------------------------------------- options: the checks' notes
    ("Black-Scholes", "Black-Scholes"),
    ("Crank-Nicolson finite differences", "differenze finite di Crank-Nicolson"),
    (
        "no second method values an American barrier option (trees refuse barriers)",
        "nessun secondo metodo valuta un'opzione americana con barriera (gli alberi la rifiutano)",
    ),
    (
        "the dividend of {d} must be after the valuation date {d}",
        "il dividendo del {0} deve venire dopo la data di valutazione {1}",
    ),
    ("a Cox-Ross-Rubinstein binomial tree", "un albero binomiale di Cox-Ross-Rubinstein"),
    (
        "the American value must not be below the European one",
        "il valore dell'americana non deve essere sotto quello dell'europea",
    ),
    ("the barrier formula (Reiner-Rubinstein)", "la formula della barriera (Reiner-Rubinstein)"),
    ("the digital formula (Reiner-Rubinstein)", "la formula della digitale (Reiner-Rubinstein)"),
    ("the double barrier's series", "la serie della doppia barriera"),
    (
        "the partial-time barrier's formula",
        "la formula della barriera attiva solo per una parte del tempo",
    ),
    ("the vanilla option (Black-Scholes)", "l'opzione vanilla (Black-Scholes)"),
    ("the vanilla call (Black-Scholes)", "la call vanilla (Black-Scholes)"),
    ("the farther of the two series", "la più lontana delle due serie"),
    (
        "one integral over the price on the window's date",
        "un integrale sul prezzo alla data della finestra",
    ),
    ("the cash, discounted", "il denaro, scontato"),
    ("the asset, paid at expiry, today", "il titolo, consegnato a scadenza, oggi"),
    ("D(T)(E[G] - K), E[G] = {n} exactly", "D(T)(E[G] - K), E[G] = {0} esatto"),
    (
        "at least the vanilla call struck at its strike",
        "almeno la call vanilla con lo stesso strike",
    ),
    ("at least the vanilla put struck at its strike", "almeno la put vanilla con lo stesso strike"),
    (
        "at least the vanilla call struck at its running extreme",
        "almeno la call vanilla con strike all'estremo toccato",
    ),
    (
        "at least the vanilla put struck at its running extreme",
        "almeno la put vanilla con strike all'estremo toccato",
    ),
    (
        "a compound call is at most its underlying",
        "una call composta vale al massimo il suo sottostante",
    ),
    (
        "a compound put is at most its discounted strike",
        "una put composta vale al massimo il suo strike scontato",
    ),
    ("X - K e^(-r T{n}), Geske's rate", "X - K e^(-r T{0}), tasso di Geske"),
    (
        "{w}, within the {n} % interval (normal)",
        "{0}, entro l'intervallo del {1} % (normale)",
    ),
    (
        "{w}, within the {n} % interval (Student-t, {n} degrees of freedom)",
        "{0}, entro l'intervallo del {1} % (t di Student, {2} gradi di libertà)",
    ),
    (
        "the simulated control ({w}) against its exact mean",
        "la variabile di controllo simulata ({0}) contro la sua media esatta",
    ),
    (
        "the simulated average against its exact mean",
        "la media simulata contro il suo valore atteso esatto",
    ),
    ("at least the geometric Asian call", "almeno la call asiatica geometrica"),
    ("at most the geometric Asian put", "al massimo la put asiatica geometrica"),
    ("at least the continuous knock-out", "almeno la knock-out continua"),
    ("at most the continuous knock-in", "al massimo la knock-in continua"),
    ("at most the continuous lookback", "al massimo la lookback continua"),
    ("the closed form", "la formula chiusa"),
    ("the closed form's bump", "la variazione finita della formula chiusa"),
    ("COS", "COS"),
    (
        "BGK's approximation, shown, not passed or failed: {n} standard errors from the estimate",
        "l'approssimazione BGK, mostrata, né superata né fallita: a {0} errori standard dalla "
        "stima",
    ),
    (
        "BGK's shift for a barrier watched on dates: an approximation; Monte Carlo values it "
        "exactly",
        "lo spostamento BGK per una barriera osservata a date: un'approssimazione; Monte Carlo la "
        "valuta esattamente",
    ),
    (
        "not run: fewer than {n} points a scrambling",
        "non eseguito: meno di {0} punti per rimescolamento",
    ),
    ("not checked: {w}", "non verificato: {0}"),
    (
        "on a curve the zero rate moves with the time to expiry, while theta holds it",
        "su una curva il tasso zero si muove con il tempo alla scadenza, mentre il theta lo tiene "
        "fermo",
    ),
    (
        "a rebate breaks in + out = vanilla",
        "un rimborso rompe l'uguaglianza knock-in + knock-out = vanilla",
    ),
    (
        "the volatility is so low for the drift that one of the two loses its digits; the value is "
        "the other's",
        "la volatilità è così bassa rispetto alla deriva che una delle due perde le sue cifre; il "
        "valore è quello dell'altra",
    ),
    (
        "a barrier has no closed form under Heston; the vanilla by COS is its control",
        "una barriera non ha una formula chiusa in Heston; la vanilla con COS è il suo controllo",
    ),
    (
        "with jumps a barrier has neither a closed form nor a grid here; the vanilla by COS is its "
        "control",
        "con i salti una barriera non ha qui né una formula chiusa né una griglia; la vanilla con "
        "COS "
        "è il suo controllo",
    ),
    (
        "not checked by a second method: a barrier has no closed form under Heston; the tolerance "
        "is "
        "the grid's measured error",
        "non verificato con un secondo metodo: una barriera non ha una formula chiusa in Heston; "
        "la "
        "tolleranza è l'errore misurato della griglia",
    ),
    (
        "the European option by COS: the right to exercise early is never worth less than nothing, "
        "so only a value below it by more than the tolerance fails",
        "l'opzione europea con COS: il diritto di esercitare prima non vale mai meno di niente, "
        "quindi "
        "fallisce solo un valore più basso di oltre la tolleranza",
    ),
    (
        "exercised on {n} dates by both; the paths' value is the middle of their range, {n} to {n} "
        "with its {n} % bands, and the tolerance half its width plus the grid's error",
        "esercitata a {0} date da entrambi; il valore dei percorsi è il centro del loro "
        "intervallo, da "
        "{1} a {2} con le sue bande del {3} %, e la tolleranza metà della sua ampiezza più "
        "l'errore "
        "della griglia",
    ),
    (
        "the same paths held to expiry, against the European option by COS: it shows the scheme's "
        "bias",
        "gli stessi percorsi tenuti fino a scadenza, contro l'opzione europea con COS: mostra la "
        "distorsione dello schema",
    ),
    ("COS, from the characteristic function", "COS, dalla funzione caratteristica"),
    (
        "Lewis's integral, a second route from the characteristic function",
        "l'integrale di Lewis, un secondo calcolo dalla funzione caratteristica",
    ),
    (
        "Lewis's integral of the characteristic function",
        "l'integrale di Lewis della funzione caratteristica",
    ),
    (
        "central difference of Lewis's value in the spot",
        "differenza centrale del valore di Lewis nel prezzo del sottostante",
    ),
    (
        "second difference of Lewis's value in the spot",
        "differenza seconda del valore di Lewis nel prezzo del sottostante",
    ),
    (
        "a grid in the spot and the variance (21.1), within the {n} % interval, the paths' bias "
        "and the grid's error",
        "una griglia nel prezzo e nella varianza, entro l'intervallo del {0} %, la "
        "distorsione "
        "dei percorsi e l'errore della griglia",
    ),
    (
        "every leg rewritten as the other type by put-call parity",
        "ogni opzione riscritta come l'altro tipo con la parità put-call",
    ),
    ("central differences", "differenze centrali"),
    ("the Black-Scholes equation, leg by leg", "l'equazione di Black-Scholes, opzione per opzione"),
    (
        "the Black-Scholes delta at the strike found",
        "il delta di Black-Scholes allo strike trovato",
    ),
    ("the price at the volatility found", "il prezzo alla volatilità trovata"),
    (
        "the value at the horizon, at that spot, is the cost",
        "il valore all'orizzonte, a quel prezzo, è il costo",
    ),
    (
        "the closed form lies in the {n} % interval",
        "la formula chiusa cade nell'intervallo del {0} %",
    ),
    (
        "one route finds a limit and the other does not",
        "un calcolo trova un limite e l'altro no",
    ),
    ("searched over the spot", "cercato lungo il prezzo del sottostante"),
    (
        "a price of {n} is below the lower bound {n} (or on it): no volatility gives it",
        "un prezzo di {0} è sotto il limite inferiore {1} (o uguale): nessuna volatilità lo dà",
    ),
    (
        "a price of {n} is not below the upper bound {n}: no volatility gives it",
        "un prezzo di {0} non è sotto il limite superiore {1}: nessuna volatilità lo dà",
    ),
    (
        "the expiry {d} must be after the valuation date {d}",
        "la scadenza {0} deve venire dopo la data di valutazione {1}",
    ),
    # ----------------------------------------------------------------- the volatility surface
    (
        "The surface is free of static arbitrage, but a forward differs from the true one.",
        "La superficie non ha arbitraggi statici, ma un forward è diverso da quello vero.",
    ),
    ("paths, QE-M with the bridge", "percorsi, QE-M con il ponte"),
    (
        "The fitted surface is free of static arbitrage on the checked grid.",
        "La superficie stimata non ha arbitraggi statici sulla griglia controllata.",
    ),
    (
        "The fitted surface has static arbitrage: {n} checks fail, {n} of them beyond the quoted "
        "strikes, where the fit's wings, not the quotes, decide; local volatility is refused where "
        "it is not defined.",
        "La superficie stimata ha arbitraggi statici: controlli falliti {0}, di cui {1} oltre gli "
        "strike "
        "quotati, dove decidono le ali della stima e non le quotazioni; la volatilità locale è "
        "rifiutata dove non è definita.",
    ),
    ("expired", "scaduta"),
    ("no bid", "nessun prezzo denaro"),
    ("no quotes left", "nessuna quotazione rimasta"),
    (
        "in the money: the out-of-the-money option at this strike is used",
        "in the money: si usa l'opzione out of the money a questo strike",
    ),
    ("the ask is missing or below the bid", "la lettera manca o è sotto il denaro"),
    (
        "the mid is outside its no-arbitrage bounds",
        "il prezzo medio è fuori dai suoi limiti di non arbitraggio",
    ),
    (
        "the expiry has {n} quotes for the fit, fewer than {n}",
        "la scadenza ha {0} quotazioni per la stima, meno di {1}",
    ),
    (
        "no forward: {w}, and no rate and dividend_yield given",
        "nessun forward: {0}, e non sono indicati tasso e rendimento da dividendi",
    ),
    (
        "fewer than two strikes with a call and a put",
        "meno di due strike con una call e una put",
    ),
    ("parity failed: {w}", "la parità non riesce: {0}"),
    (
        "the discount factor that parity implies, {n}, is not positive: the quotes do not follow "
        "C - P = D (F - K)",
        "il fattore di sconto che la parità implica, {0}, non è positivo: le quotazioni non "
        "seguono C - P = D (F - K)",
    ),
    (
        "the forward that parity implies, {n}, is not positive",
        "il forward che la parità implica, {0}, non è positivo",
    ),
    (
        "the expiry is beyond the surface's last, {d}",
        "la scadenza è oltre l'ultima della superficie, {0}",
    ),
    ("the expiry is beyond the surface's last", "la scadenza è oltre l'ultima della superficie"),
    (
        "the expiry {n} is beyond the surface's last, {n}",
        "la scadenza {0} è oltre l'ultima della superficie, {1}",
    ),
    (
        "the spot {n} is at or beyond its barrier {n}: the option is knocked out or in already",
        "il prezzo {0} è alla barriera {1} o oltre: l'opzione è già estinta o già attivata",
    ),
    (
        "the spot {n} is at or beyond the barrier {n}: knocked out or in already",
        "il prezzo {0} è alla barriera {1} o oltre: l'opzione è già estinta o già attivata",
    ),
    (
        "the model misses the surface by {n} volatility points on the option at {n} expiring on "
        "{d} "
        "(standard error {n}), above the limit of {n}",
        "il modello manca la superficie di {0} punti di volatilità sull'opzione a {1} che scade il "
        "{2} "
        "(errore standard {3}), sopra il limite di {4}",
    ),
    (
        "local volatility is not defined at spot {n} and time {n} (log-moneyness {n}, between the "
        "expiries {n} and {n}): butterfly arbitrage, the density factor g = {n} is not above zero",
        "la volatilità locale non è definita al prezzo {0} e al tempo {1} (log-moneyness {2}, fra "
        "le "
        "scadenze {3} e {4}): arbitraggio butterfly, il fattore di densità g = {5} non è sopra "
        "zero",
    ),
    (
        "local volatility is not defined at spot {n} and time {n} (log-moneyness {n}, between the "
        "expiries {n} and {n}): calendar arbitrage, total variance falls with the expiry there "
        "(dw/dT = {n})",
        "la volatilità locale non è definita al prezzo {0} e al tempo {1} (log-moneyness {2}, fra "
        "le "
        "scadenze {3} e {4}): arbitraggio calendar, la varianza totale lì scende con la scadenza "
        "(dw/dT = {5})",
    ),
    # ------------------------------------------------------------- how a block is built, by part
    _ZERO_BOND,
    (
        "Mkt-RF + RF of the Ken French Data Library: value-weighted, total return, USD",
        "Mkt-RF + RF della Ken French Data Library: pesi di mercato, rendimento totale, USD",
    ),
    ("Japan", "Giappone"),
    (
        "Australia, Hong Kong, New Zealand and Singapore",
        "Australia, Hong Kong, Nuova Zelanda e Singapore",
    ),
    ("the United States and Canada", "Stati Uniti e Canada"),
    (
        "the developed markets outside the United States, Canada included",
        "i mercati sviluppati fuori dagli Stati Uniti, Canada compreso",
    ),
    (
        "Value-weighted market of the country's firms with book-to-market data, Ken French Data "
        "Library: total return, USD, as published",
        "Mercato delle imprese del paese con dati sul book-to-market, a pesi di mercato, Ken "
        "French "
        "Data Library: rendimento totale, USD, come pubblicato",
    ),
    ("not an MSCI index", "non è un indice MSCI"),
    (
        "the file is updated about once a year and ends in a December",
        "il file è aggiornato circa una volta l'anno e finisce a dicembre",
    ),
    (
        "another set of firms than the block japan_equity",
        "un insieme di imprese diverso dal mattone «Azioni giapponesi»",
    ),
    (
        "Value-weighted portfolio '{any}' of the Ken French Data Library: total return, USD, as "
        "published",
        "Portafoglio '{0}' della Ken French Data Library, a pesi di mercato: rendimento totale, "
        "USD, "
        "come pubblicato",
    ),
    (
        "stocks below the 30th percentile of NYSE size, smaller than those of the usual small-cap "
        "indices",
        "titoli sotto il 30° percentile di dimensione del NYSE, più piccoli di quelli dei soliti "
        "indici small cap",
    ),
    (
        "value and growth are the top and bottom {n} % by book-to-market alone, large and small "
        "are "
        "split at the median NYSE size",
        "value e growth sono il {0} % più alto e più basso per solo book-to-market, grandi e "
        "piccole "
        "sono divise alla dimensione mediana del NYSE",
    ),
    (
        "Value-weighted industry portfolio '{any}' of the Ken French Data Library: total return, "
        "USD, "
        "as published",
        "Portafoglio di settore '{0}' della Ken French Data Library, a pesi di mercato: rendimento "
        "totale, USD, come pubblicato",
    ),
    (
        "food, tobacco, textiles, apparel, leather and toys",
        "alimentari, tabacco, tessili, abbigliamento, pelle e giocattoli",
    ),
    (
        "cars, televisions, furniture and household appliances",
        "auto, televisori, mobili ed elettrodomestici",
    ),
    (
        "machinery, trucks, planes, chemicals, office furniture and paper",
        "macchinari, camion, aerei, chimica, mobili da ufficio e carta",
    ),
    ("oil, gas and coal", "petrolio, gas e carbone"),
    ("computers, software and electronic equipment", "computer, software e apparecchi elettronici"),
    ("telephone and television transmission", "trasmissione telefonica e televisiva"),
    ("wholesale, retail and some services", "ingrosso, dettaglio e alcuni servizi"),
    ("health care, medical equipment and drugs", "sanità, apparecchi medici e farmaci"),
    ("utilities", "servizi di pubblica utilità"),
    (
        "all the rest: banks and insurers, mines, construction, transport, hotels, business "
        "services "
        "and entertainment",
        "tutto il resto: banche e assicurazioni, miniere, costruzioni, trasporti, alberghi, "
        "servizi "
        "alle imprese e intrattenimento",
    ),
    ("industries by SIC code, not GICS sectors", "industrie per codice SIC, non settori GICS"),
    (
        "Model: a {n}-year zero-coupon bond on the ECB AAA curve, rolled each month",
        "Modello: un titolo senza cedola a {0} anni sulla curva AAA della BCE, rinnovato ogni mese",
    ),
    (
        "Model: a {n}-year zero-coupon bond on the Bundesbank's curve of listed Federal "
        "securities, "
        "rolled each month from month end to month end",
        "Modello: un titolo senza cedola a {0} anni sulla curva della Bundesbank dei titoli "
        "federali "
        "quotati, rinnovato ogni mese da fine mese a fine mese",
    ),
    ("Deutsche Mark before {n}", "marco tedesco prima del {0}"),
    (
        "EONIA to {d}, then €STR (no spread adjustment), compounded ACT/{n}",
        "EONIA fino a {0}, poi €STR (senza correzione dello scarto), capitalizzato ACT/{1}",
    ),
    (
        "RF of the Ken French Data Library: the return of one-month US Treasury bills, from "
        "Ibbotson "
        "to {d} and from an ICE BofA index after it",
        "RF della Ken French Data Library: il rendimento dei Treasury bill USA a un mese, da "
        "Ibbotson "
        "fino a {0} e da un indice ICE BofA dopo",
    ),
    ("published to {n} % a month", "pubblicato con precisione di {0} % al mese"),
    (
        "Month-on-month change of the euro-area HICP (not seasonally adjusted)",
        "Variazione mensile dell'IPCA dell'area euro (non destagionalizzato)",
    ),
    (
        "Model: a {n}-year zero-coupon bond on the Federal Reserve Board's daily Treasury curve "
        "(staff "
        "research, without bills and the newest issues), rolled at each month's last observation",
        "Modello: un titolo senza cedola a {0} anni sulla curva giornaliera dei Treasury della "
        "Federal "
        "Reserve (ricerca interna, senza i bill e le emissioni più recenti), rinnovato all'ultima "
        "osservazione di ogni mese",
    ),
    (
        "Model: a {n}-year zero-coupon bond on the Bank of England's nominal gilt curve, rolled "
        "each "
        "month from month end to month end",
        "Modello: un titolo senza cedola a {0} anni sulla curva nominale dei gilt della Bank of "
        "England, "
        "rinnovato ogni mese da fine mese a fine mese",
    ),
    ("another supplier of bond prices from {d}", "un altro fornitore dei prezzi dal {0}"),
    (
        "Model: a {n}-year zero-coupon bond on the Swiss National Bank's curve (prices of {n} am",
        "Modello: un titolo senza cedola a {0} anni sulla curva della Banca nazionale svizzera "
        "(prezzi "
        "delle {1}",
    ),
    (
        "a new method from {d}), its annual rates made continuous, rolled each month from month "
        "end to "
        "month end",
        "un nuovo metodo da {0}), con i tassi annui resi continui, rinnovato ogni mese da fine "
        "mese a "
        "fine mese",
    ),
    ("SONIA, compounded ACT/{n}", "SONIA, capitalizzato ACT/{0}"),
    (
        "the business days are the days SONIA was published",
        "i giorni lavorativi sono quelli in cui il SONIA è stato pubblicato",
    ),
    (
        "Model: a {n}-year zero-coupon bond on the National Bank of Belgium's daily OLO curve at "
        "fixed "
        "residual terms, the published yields taken as par yields (the source does not say) and "
        "bootstrapped to zero-coupon rates, annual coupons, rolled at each month's last "
        "observation",
        "Modello: un titolo senza cedola a {0} anni sulla curva giornaliera degli OLO della Banca "
        "nazionale del Belgio a scadenze residue fisse, con i rendimenti pubblicati presi come "
        "rendimenti alla pari (la fonte non lo dice) e trasformati in tassi zero coupon, cedole "
        "annue, "
        "rinnovato all'ultima osservazione di ogni mese",
    ),
    (
        "Model: a {n}-year zero-coupon bond on the Ministry of Finance's daily curve of coupon "
        "JGBs, the "
        "published yields taken as par yields (the source does not say) and bootstrapped to "
        "zero-coupon "
        "rates, semi-annual coupons, rolled at each month's last observation",
        "Modello: un titolo senza cedola a {0} anni sulla curva giornaliera dei JGB con cedola del "
        "ministero delle Finanze, con i rendimenti pubblicati presi come rendimenti alla pari (la "
        "fonte "
        "non lo dice) e trasformati in tassi zero coupon, cedole semestrali, rinnovato all'ultima "
        "osservazione di ogni mese",
    ),
    (
        "a month counts once the files hold a day of the next",
        "un mese conta quando i file hanno un giorno del successivo",
    ),
    (
        "Month-on-month change of the US CPI-U (all items, city average, not seasonally adjusted)",
        "Variazione mensile del CPI-U degli Stati Uniti (tutte le voci, media delle città, non "
        "destagionalizzato)",
    ),
    (
        "{d}, not published, set to {n} as by the US Treasury",
        "{0}, non pubblicato, posto a {1} come fa il Tesoro USA",
    ),
    (
        "Month-on-month change of the UK CPI (D7BT, all items, not seasonally adjusted)",
        "Variazione mensile del CPI del Regno Unito (D7BT, tutte le voci, non destagionalizzato)",
    ),
    (
        "Model: a {n}-year real zero-coupon bond on the Federal Reserve Board's daily TIPS curve "
        "(staff "
        "research",
        "Modello: un titolo reale senza cedola a {0} anni sulla curva giornaliera dei TIPS della "
        "Federal "
        "Reserve (ricerca interna",
    ),
    (
        "it carries the liquidity of TIPS), its principal indexed to the Treasury's reference CPI "
        "(the "
        "CPI-U of three months before, by day), rolled at each month's last observation",
        "risente della liquidità dei TIPS), con il capitale indicizzato al CPI di riferimento del "
        "Tesoro "
        "(il CPI-U di tre mesi prima, giorno per giorno), rinnovato all'ultima osservazione di "
        "ogni "
        "mese",
    ),
    ("without the floor at maturity", "senza il minimo garantito a scadenza"),
    (
        "Month-end price of a fine ounce implied by central banks' reserves, value over fine "
        "ounces: the "
        "Eurosystem's in euros (ECB) at the ECB's last dollar rate of the month to {d}, the Swiss "
        "National Bank's in dollars from {d}",
        "Prezzo di fine mese di un'oncia fine ricavato dalle riserve delle banche centrali, valore "
        "diviso "
        "once fini: quelle dell'Eurosistema in euro (BCE) all'ultimo cambio col dollaro della BCE "
        "nel "
        "mese fino a {0}, quelle della Banca nazionale svizzera in dollari da {1}",
    ),
    ("each return within one source", "ogni rendimento dentro una sola fonte"),
    ("the banks value gold at the London price", "le banche valutano l'oro al prezzo di Londra"),
    ("no income, no storage or fund costs", "nessun provento, nessun costo di custodia o di fondo"),
    (
        "Ken French Data Library: value-weighted, total return, USD, as published",
        "Ken French Data Library: pesi di mercato, rendimento totale, USD, come pubblicato",
    ),
    (
        "large companies with the highest {n} % of book-to-market",
        "grandi imprese con il {0} % più alto di book-to-market",
    ),
    (
        "large companies with the highest {n} % of operating profitability",
        "grandi imprese con il {0} % più alto di redditività operativa",
    ),
    (
        "large companies with the highest {n} % of past returns (months {n} to {n}), chosen again "
        "every "
        "month, which costs a real fund a lot",
        "grandi imprese con il {0} % più alto dei rendimenti passati (mesi da {1} a {2}), riscelte "
        "ogni "
        "mese, il che a un fondo vero costa molto",
    ),
    (
        "no costs, and known because it did well in the past",
        "senza costi, e nota perché in passato è andata bene",
    ),
    (
        "the three small portfolios of the file together, each weighted by its number of firms "
        "times "
        "their average size in the same month",
        "i tre portafogli di piccole imprese del file insieme, ciascuno pesato per il numero di "
        "imprese "
        "per la loro dimensione media nello stesso mese",
    ),
    (
        "the fifth of the stocks with the lowest variance of daily returns",
        "il quinto dei titoli con la varianza più bassa dei rendimenti giornalieri",
    ),
    (
        "the {n} % of the stocks that pay dividends with the highest yield",
        "il {0} % dei titoli che pagano dividendi con il rendimento più alto",
    ),
    (
        "industry '{any}' of {n}, by SIC code, not GICS",
        "settore '{0}' di {1}, per codice SIC, non GICS",
    ),
    ("no costs", "senza costi"),
    ("few companies, {n} in {n} and {n} in {d}", "poche imprese, {0} nel {1} e {2} a {3}"),
    (
        "Model: a {n}-year zero-coupon bond on the US Treasury's end-of-month HQM curve of "
        "companies "
        "rated AAA, AA and A, rolled each month from month end to month end",
        "Modello: un titolo senza cedola a {0} anni sulla curva HQM di fine mese del Tesoro USA, "
        "di "
        "imprese con rating AAA, AA e A, rinnovato ogni mese da fine mese a fine mese",
    ),
    (
        "defaults and downgrades are left out, so it earns a little more than a fund",
        "insolvenze e declassamenti sono esclusi, quindi rende un po' più di un fondo",
    ),
    ("the rates have two decimals", "i tassi hanno due decimali"),
    (
        "Model: a {n}-year real zero-coupon bond on the Bank of England's implied real curve, its "
        "principal indexed to the retail prices (RPI) of three months before, by day, rolled each "
        "month "
        "from month end to month end",
        "Modello: un titolo reale senza cedola a {0} anni sulla curva reale implicita della Bank "
        "of "
        "England, con il capitale indicizzato ai prezzi al dettaglio (RPI) di tre mesi prima, "
        "giorno per "
        "giorno, rinnovato ogni mese da fine mese a fine mese",
    ),
    (
        "Month-on-month change of the country's HICP, all items, not seasonally adjusted "
        "(Eurostat)",
        "Variazione mensile dell'IPCA del paese, tutte le voci, non destagionalizzato (Eurostat)",
    ),
    ("SARON, compounded ACT/{n}", "SARON, capitalizzato ACT/{0}"),
    (
        "the business days are the days the rate was published",
        "i giorni lavorativi sono quelli in cui il tasso è stato pubblicato",
    ),
    (
        "The uncollateralized overnight call rate (Bank of Japan), compounded ACT/{n}",
        "Il tasso overnight non garantito (Banca del Giappone), capitalizzato ACT/{0}",
    ),
    (
        "CORRA from {d} (Bank of Canada), compounded ACT/{n}",
        "CORRA da {0} (Banca del Canada), capitalizzato ACT/{1}",
    ),
    (
        "before it, approximate: the Bank's target rate",
        "prima, approssimato: il tasso obiettivo della Banca",
    ),
    ("not used to hedge a currency", "non si usa per coprire una valuta"),
    (
        "Approximate: the central bank's policy rate, not a market rate, compounded ACT/{n}",
        "Approssimato: il tasso ufficiale della banca centrale, non un tasso di mercato, "
        "capitalizzato "
        "ACT/{0}",
    ),
    (
        "in the pound, the euro and the dollar a policy rate was above cash by {n} % to {n} % a "
        "year",
        "in sterline, euro e dollari un tasso ufficiale è stato sopra la liquidità dallo {0} % "
        "allo {1} % "
        "l'anno",
    ),
    (
        "JST equity total return, (p[t] + d[t]) / p[t-1] - 1",
        "JST, rendimento totale delle azioni, (p[t] + d[t]) / p[t-1] - 1",
    ),
    (
        "JST government bond total return, (p[t] + coupon[t]) / p[t-1] - 1",
        "JST, rendimento totale dei titoli di Stato, (p[t] + cedola[t]) / p[t-1] - 1",
    ),
    (
        "JST bill return of the year, coupon[t] / p[t-1]",
        "JST, rendimento dei titoli a breve nell'anno, cedola[t] / p[t-1]",
    ),
    (
        "nominal, annual, local currency of the time",
        "nominale, annuale, nella valuta locale del tempo",
    ),
    (
        "Jorda, Knoll, Kuvshinov, Schularick and Taylor ({n})",
        "Jorda, Knoll, Kuvshinov, Schularick e Taylor ({0})",
    ),
    (
        "The owner's file {any}: month-end total returns of {any} ({w} in the mapping)",
        "Il tuo file {0}: rendimenti totali a fine mese di {1} ({2} nella mappatura)",
    ),
    (
        "The owner's file {any}: month-end price returns of {any} ({w} in the mapping)",
        "Il tuo file {0}: rendimenti del solo prezzo a fine mese di {1} ({2} nella mappatura)",
    ),
    ("compared with {w}", "confrontato con {0}"),
    (
        "continued by its blocks: blocks to {d}, the fund from {d}",
        "continuato con i suoi mattoni: i mattoni fino a {0}, il fondo da {1}",
    ),
    ("hedged to {any}", "coperto in {0}"),
)
"""Whole sentences: the English one with its places, and the Italian one. The first that fits
wins, so a precise one comes before a general one."""

ENGLISH: Mapping[str, str] = {
    "{w}: leg_{n}": "{0}: leg {1}",
    "leg_{n}": "leg {0}",
    "{name} (euler)": "{0} (Euler)",
    "{name} (qe_m)": "{0} (QE, corrected)",
    "{w}_return": "{0}: return",
    "{w}_worst_drawdown": "{0}: deepest fall",
    "{name}_premiums_a_year": "{0}: premiums a year",
    "{name}_payoffs_a_year": "{0}: payoffs a year",
    "{name}_spread_a_year": "{0}: bid-ask spread a year",
    "{name}_share_paid_off": "{0}: share that paid off",
    "worst_{n}y": "Worst {0} years",
    "lookback {n}": "months looked back: {0}",
    "hold {n}": "blocks held: {0}",
    "skip {n}": "latest months skipped: {0}",
    "decide_every {n}": "months between decisions: {0}",
    "estimation_months {n}": "months of estimation: {0}",
    "maximum {n}": "most in the mix: {0}",
    "target {n}": "volatility aimed at: {0}",
    "{name} | cap inf | cost {n} bp": "{0} | no cap | cost {1} bp",
    "industries_{n} | M={n} | {n} bp | {w}": "{0} industries | M={1} | {2} bp | {3}",
    "size_bm_25 | M={n} | {n} bp | {w}": "25 by size and value | M={0} | {1} bp | {2}",
    "{n} assets, fewer than min_assets {n}": "{0} assets, fewer than the minimum of {1}",
    "call_strike ({n}) must be at least put_strike ({n})": (
        "the strike of the call ({0}) must be at least that of the put ({1})"
    ),
    "confidence {n} is not beyond the threshold: only {n} of losses lie above it at that "
    "confidence, {n} above the threshold; raise the confidence or the threshold_quantile": (
        "confidence {0} is not beyond the threshold: only {1} of losses lie above it at that "
        "confidence, {2} above the threshold; raise the confidence or the threshold's quantile"
    ),
    "{name}: {any}, built from its source ({w}), not the fund's index ({any})": (
        "{0}: built from its source ({2}), not the fund's index ({3})"
    ),
    "the fund's tracking difference against its index is not modelled (15.4)": (
        "the fund's tracking difference against its index is not modelled"
    ),
    "a grid in the spot and the variance (21.1), within the {n} % interval, the paths' bias and "
    "the grid's error": (
        "a grid in the spot and the variance, within the {0} % interval, the paths' bias and the "
        "grid's error"
    ),
    "a swap moves with rates_bp only": "a swap moves with the rates only",
    "break_even_{n}": "Break-even {0}",
    "after_fees_{n}": "After fees, {0}",
    "before_fees_{n}": "Before fees, {0}",
    "no forward: {w}, and no rate and dividend_yield given": (
        "no forward: {0}, and no rate and dividend yield given"
    ),
    "another set of firms than the block japan_equity": (
        "another set of firms than the block «Japanese equities»"
    ),
}
"""English words of the phrases recorded with a code in them; the others are shown as recorded."""

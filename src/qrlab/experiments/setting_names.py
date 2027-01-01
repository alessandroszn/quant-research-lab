"""A plain name for every setting, choice and section of the analyses (design note 22.10a).

A config's keys are short and fixed (``min_train``, ``hedge_volatilities``): good in a file, poor
on a screen. This module says each one in English and Italian. It changes nothing of what a
config means: the key stays the key, and its help text stays in the kind's schema.

- :data:`NAMES` is keyed by a key, by the end of its path (``regimes.series``) where the same key
  means different things, or by ``kind:path`` for one kind only. The longest match wins.
- :data:`CHOICES` names the values a choice or a variant's selector can take, with the same rule.
- :data:`SECTIONS` puts each kind's settings in order, in a few groups.

The tests hold every schema to it: a new key without a name, a section or a choice without a
name fails.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from qrlab.data import jkp
from qrlab.experiments.dataset_names import dataset_name
from qrlab.experiments.kinds import _blocks as b
from qrlab.experiments.kinds import _economy_files as ef
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds import _swaps as sw
from qrlab.experiments.labels._economy import ALL_FACTORS, INDICATORS, LINES, REGIONS
from qrlab.experiments.schema import Field, FieldKind, KindSchema

__all__ = [
    "CHOICES",
    "CHOICE_HELP",
    "INPUTS",
    "NAMES",
    "SECTIONS",
    "SECTION_TITLES",
    "Section",
    "SettingFact",
    "all_settings",
    "choice_help",
    "choice_name",
    "find_settings",
    "input_name",
    "is_percent",
    "section_title",
    "sections",
    "selector_field",
    "setting_name",
]

Names = Mapping[str, tuple[str, str]]

NAMES: Names = {
    # --- how files are written
    "returns_format": ("How the returns file is written", "Com'è scritto il file dei rendimenti"),
    "csv_format": ("How the CSV files are written", "Come sono scritti i file CSV"),
    "date_column": ("Column of the dates", "Colonna delle date"),
    "date_format": ("Format of the dates", "Formato delle date"),
    "delimiter": ("Separator between fields", "Separatore tra i campi"),
    "decimal_separator": ("Decimal mark", "Segno decimale"),
    "returns_price_type": ("What the returns include", "Cosa comprendono i rendimenti"),
    "position_returns_price_type": (
        "What the positions' returns include",
        "Cosa comprendono i rendimenti delle posizioni",
    ),
    "position_returns_currency": (
        "Currency of the positions' returns",
        "Valuta dei rendimenti delle posizioni",
    ),
    "transactions_format": ("How transactions are written", "Come sono scritte le operazioni"),
    "periods_per_year": ("Returns in a year", "Rendimenti in un anno"),
    "frequency": ("Frequency of the returns", "Frequenza dei rendimenti"),
    "return_frequency": ("Returns shown", "Rendimenti mostrati"),
    "column": ("Column in the file", "Colonna nel file"),
    "name_en": ("Name in English", "Nome in inglese"),
    "name_it": ("Name in Italian", "Nome in italiano"),
    "name": ("Name", "Nome"),
    "asset_class": ("Asset class", "Classe di attivo"),
    "own_series": ("My own series", "Le mie serie"),
    "own_series.returns": ("What the prices include", "Cosa comprendono i prezzi"),
    "hedged_to": ("Hedged to", "Coperto in"),
    "against": ("Blocks it is mapped to", "Mattoni a cui è mappato"),
    "prices": ("Returns from my price files", "Rendimenti dai miei file di prezzi"),
    "repeated_prices": ("Prices equal to the day before", "Prezzi uguali al giorno prima"),
    "before": ("Before its first month", "Prima del suo primo mese"),
    "ter": ("Fund's yearly cost (TER)", "Costo annuo del fondo (TER)"),
    # --- portfolio
    "blocks": ("Building blocks", "Mattoni"),
    "block": ("Building block", "Mattone"),
    "weights": ("Weights", "Pesi"),
    "weight": ("Weight", "Peso"),
    "initial_weights": ("Starting weights", "Pesi di partenza"),
    "target_weights": ("Target weights", "Pesi obiettivo"),
    "equity_weight": ("Share of equities", "Quota di azioni"),
    "candidates": ("Portfolios to compare", "Portafogli da confrontare"),
    "assets": ("Assets", "Attivi"),
    "asset": ("Asset", "Attivo"),
    "currency": ("Currency", "Valuta"),
    "euro_before_1999": ("Euro history before 1999", "Storia in euro prima del 1999"),
    "base_currency": ("Currency of the report", "Valuta del report"),
    "initial_value": ("Starting amount", "Capitale iniziale"),
    "initial_wealth": ("Starting amount", "Capitale iniziale"),
    "value": ("Value", "Valore"),
    "as_of": ("Holdings as of", "Posizioni al"),
    "real": ("After inflation", "Al netto dell'inflazione"),
    # --- strategy
    # --- the backtest lab (22.10b)
    "strategies.rule": ("Rule", "Regola"),
    "backtest_lab:strategies.weights": ("The mix", "Il mix"),
    "backtest_lab:strategies.policy": (
        "When it trades, if not like the others",
        "Quando opera, se non come le altre",
    ),
    "strategies.target": ("Volatility to aim at", "Volatilità a cui puntare"),
    "strategies.maximum": ("Most of the portfolio in the mix", "Massimo del portafoglio nel mix"),
    "strategies.defensive": ("What to hold when out", "Cosa tenere quando si esce"),
    "strategies.signal": ("How the trend is read", "Come si legge la tendenza"),
    "strategies.blocks": ("Blocks to choose among", "Mattoni tra cui scegliere"),
    "backtest_lab:strategies.lookback": ("Months looked back", "Mesi guardati indietro"),
    "strategies.skip": ("Latest months to skip", "Ultimi mesi da saltare"),
    "strategies.hold": ("How many to hold", "Quanti tenerne"),
    "strategies.budgets": ("Share of the risk of each", "Quota di rischio di ognuno"),
    "shrinkage": ("Pull past means together", "Avvicina tra loro le medie passate"),
    "decide_every": ("Decide every", "Decidi ogni"),
    "relative": ("Distance as a share of each target", "Scostamento come quota dell'obiettivo"),
    "by_block": ("A different cost for some blocks", "Un costo diverso per alcuni mattoni"),
    "benchmark.policy": ("When the benchmark trades", "Quando opera il benchmark"),
    "backtest_lab:risk_free": (
        "Block used as risk-free rate",
        "Mattone usato come tasso privo di rischio",
    ),
    "estimation": ("How the rules estimate risk", "Come le regole stimano il rischio"),
    "estimation.window": ("Past months used", "Mesi passati usati"),
    "estimation.months": ("Months in the window", "Mesi della finestra"),
    "limits": ("Limits on the chosen weights", "Limiti ai pesi scelti"),
    "limits.max_weight": ("Most in one block", "Massimo in un mattone"),
    "trading": ("Limits on each trade", "Limiti a ogni operazione"),
    "max_turnover": ("Most traded at once", "Massimo scambiato in una volta"),
    "min_trade": ("Ignore moves smaller than", "Ignora i movimenti sotto"),
    "fees": ("Yearly cost of holding", "Costo annuo di detenzione"),
    "fees.by_block": ("Yearly fee of each block", "Costo annuo di ogni mattone"),
    "fees.cash": ("Kept by the account on cash", "Trattenuto dal conto sulla liquidità"),
    "backtest_lab:plan": ("Monthly saving or withdrawal", "Versamento o prelievo mensile"),
    "backtest_lab:plan.flow": ("Amount each month", "Somma ogni mese"),
    "validation": ("How far to trust it", "Quanto fidarsi"),
    "subperiods": ("Parts to split the period into", "Parti in cui dividere il periodo"),
    "vary_by": ("Multiply each number by", "Moltiplica ogni numero per"),
    "earlier_trials": ("Other settings you tried before", "Altre impostazioni già provate"),
    "backtest_lab:grid": ("Try every combination", "Prova tutte le combinazioni"),
    "grid.strategy": ("Strategy to vary", "Strategia da variare"),
    "grid.lookback": ("Months looked back, to try", "Mesi guardati indietro, da provare"),
    "grid.skip": ("Months to skip, to try", "Mesi da saltare, da provare"),
    "grid.hold": ("How many to hold, to try", "Quanti tenerne, da provare"),
    "grid.target": ("Volatilities to aim at, to try", "Volatilità a cui puntare, da provare"),
    "grid.maximum": ("Most in the mix, to try", "Massimo nel mix, da provare"),
    "grid.shrinkage": ("Pull of the means, to try", "Avvicinamento delle medie, da provare"),
    "grid.decide_every": ("Months between decisions, to try", "Mesi tra decisioni, da provare"),
    "grid.estimation_months": ("Months of estimation, to try", "Mesi di stima, da provare"),
    "choose_until": ("Choose the best up to", "Scegli la migliore fino al"),
    "strategy": ("Strategy", "Strategia"),
    "strategy.name": ("Rule", "Regola"),
    "strategy.asset": ("Asset to hold when it rises", "Attivo da tenere quando sale"),
    "strategy.assets": ("Assets to choose among", "Attivi tra cui scegliere"),
    "strategy.cash": ("What to hold otherwise", "Cosa tenere altrimenti"),
    "lookback": ("Past periods the signal looks at", "Periodi passati guardati dal segnale"),
    "min_train": ("Periods before the first decision", "Periodi prima della prima decisione"),
    "refit_every": ("Estimate again every", "Stima di nuovo ogni"),
    "step": ("Estimate again every", "Stima di nuovo ogni"),
    "max_weight": ("Highest weight of one asset", "Peso massimo di un attivo"),
    "execution_lag": ("Delay between signal and trade", "Ritardo tra segnale e operazione"),
    # --- rebalancing
    "policy": ("Rebalancing", "Ribilanciamento"),
    "policy.type": ("When to trade", "Quando operare"),
    "policies": ("Rebalancing rules to compare", "Regole di ribilanciamento da confrontare"),
    "reference": ("Rule the others are compared with", "Regola di confronto"),
    # --- the explain lab (22.19)
    "economy:series": ("What to look at", "Cosa guardare"),
    "economy:series.indicator": ("Series", "Serie"),
    "economy:series.lines": ("Countries or parts", "Paesi o parti"),
    "economy:weights": ("Portfolio whose falls to mark", "Portafoglio di cui segnare le cadute"),
    "economy:falls": ("Worst falls to mark", "Cadute peggiori da segnare"),
    "factor_premia:areas": ("Countries and regions", "Paesi e regioni"),
    "factor_premia:factors": ("Factors", "Fattori"),
    "correction": ("Correction for how many are tried", "Correzione per quanti se ne provano"),
    "factor_premia:split": ("Compare before and from", "Confronta prima e da"),
    "explain_lab:reference": ("Compared with", "Confrontati con"),
    "explain_lab:risk_free": ("Cash the returns are above", "Liquidità di riferimento"),
    "explain_lab:factors": ("What do they depend on?", "Da cosa dipendono?"),
    "factors.shares": ("Share factors", "Fattori azionari"),
    "factors.region": ("Markets of the share factors", "Mercati dei fattori azionari"),
    "factors.blocks": ("Factors from blocks", "Fattori costruiti dai mattoni"),
    "factors.window": ("Moving windows, in months", "Finestre mobili, in mesi"),
    "attribution": ("Why did they do better or worse?", "Perché sono andati meglio o peggio?"),
    "attribution.classes": ("Groups of your own", "Gruppi scelti da te"),
    "difference": ("Is the difference luck?", "La differenza è fortuna?"),
    "explain_portfolio:base_currency": ("Currency of the analysis", "Valuta dell'analisi"),
    "explain_portfolio:reference": ("Compared with", "Confrontato con"),
    "reference.rebalancing": ("Back to its weights", "Torna ai suoi pesi"),
    "reference.changes": ("New weights from a date", "Pesi nuovi da una data"),
    "reference.changes.from": ("From", "Dal"),
    "explain_portfolio:risk_free": ("Cash the returns are above", "Liquidità di riferimento"),
    "explain_portfolio:factors": ("What does it depend on?", "Da cosa dipende?"),
    "explain_portfolio:attribution": (
        "Why did it do better or worse?",
        "Perché è andato meglio o peggio?",
    ),
    "every": ("Rebalance every", "Ribilancia ogni"),
    "band": ("Distance from target that triggers a trade", "Scostamento che fa scattare l'ordine"),
    "band_to": ("With a band, trade back to", "Con una banda, torna"),
    "to": ("Trade back to", "Torna"),
    "rebalance_every": ("Rebalance every", "Ribilancia ogni"),
    "rebalance_band": ("Or when a weight drifts by", "O quando un peso si scosta di"),
    # --- costs and taxes
    "costs": ("Trading costs", "Costi di negoziazione"),
    "explain_lab:costs": ("Yearly cost of each portfolio", "Costo annuo di ogni portafoglio"),
    "proportional": ("Cost on each amount traded", "Costo su ogni importo scambiato"),
    "fixed": ("Fixed cost of each trade", "Costo fisso di ogni operazione"),
    "costs_bp": ("Trading costs to try", "Costi di negoziazione da provare"),
    "cost_scenarios": ("Cost scenarios", "Scenari di costo"),
    "annual_cost": ("Fund costs a year", "Costi dei fondi all'anno"),
    "capital_gains_tax": ("Tax on capital gains", "Tassa sulle plusvalenze"),
    "tax_rate": ("Tax on capital gains", "Tassa sulle plusvalenze"),
    "wealth_tax": ("Stamp duty a year", "Imposta di bollo all'anno"),
    "income_tax_rate": ("Tax on income", "Tassa sui redditi"),
    "taxable_yield": ("Taxable income a year", "Reddito tassabile all'anno"),
    "losses": ("Use of past losses", "Uso delle minusvalenze"),
    "losses.fund_assets": ("Assets that are funds", "Attivi che sono fondi"),
    "fund_assets": ("Assets that are funds", "Attivi che sono fondi"),
    "carry_years": ("Years a loss lasts", "Anni di durata di una minusvalenza"),
    "tax": ("Tax position", "Posizione fiscale"),
    "tax.country": ("Country", "Paese"),
    "tax.regime": ("Regime", "Regime"),
    "tax.losses": ("Losses", "Minusvalenze"),
    "custody": ("Where each account is held", "Dove è detenuto ogni conto"),
    "custody.where": ("Where it is held", "Dove è detenuto"),
    "custody.cash": ("It is also a current account", "È anche un conto corrente"),
    "cash.bank": ("Bank", "Banca"),
    "foreign_wealth_tax": ("Wealth tax paid abroad", "Patrimoniale pagata all'estero"),
    "share": ("Investor's share", "Quota dell'investitore"),
    "statements": ("Statements are sent every", "Estratti conto inviati ogni"),
    "reported_income": ("Reported income", "Reddito dichiarato"),
    "net_income": ("Net income by year", "Reddito netto per anno"),
    "marginal_rate": ("Highest income-tax rate", "Aliquota marginale sul reddito"),
    "debt_financed": ("Bought with borrowed money", "Comprati a debito"),
    "gains_rate": ("Tax on gains", "Tassa sulle plusvalenze"),
    "income_rate": ("Tax on income", "Tassa sui redditi"),
    "gains_allowance": ("Tax-free gains a year", "Plusvalenze esenti all'anno"),
    "exempt_after_months": ("Gains are exempt after", "Plusvalenze esenti dopo"),
    "loss_carry_years": ("Years a loss lasts", "Anni di durata di una minusvalenza"),
    "wealth_tax_rate": ("Wealth tax", "Imposta patrimoniale"),
    "cost_basis": ("Units sold first", "Quote vendute per prime"),
    "lots": ("Lots of each sale", "Lotti di ogni vendita"),
    "public_share": ("Share of government bonds", "Quota di titoli di Stato"),
    "description": ("What the rules are", "Cosa dicono le regole"),
    # --- saving and withdrawals
    "plan": ("Money, costs and horizon", "Denaro, costi e orizzonte"),
    "history_lab:plan": ("Saving and withdrawals", "Versamenti e prelievi"),
    "projection.cash": ("Cash", "Liquidità"),
    "flows": ("Saving and withdrawals", "Versamenti e prelievi"),
    "flow": ("Amount each period", "Importo a ogni periodo"),
    "flows.kind": ("Direction", "Direzione"),
    "flows.amount": ("Amount", "Importo"),
    "amount": ("Amount", "Importo"),
    "first": ("From period", "Dal periodo"),
    "last": ("To period", "Al periodo"),
    "indexed": ("Grows with inflation", "Cresce con l'inflazione"),
    "flow_timing": ("Money moves at", "Il denaro si muove"),
    "goal_real": ("Goal, in today's money", "Obiettivo, a prezzi di oggi"),
    "cohort_years": ("Also from every start, for", "Anche da ogni partenza, per"),
    "early_periods": ("First periods watched for running out", "Primi periodi controllati"),
    "horizon_years": ("Horizon", "Orizzonte"),
    "horizon_months": ("Length of each path", "Durata di ogni percorso"),
    "periods": ("Length of the projection", "Durata della proiezione"),
    "horizon_periods": ("Time the move takes", "Durata del movimento"),
    # --- period
    "start": ("From", "Dal"),
    "end": ("To", "Al"),
    "future_lab:start": ("First day of the projection", "Primo giorno della proiezione"),
    "projection:start": ("First day of the projection", "Primo giorno della proiezione"),
    "window_start": ("History from", "Storia dal"),
    "window_end": ("History to", "Storia al"),
    "horizons": ("Holding periods to report", "Durate da riportare"),
    "episodes": ("Episodes to report", "Episodi da riportare"),
    "datasets": ("Sets of portfolios to study", "Insiemi di portafogli da studiare"),
    # --- assumptions and simulation
    "assumptions": ("What the future is assumed to be like", "Come si assume che sia il futuro"),
    "assumptions.method": ("Where the assumptions come from", "Da dove vengono le ipotesi"),
    "projection": ("Projection of the portfolio", "Proiezione del portafoglio"),
    "engine": ("Shape of the returns", "Forma dei rendimenti"),
    "engine.name": ("Distribution", "Distribuzione"),
    "dof": ("Fatness of the tails (degrees of freedom)", "Spessore delle code (gradi di libertà)"),
    "mean": ("Average return", "Rendimento medio"),
    "garch.mean": ("Average return", "Rendimento medio"),
    "means": ("Average return a year", "Rendimento medio all'anno"),
    "volatilities": ("Volatility a year", "Volatilità all'anno"),
    "volatility": ("Volatility", "Volatilità"),
    "correlation": ("Correlations", "Correlazioni"),
    "correlations": ("Correlations", "Correlazioni"),
    "inflation": ("Inflation a year", "Inflazione all'anno"),
    "family": ("How blocks fall together", "Come i mattoni cadono insieme"),
    "families": ("Copulas to fit", "Copule da stimare"),
    "copula": ("How assets fall together (copulas)", "Come gli attivi cadono insieme (copule)"),
    "margins": ("What is ranked", "Cosa si ordina"),
    "tail_quantile": ("Level of a joint crash", "Livello di un crollo congiunto"),
    "block_length": ("Length of the resampled blocks", "Lunghezza dei blocchi ricampionati"),
    "mean_block_length": (
        "Average length of the resampled blocks",
        "Lunghezza media dei blocchi ricampionati",
    ),
    "paths": ("Simulated futures", "Futuri simulati"),
    "option_pricing:paths": ("Simulated paths", "Percorsi simulati"),
    "vol_surface:paths": ("Simulated paths", "Percorsi simulati"),
    "hedging_lab:paths": ("Simulated paths", "Percorsi simulati"),
    "n_paths": ("Simulated paths", "Percorsi simulati"),
    "percentiles": ("Percentiles to report", "Percentili da riportare"),
    "seed": ("Seed of the random numbers", "Seme dei numeri casuali"),
    "sensitivity": ("Change one assumption at a time", "Cambia un'ipotesi alla volta"),
    "window": ("Returns used", "Rendimenti usati"),
    "volatility.window": ("Months of past volatility", "Mesi di volatilità passata"),
    "study_protection:window": ("Months of past volatility", "Mesi di volatilità passata"),
    "window_years": ("Years each forecast learns from", "Anni da cui impara ogni previsione"),
    "expanding": ("Growing window", "Finestra che cresce"),
    "estimation_uncertainty": ("Count the estimate's error", "Conta l'errore della stima"),
    "model_check_panel:countries": ("Countries", "Paesi"),
    "model_check_panel:compare": ("The one test", "L'unico test"),
    "model_check_panel:compare.method": ("Method put to the test", "Metodo messo alla prova"),
    "model_check_panel:compare.against": ("Compared with", "Confrontato con"),
    "model_check_panel:compare.horizon_years": ("Horizon of the test", "Orizzonte del test"),
    "model_check_panel:compare.band": ("Band of the test", "Banda del test"),
    "horizons_years": ("Horizons to check", "Orizzonti da verificare"),
    "origin_every": ("A new forecast every", "Una nuova previsione ogni"),
    "bands": ("Bands to check", "Bande da verificare"),
    "methods": ("Methods", "Metodi"),
    "method": ("Method", "Metodo"),
    # --- covariance, construction, optimiser
    "covariance": ("How risk is estimated", "Come si stima il rischio"),
    "covariance.estimator": ("Estimate", "Stima"),
    "decay": ("Weight of older returns", "Peso dei rendimenti più vecchi"),
    "demean": ("Take the average out first", "Togli prima la media"),
    "bounds": ("Limits on each weight", "Limiti di ogni peso"),
    "constraints.bounds": ("Limits by block", "Limiti per mattone"),
    "min": ("Lowest", "Minimo"),
    "max": ("Highest", "Massimo"),
    "constraints": ("Limits", "Limiti"),
    "classes": ("Limits by asset class", "Limiti per classe di attivo"),
    "groups": ("Limits by group", "Limiti per gruppo"),
    "range": ("Lowest and highest weight", "Peso minimo e massimo"),
    "expected": ("Expected returns", "Rendimenti attesi"),
    "expected.source": ("Where they come from", "Da dove vengono"),
    "expected.returns": ("Expected return a year", "Rendimento atteso all'anno"),
    "expected.market": ("Market weights", "Pesi di mercato"),
    "expected.tau": (
        "Uncertainty of the market's returns (tau)",
        "Incertezza dei rendimenti del mercato (tau)",
    ),
    "expected.views": ("Your views", "Le tue opinioni"),
    "expected.views.long": ("Block", "Mattone"),
    "expected.views.short": ("Beats this block", "Batte questo mattone"),
    "expected.views.excess": ("How much a year", "Quanto all'anno"),
    "risk_budgets": ("Share of the risk per block", "Quota del rischio per mattone"),
    "turnover": ("Limit on the trades", "Limite agli scambi"),
    "turnover.from": ("Today's weights", "Pesi di oggi"),
    "turnover.most": ("Largest sum of all trades", "Somma massima di tutti gli scambi"),
    "risk_free": ("Risk-free rate", "Tasso privo di rischio"),
    "risk_free_per_period": ("Risk-free return each period", "Rendimento privo di rischio"),
    "risk_aversion": ("Aversion to risk", "Avversione al rischio"),
    "frontier_points": ("Points on the frontier", "Punti della frontiera"),
    "stability": ("Stability of the weights", "Stabilità dei pesi"),
    "resamples": ("Resamples", "Ricampionamenti"),
    "es_confidence": ("Confidence of the expected shortfall", "Confidenza dell'expected shortfall"),
    # --- risk
    "risk": ("Risk and stress tests", "Rischio e stress test"),
    "confidence": ("Confidence", "Confidenza"),
    "filtered": ("Filtered historical simulation", "Simulazione storica filtrata"),
    "warmup": ("Periods to start the filter", "Periodi per avviare il filtro"),
    "backtest": ("Check of the VaR on the past", "Verifica del VaR sul passato"),
    "backtest.model": ("VaR model", "Modello del VaR"),
    "expected_shortfall": ("Check the expected shortfall too", "Verifica l'expected shortfall"),
    "draws": ("Simulated histories", "Storie simulate"),
    "significance": ("Significance of the tests", "Significatività dei test"),
    "evt": ("Extreme losses (EVT)", "Perdite estreme (EVT)"),
    "threshold_quantile": ("A loss is extreme beyond", "Una perdita è estrema oltre"),
    "min_exceedances": ("Fewest extreme losses accepted", "Minimo di perdite estreme"),
    "garch": ("Volatility that changes (GARCH)", "Volatilità che cambia (GARCH)"),
    "garch.model": ("Model", "Modello"),
    "distribution": ("Shape of the shocks", "Forma degli shock"),
    "diagnostic_lags": ("Lags of the checks", "Ritardi delle verifiche"),
    "dcc": ("Correlations that change too", "Anche correlazioni che cambiano"),
    "regimes": ("Calm and turbulent periods", "Periodi calmi e turbolenti"),
    "regimes.regimes": ("Number of regimes", "Numero di regimi"),
    "assumptions.regimes": ("Number of regimes", "Numero di regimi"),
    "methods.regimes": ("Number of regimes", "Numero di regimi"),
    "series": ("What changes regime", "Cosa cambia regime"),
    "starts": ("Random starts of the fit", "Partenze casuali della stima"),
    # --- shocks
    "shocks": ("Shocks", "Shock"),
    "shocks.blocks": ("Returns of single blocks", "Rendimenti di singoli mattoni"),
    "shocks.inflation": ("Inflation in the year", "Inflazione nell'anno"),
    "equity": ("Equities", "Azioni"),
    "rates_bp": ("Interest rates", "Tassi d'interesse"),
    "currencies": ("Currencies", "Valute"),
    "propagate": ("Spread it to the other blocks", "Propaga agli altri mattoni"),
    "history": ("Window of history", "Finestra di storia"),
    "reverse": ("Which move would cause a loss", "Quale mossa causerebbe una perdita"),
    "reverse.losses": ("Losses to explain", "Perdite da spiegare"),
    # --- margin account (22.7)
    "financing": ("Margin account: shorts and leverage", "Conto con margine: scoperto e leva"),
    "financing.cash": ("The cash earns or pays", "La liquidità riceve o paga"),
    "credit_spread": (
        "Less, on positive cash, a year",
        "In meno, sulla liquidità positiva, all'anno",
    ),
    "debit_spread": ("More, on a loan, a year", "In più, su un prestito, all'anno"),
    "initial_margin": ("Initial margin", "Margine iniziale"),
    "maintenance_margin": ("Maintenance margin", "Margine di mantenimento"),
    "borrow_fee": ("Borrowing fee of shorts", "Costo del prestito titoli"),
    "borrow_fee.rate": ("Fee a year, every short", "Costo all'anno, ogni posizione corta"),
    "borrow_fee.by_block": (
        "A different fee for some blocks",
        "Un costo diverso per alcuni mattoni",
    ),
    "borrow_fee.sensitivity": (
        "Fees also shown multiplied by",
        "Costi mostrati anche moltiplicati per",
    ),
    # --- currency hedging and swaps (22.8)
    "hedging": ("Currency hedging with forwards", "Copertura del cambio con forward"),
    "hedging.blocks": ("Blocks hedged", "Mattoni coperti"),
    "hedging.ratio": ("Share of the value hedged", "Quota del valore coperta"),
    "hedging.cost": ("Cost of the forwards, a year", "Costo dei forward, all'anno"),
    "swaps": ("Interest-rate swaps", "Swap su tassi d'interesse"),
    "swaps.name": ("Name of the swap", "Nome dello swap"),
    "swaps.curve": ("Zero curve it is valued on", "Curva a zero su cui è valutato"),
    "swaps.as_of": ("Day of the curve", "Giorno della curva"),
    "swaps.maturity": ("Maturity, in years", "Scadenza, in anni"),
    "swaps.side": ("Pays or receives the fixed rate", "Paga o riceve il tasso fisso"),
    "swaps.notional": ("Notional, a share of the value", "Nozionale, quota del valore"),
    "swaps.fixed_rate": ("Fixed rate a year", "Tasso fisso all'anno"),
    "swaps.payments_per_year": ("Fixed payments a year", "Pagamenti fissi all'anno"),
    "swaps.candidates": ("Candidates that hold it", "Candidati che lo detengono"),
    # --- protection
    "protection": ("Protection with options", "Protezione con opzioni"),
    "protection.strategy": ("Kind of protection", "Tipo di protezione"),
    "put_strike": ("Put strike, on today's value", "Strike della put, sul valore di oggi"),
    "call_strike": ("Call strike, on today's value", "Strike della call, sul valore di oggi"),
    "put_strikes": ("Put strikes to try", "Strike della put da provare"),
    "call_strikes": ("Call strikes to try", "Strike della call da provare"),
    "roll_every": ("Renew every", "Rinnova ogni"),
    "rolls": ("Renewals to try", "Rinnovi da provare"),
    "volatility.rule": ("How it is set", "Come si fissa"),
    "volatility.value": ("Volatility a year", "Volatilità all'anno"),
    "ratio": ("Price of options over past volatility", "Prezzo delle opzioni sulla volatilità"),
    "ratios": ("Price ratios to try", "Rapporti di prezzo da provare"),
    "skew": ("Slope of the smile", "Pendenza dello smile"),
    "skews": ("Slopes to try", "Pendenze da provare"),
    "spread_points": ("Bid-ask spread", "Spread denaro-lettera"),
    "spreads": ("Spreads to try", "Spread da provare"),
    "protection.rate": ("Rate of the options", "Tasso delle opzioni"),
    "rate.source": ("Where it comes from", "Da dove viene"),
    "rate.value": ("Rate a year", "Tasso all'anno"),
    "break_even": ("Price at which the put costs nothing", "Prezzo a cui la put non costa nulla"),
    "low": ("Lowest", "Minimo"),
    "high": ("Highest", "Massimo"),
    "tolerance": ("Precision", "Precisione"),
    "grid": ("Grid", "Griglia"),
    # --- options
    "model": ("Model", "Modello"),
    "underlying": ("Name of the underlying", "Nome del sottostante"),
    "position.underlying": ("Units of the underlying", "Unità del sottostante"),
    "valuation_date": ("Today", "Oggi"),
    "spot": ("Price of the underlying", "Prezzo del sottostante"),
    "day_count": ("How days are counted", "Come si contano i giorni"),
    "rates": ("Interest rates", "Tassi d'interesse"),
    "rates.type": ("Shape", "Forma"),
    "dividends.rate": ("Dividend yield a year", "Rendimento da dividendi all'anno"),
    "rates.rates": ("Rate at each maturity", "Tasso a ogni scadenza"),
    "maturities": ("Maturities", "Scadenze"),
    "below_first": ("Before the first maturity", "Prima della prima scadenza"),
    "rate": ("Interest rate a year", "Tasso d'interesse all'anno"),
    "dividends": ("Dividends", "Dividendi"),
    "dividends.type": ("How they are given", "Come si indicano"),
    "dividend_yield": ("Dividend yield a year", "Rendimento da dividendi all'anno"),
    "payments": ("Payments", "Pagamenti"),
    "date": ("Date", "Data"),
    "ex_date": ("Ex-date", "Data di stacco"),
    "per_unit": ("Amount per unit", "Importo per quota"),
    "contracts": ("Options", "Opzioni"),
    "contract": ("Option to hedge", "Opzione da coprire"),
    "type": ("Type", "Tipo"),
    "strike": ("Strike", "Strike"),
    "payoff.strike": ("Strike is", "Lo strike è"),
    # --- the options lab (22.10c)
    "options_lab:legs": ("Your options", "Le tue opzioni"),
    "options_lab:legs.side": ("Buy or sell", "Compri o vendi"),
    "options_lab:legs.quantity": ("How many", "Quante"),
    "options_lab:legs.type": ("Call or put", "Call o put"),
    "options_lab:legs.strike.value": ("Strike", "Strike"),
    "options_lab:legs.strike.as": ("Strike given as", "Strike indicato come"),
    "options_lab:legs.expiry.as": ("Expiry given as", "Scadenza indicata come"),
    "options_lab:legs.expiry.days": ("Days to expiry", "Giorni alla scadenza"),
    "options_lab:legs.expiry.date": ("Expiry", "Scadenza"),
    "options_lab:legs.volatility": ("Its own volatility", "Volatilità sua"),
    "options_lab:legs.volatility.as": ("Volatility given as", "Volatilità indicata come"),
    "options_lab:legs.volatility.value": ("Its own volatility", "Volatilità sua"),
    "options_lab:model.name": ("Model", "Modello"),
    "options_lab:method": ("How options are valued", "Come si valutano le opzioni"),
    "options_lab:method.name": ("Method", "Metodo"),
    "contract_size": ("Units behind one option", "Unità dietro un'opzione"),
    "units_held": ("Units of the underlying held", "Unità del sottostante possedute"),
    "fee": ("Fee for each option", "Commissione per ogni opzione"),
    "what_if": ("What if", "E se"),
    "spot_moves": ("Moves of the price", "Movimenti del prezzo"),
    "volatility_moves": ("Moves of the volatility", "Movimenti della volatilità"),
    "dates": ("Days to look at", "Giorni da guardare"),
    "chart_range": ("Width of the charts", "Ampiezza dei grafici"),
    "options_lab:simulation": ("Check on random paths", "Verifica su percorsi casuali"),
    "options_lab:paths": ("Simulated paths", "Percorsi simulati"),
    "expiry": ("Expiry", "Scadenza"),
    "style": ("Exercise", "Esercizio"),
    "market_price": ("Market price", "Prezzo di mercato"),
    "payoff": ("Payoff", "Payoff"),
    "payoff.kind": ("Kind", "Tipo"),
    "pays": ("It pays", "Paga"),
    "average": ("Average", "Media"),
    "fixings": ("Number of fixings", "Numero di fixing"),
    "monitoring": ("How often it is watched", "Quante volte si osserva"),
    "extreme": ("Highest or lowest so far", "Massimo o minimo finora"),
    "underlying_type": ("Option underneath", "Opzione sottostante"),
    "underlying_strike": ("Its strike", "Il suo strike"),
    "underlying_expiry": ("Its expiry", "La sua scadenza"),
    "barrier": ("Barrier", "Barriera"),
    "level": ("Level", "Livello"),
    "lower": ("Lower level", "Livello basso"),
    "upper": ("Upper level", "Livello alto"),
    "watched_until": ("It counts until", "Conta fino al"),
    "watched_from": ("It counts from", "Conta dal"),
    "at_start": ("If the price is already beyond it", "Se il prezzo è già oltre"),
    "rebate": ("Paid if it is knocked out", "Importo se si estingue"),
    "steps": ("Steps", "Passi"),
    "monte_carlo": ("Monte Carlo", "Monte Carlo"),
    "generator": ("Random numbers", "Numeri casuali"),
    "replications": ("Repetitions", "Ripetizioni"),
    "antithetic": ("Mirrored paths", "Percorsi speculari"),
    "control_variate": ("Control variate", "Variabile di controllo"),
    "scheme": ("Simulation scheme", "Schema di simulazione"),
    "spot_steps": ("Steps in price", "Passi nel prezzo"),
    "time_steps": ("Steps in time", "Passi nel tempo"),
    "variance_steps": ("Steps in variance", "Passi nella varianza"),
    "grid.scheme": ("Time-stepping scheme", "Schema di avanzamento nel tempo"),
    "monte_carlo.american": ("American exercise", "Esercizio americano"),
    "exercise_dates": ("Exercise dates", "Date di esercizio"),
    "outer_paths": ("Outer paths", "Percorsi esterni"),
    "inner_paths": ("Inner paths", "Percorsi interni"),
    "position": ("Position", "Posizione"),
    "legs": ("Number of each option", "Quantità di ogni opzione"),
    "heston": ("Heston's parameters", "Parametri di Heston"),
    "jumps": ("Jumps in the price", "Salti del prezzo"),
    "intensity": ("Jumps a year", "Salti all'anno"),
    "jumps.average": ("Average jump", "Salto medio"),
    "jumps.volatility": ("Spread of the jumps", "Dispersione dei salti"),
    "vol_surface:heston": ("Heston fitted to the quotes", "Heston tarato sulle quotazioni"),
    "stochastic_local": (
        "Between local volatility and Heston",
        "Tra volatilità locale e Heston",
    ),
    "mixing": ("Mixing weights", "Pesi del miscuglio"),
    "particles": ("Paths that find the leverage", "Percorsi che trovano la leva"),
    "steps_per_year": ("Time steps a year", "Passi temporali all'anno"),
    "steps_between_expiries": (
        "Fewest steps between expiries",
        "Passi minimi tra le scadenze",
    ),
    "largest_error": (
        "Largest error allowed (volatility points)",
        "Errore massimo ammesso (punti di volatilità)",
    ),
    "v0": ("Variance today", "Varianza di oggi"),
    "kappa": ("Speed of return to the average", "Velocità di ritorno alla media"),
    "theta": ("Long-run variance", "Varianza di lungo periodo"),
    "sigma": ("Volatility of the variance", "Volatilità della varianza"),
    "rho": ("Correlation of price and variance", "Correlazione tra prezzo e varianza"),
    "quotes.rho": ("Slope of the smile (rho)", "Pendenza dello smile (rho)"),
    "redraws": ("Quotes drawn again", "Quotazioni riestratte"),
    "local_volatility": ("Local volatility", "Volatilità locale"),
    "fit": ("Curve fitted", "Curva adattata"),
    "quotes": ("Quotes", "Quotazioni"),
    "quotes.source": ("Where they come from", "Da dove vengono"),
    "expiries": ("Expiries", "Scadenze"),
    "moneyness": ("Distance of the strikes", "Distanza degli strike"),
    "atm_volatility": ("At-the-money volatility", "Volatilità at-the-money"),
    "eta": ("Curvature (eta)", "Curvatura (eta)"),
    "gamma": ("Decay with time (gamma)", "Calo col tempo (gamma)"),
    "noise": ("Noise of the quotes", "Rumore delle quotazioni"),
    "spread": ("Bid-ask spread", "Spread denaro-lettera"),
    # --- hedging
    "hedging_lab:position": ("You sell or buy the option", "Vendi o compri l'opzione"),
    "implied_volatility": ("Volatility in the price", "Volatilità nel prezzo"),
    "compare": ("Other ways to hedge", "Altri modi di coprire"),
    "leland": ("Leland's volatility", "Volatilità di Leland"),
    "risk_aversions": ("Bands by risk aversion", "Bande per avversione al rischio"),
    "fixed_bands": ("Bands of fixed width", "Bande di larghezza fissa"),
    "heston_deltas": ("Heston's deltas", "Delta di Heston"),
    "bands_around": ("Bands drawn around", "Bande attorno a"),
    "second_option": ("A second option", "Una seconda opzione"),
    "max_units": ("Most units held", "Unità massime tenute"),
    "hedge_volatilities": ("Volatilities used to hedge", "Volatilità usate per coprire"),
    "days_per_year": ("Trading days in a year", "Giorni di borsa in un anno"),
    "proportional_cost": ("Cost of each trade", "Costo di ogni operazione"),
    "world": ("How the price really moves", "Come si muove davvero il prezzo"),
    "world.model": ("Model", "Modello"),
    "drift": ("Average return a year", "Rendimento medio all'anno"),
    # --- portfolio report
    "title": ("Title", "Titolo"),
    "language": ("Language", "Lingua"),
    "generated_at": ("Date and time printed", "Data e ora stampate"),
    "max_price_age_days": ("Oldest price accepted", "Prezzo più vecchio accettato"),
    "max_price_gap_days": ("Longest hole in the prices", "Buco più lungo nei prezzi"),
    "fx_max_age_days": ("Oldest exchange rate accepted", "Cambio più vecchio accettato"),
    "lookthrough_treatment": ("How funds' holdings are weighted", "Come si pesano le posizioni"),
    "holdings": ("Funds with a holdings file", "Fondi con il file delle posizioni"),
    "weight_basis": ("How its weights are stated", "Come sono espressi i pesi"),
    "describes": ("Whose holdings they are", "Di chi sono le partecipazioni"),
    "sector_taxonomy": ("Sectors named by", "Classificazione dei settori"),
    "tracking": ("Funds compared with their index", "Fondi confrontati con l'indice"),
    "index_hedged_to": ("Index hedged to", "Indice coperto in"),
    "distributions": ("Dividends paid by funds", "Dividendi pagati dai fondi"),
    "benchmark": ("Benchmark", "Benchmark"),
    "benchmark.source": ("Where its components come from", "Da dove vengono i componenti"),
    "benchmark.rebalancing": ("Back to its weights", "Torna ai suoi pesi"),
    "benchmark.changes": ("New weights from a date", "Pesi nuovi da una data"),
    "benchmark.changes.from": ("From", "Dal"),
    "proxies": ("Stand-ins for short histories", "Sostituti per le storie corte"),
    # --- studies
    "factors": ("Factors", "Fattori"),
    "demean_daily": ("Take the average out of daily returns", "Togli la media dai rendimenti"),
    "hac_lags": ("Newey-West lags", "Ritardi di Newey-West"),
    "burn_in_months": ("Months to start the scaling", "Mesi per avviare la scalatura"),
    "leverage_caps": ("Leverage limits to try", "Limiti di leva da provare"),
    "bootstrap": ("Bootstrap", "Bootstrap"),
    "n_resamples": ("Resamples", "Ricampionamenti"),
    "region": ("Region", "Regione"),
    "windows": ("Estimation windows to try", "Finestre di stima da provare"),
    "strategies": ("Strategies to compare", "Strategie da confrontare"),
    "bl_risk_aversion": ("Aversion to risk, Black-Litterman", "Avversione, Black-Litterman"),
    "ceq_risk_aversion": ("Aversion to risk, certain return", "Avversione, rendimento certo"),
    "categories": ("Groups of predictors", "Gruppi di predittori"),
    "category_groups": ("Data groups shown apart", "Gruppi di dati mostrati a parte"),
    "min_months": ("Fewest months in a phase", "Minimo di mesi in una fase"),
    "hlz_threshold": ("Harvey-Liu-Zhu hurdle (t)", "Soglia di Harvey-Liu-Zhu (t)"),
    "romano_wolf": ("Romano-Wolf test", "Test di Romano-Wolf"),
    "time_effects": ("Effects of time", "Effetti del tempo"),
    "support_share": ("Share of paths that must agree", "Quota di percorsi d'accordo"),
    "alpha": ("Overall significance", "Significatività complessiva"),
    "test_assets": ("Test portfolios", "Portafogli di prova"),
    "weighting": ("Weights inside the portfolios", "Pesi dentro i portafogli"),
    "intercept": ("With a zero-beta rate", "Con un tasso a beta zero"),
    "fama_macbeth_characteristics:intercept": ("With an intercept", "Con un'intercetta"),
    "fama_macbeth_characteristics:characteristics": ("Characteristics", "Caratteristiche"),
    "fama_macbeth_characteristics:lag": (
        "Months the characteristic comes first",
        "Mesi di anticipo della caratteristica",
    ),
    "fama_macbeth_characteristics:min_assets": (
        "Fewest portfolios in a month",
        "Minimo di portafogli in un mese",
    ),
    # --- [experiment] and [output]
    "experiment.name": ("Name of the analysis", "Nome dell'analisi"),
    "experiment.hypothesis": ("What you want to find out", "Cosa vuoi scoprire"),
    "experiment.seed": ("Seed of the random numbers", "Seme dei numeri casuali"),
    "output.directory": ("Folder of the results", "Cartella dei risultati"),
}
"""Key, end of a path, or ``kind:`` and either of them -> its name in English and Italian."""

CHOICE_HELP: Names = {
    "euro_before_1999=none": (
        "The euro did not exist before 1999, so the results in euros start there.",
        "L'euro non esisteva prima del 1999: i risultati in euro partono da lì.",
    ),
    "euro_before_1999=ecu": (
        "The basket of European currencies that became the euro, one to one: back to June 1974.",
        "Il paniere di valute europee che diventò l'euro, uno a uno: si risale a giugno 1974.",
    ),
    "euro_before_1999=mark": (
        "As a German saver lived it: marks and German prices, back to June 1974.",
        "Come l'ha vissuto un risparmiatore tedesco: marchi e prezzi tedeschi, da giugno 1974.",
    ),
    "euro_before_1999=lira": (
        "As an Italian saver lived it: lire and Italian prices. The lira lost value, so what was "
        "abroad looks better.",
        "Come l'ha vissuto un risparmiatore italiano: lire e prezzi italiani. La lira perdeva "
        "valore, quindi ciò che stava all'estero sembra migliore.",
    ),
    "rule=fixed": (
        "Always the same weights, the ones you type.",
        "Sempre gli stessi pesi, quelli che scrivi tu.",
    ),
    "rule=volatility_target": (
        "Your mix shrinks when markets get nervous and grows back when they calm down.",
        "Il tuo mix si riduce quando i mercati si agitano e ricresce quando si calmano.",
    ),
    "rule=trend": (
        "Each block of your mix is held while it is rising; its share waits elsewhere otherwise.",
        "Ogni mattone del tuo mix si tiene finché sale; altrimenti la sua quota aspetta altrove.",
    ),
    "rule=momentum": (
        "Only the blocks that did best over the last months, in equal parts.",
        "Solo i mattoni andati meglio negli ultimi mesi, in parti uguali.",
    ),
    "rule=dual_momentum": (
        "The blocks that did best, but only those that beat the one you shelter in.",
        "I mattoni andati meglio, ma solo quelli che battono quello in cui ti ripari.",
    ),
    "rule=inverse_volatility": (
        "The calmer a block has been, the more it weighs.",
        "Più un mattone è stato tranquillo, più pesa.",
    ),
    "rule=risk_budget": (
        "Weights such that each block brings the share of risk you typed.",
        "Pesi tali che ogni mattone porti la quota di rischio che hai scritto.",
    ),
    "rule=minimum_variance": (
        "The mix that would have moved the least over the past months.",
        "Il mix che avrebbe oscillato di meno nei mesi passati.",
    ),
    "rule=maximum_diversification": (
        "The mix whose blocks offset each other the most.",
        "Il mix i cui mattoni si compensano di più tra loro.",
    ),
    "rule=hrp": (
        "Groups the blocks that move together, then splits the risk between the groups.",
        "Raggruppa i mattoni che si muovono insieme, poi divide il rischio tra i gruppi.",
    ),
    "rule=maximum_sharpe": (
        "The best past return for its risk: the rule that trusts the past most, so the most "
        "fragile.",
        "Il miglior rendimento passato per il suo rischio: la regola che si fida di più del "
        "passato, quindi la più fragile.",
    ),
    "trade_on_signal": (
        "At every new decision, to its weights.",
        "A ogni nuova decisione, verso i suoi pesi.",
    ),
    "calendar": (
        "Every so many periods, whatever the markets did.",
        "Ogni tot periodi, qualunque cosa abbiano fatto i mercati.",
    ),
    "threshold": (
        "Only when a weight has strayed too far from its target.",
        "Solo quando un peso si è allontanato troppo dal suo obiettivo.",
    ),
    "type=buy_and_hold": (
        "Bought once and never touched again.",
        "Si compra una volta e non si tocca più.",
    ),
}
"""What a choice means, for the choices that need a sentence; the same keys as :data:`CHOICES`."""

CHOICES: Names = {
    "": ("not set", "non indicato"),
    # --- shared
    "target": ("the target", "all'obiettivo"),
    "band": ("the edge of the band", "al bordo della banda"),
    "start": ("the start", "all'inizio"),
    "end": ("the end", "alla fine"),
    # --- the economy, the factors by area (22.22)
    **{f"indicator={k}": w for k, w in INDICATORS.items()},
    **{f"series.lines={k}": w for k, w in LINES.items()},
    **{f"areas={k}": w for k, w in REGIONS.items()},
    **{f"factors={k}": w for k, w in ALL_FACTORS.items()},
    **{f"region={k}": w for k, w in REGIONS.items() if k in ff.SINGLE},
    "correction=holm": ("Holm: almost no false find", "Holm: quasi nessun falso ritrovamento"),
    "correction=benjamini_hochberg": (
        "Benjamini-Hochberg: few false finds",
        "Benjamini-Hochberg: pochi falsi ritrovamenti",
    ),
    "correction=benjamini_yekutieli": (
        "Benjamini-Yekutieli: few, whatever the links",
        "Benjamini-Yekutieli: pochi, con ogni legame",
    ),
    "countries=aus": ("Australia", "Australia"),
    "countries=bel": ("Belgium", "Belgio"),
    "countries=che": ("Switzerland", "Svizzera"),
    "countries=dnk": ("Denmark", "Danimarca"),
    "countries=esp": ("Spain", "Spagna"),
    "countries=fin": ("Finland", "Finlandia"),
    "countries=nld": ("Netherlands", "Paesi Bassi"),
    "countries=nor": ("Norway", "Norvegia"),
    "countries=prt": ("Portugal", "Portogallo"),
    "countries=swe": ("Sweden", "Svezia"),
    "euro_before_1999=none": ("none: start in 1999", "nessuna: si parte dal 1999"),
    "euro_before_1999=ecu": ("the ECU, its forerunner", "l'ECU, il suo predecessore"),
    "euro_before_1999=mark": ("the German mark", "il marco tedesco"),
    "euro_before_1999=lira": ("the Italian lira", "la lira italiana"),
    "countries=deu": ("Germany", "Germania"),
    "countries=fra": ("France", "Francia"),
    "countries=gbr": ("United Kingdom", "Regno Unito"),
    "countries=ita": ("Italy", "Italia"),
    "countries=jpn": ("Japan", "Giappone"),
    "countries=usa": ("United States", "Stati Uniti"),
    "flow_timing=start": ("the start of the period", "all'inizio del periodo"),
    "flow_timing=end": ("the end of the period", "alla fine del periodo"),
    "normal": ("Normal", "Normale"),
    "student_t": ("Student t (fat tails)", "t di Student (code grasse)"),
    "t": ("Student t (fat tails)", "t di Student (code grasse)"),
    "benchmark.source=files": ("my files", "i miei file"),
    "benchmark.source=blocks": ("the lab's building blocks", "i mattoni del laboratorio"),
    "benchmark.rebalancing=never": ("never: the weights drift", "mai: i pesi seguono i mercati"),
    "benchmark.rebalancing=monthly": ("every month", "ogni mese"),
    "benchmark.rebalancing=quarterly": ("every quarter", "ogni trimestre"),
    "benchmark.rebalancing=yearly": ("every year", "ogni anno"),
    "reference.rebalancing=never": ("never: the weights drift", "mai: i pesi seguono i mercati"),
    "reference.rebalancing=monthly": ("every month", "ogni mese"),
    "reference.rebalancing=quarterly": ("every quarter", "ogni trimestre"),
    "reference.rebalancing=yearly": ("every year", "ogni anno"),
    "monthly": ("monthly", "mensili"),
    "weekly": ("weekly", "settimanali"),
    "daily": ("daily", "giornalieri"),
    "repeated_prices=keep": ("kept, as zero returns", "tenuti, come rendimenti nulli"),
    "repeated_prices=drop": (
        "dropped: one return over both days",
        "tolti: un rendimento su entrambi i giorni",
    ),
    "none": ("none", "nessuno"),
    "total_return": ("dividends included", "dividendi compresi"),
    "price": ("price only", "solo il prezzo"),
    "total": ("income reinvested", "proventi reinvestiti"),
    "fixed": ("A fixed value", "Un valore fisso"),
    "typed": ("Typed by you", "Scritte da te"),
    "cash": ("Cash", "Liquidità"),
    "en": ("English", "Inglese"),
    "it": ("Italian", "Italiano"),
    "asset": ("the asset", "il titolo"),
    "pays=cash": ("an amount of money", "una somma di denaro"),
    "month": ("month", "mese"),
    "quarter": ("quarter", "trimestre"),
    "year": ("year", "anno"),
    # --- asset classes
    "equity": ("Equities", "Azioni"),
    "government_bond": ("Government bonds", "Titoli di Stato"),
    "gold": ("Gold", "Oro"),
    "commodities": ("Commodities", "Materie prime"),
    "credit": ("Corporate bonds", "Obbligazioni societarie"),
    "inflation_linked": ("Inflation-linked bonds", "Obbligazioni indicizzate all'inflazione"),
    "other": ("Other", "Altro"),
    "before=blocks": ("continue it with its blocks", "continuala con i suoi mattoni"),
    # --- strategies, policies and construction
    "buy_and_hold": ("Buy and hold", "Compra e tieni"),
    "trend": ("Trend following", "Segui la tendenza"),
    "rule=fixed": ("Fixed weights", "Pesi fissi"),
    "volatility_target": ("Aim at a volatility", "Punta a una volatilità"),
    "dual_momentum": (
        "The strongest, or out of the market",
        "Il più forte, o fuori dal mercato",
    ),
    "inverse_volatility": ("Less to the volatile ones", "Meno a chi oscilla di più"),
    "risk_budget": ("Share out the risk (risk parity)", "Dividi il rischio (risk parity)"),
    "moving_average": ("Above its moving average", "Sopra la sua media mobile"),
    "trailing_return": ("Up over those months", "In guadagno in quei mesi"),
    "growing": ("All the months so far", "Tutti i mesi fino a lì"),
    "rolling": ("Only the latest ones", "Solo gli ultimi"),
    "momentum": ("Hold the strongest (momentum)", "Tieni il più forte (momentum)"),
    "walk_forward": ("Weights estimated again over time", "Pesi ristimati nel tempo"),
    "trade_on_signal": ("When the signal changes", "Quando cambia il segnale"),
    "calendar": ("At fixed dates", "A date fisse"),
    "threshold": ("When a weight drifts too far", "Quando un peso si scosta troppo"),
    "policy.type=buy_and_hold": ("Never", "Mai"),
    "calendar_monthly": ("Every month", "Ogni mese"),
    "calendar_quarterly": ("Every quarter", "Ogni trimestre"),
    "calendar_annual": ("Every year", "Ogni anno"),
    "band_5_target": ("5-point band, back to target", "Banda di 5 punti, all'obiettivo"),
    "band_10_target": ("10-point band, back to target", "Banda di 10 punti, all'obiettivo"),
    "band_5_edge": ("5-point band, back to its edge", "Banda di 5 punti, al bordo"),
    "equal_weights": ("Equal weights", "Pesi uguali"),
    "minimum_variance": ("Minimum variance", "Minima varianza"),
    "mean_variance": ("Mean-variance", "Media-varianza"),
    "maximum_sharpe": ("Maximum Sharpe", "Massimo Sharpe"),
    "risk_parity": ("Equal risk (risk parity)", "Rischio uguale (risk parity)"),
    "maximum_diversification": ("Maximum diversification", "Massima diversificazione"),
    "hrp": ("Hierarchical risk parity", "Risk parity gerarchico"),
    "risk_budgeting": ("Risk shares you choose", "Quote di rischio scelte da te"),
    "black_litterman": (
        "Black-Litterman: the market and your views",
        "Black-Litterman: il mercato e le tue opinioni",
    ),
    "frontier": ("Efficient frontier", "Frontiera efficiente"),
    "sample": ("From the sample as it is", "Dal campione così com'è"),
    "ledoit_wolf": ("Shrunk (Ledoit-Wolf)", "Con contrazione (Ledoit-Wolf)"),
    "ewma": ("Recent returns count more", "I rendimenti recenti contano di più"),
    "window": ("From the window of history", "Dalla finestra di storia"),
    # --- assumptions
    "estimated": ("Estimated on a window", "Stimate su una finestra"),
    "assumptions.method=bootstrap": ("Past months drawn again", "Mesi passati riestratti"),
    "methods.method=bootstrap": ("Past months drawn again", "Mesi passati riestratti"),
    "copula": ("Joint crashes (copula)", "Crolli congiunti (copula)"),
    "regimes": ("Calm and turbulent periods", "Periodi calmi e turbolenti"),
    "gaussian": ("Gaussian (no joint crashes)", "Gaussiana (senza crolli congiunti)"),
    "families=t": ("Student t (both tails)", "t di Student (entrambe le code)"),
    "family=t": ("Student t (both tails)", "t di Student (entrambe le code)"),
    "clayton": ("Clayton (falls only)", "Clayton (solo i ribassi)"),
    # --- risk
    "historical": ("Historical", "Storico"),
    "cornish_fisher": ("Cornish-Fisher", "Cornish-Fisher"),
    "filtered_historical": ("Filtered historical", "Storico filtrato"),
    "evt": ("Extreme values", "Valori estremi"),
    "evt_filtered": ("Extreme values, filtered", "Valori estremi, filtrati"),
    "garch": ("GARCH", "GARCH"),
    "gjr": ("GJR (falls count more)", "GJR (i ribassi contano di più)"),
    "garch_filtered_historical": ("GARCH, filtered historical", "GARCH, storico filtrato"),
    "evt_garch": ("GARCH with extreme values", "GARCH con valori estremi"),
    "margins=garch": ("what GARCH leaves", "ciò che resta dopo il GARCH"),
    "returns": ("the returns", "i rendimenti"),
    "mean=constant": ("estimated", "stimato"),
    "zero": ("zero", "zero"),
    "portfolio": ("the portfolio", "il portafoglio"),
    "series=assets": ("every asset", "ogni attivo"),
    # --- protection
    "put": ("Put", "Put"),
    "protection.strategy=put": ("A put", "Una put"),
    "collar": ("A collar", "Un collar"),
    "zero_cost_collar": ("A collar that costs nothing", "Un collar a costo zero"),
    "constant": ("The same at every renewal", "La stessa a ogni rinnovo"),
    "realised": ("Past volatility times a ratio", "La volatilità passata per un rapporto"),
    "assumed": ("The block's one times a ratio", "Quella del mattone per un rapporto"),
    "euro_cash": ("The euro cash rate", "Il tasso della liquidità in euro"),
    # --- options
    "call": ("Call", "Call"),
    "black_scholes": ("Black-Scholes", "Black-Scholes"),
    "black76": ("Black-76 (on futures)", "Black-76 (su futures)"),
    "heston": ("Heston", "Heston"),
    "gbm": ("Constant volatility", "Volatilità costante"),
    "ACT/365F": ("Actual / 365", "Effettivi / 365"),
    "ACT/360": ("Actual / 360", "Effettivi / 360"),
    "flat": ("One rate", "Un tasso solo"),
    "below_first=flat": ("use the first rate", "usa il primo tasso"),
    "refuse": ("refuse", "rifiuta"),
    "curve": ("A curve by maturity", "Una curva per scadenza"),
    "yield": ("A continuous yield", "Un rendimento continuo"),
    "dividends.type=cash": ("Amounts at dates", "Importi in date"),
    "side=buy": ("Buy", "Compra"),
    "swaps.side=payer": ("Pays fixed (payer)", "Paga il fisso (payer)"),
    "swaps.side=receiver": ("Receives fixed (receiver)", "Riceve il fisso (receiver)"),
    "swaps.curve=euro_aaa": (
        "ECB, AAA euro-area government bonds",
        "BCE, titoli di Stato AAA dell'area euro",
    ),
    "swaps.curve=german": (
        "Bundesbank, German government bonds",
        "Bundesbank, titoli di Stato tedeschi",
    ),
    "swaps.curve=us": ("Federal Reserve, US Treasuries", "Federal Reserve, Treasury USA"),
    "swaps.curve=uk": ("Bank of England, gilts", "Bank of England, gilt britannici"),
    "swaps.curve=eiopa_euro": (
        "EIOPA, euro risk-free rate (swaps)",
        "EIOPA, tasso privo di rischio in euro (swap)",
    ),
    "side=sell": ("Sell", "Vendi"),
    "strike.as=price": ("price", "prezzo"),
    "strike.as=percent": ("% of price", "% del prezzo"),
    "strike.as=delta": ("delta (Δ)", "delta (Δ)"),
    "expiry.as=days": ("days from today", "giorni da oggi"),
    "expiry.as=date": ("exact date", "data esatta"),
    "volatility.as=typed": ("a year", "all'anno"),
    "volatility.as=price": ("from its price", "dal suo prezzo"),
    "european": ("only at expiry", "solo a scadenza"),
    "american": ("any time", "in ogni momento"),
    "closed_form": ("Formula", "Formula"),
    "binomial": ("Binomial tree", "Albero binomiale"),
    "trinomial": ("Trinomial tree", "Albero trinomiale"),
    "crank_nicolson": ("Finite differences", "Differenze finite"),
    "adi": ("Finite differences for Heston (ADI)", "Differenze finite per Heston (ADI)"),
    "douglas": ("Douglas", "Douglas"),
    "craig_sneyd": ("Craig-Sneyd", "Craig-Sneyd"),
    "hundsdorfer_verwer": ("Hundsdorfer-Verwer", "Hundsdorfer-Verwer"),
    "monte_carlo": ("Monte Carlo", "Monte Carlo"),
    "digital": ("Digital", "Digitale"),
    "asian": ("On the average (Asian)", "Sulla media (asiatica)"),
    "lookback": ("On the best price (lookback)", "Sul prezzo migliore (lookback)"),
    "compound": ("On another option", "Su un'altra opzione"),
    "arithmetic": ("arithmetic", "aritmetica"),
    "geometric": ("geometric", "geometrica"),
    "strike=fixed": ("fixed", "fisso"),
    "floating": ("the extreme reached", "l'estremo toccato"),
    "down_and_in": ("Born below it", "Nasce sotto"),
    "down_and_out": ("Dies below it", "Muore sotto"),
    "up_and_in": ("Born above it", "Nasce sopra"),
    "double_knock_out": ("Dies outside two levels", "Muore fuori da due livelli"),
    "double_knock_in": ("Born outside two levels", "Nasce fuori da due livelli"),
    "beyond_knocks": ("It counts at once", "Conta subito"),
    "crossing_only": ("Only a later crossing counts", "Conta solo un passaggio successivo"),
    "up_and_out": ("Dies above it", "Muore sopra"),
    "pseudo": ("Random", "Casuali"),
    "sobol": ("Sobol points", "Punti di Sobol"),
    "qe_m": ("QE, corrected", "QE, corretto"),
    "qe": ("QE", "QE"),
    "euler": ("Euler", "Eulero"),
    "svi": ("One curve per expiry (SVI)", "Una curva per scadenza (SVI)"),
    "ssvi": ("One surface (SSVI)", "Una superficie (SSVI)"),
    "synthetic": ("Made up from a surface", "Inventate da una superficie"),
    "file": ("From a file", "Da un file"),
    "heston_deltas=model": ("the model's delta", "il delta del modello"),
    "heston_deltas=minimum_variance": (
        "the minimum-variance delta",
        "il delta a varianza minima",
    ),
    "bands_around=minimum_variance": (
        "Heston's minimum-variance delta",
        "il delta a varianza minima di Heston",
    ),
    "bands_around=black_scholes": ("Black-Scholes's delta", "il delta di Black-Scholes"),
    "short": ("sell", "vendi"),
    "long": ("buy", "compri"),
    # --- portfolio report
    "mapped": ("a broker's export", "un export del broker"),
    "native": ("qrlab's own file", "un file di qrlab"),
    "as_reported": ("as reported", "come dichiarate"),
    "normalised": ("scaled to 100%", "riportate a 100%"),
    "ignored": ("not used", "non usate"),
    "describes=fund": ("the fund's own", "del fondo"),
    "describes=index": ("its index's", "del suo indice"),
    "cost_basis=average": ("all, at the average cost", "tutte, al costo medio"),
    "fifo": ("the oldest", "le più vecchie"),
    "lifo": ("the most recent", "le più recenti"),
    "specific": ("the lots you name", "i lotti che indichi"),
    "netted": ("set against gains", "compensate con le plusvalenze"),
    "tax.country=it": ("Italy", "Italia"),
    "ch": ("Switzerland", "Svizzera"),
    "custom": ("Rules typed by you", "Regole scritte da te"),
    "italy": ("In Italy", "In Italia"),
    "abroad": ("Abroad", "All'estero"),
    "abroad_privileged": ("Abroad, tax haven", "All'estero, paradiso fiscale"),
    "amministrato": ("broker pays (amministrato)", "amministrato"),
    "dichiarativo": ("you declare (dichiarativo)", "dichiarativo"),
    "contribution": ("pay in", "versa"),
    "withdrawal": ("take out", "preleva"),
    # --- studies
    "us": ("United States", "Stati Uniti"),
    "developed": ("Developed markets", "Mercati sviluppati"),
    "europe": ("Europe", "Europa"),
    "Mkt-RF": ("Market", "Mercato"),
    "SMB": ("Size (SMB)", "Dimensione (SMB)"),
    "HML": ("Value (HML)", "Valore (HML)"),
    "RMW": ("Profitability (RMW)", "Redditività (RMW)"),
    "CMA": ("Investment (CMA)", "Investimento (CMA)"),
    "Mom": ("Momentum", "Momentum"),
    "capm": ("Market only (CAPM)", "Solo mercato (CAPM)"),
    "ff3": ("Fama-French, 3 factors", "Fama-French, 3 fattori"),
    "ff5": ("Fama-French, 5 factors", "Fama-French, 5 fattori"),
    "ff3_mom": ("3 factors and momentum", "3 fattori e momentum"),
    "ff5_mom": ("5 factors and momentum", "5 fattori e momentum"),
    "size_bm_25": ("25 by size and value", "25 per dimensione e valore"),
    "industries_10": ("10 industries", "10 settori"),
    "industries_49": ("49 industries", "49 settori"),
    "log_size": ("Size (log of the average firm)", "Dimensione (log dell'impresa media)"),
    "value": ("by market value", "per capitalizzazione"),
    "shares=market": ("Market", "Mercato"),
    "shares=size": ("Size (small companies)", "Dimensione (piccole imprese)"),
    "shares=value": ("Value (cheap companies)", "Valore (imprese a buon prezzo)"),
    "shares=profitability": ("Profitability", "Redditività"),
    "shares=investment": ("Investment (cautious companies)", "Investimento (imprese prudenti)"),
    "shares=momentum": ("Momentum (recent winners)", "Momentum (chi è salito di più)"),
    "equal": ("equal", "uguali"),
    "ew": ("Equal weights (1/N)", "Pesi uguali (1/N)"),
    "vw": ("Market weights", "Pesi di mercato"),
    "maxsharpe_sample": ("Maximum Sharpe", "Massimo Sharpe"),
    "minvar_sample": ("Minimum variance", "Minima varianza"),
    "minvar_lw": ("Minimum variance, Ledoit-Wolf", "Minima varianza, Ledoit-Wolf"),
    "maxsharpe_bl": ("Maximum Sharpe, Black-Litterman", "Massimo Sharpe, Black-Litterman"),
    "time_effects=trend": ("a trend over time", "un trend nel tempo"),
    "time_effects=month": ("each month's effect", "l'effetto di ogni mese"),
}
"""Value, or end of a path and ``=value`` -> its name in English and Italian."""

INPUTS: Names = {
    "eiopa_curve": (
        "EIOPA's euro curve (swaps), one month end",
        "Curva dell'euro di EIOPA (swap), una fine mese",
    ),
    "returns": ("Returns of the assets", "Rendimenti degli attivi"),
    "transactions": ("Transactions", "Operazioni"),
    "transactions_mapping": ("How transactions are read", "Come si leggono le operazioni"),
    "prices": ("Prices", "Prezzi"),
    "prices_mapping": ("How prices are read", "Come si leggono i prezzi"),
    "instruments": ("Funds and securities", "Fondi e titoli"),
    "checks": ("Thresholds of the health checks", "Soglie dei controlli di salute"),
    "fx": ("Exchange rates", "Tassi di cambio"),
    "issuers": ("Issuer of each security", "Emittente di ogni titolo"),
    "scenarios": ("Stress scenarios", "Scenari di stress"),
    "blocks": ("Building block of each fund", "Mattone di ogni fondo"),
    "estr": ("\N{EURO SIGN}STR overnight rate (ECB)", "Tasso overnight \N{EURO SIGN}STR (BCE)"),
    "total_returns": ("Prices with dividends", "Prezzi con i dividendi"),
    "total_returns_mapping": (
        "How prices with dividends are read",
        "Come si leggono i prezzi con i dividendi",
    ),
    "benchmark": ("Benchmark", "Benchmark"),
    "benchmark_mapping": ("How the benchmark is read", "Come si legge il benchmark"),
    "extra_benchmark": ("More benchmark files", "Altri file del benchmark"),
    "extra_benchmark_mapping": (
        "How the other benchmark files are read",
        "Come si leggono gli altri file del benchmark",
    ),
    "benchmark_data": ("Data of the benchmark's blocks", "Dati dei mattoni del benchmark"),
    "market_data": ("Data of the blocks and factors", "Dati dei mattoni e dei fattori"),
    "factors": ("Factors", "Fattori"),
    "factors_mapping": ("How the factors are read", "Come si leggono i fattori"),
    "extra_prices": ("More price files", "Altri file di prezzi"),
    "extra_prices_mapping": ("How the other prices are read", "Come si leggono gli altri prezzi"),
    "holdings": ("Holdings", "Posizioni"),
    "holdings_mapping": ("How the holdings are read", "Come si leggono le posizioni"),
    "tracking": ("Funds and their index", "Fondi e il loro indice"),
    "tracking_mapping": ("How fund and index are read", "Come si leggono fondo e indice"),
    "position_returns": ("Past returns of the positions", "Rendimenti passati delle posizioni"),
    "betas": ("Sensitivity to the factors", "Sensibilità ai fattori"),
    "own_series": ("My own series", "Le mie serie"),
    "own_series_mapping": ("How my series are read", "Come si leggono le mie serie"),
    "quotes": ("Option quotes", "Quotazioni delle opzioni"),
    "portfolios": ("Test portfolios", "Portafogli di prova"),
    "momentum": ("Momentum factor", "Fattore momentum"),
    "ff3_daily": ("Three factors, daily", "Tre fattori, giornalieri"),
    "ff3_monthly": ("Three factors, monthly", "Tre fattori, mensili"),
    "ff5_daily": ("Five factors, daily", "Cinque fattori, giornalieri"),
    "ff5_monthly": ("Five factors, monthly", "Cinque fattori, mensili"),
    "mom_daily": ("Momentum, daily", "Momentum, giornaliero"),
    "mom_monthly": ("Momentum, monthly", "Momentum, mensile"),
    "ind10_daily": ("10 industries, daily", "10 settori, giornalieri"),
    "ind10_monthly": ("10 industries, monthly", "10 settori, mensili"),
    "p25_daily": ("25 portfolios, daily", "25 portafogli, giornalieri"),
    "p25_monthly": ("25 portfolios, monthly", "25 portafogli, mensili"),
    "ls_returns": ("Returns of each predictor", "Rendimenti di ogni predittore"),
    "signal_doc": ("Description of each predictor", "Descrizione di ogni predittore"),
}
"""Input -> its name; the building blocks' datasets take theirs from the catalogue of data."""

SECTION_TITLES: Names = {
    "hedging": ("Currency hedging", "Copertura del cambio"),
    "swaps": ("Interest-rate swaps", "Swap su tassi d'interesse"),
    "portfolio": ("Portfolio", "Portafoglio"),
    "market": ("Market", "Mercato"),
    "contracts": ("Options", "Opzioni"),
    "what_if": ("What if", "E se"),
    "quotes": ("Quotes", "Quotazioni"),
    "compare": ("Your portfolios, for comparison", "I tuoi portafogli, per confronto"),
    "strategy": ("Strategy", "Strategia"),
    "data": ("Data", "Dati"),
    "period": ("Period", "Periodo"),
    "rebalancing": ("Rebalancing", "Ribilanciamento"),
    "plan": ("Saving, withdrawals and goal", "Versamenti, prelievi e obiettivo"),
    "costs": ("Costs and taxes", "Costi e tasse"),
    "method": ("Method and assumptions", "Metodo e ipotesi"),
    "limits": ("Limits", "Limiti"),
    "protection": ("Protection", "Protezione"),
    "financing": ("Shorts and leverage", "Vendite allo scoperto e leva"),
    "shocks": ("Shocks", "Shock"),
    "risk": ("Risk measures", "Misure di rischio"),
    "checks": ("Checks", "Verifiche"),
    "questions": ("The three questions", "Le tre domande"),
    "simulation": ("Simulation", "Simulazione"),
    "report": ("Report", "Report"),
    "files": ("How the files are written", "Come sono scritti i file"),
    "run": ("Name and results", "Nome e risultati"),
}
"""Section -> its title in English and Italian."""


@dataclass(frozen=True)
class Section:
    """One group of a kind's settings: its id and the top-level keys it holds, in order.

    The inputs are the key ``inputs`` of the section ``data``; ``experiment`` and ``output``
    are the keys of the last section, ``run``.
    """

    id: str
    keys: tuple[str, ...]

    def title(self, language: str) -> str:
        """Return the section's title in ``language``."""
        return section_title(self.id, language)


def _layout(text: str) -> tuple[Section, ...]:
    """Read ``section: key key`` lines; every kind ends with its name and results."""
    found = []
    for line in text.strip().splitlines():
        name, _, keys = line.partition(":")
        found.append(Section(name.strip(), tuple(keys.split())))
    return (*found, Section("run", ("experiment", "output")))


SECTIONS: Mapping[str, tuple[Section, ...]] = {
    "portfolio_report": _layout("""
        data: inputs transactions_format
        portfolio: base_currency target_weights flow_timing benchmark
        risk: risk projection
        costs: tax distributions
        checks: max_price_age_days max_price_gap_days fx_max_age_days \
            lookthrough_treatment holdings tracking
        report: title language return_frequency generated_at
    """),
    "backtest": _layout("""
        strategy: strategy execution_lag
        rebalancing: policy initial_weights
        costs: costs capital_gains_tax losses
        portfolio: initial_value currency
        data: inputs returns_price_type periods_per_year
        files: returns_format
    """),
    "projection": _layout("""
        plan: plan flows goal_real
        portfolio: assets correlation
        method: engine periods start
        simulation: paths sensitivity percentiles early_periods
    """),
    "risk_report": _layout("""
        portfolio: weights
        risk: confidence covariance filtered
        method: evt garch copula regimes
        checks: backtest
        data: inputs returns_price_type periods_per_year own_series prices
        files: returns_format
    """),
    "scenario_analysis": _layout("""
        portfolio: as_of value currency
        data: inputs position_returns_currency position_returns_price_type
        files: csv_format
    """),
    "optimisation": _layout("""
        method: method covariance
        limits: bounds
        data: inputs returns_price_type periods_per_year
        files: returns_format
    """),
    "study_volatility_managed": _layout("""
        strategy: factors region demean_daily burn_in_months leverage_caps
        period: start end
        costs: costs_bp
        checks: hac_lags significance bootstrap
        data: inputs
    """),
    "study_one_over_n": _layout("""
        strategy: strategies datasets windows
        period: start end
        costs: costs_bp
        method: bl_risk_aversion ceq_risk_aversion
        checks: hac_lags significance bootstrap
        data: inputs
    """),
    "study_factor_zoo": _layout("""
        strategy: categories category_groups
        period: end min_months
        checks: hac_lags hlz_threshold significance romano_wolf time_effects
        data: inputs
    """),
    "study_rebalancing": _layout("""
        portfolio: equity_weight initial_value
        rebalancing: policies reference
        costs: cost_scenarios tax_rate
        period: end
        simulation: horizon_months n_paths mean_block_length support_share
        data: inputs
    """),
    "study_protection": _layout("""
        protection: put_strike roll_every window ratio skew spread_points
        period: end
        method: grid break_even
        checks: n_resamples mean_block_length alpha
        data: inputs
    """),
    "asset_history": _layout("""
        portfolio: blocks currency euro_before_1999 real
        period: start end
        data: inputs own_series
    """),
    "history_lab": _layout("""
        portfolio: blocks weights initial_value currency euro_before_1999 real
        period: start end horizons episodes
        plan: plan
        rebalancing: policy
        costs: costs capital_gains_tax
        financing: financing
        hedging: hedging
        protection: protection
        data: inputs own_series
    """),
    "backtest_lab": _layout("""
        portfolio: blocks currency euro_before_1999 real initial_value
        strategy: strategies decide_every execution_lag
        compare: benchmark
        period: start end
        rebalancing: policy trading
        costs: costs fees capital_gains_tax losses
        financing: financing
        hedging: hedging
        limits: limits
        plan: plan
        method: estimation risk_free
        checks: validation
        data: inputs own_series
    """),
    "future_lab": _layout("""
        portfolio: blocks candidates currency euro_before_1999
        plan: plan flows goal_real
        method: assumptions
        simulation: paths start sensitivity percentiles early_periods
        protection: protection
        data: inputs own_series
    """),
    "model_check": _layout("""
        portfolio: blocks weights currency euro_before_1999 real
        period: start end
        method: methods window_years expanding
        checks: horizons_years origin_every bands paths
        data: inputs own_series
    """),
    "model_check_panel": _layout("""
        portfolio: countries weights real
        method: methods window_years
        checks: horizons_years bands paths compare
        data: inputs
    """),
    "construction_lab": _layout("""
        portfolio: blocks currency euro_before_1999 real
        period: window_start window_end
        method: methods covariance expected risk_free frontier_points risk_budgets
        limits: constraints turnover
        compare: candidates
        checks: es_confidence stability
        data: inputs own_series
    """),
    "explain_lab": _layout("""
        portfolio: blocks candidates reference currency euro_before_1999
        questions: factors attribution difference
        period: start end
        rebalancing: policy
        costs: costs
        method: confidence risk_free
        data: inputs own_series
    """),
    "explain_portfolio": _layout("""
        portfolio: base_currency reference
        questions: factors attribution difference
        method: confidence risk_free flow_timing
        checks: max_price_age_days max_price_gap_days fx_max_age_days
        costs: distributions
        data: inputs transactions_format
    """),
    "economy": _layout("""
        questions: series
        period: start end
        portfolio: blocks weights currency falls euro_before_1999
        data: inputs
    """),
    "factor_premia": _layout("""
        questions: areas factors
        period: start end split
        method: hac_lags correction alpha
        data: inputs
    """),
    "shock_lab": _layout("""
        portfolio: blocks candidates value currency euro_before_1999
        shocks: shocks reverse
        hedging: hedging
        swaps: swaps
        period: history
        data: inputs own_series
    """),
    "option_pricing": _layout("""
        market: spot volatility valuation_date rates dividends currency underlying day_count
        contracts: contracts position
        method: model heston jumps method steps grid monte_carlo
    """),
    "options_lab": _layout("""
        contracts: legs units_held contract_size
        market: spot model rates dividends valuation_date currency underlying day_count
        what_if: what_if
        costs: fee
        method: method
        simulation: simulation
    """),
    "vol_surface": _layout("""
        market: spot valuation_date currency underlying day_count
        quotes: quotes
        method: fit heston stochastic_local local_volatility
        contracts: contracts
        data: inputs
    """),
    "hedging_lab": _layout("""
        contracts: contract position implied_volatility
        strategy: hedge_volatilities rebalance_every proportional_cost compare
        market: spot rate dividend_yield valuation_date currency underlying day_count
        method: world
        simulation: paths days_per_year
    """),
    "fama_macbeth": _layout("""
        method: test_assets model weighting intercept
        period: start end
        checks: hac_lags
        data: inputs
    """),
    "fama_macbeth_characteristics": _layout("""
        method: test_assets characteristics lag weighting intercept
        period: start end
        checks: min_assets hac_lags
        data: inputs
    """),
}
"""Kind -> its sections, in the order they are shown; the first two are the ones to start from."""

_CURVE = re.compile(r"yc_(\d+y)")
_PERCENT_UNITS = ("fraction", "fraction per year")
_NOT_PERCENT = frozenset({"v0", "theta"})  # variances: a percentage would read as a volatility
_ALSO_PERCENT = (
    "projection.assets.mean",
    "projection.assets.volatility",
    "projection.cash.mean",
    "projection.cash.volatility",
    "grid.put_strikes",
    "grid.call_strikes",
)


# ------------------------------------------------------------------------------ one name
def _ends(path: Sequence[str]) -> Iterator[str]:
    """Yield the ends of a path, the longest first: ``a.b.c``, ``b.c``, ``c``."""
    for start in range(len(path)):
        yield ".".join(path[start:])


def _of(kind: str, path: Sequence[str]) -> tuple[str, str] | None:
    for end in _ends(path):
        if f"{kind}:{end}" in NAMES:
            return NAMES[f"{kind}:{end}"]
        if end in NAMES:
            return NAMES[end]
    return None


def setting_name(kind: str, path: Sequence[str], language: str) -> str:
    """Return a setting's name in ``language``.

    ``path`` is made of the schema's keys only (no list index, no free key of a map), e.g.
    ``("strategy", "lookback")``. A key without a name is returned as it is.
    """
    names = _of(kind, path)
    return path[-1] if names is None else names[language == "it"]


def choice_name(path: Sequence[str], value: str, language: str) -> str:
    """Return the name of a value a choice, or a variant's selector, can take."""
    for end in _ends(path):
        if f"{end}={value}" in CHOICES:
            return CHOICES[f"{end}={value}"][language == "it"]
    names = CHOICES.get(value)
    if names is not None:
        return names[language == "it"]
    return value


def choice_help(path: Sequence[str], value: str, language: str) -> str:
    """Return what picking a value means, in a sentence, or the empty text."""
    for end in (*(f"{end}={value}" for end in _ends(path)), value):
        if end in CHOICE_HELP:
            return CHOICE_HELP[end][language == "it"]
    return ""


def input_name(name: str, language: str) -> str:
    """Return an input file's name: what the dataset is, or what the file holds."""
    if name in b.INPUTS:
        return dataset_name(b.INPUTS[name], language)
    if name in ff.INPUTS:  # Kenneth French's factors (22.19)
        return dataset_name(ff.INPUTS[name], language)
    if name in ef.INPUTS or name in jkp.JKP_DATASETS:  # an indicator's, an area's (22.22)
        return dataset_name(ef.INPUTS.get(name, name), language)
    if name in sw.CURVE_INPUTS:  # the swaps' curves (22.8)
        return dataset_name(sw.CURVE_INPUTS[name], language)
    curve = _CURVE.fullmatch(name)  # a study's own curves
    if curve is not None:
        return dataset_name(f"yc_aaa_spot_{curve.group(1)}", language)
    names = INPUTS.get(name)
    return name if names is None else names[language == "it"]


def is_percent(path: Sequence[str], spec: Field) -> bool:
    """Whether a number is best read as a percentage (``0.26`` as 26 %)."""
    if spec.kind is not FieldKind.NUMBER or path[-1] in _NOT_PERCENT:
        return False
    return spec.unit in _PERCENT_UNITS or any(end in _ALSO_PERCENT for end in _ends(path))


# ------------------------------------------------------------------------------ the sections
def section_title(section: str, language: str) -> str:
    """Return a section's title in ``language``."""
    return SECTION_TITLES[section][language == "it"]


def sections(kind: str, schema: KindSchema) -> tuple[Section, ...]:
    """Return a kind's sections; one it does not name yet goes in a section of its own."""
    if kind in SECTIONS:
        return SECTIONS[kind]
    keys = tuple(f.key for f in schema.parameters)
    inputs = (Section("data", ("inputs",)),) if schema.inputs else ()
    return (Section("method", keys), *inputs, Section("run", ("experiment", "output")))


# ------------------------------------------------------------------------------ every setting
@dataclass(frozen=True)
class SettingFact:
    """One setting of a kind: where it is, what it is called and its section."""

    path: tuple[str, ...]  # schema keys only
    spec: Field
    section: str
    en: str
    it: str

    def name(self, language: str) -> str:
        """Return its name in ``language``."""
        return self.it if language == "it" else self.en


def all_settings(kind: str, schema: KindSchema) -> tuple[SettingFact, ...]:
    """Return every setting of ``[parameters]``, at every level, section by section.

    A variant's selector is a setting too. The shape of a list's or a map's item is not: its
    fields are, under the list's own path.
    """
    specs = {f.key: f for f in schema.parameters}
    found: list[SettingFact] = []
    for section in sections(kind, schema):
        for key in section.keys:
            if key in specs:
                for path, spec in _walk(specs[key], ()):
                    en, it = (setting_name(kind, path, code) for code in ("en", "it"))
                    found.append(SettingFact(path, spec, section.id, en, it))
    return tuple(found)


def _walk(spec: Field, parent: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], Field]]:
    path = (*parent, spec.key)
    yield path, spec
    yield from _inside(spec, path)


def _inside(spec: Field, path: tuple[str, ...]) -> Iterator[tuple[tuple[str, ...], Field]]:
    """Yield what a table, a variant, records or a map's items hold, once per path."""
    seen = set()
    children = [*spec.fields]
    if spec.selector is not None:
        children.insert(0, selector_field(spec))
        children += [f for fields in spec.variants.values() for f in fields]
    for child in children:
        if child.key not in seen:
            seen.add(child.key)
            yield from _walk(child, path)
    if spec.item is not None:
        yield from _inside(spec.item, path)


def selector_field(spec: Field) -> Field:
    """Return a variant's selector as a choice among its options."""
    assert spec.selector is not None  # a variant has one
    return Field(spec.selector, FieldKind.CHOICE, spec.help, choices=tuple(spec.variants))


# ------------------------------------------------------------------------------ the search
def _plain(text: str) -> str:
    """Return ``text`` in lower case without accents."""
    parts = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in parts if not unicodedata.combining(c))


def find_settings(settings: Sequence[SettingFact], text: str) -> tuple[SettingFact, ...]:
    """Return the settings that answer a search, those named by it first.

    Every word must be found in the name, the key or the help, in either language; case and
    accents do not matter. An empty search finds nothing.
    """
    words = _plain(text).split()
    if not words:
        return ()
    named, told = [], []
    for fact in settings:
        name = _plain(f"{fact.en} {fact.it} {'.'.join(fact.path)} {fact.path[-1]}")
        if all(w in name for w in words):
            named.append(fact)
        elif all(w in f"{name} {_plain(fact.spec.help.en + ' ' + fact.spec.help.it)}"
                 for w in words):  # fmt: skip
            told.append(fact)
    return (*named, *told)

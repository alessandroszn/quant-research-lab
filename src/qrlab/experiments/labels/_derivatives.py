"""The tables of the options, the hedging and the volatility surface."""

from __future__ import annotations

from collections.abc import Mapping

from qrlab.experiments.labels._words import (
    B,
    C,
    K,
    M,
    N,
    P,
    R,
    S,
    T,
    TableLabels,
    Y,
    _l,
)

_LAB_GREEKS = {
    "delta": _l(
        "Delta",
        "Delta",
        N,
        "What the value gains if the price rises by 1.",
        "Quanto guadagna il valore se il prezzo sale di 1.",
    ),
    "gamma": _l(
        "Gamma",
        "Gamma",
        N,
        "How much delta changes if the price rises by 1.",
        "Quanto cambia il delta se il prezzo sale di 1.",
    ),
    "vega_per_point": _l(
        "Vega, per point",
        "Vega, per punto",
        M,
        "What the value gains if the volatility rises by 1 point.",
        "Quanto guadagna il valore se la volatilità sale di 1 punto.",
    ),
    "theta_per_day": _l(
        "Theta, per day",
        "Theta, al giorno",
        M,
        "What the value gains as one day goes by, all else equal.",
        "Quanto guadagna il valore se passa un giorno, a parità di tutto.",
    ),
    "rho_per_point": _l(
        "Rho, per point",
        "Rho, per punto",
        M,
        "What the value gains if rates rise by 1 point.",
        "Quanto guadagna il valore se i tassi salgono di 1 punto.",
    ),
}
_MOVES = {
    "spot_move": _l("Move of the price", "Movimento del prezzo", P),
    "spot": _l("Price", "Prezzo", M),
}

TABLES: Mapping[tuple[str, str], TableLabels] = {
    ("option_pricing", "prices"): TableLabels(
        "Values and Greeks",
        "Valori e greche",
        {
            "contract": _l("Contract", "Contratto", T),
            "type": _l("Call or put", "Call o put", T),
            "strike": _l("Strike", "Strike", M),
            "expiry": _l("Expiry", "Scadenza", T),
            "years": _l("Years to expiry", "Anni alla scadenza", Y),
            "price": _l(
                "Model value",
                "Valore del modello",
                M,
                "A model value, not a quote.",
                "Un valore di modello, non una quotazione.",
            ),
            "delta": _l(
                "Delta",
                "Delta",
                N,
                "Change in value per unit of the underlying.",
                "Variazione del valore per unità del sottostante.",
            ),
            "gamma": _l(
                "Gamma",
                "Gamma",
                N,
                "Change in delta per unit of the underlying.",
                "Variazione del delta per unità del sottostante.",
            ),
            "vega": _l("Vega (per 1.00 of volatility)", "Vega (per 1,00 di volatilità)", M),
            "vega_per_point": _l(
                "Vega (per point of volatility)", "Vega (per punto di volatilità)", M
            ),
            "theta": _l(
                "Theta (a year)",
                "Theta (all'anno)",
                M,
                "Change in value as the valuation date moves on, spot, volatility and rates held.",
                "Variazione del valore col passare del tempo, a spot, volatilità e tassi fermi.",
            ),
            "theta_per_day": _l("Theta (a day)", "Theta (al giorno)", M),
            "rho": _l(
                "Rho (per 1.00 of rates)",
                "Rho (per 1,00 di tassi)",
                M,
                "Change in value for a parallel shift of the zero rates.",
                "Variazione del valore per uno spostamento parallelo dei tassi zero.",
            ),
            "d1": _l("d1", "d1", N),
            "d2": _l("d2", "d2", N),
            # Heston (17.6c)
            "implied_volatility": _l(
                "Black-76 implied volatility",
                "Volatilità implicita di Black-76",
                P,
                "The model value's, on the expiry's forward.",
                "Quella del valore di modello, sul forward della scadenza.",
            ),
            "forward": _l("Forward at expiry", "Forward a scadenza", M),
            "discount": _l("Discount factor at expiry", "Fattore di sconto a scadenza", N),
            "cos_terms": _l(
                "COS terms",
                "Termini di COS",
                K,
                "Doubled until two values differ by less than 1e-10 of the forward.",
                "Raddoppiati finché due valori differiscono di meno di 1e-10 del forward.",
            ),
            "series_error": _l(
                "COS series error",
                "Errore della serie COS",
                M,
                "The change on the last doubling of the terms.",
                "La variazione all'ultimo raddoppio dei termini.",
            ),
            "range_error": _l(
                "COS range error",
                "Errore dell'intervallo COS",
                M,
                "The change on a range 1.5 times wider.",
                "La variazione su un intervallo 1,5 volte più ampio.",
            ),
            "lewis": _l(
                "Lewis's integral",
                "Integrale di Lewis",
                M,
                "The second route from the characteristic function.",
                "Il secondo calcolo dalla funzione caratteristica.",
            ),
            "lewis_error": _l("Lewis's quadrature error", "Errore di quadratura di Lewis", M),
            "d_v0": _l(
                "Derivative in v0",
                "Derivata in v0",
                M,
                "Central differences, per 1.00 of variance.",
                "Differenze centrate, per 1,00 di varianza.",
            ),
            "d_kappa": _l(
                "Derivative in kappa",
                "Derivata in kappa",
                M,
                "Central differences.",
                "Differenze centrate.",
            ),
            "d_theta": _l(
                "Derivative in theta",
                "Derivata in theta",
                M,
                "Central differences, per 1.00 of long-run variance.",
                "Differenze centrate, per 1,00 di varianza di lungo periodo.",
            ),
            "d_sigma": _l(
                "Derivative in sigma",
                "Derivata in sigma",
                M,
                "Central differences.",
                "Differenze centrate.",
            ),
            "d_rho": _l(
                "Derivative in rho",
                "Derivata in rho",
                M,
                "Central differences.",
                "Differenze centrate.",
            ),
            "d_rate": _l(
                "Derivative in the rates",
                "Derivata nei tassi",
                M,
                "A parallel shift of the zero rates, per 1.00.",
                "Uno spostamento parallelo dei tassi zero, per 1,00.",
            ),
            # Heston on a grid (21.1)
            "grid_error": _l(
                "Measured error of the grid",
                "Errore misurato della griglia",
                M,
                "Three times the largest change of the value from a quarter to twice the steps, "
                "plus the change on a wider grid.",
                "Tre volte la variazione più grande del valore da un quarto al doppio dei passi, "
                "più la variazione su una griglia più ampia.",
            ),
            "wider_grid": _l(
                "Change on a wider grid",
                "Variazione su una griglia più ampia",
                M,
                "Prices and variances 1.5 times further out, with the same steps.",
                "Prezzi e varianze 1,5 volte più lontani, con gli stessi passi.",
            ),
            "adi_scheme": _l(
                "Scheme",
                "Schema",
                T,
                "hundsdorfer_verwer and craig_sneyd are of second order in time, douglas of first.",
                "hundsdorfer_verwer e craig_sneyd sono del secondo ordine nel tempo, douglas del "
                "primo.",
            ),
            "spot_steps": _l("Steps in the spot", "Passi nello spot", K),
            "variance_steps": _l("Steps in the variance", "Passi nella varianza", K),
            "low_spot": _l("Lowest spot of the grid", "Spot più basso della griglia", M),
            "high_spot": _l("Highest spot of the grid", "Spot più alto della griglia", M),
            "highest_variance": _l(
                "Highest variance of the grid", "Varianza più alta della griglia", N
            ),
            # jumps in the price (21.3)
            "d_jump_intensity": _l(
                "Derivative in the jumps a year",
                "Derivata nei salti all'anno",
                M,
                "Central differences, per one more jump a year.",
                "Differenze centrate, per un salto in più all'anno.",
            ),
            "d_jump_average": _l(
                "Derivative in the average jump",
                "Derivata nel salto medio",
                M,
                "Central differences, per 1.00 of the average jump, which is 100 % of the price.",
                "Differenze centrate, per 1,00 di salto medio, cioè il 100 % del prezzo.",
            ),
            "d_jump_volatility": _l(
                "Derivative in the spread of the jumps",
                "Derivata nella dispersione dei salti",
                M,
                "Central differences, per 1.00 of the logarithm's standard deviation.",
                "Differenze centrate, per 1,00 di deviazione standard del logaritmo.",
            ),
            "without_jumps": _l(
                "Value without the jumps",
                "Valore senza i salti",
                M,
                "The same model with its other parameters unchanged; the difference mixes the "
                "jumps' shape with the variance they add.",
                "Lo stesso modello, con gli altri parametri invariati; la differenza unisce la "
                "forma dei salti e la varianza che aggiungono.",
            ),
            "without_jumps_error": _l(
                "Standard error without the jumps",
                "Errore standard senza i salti",
                M,
                "Empty where that value is a formula's.",
                "Vuoto dove quel valore viene da una formula.",
            ),
            # American options under Heston (21.2)
            "european": _l(
                "The European option, by COS",
                "L'opzione europea, con COS",
                M,
                "The same contract exercised at expiry only; the difference is what the right to "
                "exercise early is worth.",
                "Lo stesso contratto esercitato solo alla scadenza; la differenza è quanto vale il "
                "diritto di esercitare prima.",
            ),
            "on_dates": _l(
                "Value exercised on dates only",
                "Valore se esercitata solo su date",
                M,
                "The grid's value with the same dates as the paths that check it.",
                "Il valore della griglia con le stesse date dei percorsi che la controllano.",
            ),
            "low_estimate": _l(
                "Low estimate on paths",
                "Stima bassa sui percorsi",
                M,
                "What a rule of exercise fitted on other paths earns: on average at or below the "
                "value.",
                "Quanto rende una regola di esercizio stimata su altri percorsi: in media non "
                "supera il valore.",
            ),
            "low_standard_error": _l(
                "Standard error of the low estimate", "Errore standard della stima bassa", M
            ),
            "high_estimate": _l(
                "High estimate on paths",
                "Stima alta sui percorsi",
                M,
                "From the dual problem: on average at or above the value.",
                "Dal problema duale: in media non sta sotto il valore.",
            ),
            "high_standard_error": _l(
                "Standard error of the high estimate", "Errore standard della stima alta", M
            ),
            "exercised_early": _l(
                "Paths exercised before expiry", "Percorsi esercitati prima della scadenza", P
            ),
            "exercise_dates": _l("Exercise dates", "Date di esercizio", K),
            "dates_without_rule": _l(
                "Dates never used to exercise",
                "Date mai usate per esercitare",
                K,
                "Too few paths in the money to fit the rule there.",
                "Troppo pochi percorsi in the money per stimare lì la regola.",
            ),
            "outer_paths": _l("Outer paths", "Percorsi esterni", K),
            "inner_paths": _l("Inner paths", "Percorsi interni", K),
            "one_sided_rows": _l(
                "Variances with one-sided differences",
                "Varianze con differenze da un solo lato",
                K,
                "Where the variance's drift dominates its noise.",
                "Dove la deriva della varianza domina il suo rumore.",
            ),
            "standard_error": _l("Standard error", "Errore standard", M),
            "plain": _l(
                "Value without the control",
                "Valore senza il controllo",
                M,
                "The same paths, no control variate.",
                "Gli stessi percorsi, senza variabile di controllo.",
            ),
            "plain_standard_error": _l(
                "Standard error without the control", "Errore standard senza il controllo", M
            ),
            "bias": _l(
                "Bias by halving the step",
                "Bias dimezzando il passo",
                M,
                "These steps less half as many, on the same numbers: the coarser run's bias.",
                "Questi passi meno la metà, sugli stessi numeri: il bias del calcolo più "
                "grossolano.",
            ),
            "bias_standard_error": _l("Standard error of the bias", "Errore standard del bias", M),
            "cos_vanilla": _l(
                "Vanilla by COS",
                "Vanilla con COS",
                M,
                "The contract without its barrier: the reference, or the control's mean.",
                "Il contratto senza barriera: il riferimento, o la media del controllo.",
            ),
            "control_correlation": _l(
                "Correlation with the control", "Correlazione con il controllo", C
            ),
            "variance_ratio": _l(
                "Variance reduction",
                "Riduzione della varianza",
                R,
                "The plain estimator's variance over this one's.",
                "La varianza dello stimatore semplice su quella di questo.",
            ),
            "scheme": _l(
                "Scheme",
                "Schema",
                T,
                "qe_m: QE with the martingale correction; qe: without; euler: full truncation.",
                "qe_m: QE con la correzione di martingala; qe: senza; euler: troncamento completo.",
            ),
            "style": _l("Exercise", "Esercizio", T),
            "barrier": _l("Barrier", "Barriera", T),
            "barrier_level": _l("Barrier level", "Livello della barriera", M),
            "barrier_upper": _l(
                "Upper barrier",
                "Barriera alta",
                M,
                "With two barriers; the barrier level is then the lower one.",
                "Con due barriere; il livello della barriera è allora quello basso.",
            ),
            "barrier_watched": _l(
                "Barrier watched",
                "Barriera osservata",
                T,
                "Empty when it counts for the whole life.",
                "Vuoto quando conta per tutta la vita.",
            ),
            "method": _l("Method", "Metodo", T),
            "steps": _l(
                "Steps",
                "Passi",
                K,
                "A tree's steps, or a grid's steps in the spot.",
                "I passi di un albero, o quelli di una griglia nello spot.",
            ),
            "time_steps": _l("Time steps", "Passi nel tempo", K),
            "price_standard_error": _l(
                "Standard error of the value",
                "Errore standard del valore",
                M,
                "A Monte Carlo value is an estimate: its standard error says how far it may be.",
                "Un valore Monte Carlo è una stima: l'errore standard dice quanto può scostarsi.",
            ),
            "price_lower": _l("Value: 95 % interval, low", "Valore: intervallo al 95 %, basso", M),
            "price_upper": _l("Value: 95 % interval, high", "Valore: intervallo al 95 %, alto", M),
            "delta_standard_error": _l("Standard error of delta", "Errore standard del delta", N),
            "gamma_standard_error": _l("Standard error of gamma", "Errore standard del gamma", N),
            "vega_standard_error": _l("Standard error of vega", "Errore standard del vega", M),
            "theta_standard_error": _l("Standard error of theta", "Errore standard del theta", M),
            "rho_standard_error": _l("Standard error of rho", "Errore standard del rho", M),
            "generator": _l(
                "Numbers",
                "Numeri",
                T,
                "pseudo: pseudo-random numbers; sobol: scrambled Sobol points.",
                "pseudo: numeri pseudo-casuali; sobol: punti di Sobol rimescolati.",
            ),
            "paths": _l(
                "Paths", "Percorsi", K, "Per scrambling with Sobol.", "Per ripetizione con Sobol."
            ),
            "replications": _l("Sobol scramblings", "Ripetizioni di Sobol", K),
            "antithetic": _l("Antithetic pairs", "Coppie antitetiche", B),
            "control_variate": _l("Control variate", "Variabile di controllo", B),
            "payoff": _l("Payoff", "Payoff", T),
            "approximation": _l(
                "Approximation",
                "Approssimazione",
                B,
                "True for a barrier watched on dates: Broadie, Glasserman and Kou's shift.",
                "Vero per una barriera osservata su date: lo spostamento di Broadie, "
                "Glasserman e Kou.",
            ),
            "dates": _l(
                "Monitoring dates",
                "Date di osservazione",
                K,
                "Empty when the path is watched continuously.",
                "Vuoto quando il percorso è osservato in continuo.",
            ),
            "greeks": _l(
                "Greeks by",
                "Greche con",
                T,
                "bump: central bumps on the same numbers; likelihood_ratio: for a payoff that "
                "jumps.",
                "bump: variazioni centrate sugli stessi numeri; likelihood_ratio: per un payoff "
                "che salta.",
            ),
            "closed_form": _l("Closed form", "Formula chiusa", M),
            "closed_form_kind": _l(
                "Closed form is",
                "La formula chiusa è",
                T,
                "exact, BGK approximation, or none.",
                "esatta, approssimazione BGK, o assente.",
            ),
            "continuous": _l(
                "Watched continuously",
                "Osservata in continuo",
                M,
                "The same contract watched continuously, in closed form.",
                "Lo stesso contratto osservato in continuo, in formula chiusa.",
            ),
            "control": _l(
                "Control",
                "Controllo",
                T,
                "terminal: the discounted terminal price; geometric: the geometric average's "
                "payoff.",
                "terminal: il prezzo finale scontato; geometric: il payoff della media geometrica.",
            ),
        },
    ),
    ("option_pricing", "smile"): TableLabels(
        "The model's smile",
        "Lo smile del modello",
        {
            "moneyness": _l(
                "Log-moneyness over the square root of the time",
                "Log-moneyness sulla radice del tempo",
                N,
                "ln(strike / forward) / sqrt(T): the same grid at every expiry.",
                "ln(strike / forward) / sqrt(T): la stessa griglia a ogni scadenza.",
            ),
            "log_moneyness": _l(
                "Log-moneyness",
                "Log-moneyness",
                N,
                "ln(strike / forward).",
                "ln(strike / forward).",
            ),
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "forward": _l("Forward", "Forward", M),
            "strike": _l("Strike", "Strike", M),
            "implied_volatility": _l(
                "Implied volatility",
                "Volatilità implicita",
                P,
                "Black-76's, of Heston's out-of-the-money value; empty where none gives it or "
                "where the value is too small to read.",
                "Quella di Black-76, del valore out-of-the-money di Heston; vuota dove nessuna lo "
                "dà o dove il valore è troppo piccolo per leggerla.",
            ),
            "without_jumps": _l(  # 21.3
                "Implied volatility without the jumps",
                "Volatilità implicita senza i salti",
                P,
                "The same model with its other parameters unchanged.",
                "Lo stesso modello, con gli altri parametri invariati.",
            ),
        },
    ),
    ("option_pricing", "jumps"): TableLabels(  # 21.3
        "The jumps by each expiry",
        "I salti entro ogni scadenza",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "years": _l("Years to expiry", "Anni alla scadenza", Y),
            "intensity": _l("Jumps a year, on average", "Salti all'anno, in media", N),
            "average": _l(
                "Average jump",
                "Salto medio",
                P,
                "As a share of the price: below zero, a fall.",
                "Come quota del prezzo: sotto zero, un calo.",
            ),
            "volatility": _l(
                "Spread of the jumps",
                "Dispersione dei salti",
                P,
                "The standard deviation of a jump's logarithm.",
                "La deviazione standard del logaritmo di un salto.",
            ),
            "log_mean": _l(
                "Mean of a jump's logarithm",
                "Media del logaritmo di un salto",
                N,
                "The number many papers state instead of the average jump.",
                "Il numero che molti articoli danno al posto del salto medio.",
            ),
            "yearly_variance": _l(
                "Variance the jumps add in a year",
                "Varianza che i salti aggiungono in un anno",
                N,
                "To compare with the model's own variance.",
                "Da confrontare con la varianza del modello.",
            ),
            "expected_jumps": _l("Jumps expected by expiry", "Salti attesi entro la scadenza", N),
            "no_jump": _l(
                "Chance of no jump by expiry", "Probabilità di nessun salto entro la scadenza", P
            ),
        },
    ),
    ("option_pricing", "step_bias"): TableLabels(
        "The schemes' bias as the step shrinks",
        "Il bias degli schemi al ridursi del passo",
        {
            "steps": _l("Steps", "Passi", K),
            "series": _l("Contract and scheme", "Contratto e schema", T),
            "contract": _l("Contract", "Contratto", T),
            "scheme": _l(
                "Scheme",
                "Schema",
                T,
                "qe_m: QE with the martingale correction; qe: without; euler: full truncation.",
                "qe_m: QE con la correzione di martingala; qe: senza; euler: troncamento completo.",
            ),
            "value": _l(
                "Value at these steps",
                "Valore a questi passi",
                M,
                "Without the control, so that the scheme's bias shows.",
                "Senza il controllo, perché si veda il bias dello schema.",
            ),
            "standard_error": _l("Standard error", "Errore standard", M),
            "bias": _l(
                "Bias by halving the step",
                "Bias dimezzando il passo",
                M,
                "These steps less half as many, on the same numbers.",
                "Questi passi meno la metà, sugli stessi numeri.",
            ),
            "bias_standard_error": _l("Standard error of the bias", "Errore standard del bias", M),
            "reference": _l(
                "COS",
                "COS",
                M,
                "The vanilla's value by the characteristic function; none for a barrier.",
                "Il valore della vanilla dalla funzione caratteristica; nessuno per una barriera.",
            ),
            "difference": _l("Paths less COS", "Percorsi meno COS", M),
        },
    ),
    ("option_pricing", "greeks"): TableLabels(
        "Each Greek by each estimator",
        "Ogni greca con ogni stimatore",
        {
            "id": _l("Greek and estimator", "Greca e stimatore", T),
            "contract": _l("Contract", "Contratto", T),
            "greek": _l("Greek", "Greca", T),
            "estimator": _l(
                "Estimator",
                "Stimatore",
                T,
                "Pathwise (mixed for gamma) or likelihood ratio, on the same paths.",
                "Pathwise (misto per gamma) o likelihood ratio, sugli stessi percorsi.",
            ),
            "estimate": _l("Estimate", "Stima", N),
            "standard_error": _l("Standard error", "Errore standard", N),
            "closed_form": _l("Closed form", "Formula chiusa", N),
            "distance": _l(
                "Distance (standard errors)",
                "Distanza (errori standard)",
                N,
                "The estimate minus the closed form, in standard errors.",
                "La stima meno la formula chiusa, in errori standard.",
            ),
            "variance_per_path": _l(
                "Variance per path",
                "Varianza per percorso",
                N,
                "The estimator's variance for one path: the lower, the fewer paths it needs.",
                "La varianza dello stimatore per un percorso: più è bassa, meno percorsi servono.",
            ),
        },
    ),
    ("option_pricing", "variance_reduction"): TableLabels(
        "What each technique saves",
        "Cosa risparmia ogni tecnica",
        {
            "technique": _l("Technique", "Tecnica", T),
            "contract": _l("Contract", "Contratto", T),
            "generator": _l("Numbers", "Numeri", T),
            "antithetic": _l("Antithetic pairs", "Coppie antitetiche", B),
            "control_variate": _l("Control variate", "Variabile di controllo", B),
            "paths": _l(
                "Paths", "Percorsi", K, "Per scrambling with Sobol.", "Per ripetizione con Sobol."
            ),
            "replications": _l("Sobol scramblings", "Ripetizioni di Sobol", K),
            "value": _l("Estimate", "Stima", M),
            "standard_error": _l("Standard error", "Errore standard", M),
            "variance_ratio": _l(
                "Variance ratio",
                "Rapporto di varianza",
                N,
                "Plain pseudo-random variance over this one's at the same numbers: how many "
                "times fewer paths it needs.",
                "La varianza dei numeri pseudo-casuali semplici su quella di questa tecnica, a "
                "parità di numeri: quante volte meno percorsi le servono.",
            ),
            "closed_form": _l("Closed form", "Formula chiusa", M),
            "control": _l("Control", "Controllo", T),
        },
    ),
    ("option_pricing", "convergence"): TableLabels(
        "The value as the steps grow",
        "Il valore al crescere dei passi",
        {
            "steps": _l("Steps", "Passi", K),
            "paths": _l(
                "Paths", "Percorsi", K, "Per scrambling with Sobol.", "Per ripetizione con Sobol."
            ),
            "standard_error": _l("Standard error", "Errore standard", M),
            "lower": _l("95 % interval, low", "Intervallo al 95 %, basso", M),
            "upper": _l("95 % interval, high", "Intervallo al 95 %, alto", M),
            "contract": _l("Contract", "Contratto", T),
            "time_steps": _l("Time steps", "Passi nel tempo", K),
            "variance_steps": _l("Steps in the variance", "Passi nella varianza", K),
            "value": _l("Value at these steps", "Valore a questi passi", M),
            "reference": _l(
                "Closed form",
                "Formula chiusa",
                M,
                "Black-Scholes, the barrier formula or, under Heston, COS; none for American "
                "options, nor for a barrier under Heston.",
                "Black-Scholes, la formula delle barriere o, con Heston, COS; nessuna per le "
                "americane, né per una barriera con Heston.",
            ),
            "difference": _l("Difference from the closed form", "Differenza dalla formula", M),
        },
    ),
    ("option_pricing", "exercise_boundary"): TableLabels(
        "Early-exercise boundary",
        "Frontiera di esercizio anticipato",
        {
            "years": _l("Years from today", "Anni da oggi", Y),
            "contract": _l("Contract", "Contratto", T),
            "variance": _l("Variance today", "Varianza di partenza", N),
            "critical_spot": _l(
                "Critical spot",
                "Spot critico",
                M,
                "A put is exercised at or below it, a call at or above it.",
                "Una put si esercita a questo spot o sotto, una call a questo spot o sopra.",
            ),
        },
    ),
    ("option_pricing", "checks"): TableLabels(
        "Each value checked a second way",
        "Ogni valore controllato in un secondo modo",
        {
            "id": _l("Check", "Controllo", T),
            "check": _l("What is checked", "Cosa si controlla", T),
            "contract": _l("Contract", "Contratto", T),
            "value": _l("Value", "Valore", N),
            "second_route": _l(
                "Second route",
                "Secondo calcolo",
                N,
                "Put-call parity, a central finite difference or the implied "
                "volatility's round trip.",
                "Parità put-call, una differenza finita centrata o il ritorno "
                "dalla volatilità implicita.",
            ),
            "difference": _l("Difference", "Differenza", N),
            "tolerance": _l("Tolerance", "Tolleranza", N),
            "passed": _l("Within the tolerance", "Entro la tolleranza", B),
        },
    ),
    ("option_pricing", "profiles"): TableLabels(
        "Value and Greeks across the spot",
        "Valore e greche al variare dello spot",
        {
            "spot": _l("Spot", "Spot", M),
            "contract": _l("Contract", "Contratto", T),
            "value": _l("Model value today", "Valore di modello oggi", M),
            "payoff_at_expiry": _l("Payoff at expiry", "Valore a scadenza", M),
            "delta": _l("Delta", "Delta", N),
            "gamma": _l("Gamma", "Gamma", N),
            "vega": _l("Vega (per 1.00 of volatility)", "Vega (per 1,00 di volatilità)", M),
            "standard_error": _l("Standard error of the value", "Errore standard del valore", M),
            "delta_standard_error": _l("Standard error of delta", "Errore standard del delta", N),
            "closed_form": _l("Closed form", "Formula chiusa", M),
            "closed_form_delta": _l("Closed form's delta", "Delta della formula chiusa", N),
        },
    ),
    ("option_pricing", "position"): TableLabels(  # 17.7c
        "The position across the spot",
        "La posizione al variare dello spot",
        {
            "spot": _l("Spot", "Spot", M),
            "value": _l("Value today", "Valore oggi", M),
            "payoff_at_expiry": _l("Payoff at expiry", "Valore a scadenza", M),
            "profit_at_expiry": _l(
                "Profit at expiry, at face value",
                "Profitto a scadenza, a valore facciale",
                M,
                "The payoff at expiry less the cost today, not carried at the rate, without "
                "the underlying's dividends.",
                "Il valore a scadenza meno il costo di oggi, non capitalizzato al tasso, senza "
                "i dividendi del sottostante.",
            ),
            "delta": _l("Delta", "Delta", N),
            "gamma": _l("Gamma", "Gamma", N),
            "vega": _l("Vega (per 1.00 of volatility)", "Vega (per 1,00 di volatilità)", M),
            "theta": _l("Theta (a year)", "Theta (annuo)", M),
        },
    ),
    ("option_pricing", "position_summary"): TableLabels(  # 17.7c
        "The position: cost, Greeks and expiry",
        "La posizione: costo, greche e scadenza",
        {
            "measure": _l("Measure", "Misura", T),
            "value": _l("Value", "Valore", N),
        },
    ),
    ("options_lab", "legs"): TableLabels(  # 22.10c
        "Your options, one by one",
        "Le tue opzioni, una per una",
        {
            "leg": _l("Option", "Opzione", S),
            "side": _l("You", "Tu", S),
            "quantity": _l("How many", "Quante", N),
            "type": _l("Type", "Tipo", S),
            "style": _l("Exercise", "Esercizio", S),
            "strike": _l("Strike", "Strike", M),
            "strike_share": _l("Strike, on today's price", "Strike, sul prezzo di oggi", P),
            "expiry": _l("Expiry", "Scadenza", T),
            "days": _l("Days to expiry", "Giorni alla scadenza", K),
            "volatility": _l("Volatility used", "Volatilità usata", P),
            "price": _l(
                "Model value of one, per unit",
                "Valore di modello di una, per unità",
                M,
                "A model value, not a quote.",
                "Un valore di modello, non una quotazione.",
            ),
            "cost": _l(
                "What it costs",
                "Quanto costa",
                M,
                "Below zero: you receive it.",
                "Sotto zero: lo ricevi.",
            ),
            **_LAB_GREEKS,
        },
    ),
    ("options_lab", "summary"): TableLabels(
        "Cost, best and worst result",
        "Costo, risultato migliore e peggiore",
        {
            "basis": _l("Counted", "Conto", S),
            "cost": _l(
                "Cost today",
                "Costo oggi",
                M,
                "Below zero: you receive it.",
                "Sotto zero: lo ricevi.",
            ),
            "fees": _l("Fees", "Commissioni", M),
            "max_gain": _l(
                "Best result at the first expiry",
                "Risultato migliore alla prima scadenza",
                M,
                "\N{INFINITY} means it grows without limit with the price.",
                "\N{INFINITY} vuol dire che cresce senza limite con il prezzo.",
            ),
            "max_gain_spot": _l(
                "Price at which it is the best",
                "Prezzo a cui è il migliore",
                M,
                "Missing when the result only comes closer to it as the price rises.",
                "Manca quando il risultato ci si avvicina soltanto, man mano che il prezzo sale.",
            ),
            "max_loss": _l(
                "Worst result at the first expiry",
                "Risultato peggiore alla prima scadenza",
                M,
                "-\N{INFINITY} means the loss has no limit.",
                "-\N{INFINITY} vuol dire che la perdita non ha limite.",
            ),
            "max_loss_spot": _l("Price at which it is the worst", "Prezzo a cui è il peggiore", M),
            "horizon": _l("First expiry", "Prima scadenza", T),
            "days": _l("Days to it", "Giorni che mancano", K),
            "exact": _l(
                "Exact",
                "Esatto",
                B,
                "No: the options end on different days, and the results are searched.",
                "No: le opzioni finiscono in giorni diversi e i risultati sono cercati.",
            ),
        },
    ),
    ("options_lab", "break_evens"): TableLabels(
        "Prices at which you neither gain nor lose",
        "Prezzi a cui non guadagni e non perdi",
        {
            "break_even": _l("Break-even", "Pareggio", T),
            "basis": _l("Counted", "Conto", S),
            "spot": _l("Price at the first expiry", "Prezzo alla prima scadenza", M),
            "move": _l("From today's price", "Dal prezzo di oggi", P),
            "until": _l(
                "And up to",
                "E fino a",
                M,
                "The result is zero from the first price to this one.",
                "Il risultato è zero dal primo prezzo a questo.",
            ),
        },
    ),
    ("options_lab", "profile"): TableLabels(
        "The result at every price",
        "Il risultato a ogni prezzo",
        {
            "spot": _l("Price of the underlying", "Prezzo del sottostante", M),
            "profit_at_horizon": _l(
                "Result at the first expiry", "Risultato alla prima scadenza", M
            ),
            "net_profit_at_horizon": _l(
                "Result at the first expiry, after fees",
                "Risultato alla prima scadenza, dopo le commissioni",
                M,
            ),
            "profit_today": _l("Result today", "Risultato oggi", M),
            "value_today": _l("Value today", "Valore oggi", M),
            "value_at_horizon": _l("Value at the first expiry", "Valore alla prima scadenza", M),
            **_LAB_GREEKS,
        },
    ),
    ("options_lab", "what_if_volatility"): TableLabels(
        "Today, if the price and the volatility move",
        "Oggi, se si muovono il prezzo e la volatilità",
        _MOVES,
    ),
    ("options_lab", "what_if_time"): TableLabels(
        "As the days go by, if the price moves",
        "Col passare dei giorni, se il prezzo si muove",
        _MOVES,
    ),
    ("options_lab", "simulation"): TableLabels(
        "The same value on random paths",
        "Lo stesso valore su percorsi casuali",
        {
            "what": _l("What", "Cosa", S),
            "paths": _l("Paths", "Percorsi", K),
            "antithetic": _l("Mirrored paths", "Percorsi speculari", B),
            "value": _l("Estimate", "Stima", M),
            "standard_error": _l("Standard error", "Errore standard", M),
            "lower": _l("95 % interval, low", "Intervallo al 95 %, basso", M),
            "upper": _l("95 % interval, high", "Intervallo al 95 %, alto", M),
            "reference": _l("Formula", "Formula", M),
            "difference": _l("Difference", "Differenza", M),
            "variance_ratio": _l(
                "Variance saved by mirroring",
                "Varianza risparmiata dagli speculari",
                N,
                "2 means as precise as twice the paths.",
                "2 vuol dire preciso come con il doppio dei percorsi.",
            ),
        },
    ),
    ("options_lab", "checks"): TableLabels(
        "Each result checked a second way",
        "Ogni risultato controllato in un secondo modo",
        {
            "id": _l("Check", "Controllo", T),
            "check": _l("What is checked", "Cosa si controlla", T),
            "contract": _l("Option", "Opzione", S),
            "value": _l("Value", "Valore", N),
            "second_route": _l("Second route", "Secondo calcolo", N),
            "difference": _l("Difference", "Differenza", N),
            "tolerance": _l("Tolerance", "Tolleranza", N),
            "passed": _l("Within tolerance", "Entro la tolleranza", B),
            "note": _l("Note", "Nota", T),
        },
    ),
    ("option_pricing", "implied"): TableLabels(
        "Implied volatilities",
        "Volatilità implicite",
        {
            "contract": _l("Contract", "Contratto", T),
            "market_price": _l("Price given", "Prezzo dato", M),
            "implied_volatility": _l(
                "Implied volatility",
                "Volatilità implicita",
                P,
                "The volatility at which the model gives the price.",
                "La volatilità a cui il modello dà il prezzo.",
            ),
            "model_price": _l(
                "Model value at the stated volatility",
                "Valore di modello alla volatilità indicata",
                M,
            ),
        },
    ),
    ("hedging_lab", "frontier"): TableLabels(
        "Risk against cost as the hedge is rebalanced more often",
        "Rischio contro costo al crescere dei ribilanciamenti",
        {
            "rebalances": _l(
                "Rebalancing dates",
                "Date di ribilanciamento",
                K,
                "The dates the hedge is set, the start included.",
                "Le date in cui si fissa la copertura, inizio compreso.",
            ),
            "hedge": _l("Hedge", "Copertura", T),
            "hedge_volatility": _l(
                "Hedge volatility",
                "Volatilità della copertura",
                P,
                "The volatility of the Black-Scholes deltas.",
                "La volatilità dei delta di Black-Scholes.",
            ),
            "every_days": _l("Every (days)", "Ogni (giorni)", K),
            "mean_pnl": _l(
                "Mean P&L",
                "P&L medio",
                M,
                "Discounted to today, costs paid.",
                "Scontato a oggi, costi pagati.",
            ),
            "mean_pnl_standard_error": _l(
                "Standard error of the mean P&L", "Errore standard del P&L medio", M
            ),
            "sd_pnl": _l(
                "Standard deviation of the P&L",
                "Deviazione standard del P&L",
                M,
                "The hedge's width: what discrete dates and the world leave unhedged.",
                "L'ampiezza della copertura: ciò che date discrete e mondo lasciano scoperto.",
            ),
            "p1": _l("P&L, 1st percentile", "P&L, 1° percentile", M),
            "p5": _l("P&L, 5th percentile", "P&L, 5° percentile", M),
            "p50": _l("P&L, median", "P&L, mediana", M),
            "p95": _l("P&L, 95th percentile", "P&L, 95° percentile", M),
            "expected_shortfall_5": _l(
                "Expected shortfall at 5 %",
                "Expected shortfall al 5 %",
                M,
                "The mean of the worst 5 % of the P&Ls.",
                "La media del 5 % peggiore dei P&L.",
            ),
            "mean_cost": _l(
                "Mean cost", "Costo medio", M, "Discounted to today.", "Scontato a oggi."
            ),
            "mean_cost_standard_error": _l(
                "Standard error of the mean cost", "Errore standard del costo medio", M
            ),
            "mean_turnover": _l(
                "Mean traded value",
                "Valore scambiato medio",
                M,
                "The set-up, the rebalancing and the unwinding, not discounted.",
                "Apertura, ribilanciamenti e chiusura, non scontati.",
            ),
            "leading_sd": _l(
                "Width to leading order",
                "Ampiezza al primo ordine",
                M,
                "An approximation in the step, by quadrature: only where the hedge's volatility "
                "is the GBM world's.",
                "Un'approssimazione nel passo, per quadratura: solo dove la volatilità della "
                "copertura è quella del mondo GBM.",
            ),
            "leading_cost": _l(
                "Cost to leading order",
                "Costo al primo ordine",
                M,
                "An approximation in the step, by quadrature, with the set-up and the unwinding.",
                "Un'approssimazione nel passo, per quadratura, con apertura e chiusura.",
            ),
        },
    ),
    ("hedging_lab", "distribution"): TableLabels(
        "The P&L's distribution, hedge by hedge",
        "La distribuzione del P&L, copertura per copertura",
        {
            "pnl": _l("P&L (a bin's centre)", "P&L (centro della classe)", M),
            "series": _l("Hedge", "Copertura", T),
            "hedge_volatility": _l("Hedge volatility", "Volatilità della copertura", P),
            "every_days": _l("Every (days)", "Ogni (giorni)", K),
            "density": _l(
                "Density",
                "Densità",
                N,
                "The share of paths in the bin, per unit of P&L; the bins are shared.",
                "La quota di percorsi nella classe, per unità di P&L; le classi sono comuni.",
            ),
        },
    ),
    ("hedging_lab", "hedgers"): TableLabels(
        "Ways to hedge, compared on the same paths",
        "Modi di coprire, a confronto sugli stessi percorsi",
        {
            "mean_cost": _l("Mean cost", "Costo medio", M, "Discounted.", "Scontato."),
            "hedger": _l("Hedge", "Copertura", T),
            "detail": _l("Setting", "Impostazione", T),
            "every_days": _l(
                "Looked at every (days)",
                "Controllata ogni (giorni)",
                K,
                "With a band, a look is a trade only outside the band.",
                "Con una banda, si opera solo quando si è fuori dalla banda.",
            ),
            "risk_aversion": _l(
                "Risk aversion",
                "Avversione al rischio",
                N,
                "Per unit of currency: a higher one gives a narrower band.",
                "Per unità di valuta: più è alta, più la banda è stretta.",
            ),
            "half_width": _l("Band, shares either way", "Banda, azioni per lato", N),
            "sd_pnl": _l(
                "Standard deviation of the P&L",
                "Deviazione standard del P&L",
                M,
                "The hedge's width: the risk that is left.",
                "L'ampiezza della copertura: il rischio che resta.",
            ),
            "sd_pnl_standard_error": _l(
                "Standard error of that deviation", "Errore standard di quella deviazione", M
            ),
            "fixed_dates_sd": _l(
                "Fixed dates at the same cost",
                "Date fisse allo stesso costo",
                M,
                "Their standard deviation, read between the run's frequencies; empty when none "
                "costs as much.",
                "La loro deviazione standard, letta tra le frequenze dell'analisi; vuota quando "
                "nessuna costa altrettanto.",
            ),
            "ratio": _l(
                "Risk against those dates",
                "Rischio rispetto a quelle date",
                R,
                "Below 1, this hedge leaves less risk for the same cost.",
                "Sotto 1, questa copertura lascia meno rischio a parità di costo.",
            ),
            "mean_pnl": _l(
                "Mean P&L",
                "P&L medio",
                M,
                "Discounted to today, costs paid.",
                "Scontato a oggi, costi pagati.",
            ),
            "mean_pnl_standard_error": _l(
                "Standard error of the mean P&L", "Errore standard del P&L medio", M
            ),
            "p1": _l("P&L, 1st percentile", "P&L, 1° percentile", M),
            "p5": _l("P&L, 5th percentile", "P&L, 5° percentile", M),
            "p50": _l("P&L, median", "P&L, mediana", M),
            "p95": _l("P&L, 95th percentile", "P&L, 95° percentile", M),
            "expected_shortfall_5": _l(
                "Expected shortfall at 5 %",
                "Expected shortfall al 5 %",
                M,
                "The mean of the worst 5 % of the P&Ls.",
                "La media del 5 % peggiore dei P&L.",
            ),
            "mean_cost_standard_error": _l(
                "Standard error of the mean cost", "Errore standard del costo medio", M
            ),
            "mean_trades": _l(
                "Trades on a path, on average",
                "Operazioni per percorso, in media",
                N,
                "Before expiry, the start included; the second option's count on their own.",
                "Prima della scadenza, inizio compreso; quelle della seconda opzione contano a "
                "parte.",
            ),
            "units_limited": _l(
                "Second option at its limit",
                "Seconda opzione al limite",
                P,
                "The share of dates and paths where the units reached the limit.",
                "La quota di date e percorsi in cui le unità hanno raggiunto il limite.",
            ),
        },
    ),
    ("hedging_lab", "checks"): TableLabels(
        "Each simulation checked against an identity",
        "Ogni simulazione controllata con un'identità",
        {
            "id": _l("Check", "Controllo", T),
            "check": _l("What is checked", "Cosa si controlla", T),
            "series": _l("Hedge", "Copertura", T),
            "value": _l("Value", "Valore", M),
            "second_route": _l(
                "Second route",
                "Secondo calcolo",
                M,
                "The premium less the world's value, the costs paid, or Lewis's integral.",
                "Il premio meno il valore nel mondo, i costi pagati, o l'integrale di Lewis.",
            ),
            "difference": _l("Difference", "Differenza", M),
            "tolerance": _l("Tolerance", "Tolleranza", M),
            "passed": _l("Within the tolerance", "Entro la tolleranza", B),
            "note": _l("Note", "Nota", T),
        },
    ),
    ("vol_surface", "quotes"): TableLabels(
        "Quotes, and which entered the fit",
        "Quotazioni, e quali sono entrate nell'adattamento",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "strike": _l("Strike", "Strike", M),
            "type": _l("Call or put", "Call o put", T),
            "bid": _l("Bid", "Denaro", M),
            "ask": _l("Ask", "Lettera", M),
            "forward": _l("Forward", "Forward", M),
            "log_moneyness": _l(
                "Log-moneyness",
                "Log-moneyness",
                N,
                "ln(strike / forward).",
                "ln(strike / forward).",
            ),
            "bid_volatility": _l("Bid's implied volatility", "Volatilità implicita del denaro", P),
            "mid_volatility": _l(
                "Mid's implied volatility",
                "Volatilità implicita del medio",
                P,
                "Black-76 on the expiry's forward and discount factor.",
                "Black-76 sul forward e sul fattore di sconto della scadenza.",
            ),
            "ask_volatility": _l(
                "Ask's implied volatility", "Volatilità implicita della lettera", P
            ),
            "used": _l("Entered the fit", "Entrata nell'adattamento", B),
            "reason": _l("Why not", "Perché no", T),
        },
    ),
    ("vol_surface", "forwards"): TableLabels(
        "Forwards and discount factors",
        "Forward e fattori di sconto",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "discount": _l("Discount factor", "Fattore di sconto", N),
            "forward": _l("Forward", "Forward", M),
            "rate": _l("Rate implied", "Tasso implicito", P),
            "largest_residual": _l(
                "Largest parity residual",
                "Residuo di parità più grande",
                M,
                "Call minus put, less the line, at the strikes used.",
                "Call meno put, meno la retta, agli strike usati.",
            ),
        },
    ),
    ("vol_surface", "fit"): TableLabels(
        "The fit per expiry",
        "L'adattamento per scadenza",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "quotes": _l("Quotes fitted", "Quotazioni adattate", K),
            "a": _l("SVI a", "SVI a", N),
            "b": _l("SVI b", "SVI b", N),
            "m": _l("SVI m", "SVI m", N),
            "rho": _l("SVI rho", "SVI rho", N),
            "sigma": _l("SVI sigma", "SVI sigma", N),
            "rmse_points": _l(
                "Root mean square error (volatility points)",
                "Errore quadratico medio (punti di volatilità)",
                N,
            ),
            "largest_error_points": _l(
                "Largest error (volatility points)", "Errore più grande (punti di volatilità)", N
            ),
            "inside_spread": _l(
                "Share inside the bid-ask range",
                "Quota dentro la forchetta denaro-lettera",
                P,
            ),
            "lowest_strike_k": _l(
                "Lowest quoted log-moneyness", "Log-moneyness quotata più bassa", N
            ),
            "highest_strike_k": _l(
                "Highest quoted log-moneyness", "Log-moneyness quotata più alta", N
            ),
        },
    ),
    ("vol_surface", "checks"): TableLabels(
        "Static arbitrage, checked on a grid",
        "Arbitraggio statico, controllato su una griglia",
        {
            "check": _l(
                "What is checked",
                "Cosa si controlla",
                T,
                "butterfly: g within an expiry; calendar: total variance across two; forward: "
                "parity against the true forward (synthetic quotes).",
                "butterfly: g in una scadenza; calendar: varianza totale fra due; forward: la "
                "parità contro il forward vero (quotazioni sintetiche).",
            ),
            "expiry": _l("Expiry", "Scadenza", T),
            "later_expiry": _l("Later expiry", "Scadenza successiva", T),
            "value": _l(
                "Smallest value",
                "Valore più piccolo",
                N,
                "g's minimum, the smallest gap in total variance, or the forward's relative gap.",
                "Il minimo di g, il divario più piccolo di varianza totale, o lo scarto relativo "
                "del forward.",
            ),
            "at_log_moneyness": _l("At log-moneyness", "Alla log-moneyness", N),
            "inside_quotes": _l(
                "Violation inside the quoted strikes",
                "Violazione dentro gli strike quotati",
                B,
                "Outside them, the fit's wings decide, not the quotes.",
                "Fuori, decidono le ali dell'adattamento, non le quotazioni.",
            ),
            "left_wing": _l("Left wing's slope", "Pendenza dell'ala sinistra", N),
            "right_wing": _l("Right wing's slope", "Pendenza dell'ala destra", N),
            "passed": _l("Passed", "Superato", B),
            "detail": _l("Result", "Esito", T),
        },
    ),
    ("vol_surface", "surface"): TableLabels(
        "The implied surface",
        "La superficie implicita",
        {
            "log_moneyness": _l("Log-moneyness", "Log-moneyness", N),
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "strike": _l("Strike", "Strike", M),
            "implied_volatility": _l("Implied volatility", "Volatilità implicita", P),
            "total_variance": _l("Total implied variance", "Varianza implicita totale", N),
        },
    ),
    ("vol_surface", "local_volatility"): TableLabels(
        "Local volatility",
        "Volatilità locale",
        {
            "log_moneyness": _l("Log-moneyness", "Log-moneyness", N),
            "time": _l("Years", "Anni", Y),
            "expiry": _l("Expiry (empty between expiries)", "Scadenza (vuota fra le scadenze)", T),
            "strike": _l("Strike", "Strike", M),
            "local_volatility": _l(
                "Local volatility",
                "Volatilità locale",
                P,
                "Dupire's, from the surface's exact derivatives.",
                "Quella di Dupire, dalle derivate esatte della superficie.",
            ),
            "implied_volatility": _l("Implied volatility", "Volatilità implicita", P),
            "reason": _l("Why not defined", "Perché non è definita", T),
        },
    ),
    ("vol_surface", "round_trip"): TableLabels(
        "Each quote valued back under local volatility",
        "Ogni quotazione rivalutata sotto volatilità locale",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "strike": _l("Strike", "Strike", M),
            "type": _l("Call or put", "Call o put", T),
            "surface_volatility": _l(
                "Surface's implied volatility", "Volatilità della superficie", P
            ),
            "grid_value": _l("Grid value", "Valore sulla griglia", M),
            "grid_volatility": _l(
                "Volatility the grid implies", "Volatilità implicita dalla griglia", P
            ),
            "grid_gap_points": _l(
                "Grid less surface (volatility points)",
                "Griglia meno superficie (punti di volatilità)",
                N,
            ),
            "monte_carlo_value": _l("Monte Carlo value", "Valore Monte Carlo", M),
            "standard_error": _l("Standard error", "Errore standard", M),
            "bias_estimate": _l(
                "Monte Carlo's bias, estimated",
                "Distorsione del Monte Carlo, stimata",
                M,
                "Minus the change from half the steps, on the same increments.",
                "Meno la variazione rispetto a metà dei passi, sugli stessi incrementi.",
            ),
            "monte_carlo_volatility": _l(
                "Volatility Monte Carlo implies", "Volatilità implicita dal Monte Carlo", P
            ),
            "monte_carlo_gap_points": _l(
                "Monte Carlo less surface (volatility points)",
                "Monte Carlo meno superficie (punti di volatilità)",
                N,
            ),
            "reason": _l("Why not valued", "Perché non valutata", T),
        },
    ),
    ("vol_surface", "heston"): TableLabels(
        "Heston calibrated to the quotes",
        "Heston calibrato sulle quotazioni",
        {
            "v0": _l("v0, today's variance", "v0, la varianza di oggi", N),
            "kappa": _l("kappa, the speed of mean reversion", "kappa, la velocità di ritorno", N),
            "theta": _l("theta, the long-run variance", "theta, la varianza di lungo periodo", N),
            "sigma": _l(
                "sigma, the volatility of variance", "sigma, la volatilità della varianza", N
            ),
            "rho": _l(
                "rho, the spot-variance correlation", "rho, la correlazione spot-varianza", C
            ),
            "feller_gap": _l(
                "Feller gap",
                "Scarto di Feller",
                N,
                "2 kappa theta - sigma^2: below zero, the variance can reach 0. Reported, not "
                "imposed.",
                "2 kappa theta - sigma^2: sotto zero, la varianza può toccare 0. Riportato, non "
                "imposto.",
            ),
            "quotes": _l("Quotes fitted", "Quotazioni adattate", K),
            "rmse_points": _l(
                "Root mean square error (volatility points)",
                "Errore quadratico medio (punti di volatilità)",
                N,
            ),
            "largest_error_points": _l(
                "Largest error (volatility points)", "Errore più grande (punti di volatilità)", N
            ),
            "inside_spread": _l(
                "Share inside the bid-ask range", "Quota dentro la forchetta denaro-lettera", P
            ),
            "condition_number": _l(
                "Condition number of J'J",
                "Numero di condizione di J'J",
                N,
                "Large: some combination of parameters barely moves the fit.",
                "Grande: qualche combinazione di parametri sposta appena l'adattamento.",
            ),
            "starts": _l("Starts", "Partenze", K),
            "redraws": _l("Redraws within the spread", "Riestrazioni nello spread", K),
        },
    ),
    ("vol_surface", "heston_fit"): TableLabels(
        "Each quote against Heston",
        "Ogni quotazione contro Heston",
        {
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "strike": _l("Strike", "Strike", M),
            "type": _l("Call or put", "Call o put", T),
            "log_moneyness": _l("Log-moneyness", "Log-moneyness", N),
            "quote_volatility": _l("Mid's implied volatility", "Volatilità implicita del medio", P),
            "bid_volatility": _l("Bid's implied volatility", "Volatilità implicita del denaro", P),
            "ask_volatility": _l(
                "Ask's implied volatility", "Volatilità implicita della lettera", P
            ),
            "model_volatility": _l(
                "Heston's implied volatility", "Volatilità implicita di Heston", P
            ),
            "error_points": _l(
                "Heston less the quote (volatility points)",
                "Heston meno la quotazione (punti di volatilità)",
                N,
            ),
            "inside_spread": _l(
                "Inside the bid-ask range", "Dentro la forchetta denaro-lettera", B
            ),
        },
    ),
    ("vol_surface", "heston_stability"): TableLabels(
        "How firmly the quotes fix Heston",
        "Quanto le quotazioni fissano Heston",
        {
            "part": _l(
                "Part",
                "Parte",
                T,
                "start: one start's end point; redraw: one redraw's fit; redraws: their "
                "percentiles.",
                "start: dove arriva una partenza; redraw: l'adattamento di una riestrazione; "
                "redraws: i loro percentili.",
            ),
            "row": _l("Row", "Riga", T),
            "start_v0": _l("Start: v0", "Partenza: v0", N),
            "start_kappa": _l("Start: kappa", "Partenza: kappa", N),
            "start_theta": _l("Start: theta", "Partenza: theta", N),
            "start_sigma": _l("Start: sigma", "Partenza: sigma", N),
            "start_rho": _l("Start: rho", "Partenza: rho", C),
            "v0": _l("v0", "v0", N),
            "kappa": _l("kappa", "kappa", N),
            "theta": _l("theta", "theta", N),
            "sigma": _l("sigma", "sigma", N),
            "rho": _l("rho", "rho", C),
            "feller_gap": _l("Feller gap", "Scarto di Feller", N),
            "rmse_points": _l(
                "Root mean square error (volatility points)",
                "Errore quadratico medio (punti di volatilità)",
                N,
            ),
            "evaluations": _l("Model evaluations", "Valutazioni del modello", K),
        },
    ),
    ("vol_surface", "mixing_prices"): TableLabels(
        "Values between local volatility and Heston",
        "Valori tra volatilità locale e Heston",
        {
            "mixing": _l(
                "Mixing weight",
                "Peso del miscuglio",
                N,
                "The share kept of Heston's volatility of variance: 0 is local volatility.",
                "La quota tenuta della volatilità della varianza di Heston: 0 è la volatilità "
                "locale.",
            ),
            "contract": _l("Contract", "Contratto", T),
            "value": _l(
                "Value",
                "Valore",
                M,
                "A model value, not a quote. Every weight reprices the surface.",
                "Un valore di modello, non una quotazione. Ogni peso riprezza la superficie.",
            ),
            "standard_error": _l(
                "Standard error",
                "Errore standard",
                M,
                "The paths' alone, without the noise of the leverage.",
                "Solo dei percorsi, senza il rumore della leva.",
            ),
            "bias": _l(
                "Bias by halving the steps",
                "Bias dimezzando i passi",
                M,
                "This value less the one with half the steps, the leverage included.",
                "Questo valore meno quello con metà dei passi, leva compresa.",
            ),
            "local_volatility_value": _l(
                "Value under local volatility", "Valore sotto volatilità locale", M
            ),
            "heston_value": _l("Value under Heston", "Valore sotto Heston", M),
            "largest_error_points": _l(
                "Largest error on the surface (volatility points)",
                "Errore più grande sulla superficie (punti di volatilità)",
                N,
            ),
            "reason": _l("Why not valued", "Perché non valutato", T),
        },
    ),
    ("vol_surface", "repricing"): TableLabels(
        "The surface's own options under each weight",
        "Le opzioni della superficie sotto ogni peso",
        {
            "mixing": _l("Mixing weight", "Peso del miscuglio", N),
            "expiry": _l("Expiry", "Scadenza", T),
            "time": _l("Years to expiry", "Anni alla scadenza", Y),
            "strike": _l("Strike", "Strike", M),
            "deviations": _l(
                "Distance from the forward (standard deviations)",
                "Distanza dal forward (deviazioni standard)",
                N,
            ),
            "surface_volatility": _l(
                "The surface's implied volatility", "Volatilità implicita della superficie", P
            ),
            "model_volatility": _l(
                "The model's implied volatility", "Volatilità implicita del modello", P
            ),
            "error_points": _l(
                "Model less surface (volatility points)",
                "Modello meno superficie (punti di volatilità)",
                N,
            ),
            "standard_error_points": _l(
                "Its standard error (volatility points)",
                "Il suo errore standard (punti di volatilità)",
                N,
            ),
        },
    ),
    ("vol_surface", "leverage"): TableLabels(
        "The leverage function",
        "La funzione di leva",
        {
            "mixing": _l("Mixing weight", "Peso del miscuglio", N),
            "time": _l("Years from today", "Anni da oggi", Y),
            "expiry": _l("Expiry", "Scadenza", T),
            "log_moneyness": _l("Log-moneyness", "Log-moneyness", N),
            "strike": _l("Price", "Prezzo", M),
            "leverage": _l(
                "Leverage",
                "Leva",
                N,
                "What Heston's volatility is multiplied by, only where the particles are.",
                "Per quanto si moltiplica la volatilità di Heston, solo dove ci sono particelle.",
            ),
        },
    ),
    ("vol_surface", "prices"): TableLabels(
        "Values under local volatility",
        "Valori sotto volatilità locale",
        {
            "contract": _l("Contract", "Contratto", T),
            "type": _l("Call or put", "Call o put", T),
            "strike": _l("Strike", "Strike", M),
            "expiry": _l("Expiry", "Scadenza", T),
            "barrier": _l("Barrier", "Barriera", T),
            "level": _l("Barrier level", "Livello della barriera", M),
            "local_volatility_value": _l(
                "Value under local volatility",
                "Valore sotto volatilità locale",
                M,
                "A model value, not a quote.",
                "Un valore di modello, non una quotazione.",
            ),
            "delta": _l("Delta", "Delta", N),
            "gamma": _l("Gamma", "Gamma", N),
            "vega": _l(
                "Vega (per 1.00 of a parallel shift of implied volatility)",
                "Vega (per 1,00 di uno spostamento parallelo della volatilità implicita)",
                M,
            ),
            "atm_volatility": _l("At-the-money volatility", "Volatilità at-the-money", P),
            "black_scholes_atm": _l(
                "Black-Scholes at the at-the-money volatility",
                "Black-Scholes alla volatilità at-the-money",
                M,
            ),
            "strike_volatility": _l(
                "The strike's implied volatility", "Volatilità implicita dello strike", P
            ),
            "black_scholes_strike": _l(
                "Black-Scholes at the strike's volatility",
                "Black-Scholes alla volatilità dello strike",
                M,
            ),
            "smile_effect": _l(
                "Local volatility less Black-Scholes at the strike",
                "Volatilità locale meno Black-Scholes allo strike",
                M,
                "Zero for a vanilla, by the round trip; for a barrier, what the smile costs.",
                "Zero per una vanilla, per il ritorno; per una barriera, quanto costa lo smile.",
            ),
            # Heston on the same quotes (17.6c)
            "heston_value": _l(
                "Value under Heston",
                "Valore sotto Heston",
                M,
                "Calibrated to the same quotes: a vanilla by COS, a barrier on paths.",
                "Calibrato sulle stesse quotazioni: una vanilla con COS, una barriera sui "
                "percorsi.",
            ),
            "heston_standard_error": _l(
                "Heston's standard error",
                "Errore standard di Heston",
                M,
                "On paths only.",
                "Solo sui percorsi.",
            ),
            "heston_bias": _l(
                "Heston's bias by halving the step", "Bias di Heston dimezzando il passo", M
            ),
            "heston_method": _l("Heston's method", "Metodo di Heston", T),
            "heston_p5": _l(
                "Heston, 5th percentile over the redraws",
                "Heston, 5° percentile sulle riestrazioni",
                M,
                "Quotes redrawn within the spread, each recalibrated.",
                "Quotazioni riestratte nello spread, ognuna ricalibrata.",
            ),
            "heston_p50": _l(
                "Heston, median over the redraws", "Heston, mediana sulle riestrazioni", M
            ),
            "heston_p95": _l(
                "Heston, 95th percentile over the redraws",
                "Heston, 95° percentile sulle riestrazioni",
                M,
            ),
            "heston_reason": _l("Why Heston gives no value", "Perché Heston non dà valore", T),
            "model_gap": _l(
                "Heston less local volatility",
                "Heston meno volatilità locale",
                M,
                "Two models fitted to the same quotes, on the same contract.",
                "Due modelli adattati alle stesse quotazioni, sullo stesso contratto.",
            ),
            "reason": _l("Why not valued", "Perché non valutato", T),
        },
    ),
}

"""The words of the catalogue's cards: a question and a line for every shipped analysis (22.18, C).

One block per analysis: its id, then the question and the line in English, then in Italian. The
lines say what the analysis does, never what it found: a study's answer comes from its run.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["CARDS", "Card", "card"]


class Card(NamedTuple):
    """What a card says in one language."""

    question: str
    line: str


_TEXT = """
asset_history
How have shares, bonds and cash done?
Four asset classes month by month, in euros and after inflation.
Come sono andate azioni, obbligazioni e liquidità?
Quattro classi di attivo mese per mese, in euro e al netto dell'inflazione.

asset_history_funds
Does my fund follow its market?
Your fund's prices next to the asset class it belongs to.
Il mio fondo segue il suo mercato?
I prezzi del tuo fondo accanto alla classe di attivo a cui appartiene.

asset_history_jst
What do 150 years of markets look like?
Yearly shares and bonds since 1870, after each country's inflation.
Come sono fatti 150 anni di mercati?
Azioni e obbligazioni anno per anno dal 1870, al netto dell'inflazione di ogni Paese.

asset_history_own
How does my price file compare with German bonds?
A price series of yours next to government bonds since 1972.
Come va il mio file di prezzi contro i titoli tedeschi?
Una tua serie di prezzi accanto ai titoli di Stato dal 1972.

backtest
Would the least risky portfolio have paid off?
Minimum variance decided only on past data, with costs.
Il portafoglio meno rischioso avrebbe reso?
Minima varianza decisa solo sui dati passati, con i costi.

backtest_lab
Which simple rule did better?
Steady risk, trend, strongest market and least risk, with luck taken into account.
Quale regola semplice è andata meglio?
Rischio costante, tendenza, mercato più forte e rischio minimo, tenendo conto della fortuna.

construction_lab
Where does the risk of my mix come from?
Each asset's share of the risk, other ways to choose the weights, and how stable they are.
Da dove viene il rischio del mio portafoglio?
Quanto rischio porta ogni attivo, altri modi di scegliere i pesi e quanto sono stabili.

construction_lab_views
What changes if I add my own opinions?
Black-Litterman: from the market's weights to yours, with two opinions and risk limits.
Cosa cambia se aggiungo le mie opinioni?
Black-Litterman: dai pesi del mercato ai tuoi, con due opinioni e limiti al rischio.

economy
Are houses dear, and how did they stand in the crises?
House prices in four countries since the seventies, with a portfolio's worst falls marked.
Le case sono care, e com'erano nelle crisi?
Prezzi delle case in quattro Paesi dagli anni settanta, con le cadute di un portafoglio.

economy_commodities
What did energy, food and metals do?
Commodity prices by group since 1960, in dollars.
Cos'hanno fatto energia, alimentari e metalli?
Prezzi delle materie prime per gruppo dal 1960, in dollari.

economy_company_bonds
Do companies pay more to borrow before a crash?
The extra yield of US companies' bonds, when American shares began their worst falls.
Le imprese pagano di più i prestiti prima di un crollo?
Il rendimento in più delle obbligazioni aziendali USA, all'inizio delle cadute in Borsa.

economy_currencies
Is the euro strong or weak?
Four currencies, each against those of 64 economies.
L'euro è forte o debole?
Quattro valute, ognuna contro quelle di 64 economie.

economy_debts
How much public debt is there?
Public debt over GDP in Italy, Spain, Germany and the United States.
Quanto debito pubblico c'è?
Debito pubblico sul PIL in Italia, Spagna, Germania e Stati Uniti.

economy_stress
How tense are the markets now?
The ECB's stress index for Italy, the euro area and the US, with a portfolio's worst falls.
Quanto sono tesi i mercati adesso?
L'indice di tensione della BCE per Italia, area euro e USA, con le cadute di un portafoglio.

explain_lab
What does my portfolio depend on?
How much it moves with shares, small companies, value and bonds, and what stays unexplained.
Da cosa dipende il mio portafoglio?
Quanto si muove con azioni, piccole imprese, valore e obbligazioni, e cosa resta senza spiegazione.

explain_lab_attribution
Why did it do better or worse than another?
The difference in return split into weights, choices, exchange rates and costs.
Perché è andato meglio o peggio di un altro?
La differenza di rendimento divisa in pesi, scelte, cambi e costi.

explain_lab_luck
Is the better portfolio just lucky?
A test on two Sharpe ratios, and how many years of data an answer would take.
Il portafoglio migliore è solo fortunato?
Un test su due indici di Sharpe, e quanti anni di dati servirebbero per saperlo.

explain_portfolio
What does my real portfolio depend on, and is it any good?
From your purchases and sales: what moves it, where the difference comes from, and luck.
Da cosa dipende il mio portafoglio vero, e sta andando bene?
Dai tuoi acquisti e vendite: cosa lo muove, da dove viene la differenza, e quanto conta la fortuna.

factor_premia
Do value and momentum pay in Italy too?
Six factors in Italy, Germany and the US, before and after 2013, with luck taken into account.
Valore e momentum pagano anche in Italia?
Sei fattori in Italia, Germania e Stati Uniti, prima e dopo il 2013, tenendo conto della fortuna.

fama_macbeth
Do markets pay for risk factors?
25 groups of American shares against market, size and value.
I mercati pagano i fattori di rischio?
25 gruppi di azioni americane contro mercato, dimensione e valore.

future_lab
Will I reach my goal in 20 years?
Three portfolios on the same 2,000 possible futures, saving every month.
Arriverò al mio obiettivo in 20 anni?
Tre portafogli sugli stessi 2.000 futuri possibili, con un versamento al mese.

future_lab_bootstrap
Can I live on 4% a year for 30 years?
Withdrawals indexed to inflation, on real stretches of 150 years of history.
Posso vivere del 4 % l'anno per 30 anni?
Prelievi che seguono l'inflazione, su pezzi veri di 150 anni di storia.

future_lab_copula
What if everything falls together?
The future with each asset's own months, tied by how they fall together.
E se tutto scende insieme?
Il futuro con i mesi veri di ogni attivo, legati da come scendono insieme.

future_lab_protection
Is it worth insuring my shares for the years ahead?
Shares alone, with a protective put and with a collar, on the same futures.
Conviene assicurare le azioni per i prossimi anni?
Azioni da sole, con una put di protezione e con un collar, sugli stessi futuri.

future_lab_regimes
What if bad months come in a row?
A future that alternates calm and stormy periods, as the data do.
E se i mesi brutti arrivano in fila?
Un futuro che alterna periodi calmi e burrascosi, come fanno i dati.

future_lab_typed
What if I choose the assumptions?
You write returns and risks; the program shows where they lead. No data needed.
E se le ipotesi le scelgo io?
Tu scrivi rendimenti e rischi, il programma mostra dove portano. Non servono dati.

hedging_lab
What does hedging an option cost?
A call sold and hedged every quarter, month, week or day, in a simulated market.
Quanto costa coprire un'opzione?
Una call venduta e coperta ogni trimestre, mese, settimana o giorno, in un mercato simulato.

hedging_lab_costs
When is it worth adjusting a hedge?
Fixed dates, Leland's method and tolerance bands, with trading costs.
Quando conviene ritoccare una copertura?
Date fisse, metodo di Leland e bande di tolleranza, con i costi di scambio.

hedging_lab_heston
What if volatility changes while I hedge?
A Black-Scholes hedge in a world where volatility moves.
E se la volatilità cambia mentre mi copro?
Una copertura alla Black-Scholes in un mondo dove la volatilità si muove.

hedging_lab_heston_hedgers
Does a better model hedge better?
Five ways to hedge the same option when volatility moves.
Un modello migliore copre meglio?
Cinque modi di coprire la stessa opzione quando la volatilità si muove.

history_lab
How would a 60/40 have done?
60% shares and 40% bonds, with costs, taxes and every starting date.
Come sarebbe andato un 60/40?
60 % azioni e 40 % obbligazioni, con costi, tasse e ogni data di partenza.

history_lab_funds
How would a 60/40 with my fund have done?
Your fund's own prices, continued into the past by its market.
Come sarebbe andato un 60/40 con il mio fondo?
I prezzi veri del tuo fondo, prolungati nel passato dal suo mercato.

history_lab_jst
How would an Italian portfolio have done since 1870?
Italian shares and bonds, year by year, through wars and inflation.
Come sarebbe andato un portafoglio italiano dal 1870?
Azioni e titoli italiani, anno per anno, tra guerre e inflazione.

history_lab_plan
Did 4% a year last, whatever the starting year?
A withdrawal indexed to inflation, tried from every year of the history.
Il 4 % l'anno è bastato, da qualunque anno si partisse?
Un prelievo che segue l'inflazione, provato da ogni anno della storia.

history_lab_protection
What would insuring my shares have cost?
Shares with a put renewed every quarter, against the same shares alone.
Quanto sarebbe costato assicurare le azioni?
Azioni con una put rinnovata ogni trimestre, contro le stesse azioni da sole.

model_check
Were the past forecasts right?
The bands of the future checked against what then happened.
Le previsioni del passato erano giuste?
Le bande del futuro confrontate con quello che è successo dopo.

model_check_jst
Were 20 years of data enough to look ahead?
Two methods, calibrated on 20 years, tested on 150 years of history.
Vent'anni di dati bastavano per guardare avanti?
Due metodi, calibrati su 20 anni e messi alla prova su 150 anni di storia.

model_check_panel
Are more cautious bands more honest?
One test over several countries: bands that count their own uncertainty.
Bande più prudenti sono anche più oneste?
Un solo test su più Paesi: bande che contano anche la propria incertezza.

model_check_regimes
Does it help to tell calm from storm?
The method with two regimes against the plain one, on data not seen before.
Serve distinguere calma e burrasca?
Il metodo con due regimi contro quello semplice, su dati mai visti prima.

optimisation
What are the least risky weights?
Minimum variance on four assets, without borrowing.
Quali sono i pesi meno rischiosi?
Minima varianza su quattro attivi, senza indebitarsi.

option_pricing
How much is an option worth?
Calls and puts on an index with Black-Scholes, and the volatility behind two prices.
Quanto vale un'opzione?
Call e put su un indice con Black-Scholes, e la volatilità dietro due prezzi.

option_pricing_american
Is it worth exercising an option early?
An American put next to the European one, and an option that ends at a barrier.
Conviene esercitare un'opzione prima della fine?
Una put americana accanto a quella europea, e un'opzione che finisce a una barriera.

option_pricing_bates
What if the price can jump?
The Bates model: sudden falls make the protection far from the price worth something.
E se il prezzo può fare un salto?
Il modello di Bates: i crolli improvvisi danno valore alle protezioni lontane dal prezzo.

option_pricing_double_barriers
What if two barriers end the option?
Two barriers at once, and barriers watched only for part of the life.
E se a chiudere l'opzione sono due barriere?
Due barriere insieme, e barriere controllate solo per una parte della vita.

option_pricing_exotics
How much are the unusual options worth?
Digital, barrier, average, lookback and options on options, with exact formulas.
Quanto valgono le opzioni particolari?
Digitali, con barriera, sulla media, lookback e opzioni su opzioni, con formule esatte.

option_pricing_exotics_mc
How are options without a formula valued?
The same unusual options on simulated paths, each with its error.
Come si valutano le opzioni senza formula?
Le stesse opzioni particolari su percorsi simulati, ognuna con il suo errore.

option_pricing_futures
How much is an option on a future worth?
Black-76 on an oil future, with a curve of rates typed by hand.
Quanto vale un'opzione su un future?
Black-76 su un future del petrolio, con una curva dei tassi scritta a mano.

option_pricing_heston
What if volatility is not constant?
The Heston model, and the smile it gives across strikes.
E se la volatilità non è costante?
Il modello di Heston, e il sorriso che dà ai diversi strike.

option_pricing_heston_american
When to exercise if volatility moves?
American options under Heston, with the price at which to exercise.
Quando esercitare se la volatilità si muove?
Opzioni americane con Heston, e il prezzo a cui conviene esercitare.

option_pricing_heston_grid
How precise is the Heston calculation?
The same options on a finer and finer grid, against the exact value.
Quanto è preciso il calcolo di Heston?
Le stesse opzioni su una griglia sempre più fitta, contro il valore esatto.

option_pricing_heston_mc
Does Heston hold in a hard case?
Simulated paths where volatility often touches zero, with two schemes compared.
Heston regge in un caso difficile?
Percorsi simulati dove la volatilità tocca spesso zero, con due metodi a confronto.

option_pricing_monte_carlo
Do random simulations find the right price?
Monte Carlo against Black-Scholes, with the error of every number.
Le simulazioni casuali trovano il prezzo giusto?
Monte Carlo contro Black-Scholes, con l'errore di ogni numero.

option_pricing_position
How does a collar on an index behave?
Index, put bought and call sold: cost, sensitivities, best and worst case.
Come si comporta un collar su un indice?
Indice, put comprata e call venduta: costo, sensibilità, caso migliore e peggiore.

option_pricing_sobol
Can simulations be more precise?
Points spread evenly instead of at random, on the same options.
Le simulazioni possono essere più precise?
Punti sparsi in modo regolare invece che a caso, sulle stesse opzioni.

option_pricing_trees
How does a tree value an American option?
The Cox-Ross-Rubinstein tree, and how the value settles as it grows.
Come valuta un albero un'opzione americana?
L'albero di Cox-Ross-Rubinstein, e come il valore si assesta quando cresce.

options_lab
What do I gain or lose with an options strategy?
100 shares, a put, a call sold and a later one: the profit at every price.
Quanto guadagno o perdo con una strategia in opzioni?
100 azioni, una put, una call venduta e una più lunga: il risultato a ogni prezzo.

portfolio_report
How is my portfolio doing?
Value, returns and risks from your purchases and sales.
Come sta andando il mio portafoglio?
Valore, rendimenti e rischi dai tuoi acquisti e vendite.

portfolio_report_blocks
What are my funds really made of?
The report, with each fund told in asset classes.
Di cosa sono fatti davvero i miei fondi?
Il report, con ogni fondo raccontato in classi di attivo.

portfolio_report_full
How is my portfolio doing, in every detail?
Dollars and euros, what is inside the funds, and how well they follow their index.
Come sta andando il mio portafoglio, in ogni dettaglio?
Dollari ed euro, cosa c'è dentro i fondi e quanto bene seguono il loro indice.

projection
How much can a savings plan become?
Twenty years of monthly payments, from the bad cases to the good ones.
Quanto può diventare un piano di risparmio?
Vent'anni di versamenti mensili, dai casi brutti a quelli buoni.

risk_report
How much can I lose in a bad month?
Volatility, falls and value at risk of four assets, and a check of the model.
Quanto posso perdere in un mese brutto?
Volatilità, cadute e valore a rischio di quattro attivi, e una verifica del modello.

risk_report_copula
How much do my assets fall together?
How likely two bad days are on the same day.
Quanto scendono insieme i miei attivi?
Quanto è probabile che due giornate brutte capitino insieme.

risk_report_es
Does the model see the worst losses?
A model wrong on purpose, and the test that finds it out.
Il modello vede le perdite peggiori?
Un modello sbagliato apposta, e il test che lo scopre.

risk_report_evt
How bad can an exceptional day be?
The theory of extreme values on daily returns.
Quanto può essere brutta una giornata eccezionale?
La teoria dei valori estremi sui rendimenti di ogni giorno.

risk_report_garch
How high is the risk right now?
Volatility that rises and falls: today's risk instead of the average one.
Quant'è alto il rischio in questo momento?
La volatilità che sale e scende: il rischio di oggi invece di quello medio.

risk_report_prices
How risky are my two funds?
Straight from their price files, in euros, week by week.
Quanto sono rischiosi i miei due fondi?
Direttamente dai loro file di prezzi, in euro, settimana per settimana.

risk_report_regimes
Are we in calm or in storm?
Two regimes read from daily returns, with the probability of each day.
Siamo in un periodo calmo o burrascoso?
Due regimi letti dai rendimenti giornalieri, con la probabilità di ogni giorno.

scenarios
What would a crisis do to my holdings?
Stated shocks on a few funds, asset by asset.
Cosa farebbe una crisi ai miei investimenti?
Scosse stabilite in partenza su alcuni fondi, attivo per attivo.

shock_lab
What if shares lose 30%?
Stated shocks on two portfolios: shares, rates and currencies. No data needed.
E se le azioni perdono il 30 %?
Scosse stabilite su due portafogli: azioni, tassi e valute. Non servono dati.

shock_lab_stress
What would have to happen to lose that much?
Shocks that spread to the other assets, and stress tests run backwards.
Cosa dovrebbe succedere per perdere così tanto?
Scosse che si trasmettono agli altri attivi, e prove di stress al contrario.

vol_surface
Which volatility do option prices hide?
A surface over strikes and dates, without contradictions between prices.
Quale volatilità nascondono i prezzi delle opzioni?
Una superficie su strike e scadenze, senza contraddizioni tra i prezzi.

vol_surface_heston
Do two right models give the same value?
Heston and local volatility fitted to the same prices, on a barrier option.
Due modelli giusti danno lo stesso valore?
Heston e volatilità locale adattati agli stessi prezzi, su un'opzione con barriera.

vol_surface_stochastic_local
How much does a barrier depend on the model?
The two models mixed: none, half or all of the volatility's own movement.
Quanto dipende dal modello un'opzione con barriera?
I due modelli mescolati: niente, metà o tutto il movimento proprio della volatilità.

vol_surface_svi
When does a good fit hide a mistake?
Each date fits its prices well, and the checks find contradictions.
Quando un buon adattamento nasconde un errore?
Ogni scadenza segue bene i suoi prezzi, e i controlli trovano contraddizioni.

bands_with_estimation_error
Are forecasts that admit their uncertainty better?
Six countries, 1871 to 2020. The question was fixed before the run.
Le previsioni che ammettono la propria incertezza sono migliori?
Sei Paesi, dal 1871 al 2020. La domanda è stata fissata prima del calcolo.

factor_zoo_clear
How many published strategies are real?
Predictors with a clear original result, with many tests taken into account.
Quante strategie pubblicate sono vere?
I segnali con un risultato originale chiaro, tenendo conto dei molti test.

factor_zoo_clear_round2
Do published strategies fade after publication?
Second round on the clear predictors: stricter tests, set beforehand.
Le strategie pubblicate svaniscono dopo la pubblicazione?
Secondo giro sui segnali chiari: test più severi, decisi prima.

factor_zoo_broad
How many published strategies are real, counting the doubtful ones?
The same study, with the predictors that were only likely.
Quante strategie pubblicate sono vere, contando le dubbie?
Lo stesso studio, con anche i segnali soltanto probabili.

factor_zoo_broad_round2
Do they fade, counting the doubtful ones?
Second round on the wider set of predictors.
Svaniscono, contando anche le dubbie?
Secondo giro sull'insieme più largo di segnali.

fama_macbeth_ff3_25
What do three factors explain since 1963?
The three Fama-French factors on 25 groups of shares, over the whole history.
Cosa spiegano tre fattori dal 1963?
I tre fattori di Fama e French su 25 gruppi di azioni, su tutta la storia.

one_over_n_full
Does optimising beat equal weights?
Optimised portfolios against 1/N since 1963, after costs.
Ottimizzare batte i pesi uguali?
Portafogli ottimizzati contro 1/N dal 1963, al netto dei costi.

one_over_n_paper
Did optimising beat equal weights up to 2004?
The same comparison on the years of the original paper.
Ottimizzare batteva i pesi uguali fino al 2004?
Lo stesso confronto sugli anni dell'articolo originale.

rebalancing_60_40
How often should a 60/40 be put back in order?
Every month, every year, by bands or never: with taxes and costs, in euros.
Ogni quanto rimettere a posto un 60/40?
Ogni mese, ogni anno, a bande o mai: con tasse e costi, in euro.

rebalancing_80_20
And an 80/20?
The same study with 80% in shares.
E un 80/20?
Lo stesso studio con l'80 % in azioni.

study5_protection
Is protecting shares worth its cost?
Put and collar on European shares since 2002, with five questions set beforehand.
Proteggere le azioni vale quello che costa?
Put e collar sulle azioni europee dal 2002, con cinque domande decise prima.

study5_balanced_put
What does a put cost a balanced portfolio?
60% protected shares and 40% bonds, through history.
Quanto costa una put in un portafoglio bilanciato?
60 % azioni protette e 40 % obbligazioni, nella storia.

study5_balanced_collar
And a collar that costs nothing at the start?
The same balanced portfolio, giving up part of the gains.
E un collar che all'inizio non costa niente?
Lo stesso portafoglio bilanciato, rinunciando a una parte dei guadagni.

study5_future
What will protection cost in 20 years?
Shares alone, with a put and with a collar, on 2,000 possible futures.
Quanto costerà la protezione in 20 anni?
Azioni da sole, con una put e con un collar, su 2.000 futuri possibili.

study5_blocks_8
Does the result on falls hold? First check
The same test of study 5, with stretches of 8 quarters.
Il risultato sulle cadute regge? Prima verifica
Lo stesso test dello studio 5, con pezzi di storia di 8 trimestri.

study5_blocks_12
Does the result on falls hold? Second check
The same test of study 5, with stretches of 12 quarters.
Il risultato sulle cadute regge? Seconda verifica
Lo stesso test dello studio 5, con pezzi di storia di 12 trimestri.

volatility_managed_full
Is it worth taking less risk when markets shake?
American factors scaled by their recent volatility, over the whole history.
Conviene rischiare meno quando i mercati tremano?
Fattori americani regolati sulla volatilità recente, su tutta la storia.

volatility_managed_paper
Was it worth it up to 2015?
The same study on the years closest to the original paper.
Conveniva fino al 2015?
Lo stesso studio sugli anni più vicini all'articolo originale.

volatility_managed_demeaned
Does the way of measuring volatility matter?
The same study, with daily returns taken around their mean.
Conta il modo di misurare la volatilità?
Lo stesso studio, con i rendimenti giornalieri presi attorno alla media.

volatility_managed_europe
Is it worth it in Europe too?
The same rule on European factors since 1990, which the first study never saw.
Conviene anche in Europa?
La stessa regola sui fattori europei dal 1990, mai visti dal primo studio.

volatility_managed_developed
Is it worth it in the developed countries too?
The same rule on the developed markets since 1990.
Conviene anche nei Paesi sviluppati?
La stessa regola sui mercati sviluppati dal 1990.
"""


def _read(text: str) -> dict[str, tuple[Card, Card]]:
    """Return id -> its card in English and in Italian."""
    out = {}
    for block in text.strip().split("\n\n"):
        name, question, line, domanda, riga = block.split("\n")
        out[name] = (Card(question, line), Card(domanda, riga))
    return out


CARDS: dict[str, tuple[Card, Card]] = _read(_TEXT)
"""Analysis id -> its card in English and in Italian."""


def card(name: str, language: str) -> Card:
    """Return the words of an analysis's card."""
    return CARDS[name][language == "it"]

# Ideas

Out-of-scope ideas, triaged at each milestone. Nothing here is planned until it moves into
`ROADMAP.md`.

| Idea | Raised in | Notes |
|---|---|---|
| Exchange calendars (NYSE, Xetra, Borsa Italiana, LSE) | 1.1 `core` | Needs a reliable source of exchange holidays and early closes; until then, `BusinessCalendar` with user-supplied holidays covers them. |
| Pre-2002 TARGET closing days | 1.1 `core` | 1999–2001 had extra closing days (e.g. 31 December); only needed for euro data before 2002. |
| Complete ISO 4217 table | 1.1 `core` | `MINOR_UNITS` lists 36 common currencies; extend from the official ISO list when a portfolio needs others. |
| FRED as a data source | 1.2 `data` | Excluded: its terms prohibit storing or caching data without written consent. Reconsider only with written permission or a no-cache design. |
| Ken French portfolio files | 1.2 `data` | 25/100 size–value portfolios, industry portfolios; multi-table files. Add when a study (5.3) needs them. |
| Retry with back-off for downloads | 1.2 `data` | The ECB Data Portal intermittently returns HTTP 504; today a failed download raises and nothing is stored. |
| Issuer holdings adapters (iShares, Xtrackers, Vanguard, Amundi, SPDR, Invesco) | 1.3 `instruments` | Each needs its own terms-of-use review before any download code. |
| Exchange listings and trading currencies | 1.3 `instruments` | Needed when valuing transactions on a specific exchange (2.1). |
| FIFO and specific-lot cost basis | 2.1 `portfolio` | Average cost (Italian regime amministrato) is implemented; other methods for other tax regimes. |
| Original purchase FX rate on transfers in | 8.8 | A foreign fund's original cost is converted at the transfer date's rate; the rates of the original purchases would give the exact euro cost. |
| Publish on PyPI | 10.3 | 1.0.0 went out on GitHub only: the owner has no PyPI account yet. With the accounts, add the trusted publishers (`releasing.md`, step 4) and release the next version to PyPI. |
| Hashes of the wheel and sdist in `SHA256SUMS.txt` | 10.3 | The file lists only the two Windows files, with Windows line endings, so `sha256sum -c` fails on Linux. GitHub shows a SHA-256 for every release file; the wheel is now the install path, so the file should cover it too. |
| Distributions from the issuers' files | 11.1 | The owner types the distributions or gives a total-return file. Reading them from issuer files needs each source's terms checked first. |
| Base-currency returns in the diversification checks | 11.1 | They use each position's local-currency returns, while the risk section converts to the base currency. Which one the checks should measure is its own question. |
| A composite or per-asset-class benchmark | 11.2 | The report takes one total-return series. A weighted benchmark needs its weights, rebalancing rule and dates stated. |
| The `risk.beta` check on excess returns | 8.5, 11.2 | The check regresses plain returns (2.4); the report's section uses excess returns over the €STR when given. The checks have no risk-free series. |
| The partial first day in the return checks | 11.2 | With `flow_timing = "start"` the TWR has a return on the first date, from a deposit to that day's close. The benchmark comparison leaves it out; the volatility, drawdown and other return checks still include it when there is no benchmark. |
| Up and down capture in the report | 11.2 | `qrlab.metrics.up_capture` and `down_capture` exist; they would join the benchmark section. |
| Italian stamp duty and IVAFE on cash | 11.3 | The fixed €34.20 on current accounts and savings books (Italy and abroad) depends on average balances by account, which the ledger does not hold. |
| The foreign wealth-tax credit in the IVAFE | 11.3 | A wealth tax paid abroad on the same products is deducted up to the IVAFE; it needs a per-year input. |
| Stamp duty and IVAFE from 2027 | 11.3 | The testo unico D.Lgs. 123/2025 applies from 1 January 2027 (D.L. 200/2025); its articles must be checked before those years are computed. |
| The Agenzia's monthly average rates for the IVAFE | 11.3 | The return converts foreign values at the provvedimento's monthly averages; the report uses the ECB rate of the day. |
| Checks that `parse` leaves to the run | 12.1 | Found while writing the schemas: projection `dof`, `percentiles` and `goal_real` are checked only when the run starts; `backtest` drops `[parameters.losses]` silently when `capital_gains_tax = 0`; `n_resamples` reads as >= 1 before `BootstrapSettings` asks >= 100; a rebalancing `mean_block_length` is never bounded before the run. Each is a small fix with its test. |
| Betas estimated for the stress-test proxies | 11.4 | The report takes the owner's betas. Estimating them from the overlap of a position's returns and the factors, with standard errors and R², is a modelling choice of its own. |
| Proxies to extend the VaR backtest history | 11.4 | The backtest uses the common history of the held positions; proxied returns could reach further back, with the proxy's understatement of own risk. |
| Expected-shortfall backtests | 11.4 | For example Acerbi–Székely; the report backtests the VaR only. |
| Undefined Cornish-Fisher forecasts in a VaR backtest | 11.4 | A window whose expansion is not a quantile stops the run (as in `risk_report`); the forecast could instead be skipped and counted. |
| Percentage contribution linking (Carino, GRAP) | 2.1 `portfolio` | Planned with attribution (4.4); money contribution by position exists. |
| Automatic block length (Politis-White 2004) | 2.2 `stats` | The stationary bootstrap takes an explicit mean block length today. |
| Severity per finding in the app | 2.4 `checks` | Let the user acknowledge or snooze a finding; needs persistent state (phase 6). |
| Reconciliation with a broker export | 8.1, 8.8 | The old 8.1: run the report on a broker export and reconcile value, cash and realised gains with the broker's statements, once such an export exists. |
| Price fetcher for a licensed API | 8.8 | Automatic fund prices from an API with the user's own key, with its terms recorded; no free source with clear terms was found. |
| Germany in detail (the old 9.4) | 9 | Abgeltungsteuer with the solidarity surcharge (church tax optional); Teilfreistellung by fund type (a new instrument field); the yearly Vorabpauschale with each year's base rate; the Sparer-Pauschbetrag and the two loss pots; FIFO cost basis next to average cost. 20–30 h. The configurable model (9.3) is the first view meanwhile. |
| Swiss treaty relief and more | 9.2 | Relief for foreign withholding tax (DA-1) and the US additional withholding; real-estate funds (LIFD art. 20 cpv. 1 lett. e); pillar 3a; reports in German and French; reading the ESTV price list (ICTax) automatically, after its terms are checked. |
| Italian taxes on income | 8.6 | Recompute dividend and coupon taxes (with foreign withholding and treaties); foreign currency as redditi diversi. Stamp duty and IVAFE are phase 11.3. |
| Currency model in projections | 8.4 | Foreign assets and cash are projected in the base currency; their stated return and volatility must include the currency risk. |
| Duplicated exposure by name | 8.2 | `duplicated_exposure` matches securities by ISIN only; files without ISINs (some issuers) could use the normalised names already used for overlap, labelled approximate. |
| Fund-of-funds look-through | 2.5 `lookthrough` | A fund held inside a fund is one security; a second level needs that fund's holdings. |
| Sector for direct positions | 2.5 `lookthrough` | Master data has no sector field, so direct stocks show an unknown sector. |
| Constant-correlation shrinkage target | 3.1 `risk` | Ledoit-Wolf (2004, JPM) target; only the scaled identity is implemented. |
| Minimum-torsion effective bets | 3.1 `risk` | Meucci et al. (2015) remove the dependence of ENB on the principal-component rotation. |
| Basel traffic-light zones | 3.1 `risk` | Green/yellow/red classification of 250-day VaR backtests. |
| Duration-based rate shocks | 3.2 `scenarios` | Needs a duration (and convexity) field in master data for bond funds. |
| Residual risk in proxy replays | 3.2 `scenarios` | Proxy replays ignore specific risk; a band from the residual variance would show the uncertainty. |
| Stress-period betas | 3.2 `scenarios` | Betas estimated in calm periods understate crisis co-movement; estimate them on stress windows too. |
| Regime-switching engine | 3.3 `simulation` | Optional in the roadmap; needs a Markov-switching estimation with diagnostics. |
| Stochastic inflation | 3.3 `simulation` | Inflation is a fixed annual rate; a joint model with returns (e.g. from HICP) would widen real outcomes. |
| Sensitivity for the bootstrap engine | 3.3 `simulation` | Shifting the mean and scaling volatility of resampled history needs a stated transformation. |
| Combinatorial purged cross-validation | 4.1 `validation` | Trains on data after the test window, which breaks the train-before-test rule; only with an explicit opt-in and a documented reason. |
| Robust or resampled mean-variance | 4.2 `optimization` | Michaud resampling or robust optimisation to tame estimation error in expected returns. |
| Optimisation report section | 4.2 `optimization` | Weights, contributions and out-of-sample comparisons in the HTML report, through the experiment runner. |
| Assets entering and leaving the universe | 4.3 `backtest` | Returns must be complete today; survivorship-free universes need assets with start and end dates. |
| Market impact and spreads | 4.3 `backtest` | Costs are proportional plus fixed; size-dependent impact matters for large trades. |
| Karnosky-Singer currency attribution | 4.4 `attribution` | Forward premia and hedging costs need interest rates per currency. |
| Multi-period currency attribution | 4.4 `attribution` | Currency effects are one period; linking them needs a stated convention. |
| Other linking methods (Menchero, Frongello) | 4.4 `attribution` | Carino is one convention; others give different splits of the same total. |
| Trading costs of anomalies | 5.3 study 3 | Chen and Velikov (2023) estimate effective spreads; net-of-cost survival of the factor zoo needs their cost data. |
| Return kind carried by the data | 6.3b methodology | Metrics assume simple returns by contract; a series that carries its `ReturnKind` would catch log returns passed by mistake. |
| Code signing of the Windows build | 6.2 build | Removes the SmartScreen warning; needs a paid certificate or Azure Trusted Signing. |
| macOS build | 6.2 build, 14.7 | A PyInstaller `.app` and a disk image, built on a macOS runner with the same source-versus-frozen check. Planned as 14.7 and dropped on 2026-11-24: the owner will not pay for Apple's signing, and an unsigned app warns at every first opening. |
| Mappings for other issuers' price files | 15.3b | Amundi, Xtrackers, Invesco and the exchanges' histories have their terms recorded (15.3a); a mapping is written only from a real file, when a fund of that issuer is held. |
| A large- and mid-cap developed block | 15.4 | Ken French's market returns hold every listed stock; cap-weighted indices such as MSCI World or FTSE All-World hold large and mid caps, so part of a block difference is the small caps. A block from Ken French's size portfolios (the big ones) would sit closer to those indices. |
| A fund's TER over time | 15.4 | `ter` is one number shown beside the whole window; a dated TER schedule would match funds whose TER was cut. |
| Rebalancing with contributions | 5.3 study 4 | Monthly savings can rebalance without selling (cash-flow rebalancing), which avoids realising gains under Italian tax. |
| Hedged equity and loss carry-forward in study 4 | 5.3 study 4 | EUR-hedged equity (needs USD and EUR short rates) and the four-year carry-forward of capital losses (the engine has it since 8.6b, as `LossRules`). |
| `qrlab fetch --blocks` | 14.1a `qrlab fetch` | Download the files a choice of building blocks needs in one step; today `qrlab fetch` takes dataset names (built in 14.1a). |
| JST currency conversion | 14.1c JST blocks | Convert JST returns with its `xrusd` once its convention (year-end or average) is established; an average rate cannot convert a year-end-to-year-end return. |
| More JST countries and housing | 14.1c JST blocks | The other 12 countries are one catalogue entry each; housing total returns are in the file but are not an investable asset class. |
| Italian loss carry-forward in the history lab | 14.2a `history_lab` | The engine has it (`LossRules`); the history lab taxes realised gains without carrying losses. |
| Regime switching in the future lab | 14.3 `future_lab` | Two or more states with their own moments; it cannot be checked with this little data, so 14.4 first shows how the simple methods do. |
| Own series in the future lab | 14.3a `future_lab` | The owner's series as blocks of a simulation (their currency and their shorter history make the window rules more complex). |
| Conditional coverage in the model check | 14.4 `model_check` | Christoffersen's independence and conditional coverage tests; the euro data have too few independent origins for them, the JST data might not. |
| Shocks through betas on building blocks | 14.5a `shock_lab` | Propagate a shock to blocks it does not name through estimated betas or a factor model, as the scenario engine's proxy mode does for ISINs; every propagated number would carry its estimation window. |
| Own series in the shock lab | 14.5a `shock_lab` | Own series have no catalogue facts (class from the mapping, no maturity); they could join with a stated class and an optional duration. |
| Black-Litterman views on building blocks | 14.5b `construction_lab` | The library has Black-Litterman; views per block (or per class) could replace window means as the expected returns of maximum Sharpe and the frontier. |
| Risk parity and HRP with bounds | 14.5b `construction_lab` | Both are unconstrained by construction; a bounded risk budgeting (Spinu's problem with box constraints) would let them take the stated bounds too. |
| Turnover in the ratio optimisers | 14.5b `solve_ratio` | The Charnes-Cooper change of variables can carry a turnover limit as well (it is homogeneous in the scaled weights); not needed by the lab yet. |
| ES backtests | 16.1 EVT | Acerbi and Székely (2014) test ES itself, not only the VaR it sits beyond; the risk report backtests VaR alone. |
| Threshold choice by a stated rule | 16.1 EVT | The threshold quantile is the owner's choice, shown against the stability and mean-excess tables; an automatic rule (e.g. a goodness-of-fit sequence) could suggest one. |
| GARCH and DCC in the future lab | 16.2 GARCH | A simulation method with clustered volatility and moving correlations; monthly block returns show little clustering, so 14.4's calibration check must show it helps first. |
| Reverse stress tests under the copula or regime models | 16.5 stress | The reverse test uses a normal model of the window; the tail models of 16.3 and 16.4 would put the most likely move, and its probability, where the tails really are. |
| The set of all moves behind a loss | 16.5 stress | The reverse test gives the most likely move only; the region of every move that loses at least the loss, and its probability by simulation, would show the others. |
| External factors behind the blocks | 16.5 stress | Here the blocks themselves are the risk factors; a factor model (Fama-French, rates, the dollar) would let a stated factor shock reach every block and fund. |
| Factor stresses on funds and the owner's portfolio | 16.5 stress | The plan's "blocks and funds": the funds come with Level 15 (the owner's own portfolio and data). |
| Student-t within each regime | 16.4 regimes | The regimes are normal inside, so fat tails come only from the mixing; with fat-tailed days a normal mixture takes outliers for a short regime (seen on the example's assets). A Student-t inside each regime would keep the regimes for lasting stretches. |
| Time-varying transition probabilities | 16.4 regimes | Transitions driven by a variable such as the yield curve's slope (Diebold, Lee and Weinberg 1994). |
| Switching autoregressions | 16.4 regimes | A regime-dependent persistence of returns. |
| Regimes in the history lab | 16.4 regimes | Past episodes labelled by their regime; the risk report's probabilities already show them. |
| Rank-aware standard errors for copulas | 16.3 copulas | The copula fits' standard errors treat the ranks as known; for Clayton they are about half the true spread. A bootstrap over the rows (re-ranking each time), or Genest, Ghoudi and Rivest's (1995) variance, would give the right one. |
| Vine, Gumbel and skewed-t copulas | 16.3 copulas | A different copula per pair (vines), upper-tail dependence (Gumbel), asymmetric tails (skewed t). |
| A time-varying t copula | 16.3 copulas | A DCC-like recursion for the t copula's matrix; after 16.4. |
| Multi-step volatility forecasts | 16.2 GARCH | The term structure of GARCH volatility (the forecast `h` periods ahead reverts to the long-run level at the rate of the persistence), for VaR over horizons longer than one period. |
| Percent weights for file columns | 14.6b R4 | The risk report's and the optimiser's weights are per column of a returns file, not per catalogue block, so the guided form still asks them as fractions; a percent table over the file's columns needs the file read in the form. |
| The emerging split from the look-through | 15.2 blocks | An All-World fund's split between developed and emerging markets could come from its holdings file; it needs a country classification, which differs between index providers (Korea is emerging for MSCI, developed for FTSE). |
| A USD cash block | 15.2 blocks | US T-bills (the Ken French risk-free rate) as a block, so USD cash keeps its currency risk instead of being mapped to euro cash. |
| Mappings that follow the index over time | 15.2 blocks | A mapping is one split typed today; a dated series of splits (from factsheets) would let a fund's history be said in blocks period by period. |
| One running app for several projects | 14.6 | A second double click on a `.qrlab` file opens a second window; a single instance receiving the file (a local socket) would open it in the running app instead. |
| American options by Monte Carlo | 17.3 Monte Carlo | Longstaff and Schwartz's (2001) regression of the continuation value on the paths, with a low-biased and a high-biased (Andersen-Broadie dual) estimate around the price; the trees and the grid value American options today. |
| Double and partial-time barriers | 17.4 exotics | Two barriers at once (Ikeda-Kunitomo), or a barrier watched over part of the life (Heynen-Kat); QuantLib has engines for both to check against. |
| Seasoned and average-strike Asian options | 17.4 exotics | Fixings already past (their average carried into the formula) and the average as the strike; the 17.4 Asians start today and pay on the average price. |
| American exotics | 17.4 exotics | American digitals and lookbacks, on the grid; 17.4 values European exotics only (and 17.2's American barriers). |
| Discrete lookbacks in closed form | 17.4a exotics | Broadie, Glasserman and Kou's (1999) shift of the extreme; 17.4a refuses a lookback watched on dates and leaves it to Monte Carlo, where it is exact. |
| A source of option quotes with clear terms | 17.5 surfaces | None was found on 2026-11-26 (the data-sources guide). With one, a surface could be read from the market, and the ECB's curve files, promised for 17.5 by note 17.1, would come with it. |
| Arbitrage-free repair of an SVI fit | 17.5 surfaces | The raw fit is checked, not constrained. Martini and Mingone's (2021) full conditions, or the interpolation of call prices across expiries (Gatheral and Jacquier 2014, §5), would keep SVI's flexibility without static arbitrage. SSVI is free of it by construction today. |
| American exercise under local volatility | 17.5b local volatility | The grid's policy iteration of 17.2 would carry over, with the coefficients by node; 17.5b refuses it to keep the step small. |
| Barriers by Monte Carlo under local volatility | 17.5b local volatility | The Brownian bridge is exact only with a constant volatility over the step; a local one needs an approximate crossing probability or many steps. The grid values them today. |
| American exercise under Heston | 17.6 Heston | A two-dimensional grid with policy iteration, or least-squares Monte Carlo on QE's paths; 17.6 values European options and barriers. |
| A two-dimensional grid for Heston | 17.6 Heston | ADI schemes (Craig-Sneyd, Hundsdorfer-Verwer) in the spot and the variance; 17.6 has the characteristic function and paths, and QuantLib's grid serves as a check. |
| Stochastic local volatility | 17.6 Heston | Heston with a leverage function, so that it reprices the surface exactly as local volatility does while keeping Heston's dynamics. |
| Time-dependent Heston parameters, jumps (Bates), rough volatility | 17.6 Heston | Each changes the characteristic function or the paths; 17.6 has constant parameters and no jumps. |
| Sobol points for the QE scheme | 17.6 Heston | QE draws two normals per step, one for the variance and one for the spot; low-discrepancy points would need an ordering of those dimensions, as the Brownian bridge does for 17.3. |
| Broadie and Kaya's exact scheme for Heston | 17.6 Heston | The variance drawn from its non-central chi-square law and its integral by Fourier inversion: no bias, slow, and a benchmark for QE. 17.6b measures QE's bias by halving and against Andersen's table instead. |
| A barrier's bridge with the variance's own bridge | 17.6 Heston | 17.6b's bridge takes the variance as constant within a step, a bias that falls with the step (0.071, 0.022 and 0.011 at 4, 16 and 64 steps on the validation page's case). Conditioning on the variance's path within the step would reduce it. |
| Greeks on Heston's paths | 17.6 Heston | Pathwise and likelihood-ratio deltas and vegas on QE's paths, as 17.3 has for Black-Scholes; 17.6 gives delta and gamma by COS for vanillas, and none for barriers. |
| Exotic payoffs under Heston | 17.6 Heston | Asians, lookbacks and digitals on QE's paths; 17.6 values vanillas and barriers. |
| Carr-Madan by the fast Fourier transform | 17.6 Heston | Many strikes on a grid at once; COS does that already, and Lewis's integral is the check, with no damping exponent to choose. |
| Weights in Heston's calibration | 17.6 Heston | 17.6c weighs every quote's implied-volatility error equally. Weights by the spread or by vega, or a loss in prices, would change which quotes the fit serves; each needs its own stated reason. |
| Quotes redrawn in price within the spread | 17.6 Heston | 17.6c redraws each quote's volatility uniformly between its bid and ask volatilities. Drawing the price uniformly is another, equally arbitrary, reading of "any price in the spread"; the two could be set side by side. |
| Leland's volatility and Whalley-Wilmott's band | 17.7 Hedging | 17.7a rebalances on fixed dates. Leland's adjusted volatility prices the costs into the delta, and a no-trade band around the delta trades only when the hedge drifts too far; both would move the frontier of width against cost. |
| Hedging with Heston's delta, or vega with a second option | 17.7 Hedging | 17.7a's hedger uses Black-Scholes deltas in every world. In a Heston world a hedger that knows the model, or one that also holds a second option against vega, would show how much of the width that stops falling is model risk that a better hedge removes. |
| Jumps in the hedging world | 17.7 Hedging | A world with jumps (Merton, or Bates on Heston) leaves a width that no delta hedge removes, of another kind than Heston's. |
| A put on a whole portfolio | 17.7 Protection | 17.7b protects one block at a time. A put on a multi-block portfolio is a basket option, which no listed contract is; its price needs the blocks' joint law, not one volatility. |
| The realised rule on the future lab's paths | 17.7 Protection | 17.7b prices options on simulated paths at a constant or an assumed volatility. A realised rule would let the price follow each path's own recent volatility, so that protection grows dearer after a fall, as it does in markets. |
| An implied-volatility series imported by hand | 17.7 Protection | The history lab prices options from realised volatility times a ratio. An implied-volatility index (VSTOXX, VIX) downloaded by the owner, with its terms checked, would replace the ratio with what options actually cost. |
| A protective put watched between month ends | 17.7 Protection | The labs mark the sleeve monthly, so a fall and recovery inside a quarter leave the put out of the money at expiry. Rolling monthly, or a daily history, would show how much protection depends on its term. |
| Positions under every method, and over several expiries | 17.7 Explorer | 17.7c values positions with the closed forms only, so every Greek is exact, and on one expiry, so the payoff at expiry is one function. Positions on trees, grids, Monte Carlo or Heston would sum those methods' profiles with their errors; a calendar spread needs a value at the first expiry instead of a payoff. |
| Custom legs in the explorer | 17.7 Explorer | The *Explore* tab offers ten presets; a config's `position` table already takes any legs. A leg editor in the tab would let the owner draw any position without writing TOML. |
| Profit at expiry carried at the rate | 17.7 Explorer | 17.7c's profit is at face value, as textbook diagrams draw it. Carrying the cost to expiry at the zero rate, with the underlying's dividends reinvested, would give break-evens in expiry money (a synthetic forward's at the forward). |
| Sleeves in the model check, the shock lab and the construction lab | 17.7 Protection | 17.7d leaves a protected candidate out of the three analyses and says *not applicable*. Each would need its own model of the option: the bands of a protected path, the shock's effect through the strike, a sleeve's covariance with the blocks. |
| A common start chosen by the library | 17.7 Protection | 17.7d names the periods when the candidates' histories differ, and the owner sets `start`. The library could find the first month every candidate can run, but it would need the blocks' data at every *Check* and would change a candidate's period without being asked. |
| Hedging along a block's daily history | 17.7 Hedging | The lab's blocks are monthly, so 17.7a hedges on simulated paths only. A daily history would let the hedge run on what happened, with its own data source and terms. |
| Study 5's drawdown test with longer blocks | Study 5 | H4's bootstrap breaks up the 2008-2009 fall (about six quarters) with blocks of four, so the resampled drawdown advantage is centred below the estimate and its percentile interval reaches below zero. A pre-registered rerun with longer blocks, or a test built for extremes, would say how much of H4 rests on the block length. |
| The yearly roll as its own hypothesis | Study 5 | In Study 5's grid a 12-month 90 % put protected more than the quarterly one and cost less (one descriptive row among 39). Only a new pre-registered study, on other data or a later sample, could test it. |
| Ledoit and Wolf's calibration of the block length | 13.1 Inference | 13.1 takes the circular bootstrap's block length from the caller. Ledoit and Wolf's Algorithm 3.1 picks it by simulating a VAR(1) fitted to the data and choosing the length whose test has the closest size to nominal; it is a procedure of its own, with its own pseudo-model. |
| A knock-out's rebate at the hit by Monte Carlo, watched continuously | 17.4b exotics | The bridge gives the probability of a hit between dates, but the rebate is discounted from the hit's time; the first-passage time of the bridge would give it. 17.4b refuses it and names the closed form. |

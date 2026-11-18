# Plan for Levels 15 to 17 — your portfolio and outside data, deeper risk, derivatives

Status: **approved 2026-11-18** by the owner, with the order proposed below (where 14.7 and Level 13 go is still the owner's call), at the owner's request. It is a plan for three new levels,
not a phase note: each phase below gets its own design note, approved before any code. The
rules stay:

- analytics, not investment advice;
- no financial logic in the app;
- every source's terms read and recorded before any use;
- every formula checked by hand and against an independent implementation.

## What the owner asked for (2026-11-18)

- **Your portfolio and the lab together, with outside data:**
  - download data from the app, not only from the command line;
  - bring the real portfolio into the Portfolio Lab as a candidate;
  - prices of the funds actually held, from outside sources.
- **Quant work "of a high level, and much further":** both of these.
  - **Deeper risk:** beyond the VaR the library has.
  - **Derivatives pricing:** barrier options and other exotics, and further.

## What already exists

| Need | Exists | Missing |
|---|---|---|
| Download data | `qrlab fetch` (Ken French, ECB, Bundesbank) into the raw store, with provenance | a button in the app |
| Your portfolio | instruments and transactions (8.8), TWR/MWR, look-through, Italian taxes, the report | a mapping from each fund to the lab's building blocks; the portfolio as a lab candidate |
| Fund prices | price files downloaded **by hand** from the issuer (Vanguard, iShares; terms recorded on 2026-11-15/16) through CSV mappings | other issuers; the funds' own history next to the blocks' (tracking difference); no automated download exists, and the terms read so far allow none |
| Risk | historical, parametric, Cornish-Fisher and filtered (EWMA) VaR/ES; Kupiec and Christoffersen backtests; Euler contributions to volatility and ES; a factor risk model; sample, EWMA and Ledoit-Wolf covariances; stress scenarios | extreme value theory; GARCH; dynamic correlations; copulas; regimes; reverse stress tests |
| Derivatives | nothing | everything: contracts, pricing models, Greeks, volatility surfaces, hedging |

## Level 15 — Your portfolio and outside data (30–45 h)

### 15.1 Download from the app (4–6 h)

- **The button:** on the Data screen, *Download* calls the library's `fetch_dataset` for the
  datasets `qrlab fetch` lists, in the run queue, with the same provenance.
- **Placement:** done **inside 14.6b**, the Lab screen, which needs it most: a project's
  missing dataset gets a *Download* button next to its message.

### 15.2 Your portfolio in the Lab (10–14 h)

- **A mapping from fund to building block:**
  - each instrument of a portfolio is mapped to one block or a mix of blocks (a 60/40 fund to
    two blocks), typed by the owner, with a suggestion from the instrument's asset class and
    benchmark that is shown, never applied silently;
  - unmapped funds are listed, never dropped.
- **The portfolio as a candidate:** its current weights, valued at a stated date with dated FX,
  become a lab candidate, *"my portfolio on 2026-11-18"*, next to the alternatives. It flows
  through all five analyses.
- **What the mapping cannot see:** fund costs, tracking error, currency hedging, so the output
  says which of them each block leaves out.

### 15.3 Fund prices: sources and terms (6–10 h, research first)

- **A survey of the issuers whose funds the owner holds or may hold:** Amundi, Xtrackers
  (DWS), SPDR, Invesco, beyond Vanguard and iShares.
  - Each website's terms are read in full and the decision recorded in the data-sources
    guide, as for Vanguard and iShares.
  - A mapping is added only where the decision allows it.
- **Automated download only where the terms allow it.** None of the terms read so far does
  (Vanguard forbids repeated automated access; iShares requires approval), so the default is
  still files downloaded by hand.
- **Exchanges and aggregators:** Borsa Italiana, Xetra and the usual free price websites are
  rechecked. Their terms found so far forbid this use, and that is recorded, not worked
  around.

### 15.4 Real funds against their blocks (10–15 h)

- **Tracking difference and tracking error** of each held fund against its block (or its
  benchmark), over the fund's own history, annualised, with the fund's TER beside it.
- **The lab with real funds:** a held fund's own history can stand in for its block where it
  is long enough, labelled, so the history lab can be run on what is actually held.

**M15:** the owner's real portfolio sits in the lab next to the alternatives, every price with
its source and terms recorded.

## Level 16 — Deeper risk (45–65 h)

Each model enters the library with its estimation, its diagnostics and **its backtest**
(14.4's discipline). A model that does not hold up in the backtest is reported as such.

### 16.1 Extreme value theory (10–14 h)

- **Method:** peaks over threshold with a generalised Pareto tail, estimated by maximum
  likelihood with standard errors; the Hill estimator as a check.
- **Threshold choice:** a mean-excess plot and parameter stability across thresholds, both
  shown.
- **Outputs:** EVT VaR and ES, in the same backtests as the existing methods.
- **Tests:** the GPD fit on draws from a known GPD; tail quantiles of a Student-t against the
  closed form; the estimator against SciPy's `genpareto` fit.

### 16.2 GARCH and dynamic correlations (12–18 h)

- **Volatility models:** GARCH(1,1) and GJR-GARCH with normal or Student-t innovations, by
  maximum likelihood, with standardised-residual diagnostics (Ljung-Box, ARCH-LM). This
  replaces EWMA as an option in filtered historical simulation (already in IDEAS).
- **Correlations:** DCC(1,1) for time-varying correlations between blocks, for the risk
  report and the future lab.
- **Dependency decision:** write the likelihood with SciPy, or use the `arch` package (Kevin
  Sheppard, NCSA licence). The phase note proposes one; either way the results are checked
  against the other on the same data.

### 16.3 Copulas (8–12 h)

- **Copulas:** Gaussian, Student-t and Clayton copulas on the blocks' returns, fitted to the
  ranks.
- **Tail dependence:** shown, because it is what a crisis feels like (assets falling
  together).
- **Simulation:** joint tails for the future lab, as a fourth method beside estimated,
  bootstrap and typed.
- **Tests:** the fitted parameters on draws from known copulas; Kendall's tau against its
  closed-form link to each copula's parameter.

### 16.4 Regimes (8–12 h)

- **Model:** a two- or three-state Markov-switching model of returns (Hamilton filter;
  statsmodels' `MarkovRegression` as the independent check).
- **Outputs:** the probability of each regime through history, and a regime-switching engine
  for the future lab (planned in Level 14 as an option).
- **Honesty:** regimes are easy to overfit. The check of 14.4 decides whether the engine is
  better calibrated than a single regime, and the output says so either way.

### 16.5 Reverse stress tests and factor stresses (7–9 h)

- **Reverse stress test:** the most likely factor move (under the estimated covariance) that
  produces a stated loss, for example −25 %. It answers *"what would it take?"* rather than
  *"what if?"*.
- **Factor stresses:** shocks to factors propagated to blocks and funds through estimated
  betas, with their estimation windows (the idea recorded in 14.5a).

**M16:** the risk numbers come with models of tails, volatility clustering, joint crashes and
regimes, each backtested, and with the question run backwards.

## Level 17 — Derivatives pricing (70–100 h)

A new area for the project, built like the rest:

- each formula first worked by hand;
- checked against published values (Hull; Haug, *The Complete Guide to Option Pricing
  Formulas*);
- checked against an independent implementation;
- checked against the model's own internal identities: put-call parity, the convergence order
  of each numerical method.

The use is research and learning, and analysing protection on the owner's own portfolio (a
protective put, a collar). **No trading, no quotes from brokers.**

### 17.1 Foundations and Black-Scholes (12–16 h)

- **Contracts:** option contracts as data (underlying, strike, expiry, call or put, European
  or American, barrier, averaging), with explicit day counts and rates (the ECB curve already
  in the library) and dividends (continuous yield or discrete).
- **Black-Scholes-Merton:**
  - prices and the Greeks (delta, gamma, vega, theta, rho), in closed form;
  - Black-76 for futures;
  - implied volatility by a safeguarded Newton or Brent solver.
- **Tests:** put-call parity; the Greeks against finite differences; Hull's worked examples.

### 17.2 Trees and finite differences (12–16 h)

- **Trees:** Cox-Ross-Rubinstein binomial and trinomial trees, for American exercise.
- **Finite differences:** Crank-Nicolson on the Black-Scholes PDE, with barriers as
  boundary conditions.
- **Tests:** convergence to Black-Scholes at the expected order; the American put against
  published values; early-exercise boundaries.

### 17.3 Monte Carlo done properly (12–16 h)

- **Paths:** geometric Brownian motion and general paths.
- **Variance reduction:** antithetic variates, control variates, Sobol quasi-random numbers
  with scrambling.
- **Greeks:** pathwise and likelihood-ratio estimators.
- **Error and seeds:** standard errors on every price, seeded like the rest of the library.
- **Tests:** Monte Carlo against closed forms within the stated error; the variance reduction
  measured, not assumed.

### 17.4 Exotic options (12–18 h)

- **Barriers:** knock-in and knock-out, up and down.
  - In closed form (Reiner-Rubinstein, as in Haug).
  - By Monte Carlo with the Brownian-bridge correction for discrete monitoring
    (Broadie-Glasserman-Kou).
  - By the PDE of 17.2.
  - All three agree.
- **Asian options:** the geometric average in closed form; the arithmetic average by Monte
  Carlo with the geometric one as control variate.
- **Lookback** (Goldman-Sosin-Gatto), **digital** and **compound** options.
- **Tests:** in-out parity for barriers; Haug's tables; the three methods agreeing within
  their errors.

### 17.5 Volatility surfaces and local volatility (10–16 h)

- **The surface:** SVI fitted per expiry, with checks for butterfly and calendar arbitrage.
- **Local volatility:** Dupire's local volatility from the surface.
- **Data:** option quotes with clear free terms are rare. The phase note searches for a
  source; until one is found, surfaces are built from quotes the owner imports, or from
  synthetic ones, labelled.

### 17.6 Stochastic volatility: Heston (12–18 h)

- **Pricing:** Heston prices by its characteristic function (the COS method, with Carr-Madan
  as a check).
- **Paths:** Monte Carlo with the QE scheme (Andersen).
- **Calibration:** to a surface, with the parameters' stability shown (as in 14.5b).
- **Tests:** published Heston benchmark prices; the method against Monte Carlo; the limits
  that reduce to Black-Scholes.

### 17.7 Hedging and protection (8–12 h)

- **Delta hedging simulated:** discrete rebalancing, with costs, giving the distribution of
  the hedging error. This is where the theory meets frictions.
- **Protection on the owner's portfolio:** protective puts and collars on a block or a
  portfolio, analysed in the history lab and the future lab (cost of protection against
  drawdown avoided).

**M17:** a derivatives library whose every price is checked three ways, and an honest view of
what protection would have cost.

## Order — a proposal

1. **Finish Level 14:**
   - 14.6b, the Lab screen, with 15.1's *Download* button;
   - 14.6c, the double click on a project.
2. **Level 15:** 15.2 your portfolio in the Lab, then 15.3 and 15.4.
3. **Level 16, deeper risk:** it builds directly on what exists and applies at once to the
   real portfolio and the lab.
4. **Level 17, derivatives:** a new area; it is best started with the foundations of 16 in
   place, since 17.7 uses the lab.
5. **14.7 (macOS) and Level 13 (deeper research):** the owner decides where they go; they
   are independent of the above.

## Dependencies and decisions to take in the phase notes

- **`arch`** for GARCH (16.2), or our own likelihood. Proposal: our own likelihood, with
  `arch` as a **test-only** dependency to cross-check, so the library does not depend on it.
- **QuantLib** (BSD-style licence) as a **test-only** dependency for Level 17, to cross-check
  prices independently of our code. The library never depends on it.
- **Option data:** no source chosen. Terms first, as always.

## Risks

- **Scope:** about 145–210 hours across the three levels. Each phase is useful alone, and the
  owner can stop after any of them.
- **False precision:** EVT, GARCH, copulas and Heston produce precise-looking numbers from
  few data. Every model comes with its standard errors, its backtest and its parameter
  stability, and the output says when the data cannot support it.
- **Data terms:** fund prices and option quotes are where free, clean data is rarest. The plan
  assumes files downloaded by hand unless a source's terms allow more.
- **Numerical correctness in Level 17:** wrong prices look plausible. The three-way checks
  are mandatory, not optional.

## Not in these levels

- Live prices, broker connections, order placement or any trading.
- Machine-learning return forecasts.
- Personalised advice of any kind: protection is analysed, never recommended.

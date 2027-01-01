# Roadmap — Quant Research Lab

## How to read this roadmap

There are **no calendar dates**. The project can start in any month and move at any pace.
Phases are ordered by **dependency**: each one only uses what earlier phases built. Every phase
has an indicative effort in **focused hours** (working with Claude Code, including your review)
and a definition of done. Milestones are defined by **capability**, not by time.

Indicative total: **600–850 focused hours**. This is an estimate with wide uncertainty, not a
commitment; it is revised at each milestone.

## Vision

One coherent platform with three pillars, all built on the same tested library (`qrlab`):

1. **Portfolio & ETF analytics** — import a real portfolio (transactions, positions, cash in
   several currencies) and get a complete, explainable X-ray:
   - correct performance (time-weighted and money-weighted);
   - risk, factor exposures, and look-through exposures to countries, sectors and currencies;
   - ETF overlap, costs and tracking quality;
   - a configurable **health-check engine** of dozens of controls;
   - stress tests;
   - Monte Carlo **projections** for goals, savings plans and withdrawals.
2. **Research lab** — empirical asset pricing and strategy research: a backtest engine that makes
   look-ahead bias structurally hard, portfolio optimisation, time-aware validation,
   multiple-testing-aware inference, and four reproducible studies on public data.
3. **Desktop application** — a Windows `.exe` (PySide6) that puts both pillars behind a clean
   interface. Every analysis run from the app saves its configuration and can be reproduced
   from the command line.

"Huge" is only worth something if every part is **correct and verified**. Breadth is added layer
by layer, and no layer starts before the one below it is tested and reviewed.

## Decisions

| Topic | Decision |
|---|---|
| Product | Library + command-line interface + Windows desktop app (`.exe`) |
| Scope | Portfolio & ETF analytics + research lab + app, as below |
| Visibility | Private GitHub repository until the first milestone with a complete, verified deliverable (proposed: M2); then public |
| Development | Claude Code on the local Windows PC; rules in `CLAUDE.md` |
| Base currency | Configurable; EUR by default |
| Personal data | Real portfolios live only in the git-ignored `data/` folder; never committed or published |
| Positioning | Analytics and research tooling, not investment advice; reports say so |

## Overview

| Level | Phases | Milestone | Indicative hours |
|---|---|---|---|
| 0 | Setup | — | 4–6 |
| 1 Foundations | core, data, instruments, metrics | **M1 Analytics core** | 70–100 |
| 2 Portfolio | accounting & performance, stats, reporting v1, checks, look-through & ETF analysis | **M2 Portfolio X-ray** | 130–180 |
| 3 Risk & projections | risk models, scenarios, simulation & planning | **M3 Risk & Planning** | 80–110 |
| 4 Construction & backtest | validation, optimisation, backtest, attribution | **M4 Construction & Backtest** | 100–130 |
| 5 Research | inference, experiments/CLI, four studies | **M5 Research** | 120–170 |
| 6 Product | desktop app, `.exe` and installer, docs, release | **M6 v1.0** | 110–150 |
| 7 Gap closing | `periods_per_year` check, output notices, returns price type, currencies and look-through in the report kind | — (done) | 15–20 |
| 8 Real portfolio | first real run, issuer holdings, risk, projection, risk-free rate, Italian tax, Italian report | **M8 Real portfolio** (done) | 38–58 |
| 9 Tax regimes | a common shape for tax regimes, Switzerland, a configurable model (Germany skipped) | **M9 Tax regimes** (done) | 26–40 |
| 10 Publication | the Linux check, ready for readers, release 1.0.0 | **M10 v1.0 public** (done) | 12–22 |
| 11 Complete report | total returns, benchmark, stamp duty and IVAFE, VaR backtest and proxies, small items | **M11 Complete report** (done) | 30–48 |
| 12 Usable app | forms from parameter schemas, cancel and queue, interactive charts, PDF and icon | **M12 App 1.x** (done) | 36–52 |
| 14 Portfolio Lab | building blocks and their history, the history lab, the future lab, trust in the models, what-if and construction, the lab in the app (macOS dropped) | **M14 Portfolio Lab** (done) | 96–142 |
| 15 Your portfolio and outside data | download from the app, your portfolio in the lab, fund-price sources and terms, real funds against their blocks | **M15 Your portfolio in the lab** (done) | 30–45 |
| 16 Deeper risk | extreme value theory, GARCH and DCC, copulas, regimes, reverse stress tests | **M16 Deeper risk** (done) | 45–65 |
| 17 Derivatives pricing | Black-Scholes and Greeks, trees and finite differences, Monte Carlo, exotics, volatility surfaces, Heston, hedging and protection | **M17 Derivatives** (done) | 70–100 |
| 13 Deeper research | Romano-Wolf and studentized bootstrap, Fama-MacBeth, daily international factors, the factor zoo again | **M13 Research 2** (done) | 38–56 |
| 18 Release and quality | v1.4.0 prepared, release files that check everywhere, downloads that retry, IDEAS triaged | **M18 Release quality** (done) | 8–12 |
| 19 Research 3 | expected-shortfall backtests, joint pricing-error tests, unbalanced Fama-MacBeth, Study 1 out of sample, Study 5 with longer blocks | **M19 Research 3** (done) | 38–56 |
| 20 Your portfolio and taxes | stamp duty and IVAFE from 2027, the IVAFE's details and cash, a composite benchmark, the ES backtest in the report, cost-basis methods, issuer holdings | **M20 Portfolio and taxes 2** | 32–52 |
| 21 Deeper derivatives | a 2-D grid and American options under Heston, Bates jumps, double and partial barriers, hedging with costs, stochastic local volatility | **M21 Derivatives 2** | 54–80 |
| 22 More data, short positions and swaps | more equity markets, foreign government bonds and cash, gold, Italian and European bonds, your funds across the lab, short positions, swaps and currency hedging | **M22 Data 2** | set step by step |

Level 14 comes before Level 13, by the owner's decision of 2026-11-17. Levels 15 to 17 follow
Level 14 (plan `docs/design/levels-15-17-plan.md`, approved 2026-11-18); where 14.7 and
Level 13 go is still the owner's call. On 2026-11-18, after steps R1 to R3 of 14.6b, the owner
moved Level 16 first: the rest of the redesign (R4 to R7) and Level 15 come after it, then 17.
After 16.1 and 16.2a, the owner asked for the app at its best: the redesign grew by R8 to R11
(addendum to `docs/design/14.6b-app-redesign.md`, approved 2026-11-18), and R4 to R11 come
now, before 16.2b and the rest of Level 16. Built so far: R4 to R11 (R7 as R7a and R7b).
Levels 18 to 21 follow M13, in that order (plan `docs/design/levels-18-21-plan.md`, approved
2026-12-14). GitHub is paused until 2027-01-01, so they start locally. Level 22 comes before
19.2, by the owner's decision of 2026-12-16 (plan `docs/design/level-22-data-plan.md`).

Releases: each phase ends with a SemVer minor release (`v0.N.0`). v1.0 was planned at M6; it
was cut at M10, on 2026-11-16, on GitHub (PyPI follows once the owner has an account). After
it, each of Levels 11 to 13 ends in a minor release (`v1.1.0`, `v1.2.0`, `v1.3.0`); `v1.1.0`
was cut at M11 and `v1.2.0` at M12, both on 2026-11-17, on GitHub. Level 14 came first, so
`v1.3.0` was cut at M14, M15, M16 and M17 together, with phase 13.1, on 2026-12-13; `v1.4.0`,
prepared on 2026-12-14, holds M13 and Level 18; `v1.5.0`, `v1.6.0` and `v1.7.0` follow M19,
M20 and M21. No tag before 2027-01-01.

---

## Level 0 — Setup (4–6 h)

- Move the verified skeleton to the Windows PC, run `uv sync` and the full quality gate.
- Private GitHub repo, first commit, CI green on Linux and Windows, `CHANGELOG.md`, tag v0.1.0.
- **Done when:** gate passes locally and in CI.

## Level 1 — Foundations → M1 Analytics core

### 1.1 `core` (12–18 h)
- Validated time series: sorted, unique `DatetimeIndex`; explicit NaN policy.
- Frequencies with explicit periods per year; business-day calendars.
- Returns: simple ↔ log, price → returns, excess returns, compounding, aggregation across
  frequencies.
- **Currency-aware amounts:** every monetary value carries its currency. Mixing currencies
  without an explicit, dated FX conversion raises an error.
- **Tests:** hand-calculated examples; round-trips; misalignment and currency-mixing raise.

### 1.2 `data` (20–30 h)
- A provider interface, so analytics never depend on where data comes from.
- Raw downloads stored unchanged, with provenance: source, URL, date, SHA-256 hash and range.
- Local cache; schema and unit validation.
- **Sources:**
  - Ken French Data Library (factors; portfolio files are added when a study needs them).
  - ECB reference FX rates.
  - ECB Data Portal: €STR (euro risk-free rate) and euro-area HICP (inflation). *FRED was
    dropped after the terms-of-use review: its terms prohibit storing or caching its data.*
  - **User CSV import** for prices, with an explicit mapping layer (formats never guessed).
    *Broker transaction import moved to 2.1, where the transaction schema is defined.*
  - ETF prices: the free source is chosen after reviewing its terms of use. User-supplied CSV is
    always supported.
- **Tests:** small committed fixture files; no network in tests.

### 1.3 `instruments` (12–18 h)
- Master data for ETFs and other assets:
  - ISIN, currency, domicile, replication method, distribution policy (accumulating or
    distributing), TER, benchmark index, asset class.
- Holdings snapshots with an **as-of date**, used later for look-through analysis.
- **Tests:** validation of ISIN check digits; missing or stale fields reported explicitly.

### 1.4 `metrics` (25–35 h)
- **Performance:**
  - arithmetic and geometric annualised return, volatility;
  - Sharpe ratio with the Lo (2002) standard error, Sortino;
  - drawdowns (depth, duration, recovery), Calmar, Ulcer index.
- **Risk:**
  - historical and parametric VaR/ES, skewness and kurtosis;
  - downside deviation, hit rate, gain/loss ratio.
- **Relative to a benchmark:**
  - tracking error, information ratio, beta and alpha;
  - up/down capture, active share (once holdings are available).
- **Tests:** hand-calculated series; analytical normal cases; simulation coverage of standard
  errors.

*Status: implemented and verified locally on 2026-11-10; pending CI on GitHub and your review.*

**M1 — Analytics core:** any return series, in any currency, can be loaded with provenance and
fully analysed with verified metrics.

## Level 2 — Portfolio → M2 Portfolio X-ray

### 2.1 `portfolio`: accounting & performance (25–35 h)
*Status: implemented and verified locally on 2026-11-10; pending CI and review.*
- **Broker transaction import** (moved from 1.2): broker exports mapped to the transaction
  schema, reusing the explicit CSV mapping layer of `data`.
- **Accounting:** transactions (buy, sell, dividend, fee, tax, deposit, withdrawal, FX), from
  which positions and cash are derived; multi-currency valuation in the base currency.
- **Performance:**
  - time-weighted return (TWR), measuring the investments;
  - money-weighted return (IRR/XIRR), measuring the investor's experience;
  - contribution by position;
  - the share of return coming from currency.
- **Tests:** a hand-reconciled toy portfolio (every number checked by hand); TWR equals simple
  return when there are no flows; XIRR agrees with closed-form cases.

### 2.2 `stats` (20–25 h)
*Status: implemented and verified locally on 2026-11-10; pending CI and review.*
- OLS with Newey–West standard errors (wrapping statsmodels); rolling regressions.
- Factor exposures (CAPM, FF3, FF5, momentum); stationary block bootstrap for confidence
  intervals.
- **Tests:** agreement with statsmodels; known-answer simulations.

### 2.3 `reporting` v1 (15–20 h)
*Status: implemented and verified locally on 2026-11-10; pending CI and review.*
- Tables and figures (Matplotlib, Agg backend) and a portfolio report in HTML.
- Every report states its data as-of dates, its assumptions and a "not investment advice" note.

### 2.4 `checks`: portfolio health-check engine (30–40 h)
- **A rule framework.** Each check has:
  - an identifier and a category;
  - a configurable threshold;
  - a severity (info / warning / critical);
  - a plain-language explanation;
  - the numbers that triggered it.
- **Initial checks, about 30**, grouped by category:
  - *Concentration:* largest position, top-5 weight, Herfindahl index, single issuer, single
    country, single sector, single currency.
  - *Diversification:* average correlation, diversification ratio, effective number of bets.
  - *Risk:* volatility vs. target, drawdown vs. tolerance, VaR/ES, beta, tail risk.
  - *Costs:* weighted TER, estimated total cost of ownership, trading-cost drag.
  - *ETF quality:* tracking difference and tracking error, fund size, replication method,
    domicile, distribution policy vs. stated preference.
  - *Overlap:* holdings overlap between ETFs; redundant funds.
  - *Currency:* unhedged foreign-currency exposure vs. base currency.
  - *Drift:* deviation from target weights; rebalancing needed.
  - *Data quality:* stale prices, stale holdings, missing data.
- **Tests:** for every check, a constructed portfolio that must trigger it and one that must not.
- *Split (design notes 2.4 and 2.5):* 27 checks use data that exists after 2.3. The 9 that
  need look-through are added in 2.5: country, sector and issuer concentration, fund overlap,
  duplicated exposure, tracking difference, tracking error, TD vs. TER, and stale holdings.
  The effective number of bets needs the risk models of 3.1.

### 2.5 Look-through & ETF analysis (25–35 h)
- Aggregated exposures through ETF holdings by country, sector, currency and issuer, with
  holdings as-of dates shown.
- Pairwise and portfolio-level ETF overlap.
- Tracking difference (ETF return minus index return, net of costs) and tracking error.
- Cost analysis: TER vs. realised tracking difference.
- **Tests:** synthetic ETFs with known holdings; overlap of identical funds is 100%.
- Adds the 9 look-through and tracking health checks (36 in total) and a look-through
  section in the portfolio report (design note 2.5).

**M2 — Portfolio X-ray:** import a real portfolio and get a complete, verified report of
performance, risk, exposures, ETF analysis and health checks. *Proposed moment to make the repo
public.*

## Level 3 — Risk & projections → M3 Risk & Planning

### 3.1 `risk` models (30–40 h)
- **Covariance estimators:** sample, EWMA, Ledoit–Wolf shrinkage.
- **Risk decomposition:** marginal and component contribution to volatility and ES; a factor
  risk model.
- **VaR/ES methods:** historical, parametric, Cornish–Fisher, filtered historical simulation.
- **VaR backtesting:** Kupiec and Christoffersen tests.
- **Tests:** component contributions sum to the total; analytical normal cases; VaR backtests
  on simulated data with a known exceedance rate.

### 3.2 `scenarios`: stress tests (20–30 h)
- Historical replays (e.g. 2008 crisis, 2020 Covid crash, 2022 rate shock) on the current
  portfolio.
- Hypothetical shocks to markets, factors, rates and FX, mapped to positions through
  estimated sensitivities.
- **Tests:** the shock of a single asset reproduces its weight times the shock; consistency
  between historical and mapped shocks.

### 3.3 `simulation`: projections & planning (30–40 h)
- **Monte Carlo engines:** parametric (normal, Student-t), block bootstrap of history,
  optionally regime-switching.
- **Planning:**
  - savings plans (PAC), lump sums, withdrawals;
  - inflation, fees, and a configurable tax model (e.g. Italian capital-gains rules,
    documented);
  - rebalancing during the projection.
- **Outputs:**
  - distributions, never single numbers: fan charts and percentiles;
  - probability of reaching a goal; sequence-of-returns risk;
  - sensitivity to assumptions.
- **Tests:** the expected value of the parametric engine matches the closed form; Monte Carlo
  error shrinks as 1/√N; seeded and reproducible.

**M3 — Risk & Planning:** the portfolio can be stress-tested and projected forward, with every
assumption visible and every risk number verified.

## Level 4 — Construction & backtest → M4

### 4.1 `validation` (15–20 h)
- Expanding and rolling walk-forward splits; purged and embargoed splits.
- **Tests:** the property *train strictly before test* is checked.

### 4.2 `optimization` (35–45 h)
- **Portfolio construction methods:**
  - 1/N, minimum variance, mean-variance with constraints;
  - risk parity / equal risk contribution, maximum diversification;
  - Black–Litterman, Hierarchical Risk Parity (López de Prado, 2016).
- **Constraints:** long-only, bounds, groups, turnover.
- **Rebalancing policies:** calendar vs. threshold, with costs and taxes.
- SciPy solvers first; `cvxpy` only if the constraints require it, as a documented decision.
- **Tests:** analytical two-asset solutions; constraint satisfaction; equal risk contributions
  verified.

### 4.3 `backtest` engine (30–40 h)
- Signals → target weights → realised weights → returns. `execution_lag ≥ 1` is required.
- Proportional and fixed costs; weight drift between rebalances; cash; time-series and
  cross-sectional strategies.
- Gross and net results are always reported together.
- **Leak test:** a deliberately leaked signal must give a different result, and the default
  API must refuse it.
- **Tests:** hand-checked P&L on a 3-asset toy example.

### 4.4 `attribution` (20–25 h)
- Brinson–Fachler (allocation, selection, interaction), factor-based attribution, currency
  attribution.
- **Tests:** effects sum to the active return; textbook examples.

**M4 — Construction & Backtest:** portfolios can be built, rebalanced and backtested without
look-ahead, and their results attributed.

## Level 5 — Research → M5

### 5.1 Inference (15–20 h)
- Holm and Benjamini–Hochberg corrections; probabilistic and deflated Sharpe ratio (Bailey &
  López de Prado, 2014); tests of Sharpe-ratio differences; bootstrap confidence intervals.

### 5.2 `experiments` runner + CLI (15–20 h)
- Every analysis or study is a TOML config. `qrlab run <config>` loads data, runs it, and writes
  a record: hypothesis, data and hashes, parameters, number of configurations tried, in-sample
  vs. out-of-sample, code version.
- This is the single entry point used by scripts, the CLI and the desktop app.

### 5.3 Studies (each 25–40 h, reproducible with one command, with a written report)
1. **Volatility-managed portfolios.** Moreira & Muir (2017, *JF*) vs. the critique of
   Cederburg, O'Doherty, Wang & Yan (2020, *JFE*): replicate, then evaluate out of sample and
   after costs.
2. **1/N vs. optimisation.** DeMiguel, Garlappi & Uppal (2009, *RFS*), extended with shrinkage,
   risk parity, Black–Litterman and HRP.
3. **The factor zoo.** Harvey, Liu & Zhu (2016, *RFS*), McLean & Pontiff (2016, *JF*), using
   Open Source Asset Pricing data (Chen & Zimmermann; terms checked first).
4. **Rebalancing for a EUR ETF investor.** Calendar vs. threshold rebalancing after costs, taxes
   and currency effects, using the platform's own portfolio, optimisation and simulation modules.

An honest null result is a valid result and is reported as such.

**M5 — Research:** four reproducible studies with reports.

## Level 6 — Product → M6 v1.0

### 6.1 Desktop app `qrlab_app` (60–80 h)
- PySide6. A thin layer over the experiments runner; **no financial logic in the GUI**.
- Long runs execute in worker threads.
- **Screens:**
  - Portfolio: import, X-ray, health checks.
  - Risk.
  - Scenarios.
  - Projections.
  - Optimiser.
  - Backtests & studies.
  - Data: sources, provenance, freshness.
  - History of runs.
- **Tests:** view-model logic unit-tested; off-screen smoke test in CI.

### 6.2 Windows `.exe` and installer (15–25 h)
- PyInstaller one-folder build, produced by a Windows job in GitHub Actions; installer on top
  (e.g. Inno Setup).
- The built executable runs a sample analysis end-to-end in CI.
- Known limits: large bundle size; a SmartScreen warning without code signing. Qt (LGPL)
  licence notices are shipped.

### 6.3 Docs, release and launch (30–40 h)
- API freeze; docs site (MkDocs Material) with guides, API reference, one methodology page per
  risk in the risk register, and the studies.
- PyPI release; Zenodo DOI; a combined working paper of the studies.
- Launch: README with figures. (No website or LinkedIn posts: decided by the owner on
  2026-11-13.)

**M6 — v1.0.**

## Level 7 — Gap closing (done)

The methodology pages and the corrected risk register (6.3b) found four places where the code
promised less than the documentation implied. Each phase had its own design note in
`docs/design/`.

- **7.1:** `periods_per_year` is checked against the frequency of the dates.
- **7.2:** notices that travel with the outputs (`NOTICE.txt`, the record, the CLI, the app,
  figures).
- **7.3:** returns files declare total or price returns.
- **7.4:** several currencies (7.4a) and look-through and tracking (7.4b) in the
  `portfolio_report` kind.

## Level 8 — The report on a real portfolio → M8

Plan: `docs/design/level-8-plan.md`. Each phase still has its own design note, approved before
any code. Real files stay in `data/`; everything published is synthetic.

### 8.1 First run on the real portfolio (3–5 h) — replaced by 8.8
- *There was no broker export to run, and qrlab should not need one. The reconciliation with a
  broker export is in `docs/IDEAS.md`.*
- Run `portfolio_report` on the owner's files in `data/`, with private mappings there.
- Reconcile the end value and cash with the broker's statement, and realised gains with its
  tax statement.
- Output: a public list of gaps with no personal data. It orders 8.2–8.7.

### 8.2 Issuer holdings as published (6–10 h)
- Country names to ISO 3166-1 alpha-2, with aliases; an unknown name raises.
- An issuer map file, passed to the kind.
- Holdings mappings for the issuers held, from files downloaded by hand; terms reviewed.

### 8.3 Risk and stress tests in the report kind (6–8 h)
- Position returns from the report's price files; `RiskSummary` with covariance, VaR, ES and
  optional scenarios.

### 8.4 Projection in the report kind (5–8 h)
- `[parameters.projection]` from the current value and weights; a distribution with stated
  assumptions and sensitivity.

### 8.5 Risk-free rate (4–6 h)
- Optional €STR input: Sharpe ratio on excess returns in the report, and beta on excess
  returns in the checks.

### 8.6 Italian tax position (10–15 h)
- *Redditi di capitale* versus *redditi diversi*, the losses balance (*zainetto fiscale*) with
  its four-year expiry, 26 % and 12.5 % rates, and reconciliation with the broker's taxes.
- Loss carry-forward in `TaxModel` for simulation and backtest.
- Rules stated with sources and checked against the law in force; analytics, not tax advice.

### 8.7 A report entirely in Italian (4–6 h)
- Translate import notes, not-applicable reasons and library messages shown in the report.
- Total-return position returns for the diversification checks.

### 8.8 A portfolio built in the app (16–22 h)
- **8.8a:**
  - a native transactions file, read without a mapping;
  - an original cost on transfers in, for a starting position;
  - `transactions_format` in the report.
- **8.8b:** a Portfolio screen in the app, with tables for transactions and instruments,
  Validate and Create report; files downloaded by hand are imported on the Data screen.
- Market data come from public sources, downloaded by qrlab only where their terms allow it.

**M8 — the report of a portfolio built in the app from public data, with its Italian tax
position (done). The reconciliation with a broker export moved to IDEAS with 8.1.**

## Level 9 — Tax regimes beyond Italy → M9

Plan: `docs/design/level-9-plan.md`. Each phase has its own design note, approved before any
code, and checks its rules against the law in force, with sources.

### 9.1 Tax regimes as a common shape (8–12 h)
- One interface and one result shape for every country; Italy moves behind it unchanged.
- `[parameters.tax] country = "..."` in the report kind; `TaxModel` presets per country.

### 9.2 Switzerland, private investor (12–18 h)
- Gains tax-free, with the ESTV safe-haven criteria checked; income at a stated marginal rate;
  accumulating funds' yearly income; 35 % withholding tax as refundable; cantonal wealth tax.

### 9.3 A configurable model for other countries (6–10 h)
- Rates, loss offset and carry, exempt holding period and wealth tax, all stated; labelled as
  a simplified model, not a country's law.

### 9.4 Germany (20–30 h, optional) — skipped on 2026-11-16, in IDEAS
- Abgeltungsteuer, Teilfreistellung, Vorabpauschale, Sparer-Pauschbetrag, loss pots and FIFO
  cost basis.

**M9 — the tax position of a portfolio in Italy, Switzerland or a configured country.**

## Level 10 — Publication → M10

Plan for Levels 10 to 13: `docs/design/levels-10-13-plan.md`. Each phase has its own design
note, approved before any code.

### 10.1 The Linux check, locally (3–6 h) — done
- The quality gate on Linux, Python 3.11 and 3.13, in a WSL Ubuntu installed by the owner (or
  CI, once the minutes return). Every failure fixed with a regression test.

### 10.2 Ready to be read by others (4–8 h) — done
- `scripts/audit_history.py` ends with `CLEAN` (one accepted exception, its own test file);
  README, roadmap, version, screenshots and the
  data-sources table brought up to date; the not-advice notice checked everywhere.

### 10.3 Release 1.0.0 (5–8 h) — done
- The history rewritten with the `noreply` address and published in a new repository (the
  old one stays private as an archive; design note 10.3).
- As `docs/project/releasing.md`: the owner's one-time setup, `v1.0.0rc1` on TestPyPI, then
  `v1.0.0` on PyPI with the docs and the Windows installer.
- **Deviation:** the owner has no PyPI account yet, so `v1.0.0rc1` and `v1.0.0` went out on
  GitHub only (wheel, sdist, Windows installer) with the docs on Pages; the PyPI publish jobs
  were rejected. PyPI follows with a later version.

**M10 — v1.0, public, with CI green on Linux and Windows (done).**

## Level 11 — A complete portfolio report → M11

### 11.1 Total returns for distributing funds (8–12 h) — done
- An optional total-return series (or the distributions) per fund for risk and the checks;
  without it, the report says so for each distributing fund.

### 11.2 A benchmark in the report (6–10 h) — done
- A benchmark input with dated FX; active return, tracking error, information ratio and beta,
  also on excess returns over the €STR.

### 11.3 Italian stamp duty and IVAFE (6–10 h) — done
- Yearly items in the Italian tax section, checked against the law in force with sources.

### 11.4 VaR backtest and factor proxies in the report (6–10 h) — done
- Kupiec and Christoffersen in the risk section; proxies for positions without a long
  history, labelled as such.

### 11.5 Small open items (4–6 h) — done
- Loss-rule keys in the configs; income tax in the `projection` kind; Italian country names.

**M11 — a portfolio report with total returns, a benchmark and the Italian wealth taxes (done).**

## Level 12 — A usable app → M12

### 12.1 A form for each analysis (14–20 h) — done
- Parameter schemas in the kinds, the single source for validation, docs and the app's form;
  the TOML stays available and always agrees.

### 12.2 Cancelling a run, and a queue (8–12 h) — done
- A cancellation hook in the runner; no partial results that look complete.

### 12.3 Interactive charts (8–12 h) — done
- Matplotlib's Qt backend on the data files the runner writes; nothing recomputed in the app.

### 12.4 PDF export and an icon (6–8 h) — done
- Qt's PDF writer considered before any new dependency.

**M12 — an app where every analysis is a form, can be stopped, and exports to PDF (done).**

## Level 14 — The Portfolio Lab → M14

Plan: `docs/design/level-14-plan.md` (approved 2026-11-17). It comes before Level 13, by the
owner's decision. Each phase has its own design note, approved before any code.

### 14.1 Building blocks and their history (20–30 h)

Done in steps: 14.1a (the catalogue from the sources in use), 14.1b (German bonds since 1972
and the owner's series; `docs/design/14.1b-long-history-and-own-series.md`), 14.1c (JST
annual blocks).

- A search for free sources of gold, commodities, credit and inflation-linked bonds, terms
  read first; a catalogue of asset-class building blocks with their sources and history.

### 14.2 The history lab (14–20 h)

In two steps (`docs/design/14.2-history-lab.md`): 14.2a, the allocation through history, its
worst periods and the named episodes; 14.2b, contributions, withdrawals and cohorts.

- An allocation through all of history and through named episodes; every start date as a
  cohort; the worst real returns over 1 to 20 years.

### 14.3 The future lab (16–24 h)

In two steps (`docs/design/14.3-future-lab.md`): 14.3a, candidates on the same simulated
paths under one of three methods; 14.3b, rebalancing bands and sensitivity.

- Assumptions estimated from history, bootstrapped from it or typed, never mixed silently;
  candidates compared on the same random paths.

### 14.4 How far to trust the models (8–12 h)
- The simulator checked against history: band coverage and PIT histograms.

### 14.5 What-if and construction (10–14 h)
- Shocks on building blocks, risk contributions, the efficient frontier with group bounds.

### 14.6 The Portfolio Lab in the app (18–26 h)

In three steps (`docs/design/14.6-portfolio-lab-app.md`): 14.6a, the project file and
`qrlab lab` (done); 14.6b, the Lab screen, with 15.1's *Download* button (done); 14.6c, the
double click on a project (built 2026-11-22, `docs/design/14.6c-double-click-on-a-project.md`).

- A screen to build and compare up to six candidates; a project saved as one `.qrlab` file.

### 14.7 The same program on macOS (10–16 h) — dropped
- A `.app` in a disk image, built and self-tested in CI.
- Dropped on 2026-11-24 by the owner's decision: no paid Apple signing. Back in
  `docs/IDEAS.md`.

**M14 — a lab to build and test a portfolio of asset classes against history and simulated
futures, on Windows (done).**

## Level 15 — Your portfolio and outside data → M15

Plan: `docs/design/levels-15-17-plan.md` (approved 2026-11-18). Each phase has its own design
note, approved before any code.

### 15.1 Download from the app (4–6 h) — built
- *Download* on the Data screen for the datasets `qrlab fetch` lists; built inside 14.6b (R7b).

### 15.2 Your portfolio in the Lab (10–14 h) — built
- Each fund mapped to building blocks by the owner; the real portfolio as a lab candidate.
- Two steps (design note `docs/design/15.2-your-portfolio-in-the-lab.md`, approved
  2026-11-22): 15.2a, the mapping in the library and the portfolio report (built 2026-11-22);
  15.2b, the portfolio as a candidate in a project, the command line and the app (built
  2026-11-22).

### 15.3 Fund prices: sources and terms (6–10 h)
- The other issuers' terms read and recorded; mappings only where the terms allow.
- Two steps (design note `docs/design/15.3-fund-price-sources.md`, approved 2026-11-23):
  15.3a, the survey and the source named in every result (built 2026-11-23); 15.3b, the
  mappings written from files the owner downloads.
- Closed with 15.3a on 2026-11-24: the owner's funds are Vanguard's and iShares', which have
  mappings. 15.3b is in `docs/IDEAS.md`, for when a fund of another issuer is held.

### 15.4 Real funds against their blocks (10–15 h)
- Tracking difference and error against the blocks; a fund's own history in the lab.
- Two steps (design note `docs/design/15.4-real-funds-against-their-blocks.md`, approved
  2026-11-23): 15.4a, a fund against its blocks in `asset_history` (built 2026-11-23);
  15.4b, a fund continued by its blocks in `asset_history` and `history_lab` (built
  2026-11-23).

**M15 — the owner's real portfolio in the lab next to the alternatives (done).**

## Level 16 — Deeper risk → M16

### 16.1 Extreme value theory (10–14 h) — built
- Peaks over threshold with a generalised Pareto tail; EVT VaR and ES, backtested.
- Built 2026-11-18 (design note `docs/design/16.1-extreme-value-theory.md`): `qrlab.risk.evt`
  and an optional `[parameters.evt]` in `risk_report`, with a daily example.

### 16.2 GARCH and dynamic correlations (12–18 h) — built
- GARCH(1,1) and GJR-GARCH by maximum likelihood; DCC correlations.
- Design note `docs/design/16.2-garch-and-dcc.md` (approved 2026-11-18), in two steps:
  16.2a, univariate GARCH in the library and the risk report (built 2026-11-18); 16.2b, DCC
  (built 2026-11-20).

### 16.3 Copulas (8–12 h) — built
- Gaussian, Student-t and Clayton copulas; tail dependence; a copula method in the future lab.
- Two steps (design note `docs/design/16.3-copulas.md`): 16.3a, the library and the risk report
  (built 2026-11-20); 16.3b, the future lab's copula method and its model check (built
  2026-11-20).

### 16.4 Regimes (8–12 h) — built
- Markov-switching returns and a regime engine, checked by 14.4's calibration test.
- Two steps (design note `docs/design/16.4-regimes.md`): 16.4a, the library and the risk report
  (built 2026-11-21); 16.4b, the future lab's regime method, its model check and example data
  with known regimes (built 2026-11-21).

### 16.5 Reverse stress tests and factor stresses (7–9 h) — built
- The most likely factor move behind a stated loss; factor shocks through estimated betas.
- In the shock lab, on building blocks (design note `docs/design/16.5-reverse-and-factor-stress.md`,
  built 2026-11-21); factor stresses on funds wait for Level 15.

**M16 — tails, clustering, joint crashes and regimes, each backtested (done).**

## Level 17 — Derivatives pricing → M17

### 17.1 Foundations and Black-Scholes (12–16 h) — built
- Option contracts as data; Black-Scholes-Merton, Black-76, the Greeks, implied volatility.
- Two steps (design note `docs/design/17.1-foundations-and-black-scholes.md`, approved
  2026-11-24): 17.1a, the library (built 2026-11-24); 17.1b, the kind `option_pricing`, its
  examples, the *Options* screen, the guide and the validation page (built 2026-11-24);
  17.1c, the app's charts on a numeric axis (the spot), which the app's charts lacked (built
  2026-11-24).

### 17.2 Trees and finite differences (12–16 h) — built
- Binomial and trinomial trees for American exercise; Crank-Nicolson with barriers.
- Three steps (design note `docs/design/17.2-trees-and-finite-differences.md`, approved
  2026-11-24): 17.2a, the trees (built 2026-11-24); 17.2b, Crank-Nicolson (built 2026-11-25); 17.2c,
  the kind (built 2026-11-25).

### 17.3 Monte Carlo done properly (12–16 h) — built
- Variance reduction, Sobol sequences, pathwise and likelihood-ratio Greeks.
- Two steps (design note `docs/design/17.3-monte-carlo.md`, approved 2026-11-25): 17.3a, the
  library (built 2026-11-25); 17.3b, the kind (built 2026-11-26).

### 17.4 Exotic options (12–18 h) — built
- Barriers three ways, Asian, lookback, digital and compound options.
- Three steps (design note `docs/design/17.4-exotic-options.md`, approved 2026-11-26): 17.4a,
  the closed forms (built 2026-11-26); 17.4b, Monte Carlo and the grid (built 2026-11-26);
  17.4c, the kind (built 2026-11-26).

### 17.5 Volatility surfaces and local volatility (10–16 h)
- SVI with arbitrage checks; Dupire's local volatility.
- Three steps (design note `docs/design/17.5-volatility-surfaces.md`, approved 2026-11-26):
  17.5a, the surface (built 2026-11-26); 17.5b, local volatility (built 2026-11-27); 17.5c,
  the kind `vol_surface` (built 2026-11-27).

### 17.6 Stochastic volatility: Heston (12–18 h)
- Characteristic-function pricing, QE Monte Carlo, calibration with stability.
- Three steps (design note `docs/design/17.6-heston.md`, approved 2026-11-27): 17.6a, pricing
  (built 2026-11-27); 17.6b, paths (built 2026-11-28); 17.6c, calibration and the lab (built
  2026-11-28).

### 17.7 Hedging and protection (11–15 h)
- Discrete delta hedging with costs; protective puts and collars in the lab.
- Two steps (design note `docs/design/17.7-hedging-and-protection.md`, approved 2026-11-29):
  17.7a, delta hedging (built 2026-11-29); 17.7b, protection in the labs (built
  2026-11-29). Then the *Options* screen's explorer and protection on a Lab project (design
  note `docs/design/17.7c-options-explorer-and-lab-protection.md`, approved 2026-11-29):
  17.7c, the explorer (built 2026-11-30); 17.7d, protection on a project (built 2026-11-30).
  Then Study 5, *What protection would have cost* (design note
  `docs/design/17.7-study-5-protection.md`, pre-registered and approved 2026-12-01): step (a),
  the module and the kind on synthetic data (built 2026-12-01); step (b), the real run and the
  report (run 2026-12-01, `docs/studies/05-protection.md`).

**M17 — derivatives prices checked three ways, and what protection would have cost (done).**

## Level 13 — Deeper research → M13

### 13.1 Inference across many strategies (10–14 h)
- Romano-Wolf stepdown; the studentized bootstrap for Sharpe differences (Ledoit-Wolf 2008).
- Two steps (design note `docs/design/13.1-inference-across-strategies.md`, approved
  2026-12-02): 13.1a, the circular block bootstrap and the studentized Sharpe test (built
  2026-12-02); 13.1b, Romano-Wolf (details approved and built 2026-12-04).

### 13.2 Fama-MacBeth regressions (10–14 h)
- Newey-West standard errors and the Shanken correction, cross-checked on known premia.
- Two steps (design note `docs/design/13.2-fama-macbeth.md`, approved 2026-12-07): 13.2a, the
  library (built 2026-12-07); 13.2b, the kind `fama_macbeth` and its app screen (details
  approved and built 2026-12-08). **Done.**

### 13.3 Daily international factors (4–6 h)
- Ken French's daily Developed and Europe factors.
- Two steps (design note `docs/design/13.3-daily-international-factors.md`, approved
  2026-12-08): 13.3a, the parser (built 2026-12-08); 13.3b, Study 1's kind on Developed and
  Europe (built 2026-12-10). **Done.**

### 13.4 The factor-zoo study, again (14–22 h)
- Romano-Wolf on the zoo, time effects in the decay regression, decay by category; an honest
  write-up.
- Three steps (design note `docs/design/13.4-factor-zoo-again.md`, approved 2026-12-10, which
  pre-registers H4-H6): 13.4a, the library (built 2026-12-10); 13.4b, the kind and the round-2
  configs (built 2026-12-11); 13.4c, the real run and the write-up, section 7 of
  `docs/studies/03-factor-zoo.md` (run 2026-12-11). **Done.**

**M13 — research results that hold up under multiple testing and cross-sectional tests (done).**

## Level 18 — Release and quality → M18

Plan: `docs/design/levels-18-21-plan.md` (approved 2026-12-14).

### 18.1 v1.4.0 prepared (2–3 h)
- **The release branch with M13:**
  - the version and CITATION;
  - the CHANGELOG moved under 1.4.0;
  - the date set on the tag's day.
- **The Qt fix:** into 1.3.0 (the owner's option A; d65a9b7 on `release/v1.3.0`).
- **No tag** before 2027-01-01. **Done** (`release/v1.4.0`, dated provisionally 2026-12-14).

### 18.2 Release files that check everywhere (2–4 h)
- `SHA256SUMS.txt` lists the wheel, the sdist and the Windows files, with LF endings.
- The release workflow checks it. **Done** (`packaging/checksums.py`; workflows first run in
  January).

### 18.3 Downloads that retry (3–5 h)
- Retry with back-off on transient HTTP errors and timeouts, a stated number of times.
- Never on other errors, and never a partial file. **Done** (`RetryingFetcher`).

### 18.4 IDEAS triaged (1 h)
- Rows done or out of date are corrected or removed.
- Rows moved into this plan are marked. **Done** (`IDEAS.md` in two tables: *Open* and *Moved
  into the roadmap*).

**M18 — v1.4.0 ready to tag, release files that check on every platform, downloads that survive
a transient error.**

## Level 19 — Research 3 → M19

### 19.1 Backtests of expected shortfall (10–14 h)
- Acerbi and Székely's Z1 and Z2, with simulated p-values.
- Basel traffic-light zones for VaR.
- **Done** in two steps: 19.1a the library (`risk.es_backtest`, `risk.traffic_light`), 19.1b the
  kind `risk_report`. The portfolio report's part is 20.4.

### 19.2 Joint tests of the pricing errors (6–10 h)
- GRS for traded factors.
- The Fama-MacBeth χ², with and without Shanken's correction.
- **Done:** `stats.grs_test`, the χ² statistics, and the table `joint_tests` of `fama_macbeth`.

### 19.3 Fama-MacBeth on unbalanced panels (10–14 h)
- Assets entering and leaving.
- Characteristics that change, with a stated lag.
- **Done** in two steps: 19.3a the library (`stats.characteristic_premia`), 19.3b the kind
  `fama_macbeth_characteristics` on the 49 industries, the 10 industries or the 25 size and
  book-to-market portfolios, with log size. Book-to-market waits for its timing (IDEAS).

### 19.4 Study 1 out of sample on Developed and Europe (8–12 h)
- Pre-registered before any number is computed.
- The data is already stored.
- **Done:** two configs, from 1990, and a new §8 of the Study 1 page. Volatility-managed
  momentum is replicated in Europe (cap 5×, 10 bp: +0.67 Sharpe a year, p 0.002); the other
  factors again gain nothing in real time.

### 19.5 Study 5 again, with longer blocks (4–6 h)
- H4's drawdown test with blocks that keep 2008-09 whole, pre-registered.
- **Done:** two configs, blocks of 8 and 12 quarters, and a new §4.6 of the Study 5 page. H4 is
  robust to the block length, by a thin margin and on one crisis.

**M19 — expected shortfall backtested, Fama-MacBeth with joint tests and unbalanced panels, two
studies checked out of sample or against their own fragility.**

## Level 20 — Your portfolio and taxes → M20

### 20.1 Stamp duty and IVAFE from 2027 (6–10 h)
- The articles of D.Lgs. 123/2025 and D.L. 200/2025 are read first.
- The rules then depend on the year.
- **Done** with 20.2: for a natural person the testo unico says the same, so 2027 is computed with
  the new articles as sources. Two errors of cents in the stamp duty are fixed (leap years,
  rounding).

### 20.2 The IVAFE's details, and cash (6–10 h)
- The foreign wealth-tax credit.
- The Agenzia's monthly average rates, with their terms read first.
- The fixed €34.20 on cash accounts.
- **Done:** `cash` and `foreign_wealth_tax` in the report's `custody`. The monthly rates are the
  mean of the ECB's daily rates, equal to the published ones, so no new source.

### 20.3 A composite benchmark (6–8 h) — done
- Stated weights, rebalancing and dates, of the owner's files or of building blocks.
- Up and down capture in the report.
- A *Benchmark* tab in *My funds*.

### 20.4 The ES backtest in the report (3–5 h) — done
- 19.1's tests and zones next to the VaR backtest.
- No p-value for Z1 when the historical tail is too short to give one.

### 20.5 Cost-basis methods (5–9 h) — done
- FIFO, LIFO and specific-lot cost basis in the configurable tax model.
- Average cost stays for the Italian *amministrato*; *dichiarativo* follows the law, last in first
  out. Funds' charges no longer reduce their capital income.

### 20.6 Issuer holdings (6–10 h) — done
- Each issuer's terms are read first: Vanguard, iShares, Amundi and Invesco by hand, Xtrackers and
  SPDR out, no automatic download.
- A tab in *My funds* that recognises the issuer's file; a swap fund takes its index's holdings.
- Vanguard and iShares are read. Amundi and Invesco wait for one real file each.

**M20 — the 2027 wealth-tax rules, the IVAFE's details, a composite benchmark and an ES backtest
in the owner's report.**

## Level 21 — Deeper derivatives → M21

### 21.1 A two-dimensional grid for Heston (12–16 h) — done
- ADI schemes: Douglas, Craig-Sneyd and Hundsdorfer-Verwer, in `qrlab.derivatives` and, as
  `method = "adi"`, in `option_pricing`.
- Knock-in and knock-out barriers, which also check the barriers valued on paths.
- Checked against the characteristic function, an exact barrier formula and QuantLib.

### 21.2 American options under Heston (8–12 h) — done
- On the grid, by a splitting, with the critical spot; and by least-squares Monte Carlo, between a
  low and a high estimate. Each is checked against the other.
- Checked against published values, exact limits, policy iteration and QuantLib.

### 21.3 Jumps: Bates (6–10 h) — done
- Merton jumps on Heston, in the characteristic function and in the paths, with barriers whose
  bridge is cut at every jump. In `option_pricing`, the table `[parameters.jumps]`.
- Checked against published values, Merton's series, an exact simulation and QuantLib.

### 21.4 Double and partial-time barriers (8–12 h) — done
- A level on each side of the spot, or one level watched for part of the life, by formula, on the
  grid and on paths. In `option_pricing`, the types `double_knock_out` and `double_knock_in`, and
  `watched_until` and `watched_from`.
- Checked against Haug's table, a second formula for each, and QuantLib where it is right.

### 21.5 Hedging with costs, and with a better model (8–12 h) — done
- Leland's volatility, a no-trade band, Heston's two deltas and a second option, compared with fixed
  dates on the same paths. In `hedging_lab`, the table `[parameters.compare]`.
- Checked against hand examples, the mean every hedge must have, the direct formula for Heston's
  deltas, and the shortest interval of a published table (the paper does not explain the others).

### 21.6 Stochastic local volatility (12–18 h) — done
- Heston with a leverage function, by the particle method, at several mixing weights. In `vol_surface`,
  the table `[parameters.stochastic_local]`.
- Its error is measured in every run on the surface's own options; above a stated limit there is no value.
- Checked against hand examples, local volatility's grid at a weight of 0, and QuantLib (one barrier
  differs by 0.8 %, not explained).

**M21 — Heston on a grid and with American exercise, jumps, double and partial barriers,
hedging with costs, and a model that fits the surface with Heston's dynamics.**

## Level 22 — More data, short positions and swaps → M22

It comes before 19.2, in this order: 22.1, 22.2, 22.3, 22.5, 22.4, 22.7, 22.8. Each source's
terms are read in full when its step starts.

- **22.1 More equity markets and dollar cash:** Japan, Asia-Pacific, North America, US
  industries, US small and value stocks, US Treasury bills.
- **22.2 Government bonds, cash and inflation in other currencies:** United States, United
  Kingdom, Switzerland, Canada.
- **22.3 Gold:** the month-end price implied by central banks' reserves.
- **22.4 Italian and other European bonds:** from published yields, as an approximation whose
  error is measured on Germany.
- **22.5 Your ETFs and stocks everywhere in the lab.**
- **22.6 An optional paid source for prices:** only if the owner decides.
- **22.7 Short positions:** with a stated borrowing fee and a margin rule.
- **22.8 Interest-rate swaps and currency hedging.**
- **22.14 Bands that count the estimate's error:** done. A setting, a pre-registered study on six
  countries, and what the check says next to each projection.
- **22.15 A clear app:** done. A simple and a nerd version, a new Home, a page that explains the
  parts, flat pages, no flashing windows.
- **22.16 More data:** done. 167 blocks, with the euro continued before 1999.
- **22.17 The results in the app's language:** done. The words in the tables, the charts' lines and
  months, the single values and the names in the answer, translated only when they are shown.
- **22.18 More in sight:** done. One advanced mode, on by default, with every page in the side bar; a
  catalogue of the shipped analyses to try with one click; new Activity and Settings pages.
- **22.19 Three analyses that were missing:** done. A page that says what a portfolio depends on, why it
  did better or worse than its reference, and whether the difference is more than luck.
- **22.19b Explain my portfolio:** done. The same three questions on the real portfolio, from its
  transactions, with the funds against their blocks, the moves and the costs apart.
- **22.20 Prices in My funds:** done. The downloaded price files are chosen once per fund, checked and joined to
  the older ones, and every analysis of the portfolio finds them.
- **22.21 Holes in the funds' prices:** done. A few days without a price no longer refuse the report or the
  explanation: those days are left out, or the month is closed at the latest price, and the run says which.
- **22.22 Faster, clearer, richer:** done. A process waits ready, so short analyses answer in about a second or
  less; the chart comes first on every result; a page on the economy, and the factors' average returns by country.

**M22 — the lab's blocks cover the main currencies, gold and the owner's own funds, with short
positions, swaps and hedging whose costs are stated.**

---

## Working method for each phase

1. **Design note:** inputs, outputs, edge cases, risks, test plan with hand-calculated
   examples. Reviewed before any code.
2. **Tests first** for financial formulas.
3. **Implement** in small PRs on feature branches; the quality gate must pass.
4. **Review** the diff, update `CHANGELOG.md`, tag the release.

## Risks to the plan

| Risk | Mitigation |
|---|---|
| Breadth without depth | No phase starts before the one below is tested and reviewed; each milestone is a usable, verified deliverable |
| Scope creep | Each phase has a fixed list; new ideas go in `docs/IDEAS.md` and are triaged at milestones |
| Data licences and availability (especially ETF prices and holdings) | Provider interface; user CSV import always works; terms of use reviewed before any source is added; data never committed |
| Projections taken as promises | Distributions only, assumptions shown, sensitivity analysis, explicit disclaimer |
| The app absorbs research time | The app starts after M5 and contains no financial logic |
| Personal financial data leaks | Data folder git-ignored; no real data in tests, fixtures, screenshots or reports that get published |

## Out of scope until v1.0

Live trading or broker APIs, intraday or tick data, machine-learning return forecasts, web
dashboards, macOS/Linux app builds, paid data (CRSP/Compustat), personalised investment advice.

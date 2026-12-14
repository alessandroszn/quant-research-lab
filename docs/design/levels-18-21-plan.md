# Plan for Levels 18 to 21 — release quality, research, your portfolio and taxes, derivatives

Status: **approved 2026-12-14** by the owner, with the order proposed below. It is a plan for four new
levels, not a phase note: each phase below gets its own design note, approved before any code.
The rules stay:

- analytics, not investment advice;
- no financial logic in the app;
- every source's terms read and recorded before any use, every download only with the owner's
  OK (file names and sizes first);
- every formula checked by hand and against an independent implementation;
- every study pre-registered before its numbers exist, with the count of configurations tried.

**GitHub is paused until 2027-01-01** (the owner, 2026-12-13). Everything below is done
locally; pushes, CI, builds, tags and releases wait, each with its own OK.

## What the owner asked for (2026-12-14)

Every level of the roadmap is done, up to M13. The owner chose all four directions offered:

- **Research, pre-registered:**
  - Study 1 out of sample on Developed and Europe;
  - joint tests of the pricing errors and unbalanced panels in Fama-MacBeth;
  - backtests of expected shortfall;
  - Study 5 again, with longer blocks.
- **Your portfolio and taxes:**
  - stamp duty and IVAFE from 2027, and on cash;
  - cost-basis methods;
  - a composite benchmark;
  - issuer holdings, terms first;
  - the ES backtest in the report.
- **Deeper derivatives:**
  - American options and a two-dimensional grid under Heston;
  - Bates jumps;
  - stochastic local volatility;
  - double and partial barriers;
  - hedging with transaction-cost bands.
- **Release and quality:**
  - v1.4.0 prepared;
  - release files that check on every platform;
  - robustness items, with no new analytics.

## What already exists, and what is missing

| Area | Exists | Missing |
|---|---|---|
| VaR and ES backtests | `risk.var_backtest`: Kupiec and Christoffersen, on historical, parametric, Cornish-Fisher, filtered, EVT and GARCH forecasts. ES computed (Acerbi-Tasche) | any test of ES itself (Acerbi-Székely 2014); Basel traffic-light zones |
| Fama-MacBeth | 13.2: balanced panel, fixed betas, Newey-West and Shanken errors, each asset's pricing error | a joint test of the pricing errors (GRS for traded factors, the Fama-MacBeth χ² with Shanken's correction); unbalanced panels with characteristics that change, with a stated lag |
| Study 1 | the US study (2026-11). Since 13.3b the kind reads Developed or Europe files (`region`), with no real run | its pre-registration and the run |
| Study 5 | H4's drawdown test with blocks of four quarters, which break up the 2008-09 fall | a pre-registered rerun with longer blocks |
| Italian wealth taxes | stamp duty and IVAFE on securities, by year, for the rules in force up to 2026 | the rules from 2027 (testo unico D.Lgs. 123/2025, in force from 1 January 2027 by D.L. 200/2025); the fixed €34.20 on cash accounts; the foreign wealth-tax credit; the Agenzia's monthly average rates |
| Cost basis | average cost (regime amministrato) for gains. FIFO lots in `tax/lots.py` for holding periods (Switzerland, the configurable regime) | FIFO and specific-lot *cost basis* for gains, for regimes that use them (the IDEAS row is partly out of date and gets corrected) |
| Benchmark | one total-return series in the report. `metrics.up_capture` and `down_capture` exist | a composite benchmark with stated weights, rebalancing and dates; capture ratios in the report |
| Issuer holdings | look-through from holdings files downloaded by hand | adapters, each only after its issuer's terms are read |
| Heston | characteristic function (European), QE paths (barriers), calibration | a two-dimensional grid; American exercise; jumps (Bates); stochastic local volatility |
| Exotics | single barriers, Asians, lookbacks and digitals, by formula, with Monte Carlo and grids as checks | double barriers (Ikeda-Kunitomo); partial-time barriers (Heynen-Kat) |
| Hedging | delta hedging on fixed dates, Black-Scholes deltas in every world, the frontier of width against cost | Leland's volatility; a no-trade band (Whalley-Wilmott); a Heston-aware hedger |
| Release files | `SHA256SUMS.txt` with the two Windows files only, with Windows line endings | the wheel and the sdist in it, with LF endings, so `sha256sum -c` works on Linux |
| Downloads | a failed download raises and stores nothing | retry with back-off on transient errors (the ECB portal's HTTP 504) |

## Order, and why

1. **Level 18, release and quality (8–12 h), first:**
   - it is short;
   - it readies v1.4.0 for January;
   - it fixes the release files before the next releases need them.
2. **Level 19, research (38–56 h):**
   - its ES backtest (19.1) is needed by 20.4;
   - its two studies only need data already in the raw store.
3. **Level 20, your portfolio and taxes (32–52 h):**
   - the 2027 rules must be read first, and the year has not started yet;
   - 20.4 uses 19.1.
4. **Level 21, deeper derivatives (54–80 h):**
   - the largest level, independent of the others;
   - last, so the shorter levels reach their milestones first.

The owner may reorder whole levels. Inside a level the order follows the dependencies stated.

## Level 18 — Release and quality → M18 (8–12 h)

### 18.1 v1.4.0 prepared (2–3 h)

- **A release branch `release/v1.4.0` with M13 (13.2–13.4):**
  - the version in `pyproject.toml` and `CITATION.cff`;
  - the CHANGELOG's *Unreleased* entries moved under 1.4.0;
  - the date left to the day of the tag.
- **A decision for the owner:** whether the Qt fix (`fix/redraw-in-signal`, merged into main as
  4bd421e) also goes into 1.3.0, as a 1.3.1 or by adding it to the release branch before the
  tag, or only into 1.4.0.
- **Nothing is tagged.** The tags wait for January: v1.3.0 first, then v1.4.0.

### 18.2 Release files that check everywhere (2–4 h)

- **What changes:** `SHA256SUMS.txt` lists the wheel, the sdist and the two Windows files, with
  LF line endings.
- **The release workflow checks it:**
  - with `sha256sum -c` on Linux;
  - with an equivalent check on Windows.
- **Tests:** on files built locally.

### 18.3 Downloads that retry (3–5 h)

- **Transient errors only:** HTTP 429, 502, 503 and 504, and timeouts.
- **The retries:** a stated number of them (3), with exponential back-off and a stated cap.
- **What it reports:** every attempt is logged in the provenance or in the error message.
- **What it never does:** retry a 4xx error other than 429, or store a partial file.
- **Tests:** a fake transport, so no network is needed.

### 18.4 IDEAS triaged (1 h)

- **The rows done or out of date:** they are corrected or removed, for example FIFO lots.
- **The rows moved into this plan:** they are marked as planned, with their phase.

**M18 — v1.4.0 ready to tag, release files that check on every platform, downloads that
survive a transient error.**

## Level 19 — Research, pre-registered → M19 (38–56 h)

### 19.1 Backtests of expected shortfall (10–14 h)

- **Acerbi and Székely (2014):**
  - the tests Z1 (conditional on a VaR exception) and Z2 (unconditional);
  - p-values simulated under the forecast distribution, with a stated number of draws and a
    seed.
- **Basel traffic-light zones** for 250-day VaR backtests: green, yellow and red, from the
  binomial cumulative probabilities.
- **Where:** in `risk`, next to `var_backtest`, for every forecast method that has a
  distribution. That covers historical, parametric, filtered, EVT and GARCH.
- **Checked by:**
  - hand examples;
  - the papers' own tables where they apply;
  - a size check on simulated data.

### 19.2 Joint tests of the pricing errors (6–10 h)

- **GRS (Gibbons, Ross and Shanken 1989)** for traded factors, with its exact F distribution
  under normality.
- **The Fama-MacBeth χ²** of the pricing errors, with and without Shanken's correction.
- **Checked by:**
  - hand examples;
  - a known case: the CAPM on Ken French's 25 portfolios over a stated sample, against the
    literature's order of magnitude only, not as a target.
- **The kind `fama_macbeth`** gains them as tables.

### 19.3 Fama-MacBeth on unbalanced panels (10–14 h)

- **Cross-sections of different sizes:** assets enter and leave.
- **Characteristics that change each period,** with a stated lag between the characteristic and
  the return, against look-ahead.
- **Newey-West errors** carry over; Shanken's correction does not apply to characteristics, and
  the note says so.
- **Checked by:**
  - hand examples;
  - statsmodels, one regression per period.

### 19.4 Study 1 out of sample on Developed and Europe (8–12 h)

- **First the pre-registration:**
  - the hypotheses H1 and H2 restated for the new regions;
  - the windows, from July 1990 as the files allow;
  - the caps and costs, as in the US study;
  - the count of configurations tried.

  All of it is written and approved before any number is computed.
- **The data:** Ken French's daily Developed and Europe factors, parsed since 13.3 and already
  in the raw store. No new download is needed.
- **The write-up:** a new section of `docs/studies/01-volatility-managed.md`. Its sections as
  published stay unchanged.

### 19.5 Study 5 again, with longer blocks (4–6 h)

- **What changes:** H4's drawdown test with blocks long enough to keep the 2008-09 fall whole.
- **Pre-registered:**
  - the block lengths, for example 8 and 12 quarters, fixed before the run;
  - the test, the same as before.
- **The write-up:** a new section of `docs/studies/05-protection.md`.

**M19 — expected shortfall backtested, Fama-MacBeth with joint tests and unbalanced panels,
two studies checked out of sample or against their own fragility.**

## Level 20 — Your portfolio and taxes → M20 (32–52 h)

### 20.1 Stamp duty and IVAFE from 2027 (6–10 h, the law first)

- **The reading:**
  - the articles of D.Lgs. 123/2025 and of D.L. 200/2025, from the official texts;
  - the differences from the current rules, quoted in the note.
- **The code:** the rules become year-dependent. Years up to 2026 keep today's rules, and from
  2027 the new ones apply.
- **Tests:** hand examples for each year.

### 20.2 The IVAFE's details, and cash (6–10 h)

- **The foreign wealth-tax credit:**
  - a per-year input, typed by the owner;
  - deducted up to the IVAFE.
- **The Agenzia's monthly average rates:**
  - their source and terms are read first;
  - where the terms do not allow a download, the owner types the rates.

  The report today uses the ECB rate of the day, and says so.
- **The fixed €34.20 on cash accounts:**
  - it needs each account's average balance, which the ledger does not hold today;
  - a typed balance per account and year, or a computed one if the ledger gains cash movements.

  The phase note proposes which.

### 20.3 A composite benchmark (6–8 h)

- **What the owner states:** the weights, the rebalancing rule (for example monthly) and the
  dates.
- **What the library does:** builds its total return from the components' total returns, in one
  currency at dated FX.
- **In the report:** up and down capture against it.

### 20.4 The ES backtest in the report (3–5 h)

- **What it adds:** 19.1's tests and traffic-light zones, next to the report's VaR backtest.

### 20.5 Cost-basis methods (5–9 h)

- **FIFO and specific-lot cost basis** for gains, for regimes that use them.
- **Average cost** stays the default of the Italian regime amministrato.
- **The phase note** first checks what `tax/lots.py` already provides.

### 20.6 Issuer holdings (6–10 h, terms first)

- **The terms first:** each issuer the owner holds or may hold is read in full, and the decision
  recorded in the data-sources guide. That means iShares, Xtrackers, Vanguard, Amundi, SPDR and
  Invesco.
- **The adapters:** written only where the decision allows.
- **The same files by hand:** where it does not, they keep working.

**M20 — the 2027 wealth-tax rules, the IVAFE's details, a composite benchmark and an ES
backtest in the owner's report.**

## Level 21 — Deeper derivatives → M21 (54–80 h)

### 21.1 A two-dimensional grid for Heston (12–16 h)

- **ADI schemes in spot and variance:** Douglas, Craig-Sneyd and Hundsdorfer-Verwer.
- **The boundary conditions,** stated in the note.
- **Checked by:**
  - the characteristic function for European options;
  - QuantLib's grid;
  - convergence tables.

### 21.2 American options under Heston (8–12 h)

- **Two ways:**
  - on 21.1's grid, by a penalty method or policy iteration;
  - by least-squares Monte Carlo (Longstaff-Schwartz) on the QE paths.
- **Checked by:** each method against the other, and against QuantLib where it has an engine.

### 21.3 Jumps: Bates (6–10 h)

- **What it adds:** Merton's log-normal jumps on top of Heston, in the characteristic function
  and in the paths.
- **Checked by:** the characteristic function against the paths, and against QuantLib's Bates
  engine.

### 21.4 Double and partial-time barriers (8–12 h)

- **Two new barrier types:**
  - Ikeda and Kunitomo's double barriers;
  - Heynen and Kat's partial-time barriers.
- **Checked by:**
  - formula, grid and Monte Carlo against each other;
  - QuantLib's engines for both.

### 21.5 Hedging with costs, and with a better model (8–12 h)

- **Leland's volatility:** it prices the costs into the delta.
- **A no-trade band around the delta** (Whalley-Wilmott): trade only when the hedge drifts too
  far.
- **A Heston-aware hedger,** and a vega hedge with a second option.
- **The result:** the frontier of width against cost, for each hedger, in the same worlds as
  17.7a.

### 21.6 Stochastic local volatility (12–18 h, last)

- **The model:** Heston with a leverage function, calibrated so that it reprices the surface
  exactly, by the particle method.
- **Checked by:** repricing the local-volatility surface's European options, and barriers
  against both pure models.
- **Why last:** it is the heaviest phase. If its error cannot be bounded on synthetic surfaces,
  it stops there and the result is reported.

**M21 — Heston on a grid and with American exercise, jumps, double and partial barriers,
hedging with costs, and a model that fits the surface with Heston's dynamics.**

## Releases

| Version | Content | Tagged |
|---|---|---|
| v1.3.0 | M14–M17 plus 13.1 (and the Qt fix, if the owner chooses) | after 2027-01-01, each step with its OK |
| v1.4.0 | M13 plus Level 18 | after v1.3.0 |
| v1.5.0 | M19 | at its milestone |
| v1.6.0 | M20 | at its milestone |
| v1.7.0 | M21 | at its milestone |

## Left in IDEAS

The rest of `docs/IDEAS.md` stays there. That includes, for example:

- Jagannathan-Wang and Kan-Robotti-Shanken errors;
- rough volatility and time-dependent Heston;
- exchange calendars, which need a source with clear terms;
- PyPI, which needs the owner's account;
- vine copulas;
- regime extensions;
- Black-Litterman on blocks.

## New dependencies

None planned. QuantLib is already a test dependency. Any new one would be proposed in its
phase's note with a documented reason.

## Proposals to approve

1. **The four levels and their order:** 18 release and quality, 19 research, 20 your portfolio
   and taxes, 21 deeper derivatives.
2. **The phases listed in each level,** with their scopes and estimates (132–200 h in all).
3. **The releases:** v1.4.0 = M13 + Level 18, then one minor release per level.
4. **The decision about the Qt fix** and v1.3.0, taken in 18.1.
5. **Everything local until 2027-01-01.**

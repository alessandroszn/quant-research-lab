# Level 14 plan — the Portfolio Lab

Status: **approved 2026-11-17**, at the owner's request. It is a plan for a new level, not a
phase note: each phase below gets its own design note, approved before any code. The rules
stay: **analytics, not investment advice; no financial logic in the app; every assumption
stated; distributions, never single numbers.**

## What the owner asked for

A program that opens with a double click, first on Windows and then on macOS, the same on
both. In it, a meticulous lab to think about and build a portfolio **from asset classes, not
from single stocks**: equities, government bonds, cash and the rest. The lab should:

- simulate the future with Monte Carlo, under assumptions the owner can see and change;
- replay the past, and show whether the portfolio's behaviour repeats across many historical
  scenarios, not only one;
- run "what if" scenarios;
- let several candidate portfolios be compared, so the owner can reflect, change and decide.

## What already exists, and what is missing

A read of the code (2026-11-17) found that most of the engine exists, but it is not wired
together for this use.

| Need | Exists | Missing |
|---|---|---|
| Monte Carlo | normal and Student-t engines in the `projection` kind; a stationary block bootstrap engine and `log_moments` (calibration from a history) in `qrlab.simulation`, used by no kind | assumptions estimated from history or bootstrapped from it; regime switching; stochastic inflation; a currency model |
| Savings and withdrawals | flows, indexed flows, depletion, goal probability, sequence risk, taxes with Italian loss rules, costs, a sensitivity table | rebalancing bands in projections; comparing several portfolios on the same random paths |
| History | the `backtest` kind runs a fixed allocation with calendar or band rebalancing, costs and taxes; study 4 does it for 60/40 | flows during a backtest; results in real terms; rolling worst periods; historical start-date cohorts |
| Past crises | the `scenario_analysis` engine (direct replay, proxy by betas, shocks, FX) | a library of named episodes; building blocks instead of ISINs; rate shocks through duration |
| Construction | minimum variance, mean-variance, maximum Sharpe, risk parity, maximum diversification, HRP, Black-Litterman, the efficient frontier, group bounds, all in `qrlab.optimization` | the frontier, group bounds, Black-Litterman and typed assumptions in the `optimisation` kind |
| Data | Ken French equities (US since 1926; Developed and Europe since 1990), ECB FX, €STR, HICP, AAA yields at 6 and 7 years | a catalogue of asset-class "building blocks"; more curve maturities; long international history; gold, credit, inflation-linked bonds |
| App | a form for every analysis (12.1), a run queue (12.2), interactive charts (12.3, proposed) | a screen to build and compare allocations; a project saved as one file |
| macOS | nothing (in IDEAS) | a build, its CI check, a decision on Apple's signing |

## Data: what can be used

Every source is added only after its terms are checked and recorded, as always. The status at
the time of this plan:

| Source | What it gives | Terms |
|---|---|---|
| Ken French Data Library (in use) | monthly equity returns: US since 1926; Developed, Europe (and Emerging, to add) since about 1990 | recorded: local research use with citation, no redistribution |
| ECB Data Portal (in use) | AAA euro government curve (Svensson, all maturities), FX, €STR, HICP | recorded: free reuse with citation |
| Jordà-Schularick-Taylor Macrohistory, release 6 | **annual** total returns on equities, government bonds, bills and housing, 18 countries, 1870–2020 | checked 2026-11-17: CC BY-NC-SA 4.0, non-commercial use, attribution; raw files would not be redistributed |
| Damodaran (NYU) | annual US stocks, bonds, bills, Baa credit, real estate, gold since 1928 | **no terms found**: not used unless the terms are confirmed |
| OECD | long-term interest rates, share-price indices (price only) | open licence stated; the exact terms for each dataset to confirm |
| Gold, commodities, credit, inflation-linked bonds | no free source with clear terms found yet | **searched for in 14.1** (the owner's choice, 2026-11-17); until one is found and its terms recorded, the owner's own files, imported as today |

**Government bond returns** would be built from the ECB curve as constant-maturity bonds (for
example 2, 5, 10 and 20 years), extending what study 4 does for 7 years. This is a model, so
it would be labelled as one and checked against an actual bond index's history where one is
available to the owner.

**Two horizons:** monthly data since about 1990 (euro bonds since 2004), and annual data since
1870 (JST) for the long scenarios: the 1970s inflation, the 1929 crash, Japan after 1990,
wars. The app would always say which one a result uses.

## The phases

Each phase ends usable on its own. The estimates are indicative, as everywhere in the roadmap.

### 14.1 Building blocks and their history (20–30 h)

- **A search for free sources** of gold, commodities, corporate credit and inflation-linked
  bonds, each with its terms read and recorded before any use. A source whose terms do not
  allow the use is not used; the result of the search goes in the phase's note, including
  what was not found.
- A catalogue of **building blocks**: the asset classes the data can support, each with its
  sources, currency, start date and how it is built. Examples: world developed equities,
  Europe, US, emerging; euro government bonds at several maturities; euro cash (€STR); and the
  owner's own series (gold, credit, a specific ETF).
- Everything converted to the investor's currency with dated FX, and to real terms with HICP
  when asked.
- `qrlab fetch` for the sources whose terms allow downloading (already in IDEAS).

### 14.2 The history lab (14–20 h)

- **An allocation through all of history**, with its rebalancing rule, costs and taxes, also
  with contributions or withdrawals, in nominal and real terms.
- **A library of named episodes** with their dates and sources: 1929–32, 1973–74, 1987,
  2000–02, 2007–09, the euro crisis of 2011, 2020, 2022 (equities and bonds down together),
  and from the annual data the 1970s inflation and Japan after 1990.
- **Does it repeat?** For the same portfolio across all episodes: the depth of the fall, the
  time to recover, the worst real return over 1, 3, 5, 10 and 20 years, and every historical
  start date as a cohort (what an investor who started in each month or year would have
  lived through, with the same plan).

### 14.3 The future lab (16–24 h)

- **Three explicit ways to set the assumptions**, never mixed silently:
  - estimated from a stated window of history (`log_moments`);
  - a block bootstrap of history, which keeps crises and fat tails;
  - typed by the owner (capital market assumptions).
- **Candidates compared on the same random paths,** so differences between portfolios are not
  noise from different draws: outcome distributions, goal probability, depletion, drawdowns.
- Rebalancing bands, as in the backtest. Regime switching and stochastic inflation as
  options, if the design note confirms they can be checked.

### 14.4 How far to trust the models (8–12 h)

- **An honest check of the simulator against history:** calibrate on data up to a date,
  simulate forward, and count how often the realised path fell inside each band (coverage, PIT
  histograms). The lab then shows, next to each projection, how well that method did in the
  past. If a method's bands are too narrow, the owner sees it.

### 14.5 What-if and construction (10–14 h)

- **Shocks on building blocks:** equities −x %, rates +y basis points (through each bond's
  duration), a currency move, inflation, together or alone.
- **Risk contributions** of each block; **the efficient frontier** with group bounds (for
  example "bonds between 20 % and 60 %"), using the library's optimisers.
- Construction stays a tool for thinking: every portfolio is shown with its in-sample
  assumptions and with the history and future labs, never as a recommendation.

### 14.6 The Portfolio Lab in the app (18–26 h)

- **A new screen:** pick building blocks, set the weights (they must add up to 100 %), name up
  to four candidates, choose the plan (savings, withdrawals, horizon) and the analyses; run
  them through the queue; compare them side by side with the interactive charts of 12.3.
- **A project is one file** (for example `my-plan.qrlab`): candidates, plan and choices
  together. The installer associates the extension, so a double click opens it in the app.
  Inside, it is the same configs the command line runs: everything stays reproducible.

### 14.7 The same program on macOS (10–16 h)

- A PyInstaller `.app` in a disk image, built on a macOS runner in CI, with the same self-test
  as Windows.
- **Apple's signing:** without the Apple Developer Program (99 USD a year), macOS warns at the
  first opening and the user has to allow it once. The owner decides; the build works either
  way.
- **Dropped on 2026-11-24:** the owner will not pay for the signing; the macOS build is back in
  `docs/IDEAS.md` and M14 is complete on Windows.

**Total: 96–142 h.**

## Order with the existing roadmap

Decided by the owner on 2026-11-17:

1. **12.3 (interactive charts)**, which the lab depends on;
2. **12.4 (PDF and icon)**, then the **v1.2.0** release that closes M12;
3. **Level 14, the Portfolio Lab**;
4. **Level 13 (deeper research)** after it.

The owner also chose **both** meanings of "a file that opens": the program itself, with a
double click on Windows and then macOS, and a project saved as one file that opens the app
(14.6).

## Risks

- **Data is the real limit.** Free, well-licensed data for euro investors is short (about
  1990 for international equities, 2004 for euro bonds). The annual series go back to 1870
  but only once a year. Every result says which data it rests on and how long it is.
- **Models can look more certain than they are.** Phase 14.4 exists for that reason, and every
  projection keeps its stated assumptions and sensitivity.
- **Scope.** Seven phases are a lot; each one is useful alone, and the owner can stop after
  any of them.
- **macOS** needs a Mac only for signing, not for building: CI builds it.

## Not in this level

- Single stocks and stock picking.
- Live prices or a broker connection.
- Personalised advice of any kind.

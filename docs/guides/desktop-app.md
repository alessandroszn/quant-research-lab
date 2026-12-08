# The desktop app

The desktop app runs every analysis of the library without the command line. It is a thin layer
over the experiment runner, with no financial logic of its own. An app run and a command-line
run of the same config write identical outputs and the same `record.json`.

Start it with `qrlab-app`, which needs the `app` extra, or install the Windows program (see
{doc}`../getting-started/installation`).

**Opening a project with a double click** (phase 14.6c). The installer associates `.qrlab`
files with the program, so a double click on a Portfolio Lab project runs
`QuantResearchLab.exe PROJECT.qrlab` (`qrlab-app PROJECT.qrlab` from the source):

- **A project in a workspace's `lab/` folder** opens that workspace on the Lab screen, with the
  project selected. A workspace is a folder with `configs/` and `results/`.
- **A project anywhere else,** in Downloads for example, opens once it is copied into a
  workspace. The app offers to copy it into the open workspace's `lab/` or into a workspace
  you choose, or to cancel.
  - The copy is byte for byte, and the original file stays where it is.
  - A name already taken by a different project in `lab/` asks for another name: nothing is
    ever overwritten.
- **An invalid project** still opens: *Check* says what is wrong.
- **Each double click starts its own window.** A project double-clicked while the app is
  already open opens in a second window.

## Workspaces

A workspace is a folder with four sub-folders:

| Folder | Content |
|---|---|
| `configs/` | the experiment configs (TOML) |
| `data/` | your files and the raw store; keep real data here |
| `portfolios/` | one folder per portfolio described on the Portfolios screen |
| `results/` | the outputs of every run, with their records |

On the **Home** screen, open a workspace or create a new one; recent workspaces are listed
there too. The app never copies your files elsewhere, never connects to the internet and writes
no logs outside `results/`.

## Screens

The side bar groups the screens by what they are for. Each screen opens with its name and the
question it answers. The status bar at the bottom says what is running and what waits. The
app follows Windows' light or dark mode.

| Group | Screen | What it shows |
|---|---|---|
|  | Home | open or create a workspace; the recent ones |
| My portfolios | Portfolios | describe a portfolio in two tables, then create its report config |
| My portfolios | Report | `portfolio_report` |
| My portfolios | Risk and scenarios | `risk_report` and `scenario_analysis` |
| My portfolios | Projections | `projection` |
| Portfolio Lab | Asset classes | `asset_history`: the history of the building blocks (phase 14.1), with your own series as blocks (14.1b) and annual JST blocks since 1870 (14.1c) |
| Portfolio Lab | The past | `history_lab`: an allocation of building blocks through history, its worst periods and the named episodes (phase 14.2a), with a plan of contributions or withdrawals and its cohorts at every start date (14.2b) |
| Portfolio Lab | The future | `future_lab`: up to six candidate allocations projected on the same simulated paths, with assumptions estimated from a window, bootstrapped from it or typed (phase 14.3) |
| Portfolio Lab | Trust in the models | `model_check`: the future lab's methods calibrated before every origin date and checked against what came next: PIT, band coverage, CRPS, tests on non-overlapping origins (phase 14.4) |
| Portfolio Lab | What if | `shock_lab`: stated shocks (equities, rates through each bond model's maturity, a currency, inflation, named blocks) on up to six candidates, block by block, with every unshocked block listed (phase 14.5a) |
| Portfolio Lab | Construction | `construction_lab`: on a stated window, each candidate's risk contributions (volatility and expected shortfall), the construction methods under bounds and group bounds, the constrained frontier, and how stable each method's weights are over resamples of the window (phase 14.5b) |
| Advanced research | Optimiser | `optimisation` |
| Advanced research | Options | `option_pricing`: options valued with Black-Scholes, Black-76, trees, Crank-Nicolson (American and barrier options too), Monte Carlo (with standard errors and variance reduction) or Heston's stochastic volatility (by COS, or on paths), their Greeks, every value checked a second way, and the value's convergence (phases 17.1b, 17.2c, 17.3b, 17.6c); `vol_surface`: an implied-volatility surface fitted to synthetic or imported quotes, its static-arbitrage checks, Dupire's local volatility and values under it, and Heston calibrated to the same quotes with its stability (phases 17.5c, 17.6c); `hedging_lab`: delta hedging simulated on discrete dates with costs, in a GBM or a Heston world, the P&L's distribution against the cost, every mean checked against an identity (phase 17.7a) |
| Advanced research | Factor premia | `fama_macbeth`: Fama-MacBeth regressions of Ken French portfolios on CAPM, FF3 or FF5 (with or without momentum), with Fama-MacBeth and Shanken errors side by side, the pricing errors and the cross-sectional R², in sample (phase 13.2b) |
| Advanced research | Backtests and studies | `backtest` and the four studies |
| Other | Data | the raw store: source, dataset, download date, age, size, hash and terms of each file; *Import a downloaded file* |
| Other | Activity | the runs of this session (waiting, running and finished, with *Cancel*, *Open folder* and *Clear finished*) above every run of the workspace, newest first, with status, configurations tried and errors |
| Other | Settings | language, recent workspaces, version information and the settings file |

Each analysis screen has three columns:

- **Left:** the configs of its kinds, with *New from template* and *Duplicate*.
- **Centre:** the config in two tabs, *Form* and *TOML*, with *Save*, *Validate*, *Run* and
  *Cancel*.
  Validation shows the runner's messages unchanged.
  - **Form** is built from the kind's schema (the same keys as {doc}`kinds`). Each key's
    tooltip is its help, and its label carries its unit. Values are typed as text and can be
    left blank: the form fills nothing in. Optional tables and lists have a tick box, lists
    and maps have *Add* and *Remove*, and an input has *Choose…*. After each change the
    schema check runs, and the field it names is marked in red.
  - **TOML** is the file as text. A config the form cannot show exactly, such as one with an
    unknown key, stays here with the reason.
  - **Comments:** the form writes TOML without comments. When the file has comments and the
    form changed it, *Save* (and *Validate* or *Run*, which save first) asks before writing.
- **Right:** the results.
  - Each table carries its sample tag (in-sample, out-of-sample or descriptive).
  - **A dated table also has a Chart view** next to its Table view: a backtest's values and
    weights, a projection's fan, the risk report's VaR backtest, the portfolio report's value
    and TWR. Matplotlib's toolbar zooms, pans and saves an image; a line follows the cursor
    and the values of the nearest date show below, in the app's language; tick boxes show or
    hide the lines (eight at first). The chart draws the values as written: nothing is
    computed.
  - The scalars and figures are shown below the tables.
  - *Open report* and *Open folder* open them in the system's browser and file manager.
  - **Export PDF…** prints the report to an A4 PDF where you choose. The PDF is laid out by
    Qt, not by a browser: the words and numbers are the report's, the style is simpler, and a
    report with a wide table prints in landscape. For a print exactly as the browser shows it,
    use *Open report* and the browser's *Save as PDF*.

## Describing a portfolio (Portfolios)

A portfolio is a folder `portfolios/<name>/` with `transactions.csv`, the native qrlab file,
and `instruments.toml`, and `blocks.toml` once building blocks are typed. No broker export
is needed. The screen has three tables:

- **Instruments:** one row per fund, with ISIN, name, type, asset class, currency, the date of
  the facts and, where known, domicile, replication, distribution, TER, benchmark, hedging,
  inception, fund size and source. The facts come from the fund's KID or factsheet.
  `unknown` and `none` mean what they mean in the TOML file.
- **Transactions:** one row per transaction, its kind picked from a list. Only the cells its
  kind uses can be edited; the others are greyed out.
- **Building blocks** (phase 15.2):
  - each fund (its ISIN) and the cash in each currency (`EUR`) said in building blocks of the
    Portfolio Lab, one row per block, with a holding's shares adding up to 1, typed in the
    cells;
  - beside each fund, a suggestion from its asset class and benchmark, never applied;
  - the report config made from the screen then gets the `blocks` input. Its run writes the
    block weights and what each block leaves out of each fund.
- **Starting position:** for what you hold today without its history. It adds a deposit and
  one transfer in per instrument on a start date. You fill in:
  - the units;
  - the market price on that day, which is what performance starts from;
  - your original cost per unit, which gains and taxes use;
  - the cash.

*Validate and save* reads both tables exactly as the report will
({py:mod}`qrlab.experiments.portfolios`).

- **A problem** names its table, its row and the library's message, and nothing is written.
- **When both tables are valid,** both files are written through the library's writers, with
  the rows sorted by date.

*Create report config* writes a `portfolio_report` config with the portfolio's files and
`transactions_format = "native"`, and opens it on the Portfolio report screen. There you fill
in the price file, its mapping, the checks and the parameters, then Validate and Run.

**Your portfolio in the Lab.** Once that report has run, *Add my portfolio…* on the Lab screen
lists the finished reports with building blocks. It adds the one you pick as a candidate,
through the same library as `qrlab lab --add-portfolio`:

- **The weights are the report's.** They cannot be edited here, and the column says "your
  portfolio on" its date.
- **Its blocks stay chosen** while it is a candidate.
- **Removing it** removes its source too.

**Protection in the Lab** (17.7d). The *Protection* box under the blocks lists the project's
protected sleeves, up to three: a block held with puts or a collar rolled on it, priced by a
stated rule (the options guide, *Protection on a building block*).

- **Add, Edit, Remove:** the dialog asks the block, the strategy, the strikes in %, the roll,
  the volatility rule (scaled: the block's own volatility times a ratio over a window; or
  constant), the skew, the spread and the rate. It only writes the table; *Check* runs the
  library's checks and shows their message unchanged.
- **The weights:** each sleeve is one more row, `equity_put90 (protected …)`, typed like a
  block's. Removing a sleeve removes its weights.
- **The comparison:** a protected candidate's past shows its return and deepest fall without
  the protection too. The model check, the shock lab and the construction lab say *not
  applicable* for it, with the reason. When the candidates' histories cover different
  periods, the past says which; set `start` in the history analysis to align them.

**Prices and issuer files** (holdings, NAV history) are downloaded by you from the issuer's
website. *Import a downloaded file*, on the Data screen, copies one into the raw store,
unchanged, with its provenance. The app never downloads them itself (see
{doc}`data-sources`).

**The JST workbook** (`JSTdatasetR6.xlsx`, from macrohistory.net) is imported the same way:
name the dataset `JSTdatasetR6` and it is recorded with JST's source and licence, so the
*Asset classes* screen can read it as its `jst` input.

**A Vanguard fund, step by step.**

1. **Download** the two exports from the fund's page on a Vanguard Europe website:
   - *Download* under *Holdings details*;
   - *Download … prices* under *Prices and distribution*.
2. **Copy the price mappings** `configs/csv_mappings/vanguard_prices_market_eur.toml` (and,
   if you want the NAV, `vanguard_prices_nav_usd.toml`) into your workspace. Replace the
   made-up ISIN with your fund's.
3. **In the report config,** use `vanguard_holdings.toml` as the fund's `holdings_mapping`,
   with `as_of` set to the date in the file's preamble ("As at …"). The price mapping goes in
   `prices_mapping`.

**An iShares fund, step by step** (Italian website; see {doc}`data-sources` about its terms).

1. **Download** two files from the fund's page on ishares.com/it:
   - *Informazioni dettagliate sulle partecipazioni e dati analitici*, the holdings CSV;
   - *Scarica*, next to the fund's name, the fund-data file (`.xls`, really an XML
     spreadsheet, with the NAV history).
2. **Copy `configs/csv_mappings/ishares_nav.toml`** into your workspace. Replace the made-up
   ISIN with your fund's, and the currency with your share class's.
3. **In the report config:**
   - `ishares_holdings_it.toml` is the fund's `holdings_mapping`, with `as_of` set to the date
     on the CSV's first line;
   - the NAV mapping goes in `prices_mapping`.

   A country name the mapping does not list stops the run with its line: add it to the
   mapping's `country_values`.

## Things to know

- **Runs wait in a queue and run one at a time.** *Run* saves, validates and adds the config
  to the queue; the screen shows its place in line, then the seconds it has run. Runs of
  several screens line up in the order they were added.
  - Each run starts its own process, so it can be cancelled at once, whatever it is
    computing. Starting the process takes a few seconds, before the run itself.
  - *Cancel* (on the screen, or on the Queue screen) removes a waiting run, or ends a running
    one. The earlier results stay as they were; a cancelled run is not recorded and not
    counted as a configuration tried.
  - What was queued is what runs: a config that changed after it was queued is not run. Two
    runs that would write the same output folder cannot wait together.
  - The queue lasts for the session; *History* is the lasting record. Closing the app, or
    opening another workspace, with runs waiting or running asks whether to cancel them. The
    language cannot change until the queue is empty.
- **Unsaved edits are never lost silently.** Changing config or portfolio, opening another
  workspace, changing language or closing the window first asks *Save / Discard / Cancel*. A
  portfolio that does not validate is not saved: the app stays on it and shows the problem.
- **Re-running a config** replaces its outputs after asking. The trial ledger keeps every run.
- **Language:** English or Italian. Numbers and dates on screen follow it; files on disk never
  change. The runner's own messages and identifiers (kinds, files, tables, columns) stay as
  recorded.
- **Settings** are stored in an INI file, never in the Windows registry:
  `%APPDATA%\qrlab\qrlab-app.ini` on Windows. It holds only the language, the recent workspaces
  and the window size. The only registry entries are the installer's `.qrlab` association,
  under your user's `Software\Classes`; uninstalling removes them.
- **Shortcuts:** `Ctrl+S` saves the config and `F5` refreshes the screen.

## Self-test

`QuantResearchLab.exe --self-test WORKSPACE` (or `qrlab-app --self-test WORKSPACE`) runs every
config of a workspace through the real window and its queue, each in its own process, without
showing the window. Then it makes the example workspace in a temporary folder, opens its
example project the way a double click does, runs it all and checks that every row of the
comparison is current. It exits with code 0 only if every run succeeds and the comparison is
complete; a workspace without configs fails. The Windows build uses it in CI, also on an
installed copy.

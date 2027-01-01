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

## Advanced mode

The app opens with every page in the side bar, under the name of its section. *Advanced mode*, the
first tick in *Settings*, turns that off: what is left is the easy version. The choice is remembered.

| Advanced mode | Side bar | An analysis shows |
|---|---|---|
| **On** (as it starts) | every page | the answer, the numbers and the chart, the earlier runs, the file as text and every setting |
| **Off** | Home, My funds (with its Report), Try a portfolio, Compare, Data, How it works | the answer, the numbers and the chart |

- **The results are the same:** the tick hides, it never computes. Warnings that change how a number
  is read stay in both.
- **Unsaved changes are kept** when it changes.
- **An analysis opened from a file or from Activity** brings every page back for that session,
  without changing your choice.

## What can I do

Every analysis the program ships, 95 of them, each on a card with its question. *Try* copies it to the
working folder, already filled in, and runs it at once. The mark says what it needs:

| Mark | Meaning | The button |
|---|---|---|
| **Ready** | its data are in the folder, or it needs none | *Try* |
| **Needs your funds** | it reads your own transactions or prices | leads to *My funds* |
| **Data to download** | public files are missing; the card names them | leads to *Data*, with those files listed |
| **Invented data** | it can only run on made-up files | *Try*, with a banner over the results |

- **With your downloaded files,** a copy reads the newest one of each dataset, over every month they
  share. The example's own dates belong to made-up files and are not kept. Your starting values go on top.
- **Nothing is overwritten.** The copy is named after its question; a name already taken gets a number.
  An analysis already tried, with the same settings, shows its result instead of running again.
- **The studies** are copied as they are: they were set before looking at the results, so changing one
  makes another study. Each reads the exact files it names, not newer ones.
- **Search and filters:** by words, by page and by what is needed. *New analysis…* on a page opens the
  cards of that page; *From an empty sheet* is there for the rest.
- **Trying many** makes a lucky result more likely. The count of configurations tried, and its caution,
  stay beside the results that have them.

## The quick pages

*Try a portfolio* and *Compare* are a fast way in, with no file names and no configs. They edit the
same lab projects as the rest of the app and show the same results.

**Try a portfolio.** Pick a starting mix (invented examples, not advice), move the weights, press
*Calculate*. Four questions, each with a few numbers, a sentence and a chart or bars:

| Question | Analysis behind it |
|---|---|
| How did it do? | `history_lab`: return a year, deepest fall, worst 12 months |
| How much could I lose? | `history_lab`: the worst 1, 3, 5 and 10 years, and the deepest falls |
| And if markets crash? | `shock_lab`: equities -30 %, rates +2 points, dollar -10 %, all together |
| Will I reach my goal? | `future_lab`: the share of simulated futures that reach the goal |

- **Saved as you go.** The page writes a project in `lab/` and runs it with the runner the command
  line uses: the same project gives byte-identical tables. Only what changed is run again.
- **Weights must add up to 100 %.** The page says how many points are missing or too many.
- **A changed portfolio** keeps its last answer on show, marked as old, until it is calculated again.
- **What limits the answer stays visible:** the months covered, the block that makes the history
  short, how many portfolios were tried, and *What is assumed*. *All the details* opens the full
  result.
- **Annual blocks** (JST) and protected sleeves are for the other Lab pages.

**Compare** puts up to four portfolios of the project side by side. Each keeps its colour. Histories
that start together but end in different months share a chart of their common months; the page says so,
and each number still covers its own whole history.

**Building blocks** are grouped by kind everywhere, with a search field, their currency and the
first year of their data.

## The working folder

A working folder (a *workspace* in the command line and in this guide) is a folder with four
sub-folders:

| Folder | Content |
|---|---|
| `configs/` | the experiment configs (TOML) |
| `data/` | your files and the raw store; keep real data here |
| `portfolios/` | one folder per portfolio described on the *My funds* screen |
| `results/` | the outputs of every run, with their records |

The button under the app's name says which one is open. Its menu opens or makes another, lists the
recent ones and shows the folder in Explorer. The app never copies your files elsewhere, downloads only
the official data you ask for on the *Data* screen, and writes no logs outside `results/`.

- **A folder inside a workspace** opens that workspace.
- **A folder that is not a workspace** is never changed without asking. Answer no and it stays as
  it was.

## Screens

The side bar groups the screens by what they are for. A click on a section's name folds it; in a low
window the sections you are not in fold by themselves. An analysis
screen opens on its newest result; one never used says what to do first. Each screen opens with its name and the
question it answers. The status bar at the bottom says what is running and what waits. The
app follows Windows' light or dark mode.

| Group | Screen | What it shows |
|---|---|---|
|  | Home | the portfolios of a project on one chart, with their return, deepest fall and chance of the goal, and what to do next; without a folder, how to begin |
| My funds | My funds | describe a portfolio in two tables, then create its report config |
| My funds | Report | `portfolio_report` |
| My funds | Risk and scenarios | `risk_report` (from a returns file, or straight from your price files: daily, weekly or monthly, on the days they all hold, in one currency at the ECB rate, with a coverage table; step 22.5b) and `scenario_analysis` |
| My funds | Projections | `projection` |
| Portfolio Lab | Asset classes | `asset_history`: the history of the building blocks (phase 14.1), with your own series as blocks (14.1b) and annual JST blocks since 1870 (14.1c) |
| Portfolio Lab | Economy | `economy`: up to eight countries or lines of one indicator (houses, offices, commodities, the strength of a currency, debts, financial stress, what companies pay to borrow), with the worst falls of a portfolio marked and where each line stood when they began. It describes: none of these is something one could hold (step 22.22) |
| Portfolio Lab | The past | `history_lab`: an allocation of building blocks through history, its worst periods and the named episodes (phase 14.2a), with a plan of contributions or withdrawals and its cohorts at every start date (14.2b) |
| Portfolio Lab | The future | `future_lab`: up to six candidate allocations projected on the same simulated paths, with assumptions estimated from a window, bootstrapped from it or typed (phase 14.3) |
| Portfolio Lab | Trust in the models | `model_check`: the future lab's methods calibrated before every origin date and checked against what came next: PIT, band coverage, CRPS, tests on non-overlapping origins (phase 14.4). `model_check_panel`: two methods compared over several countries, with one test (22.14). What a project's check found is also written next to its projection |
| Portfolio Lab | What if | `shock_lab`: stated shocks (equities, rates through each bond model's maturity, a currency, inflation, named blocks) on up to six candidates, block by block, with every unshocked block listed (phase 14.5a); your own series are shocked through the blocks they are mapped to (step 22.5a) |
| Portfolio Lab | Construction | `construction_lab`: on a stated window, each candidate's risk contributions (volatility and expected shortfall), the construction methods under bounds and group bounds, the constrained frontier, and how stable each method's weights are over resamples of the window (phase 14.5b) |
| Advanced research | Optimiser | `optimisation` |
| Advanced research | Options | `options_lab`: a strategy of up to twelve options and the underlying, from a ready shape or leg by leg, with its result at every price drawn as you type (step 22.10c); `option_pricing`: options valued with Black-Scholes, Black-76, trees, Crank-Nicolson (American and barrier options too), Monte Carlo (with standard errors and variance reduction) or Heston's stochastic volatility (by COS, on a grid or on paths, American options and jumps in the price too), their Greeks, every value checked a second way, and the value's convergence (phases 17.1b, 17.2c, 17.3b, 17.6c); `vol_surface`: an implied-volatility surface fitted to synthetic or imported quotes, its static-arbitrage checks, Dupire's local volatility and values under it, and Heston calibrated to the same quotes with its stability, and the models between the two that keep the surface (phases 17.5c, 17.6c, step 21.6); `hedging_lab`: delta hedging simulated on discrete dates with costs, in a GBM or a Heston world, the P&L's distribution against the cost, every mean checked against an identity (phase 17.7a), and compared with a band around the delta, Leland's volatility, Heston's deltas and a second option (step 21.5) |
| Advanced research | Factor premia | `factor_premia`: the average return of the market, value, size, momentum and other factors, country by country, tested together so that a lucky one is not taken for a real one, and before and after a date you choose; in sample, before costs (step 22.22); `fama_macbeth`: Fama-MacBeth regressions of Ken French portfolios on CAPM, FF3 or FF5 (with or without momentum), with Fama-MacBeth and Shanken errors side by side, the pricing errors and the cross-sectional R², and the joint tests of the pricing errors (GRS and the Fama-MacBeth χ²), in sample (phases 13.2b and 19.2); `fama_macbeth_characteristics`: the premium of log size, known a stated number of months before each return, across the 49 or 10 industries or the 25 size and book-to-market portfolios as they enter and leave, with the months left out listed, in sample (phase 19.3) |
| Advanced research | Explain the results | `explain_lab`: one to four portfolios of building blocks (your own series too) against a reference, with three questions to turn on: the factors they depend on and what stays unexplained, where the difference in return comes from (weights, choices, exchange rates, costs) (the factors can be those of one country, step 22.22), and whether the difference of the Sharpe ratios may be luck, with the years of data an answer would take; in sample (step 22.19). `explain_portfolio`: the same three questions on your real portfolio, from its transactions (step 22.19b) |
| Advanced research | Backtests and studies | `backtest_lab` (up to six strategies and a benchmark on building blocks), `backtest` (one strategy on a returns file) and the studies |
| Other | Data | the building blocks' data in words, by source, with their age and terms; under *Technical details*, every file of the raw store with its size and hash; the downloads; *Import a downloaded file* |
| Other | What can I do | every analysis on a card, to try with one click |
| Other | Activity | *Now*: a card for each run waiting or running, with its time and *Stop*, and how long that kind usually takes after three runs (the median). *Done*: every run of the workspace under its day, with its outcome, how long it took and its answer in a sentence, or why it failed. A search and two filters; a double click opens the result; the dots at the end of a line run it again, show its folder or copy the path |
| Other | How it works | the parts of the app in plain words, with a button to each |
| Other | Settings | six groups: General, Appearance, Numbers and charts, Analyses, Folders, About |

Each analysis screen shows one thing at a time:

- **At the top:** two drop-down lists, for the project (*My analyses* are the folder's own) and for the
  analysis; *New analysis*; the button that changes between results and settings; *Run*, and *Cancel*
  while it runs.
- **Settings:** the config in two tabs, *Form* and *TOML* (in advanced mode), with *Save*, *Validate* and
  *Duplicate* under them. Validation shows the runner's messages unchanged.
  - **Form** is the settings page described below. **TOML** is the file as text: a config the page
    cannot show exactly, such as one with an unknown key, stays there with the reason.
  - **Comments:** the page writes TOML without comments. When the file has comments and the
    page changed it, *Save* (and *Validate* or *Run*, which save first) asks before writing.
- **Results:** what the page opens on. First the answer in a sentence, then the chart as tall as the
  window allows, with the main numbers beside it (above it in a narrow window). Where there is no line
  to draw, bars show the saved table (step 22.22).
  - **A run that failed** says why, in the place of the chart, with a button to what helps: the data,
    the files or the settings.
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

## The settings page

One page for all the analyses, built from each kind's schema (the keys of {doc}`kinds`).

- **Sections** in plain words, which fold. A closed one sums itself up in a line. The first two start
  open.
- **Every setting** has a name, its unit and an explanation. Its key in the file is in the tooltip and
  in the side panel.
- **Controls that suit the value:** a calendar, percentages typed as percentages, buttons for a few
  choices, minus and plus for whole numbers, one small box per item of a list, portfolios side by
  side with their totals, and correlations typed once for both sides.
- **Numbers as you write them.** In Italian a decimal comma and `31/12/2026` are read, and so is the
  file's own way. Text the page cannot read is kept as typed and said next to the box.
- **Nothing is filled in.** A blank box is a setting not given. The page counts the settings that still
  have the example's value.
- **Data by name:** when a file was downloaded, or a returns file's assets and dates. *Path* shows
  where it is.
- **The side panel** says what will be computed (blocks, the months they share, portfolios, simulated
  futures, money paid in, periods only used to learn), whether the settings are complete, with *Show me
  where*, and what the setting in use does. These are counts of what is typed, not results.
- **Blocks by name.** Where a setting names one of the portfolio's blocks (what a strategy chooses among,
  what it holds when it is out), the page offers the chosen blocks and your own series. Costs and weights
  have a line for each. *My own series* is in the data section of the past, future, trust, what-if and
  construction labs (step 22.5a); in the risk report, without a returns file, the weights have a line
  for each of your series. A strategy's rule is explained in a sentence, and its grid shows only the numbers
  that rule has.
- **Search** finds a setting by its name, key or explanation in either language. *Changed only* shows
  what differs from the example, and the arrow beside a setting puts the example's value back. *Undo*
  is Ctrl+Z.
- **Presets** (the bookmark): the settings saved under a name in the workspace's `presets/` folder, to
  use in another analysis of the same kind. The data files and the results folder are not part of it.

## The app's own settings

The *Settings* page has a list of groups on the left and one group at a time on the right. *General*
holds advanced mode, the language and *Restore…*, which puts the first values back after asking and
leaves the language and the folders alone. A sample number and a small chart show the choices of
*Numbers and charts* as they change. In the other groups:

- **Appearance:** the theme (as the system, light or dark), the text size (9 to 14 points) and the
  room around buttons and boxes (compact, normal, roomy). The window is drawn again to show a
  change, after asking if something is unsaved.
- **Numbers:** the significant digits of the numbers in tables (3 to 10). Files on disk keep every
  digit.
- **Charts:** the colours of the lines (safe with colour blindness, the default; bright; soft) and
  the height of a chart (low, normal, tall).
- **Runs at the same time:** 1 to 4. More than one ends sooner and uses more memory; each run is
  the same command-line runner either way, so the results do not change.
- **Folders:** where a report is saved first; *Forget* goes back to the folder last chosen.
- **Starting values of new analyses:** currency, tax on gains, cost per trade, starting sum and the
  window of history. A new analysis copied from an example takes a ticked value wherever the example
  has that setting, and says which ones it took; each can be put back with *Back to the example's
  value*. Nothing already saved changes, and an example that would no longer validate is refused
  with the reason.

## Describing a portfolio (My funds)

A portfolio is a folder `portfolios/<name>/` with `transactions.csv`, the native qrlab file,
and `instruments.toml`, `blocks.toml` once building blocks are typed, `benchmark.toml` once a
benchmark is chosen, `prices.toml` once a fund has its price file and `holdings.toml` once a fund
has its holdings file. No broker export is needed. The screen has six tabs:

- **Instruments:** one row per fund, with ISIN, name, type, asset class, currency, the date of
  the facts and, where known, domicile, replication, distribution, TER, benchmark, hedging,
  inception, fund size and source. The facts come from the fund's KID or factsheet.
  `unknown` and `none` mean what they mean in the TOML file.
- **Transactions:** one row per transaction, its kind picked from a list. Only the cells its
  kind uses can be edited; the others are greyed out.
- **Prices** (step 22.20):
  - one row per fund. *Choose or add a file…* takes the price file you downloaded, Euronext's, Amundi's,
    Vanguard's or iShares' ({doc}`data-sources`). The app recognises it and shows its source, currency, first
    and last day. **Choose the first date on the page before you download:** Euronext's gives five days
    otherwise;
  - three checks that it is the right file: the ISIN, when the file states it; the currency, which must be the
    one you bought the fund in; and the largest distance between the prices of your trades and the file's on
    the same day. Above 5 % the app warns you and leaves the choice to you: a split does it too;
  - **a newer file continues the older ones.** They must come from the same source, share at least one day and
    agree on every day they share. Otherwise nothing is joined, and the first day that differs is shown. Older
    files are kept, so a history longer than the site's own can be built up;
  - under the table, what is missing for the current fund: prices that start too late, stop too early or have
    a long hole while you held it, and whether there are 36 whole months of them;
  - **a few days without a price are no problem** (step 22.21). When a fund you hold has none for more than 5 days, and
    the next one comes within 14 days of the last, the portfolio is not valued on those days: its total return does
    not change. The tab says how many there are. A deposit or a withdrawal on one of them still stops the analysis,
    because that day's value is needed;
  - for a fund that pays dividends choose *Non-Adjusted* on Euronext's page: the dividends come from your
    transactions. A file that no layout reads can still be added in the analysis, with its own mapping.
- **Building blocks** (phase 15.2):
  - each fund (its ISIN) and the cash in each currency (`EUR`) said in building blocks of the
    Portfolio Lab, one row per block, with a holding's shares adding up to 1, typed in the
    cells;
  - beside each fund, a suggestion from its asset class and benchmark, never applied;
  - the report config made from the screen then gets the `blocks` input. Its run writes the
    block weights and what each block leaves out of each fund.
- **Benchmark** (step 20.3):
  - what to compare the portfolio with: blocks chosen from the Lab's list, a weight in per cent for
    each, how often the benchmark goes back to those weights, and a name;
  - *Create report config* takes it over, with the newest stored file of each source. A source not
    stored yet is named, with the Data page as the place to get it;
  - a benchmark from your own files, or with new weights from a date, is set in the report's
    settings instead.
- **What the funds hold** (step 20.6):
  - one row per fund. *Choose file…* takes the holdings file you downloaded from the issuer's
    website, Vanguard's or iShares' today ({doc}`data-sources`);
  - the app recognises the issuer and shows the file's date, how many holdings it has, their total
    weight and the five largest. Look at them: iShares' file does not name its fund, so the app
    cannot tell a wrong one. A file that is not recognised is refused, with the reason;
  - *Validate and save* copies the file, unchanged, into `portfolios/<name>/holdings/`, and a new
    report then shows countries, sectors, currencies, the largest companies and the overlap
    between funds;
  - a **swap fund** (replication *synthetic*) needs the file of a physical fund on the same index:
    its own file lists collateral, not what you are exposed to;
  - *Remove selected row* takes the file out of the next reports. It stays on the disk.
- **Starting position:** for what you hold today without its history. It adds a deposit and
  one transfer in per instrument on a start date. You fill in:
  - the units;
  - the market price on that day, which is what performance starts from;
  - your original cost per unit, which gains and taxes use;
  - the cash.

*Validate and save* reads every table exactly as the report will
({py:mod}`qrlab.experiments.portfolios`).

- **A problem** names its table, its row and the library's message, and nothing is written.
- **When every table is valid,** the files are written through the library's writers, with
  the rows sorted by date.

*Create report config* writes a `portfolio_report` config with the portfolio's files and
`transactions_format = "native"`, and opens it on the Portfolio report screen. With the funds' prices
chosen it also has them, the exchange rates when something is in another currency, and
the thresholds of the checks: a copy of the example's in the portfolio's folder, `checks.toml`, with the
volatility on 252 days a year. **They are examples, not recommendations:** change them there, and later
reports use yours. You fill in the other parameters, then Validate and Run. Without prices you also add the
price file, its mapping and the checks.

**Explain the results** (step 22.19b) writes an `explain_portfolio` config with the portfolio's files and
the newest stored files of the blocks and of the factors. Its settings are filled in, in sight and free to
change, and with the funds' prices chosen nothing is left to add: press *Run*. It answers what the portfolio can already answer:

| Question | What it needs |
|---|---|
| What do today's funds depend on? | 36 months of their **prices**; the transactions may be of yesterday |
| What did the portfolio depend on, as it was held? | 36 whole months of transactions |
| Why did it do better or worse than the benchmark? | a benchmark, the funds said in blocks, one whole month |
| Is the difference luck? | a benchmark and 36 whole months of transactions |

- **A question without enough history is left out,** and the first table of the results says why.
- **A month without a price in its last three days** ends at the latest one, when it is at most 5 days old (step
  22.21). The total return is exact; the split between that month and the next is approximate, and the notice names the
  month. With an older price, only the months after it are explained, and a warning says so.
- **The difference in return** is split into weights, choices and exchange rates, as on typed portfolios, and into
  three parts only a real one has: your funds against their blocks, what you bought and sold during the month,
  and the costs and taxes you paid. They add up exactly.
- **Today's funds were chosen knowing how they had done:** what the factors do not explain there says nothing
  about skill.
- **Data that are missing** are named, with the Data page as the place to get them, and nothing is written.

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
2. **Choose the prices file** in *My funds*, tab *Prices*: the app reads the column in the currency you bought
   in. In a config written by hand, copy `configs/csv_mappings/vanguard_prices_market_eur.toml` (or
   `vanguard_prices_nav_usd.toml` for the NAV), replace the made-up ISIN with your fund's and give it as
   `prices_mapping`.
3. **Choose the holdings file** in *My funds*, tab *What the funds hold*. In a config written by
   hand, use `vanguard_holdings.toml` as the fund's `holdings_mapping`, with `as_of` set to the
   date in the file's preamble ("As at …"): another date stops the run.

**An iShares fund, step by step** (Italian website; see {doc}`data-sources` about its terms).

1. **Download** two files from the fund's page on ishares.com/it:
   - *Informazioni dettagliate sulle partecipazioni e dati analitici*, the holdings CSV;
   - *Scarica*, next to the fund's name, the fund-data file (`.xls`, really an XML
     spreadsheet, with the NAV history).
2. **Choose the fund-data file** in *My funds*, tab *Prices*. In a config written by hand, copy
   `configs/csv_mappings/ishares_nav.toml`, replace the made-up ISIN with your fund's and the currency
   with your share class's, and give it as `prices_mapping`.
3. **In the report config:**
   - the holdings CSV is chosen in *My funds*, tab *What the funds hold*. In a config written by
     hand, `ishares_holdings_it.toml` is the fund's `holdings_mapping`, with `as_of` set to the
     date on the CSV's first line: another date stops the run.

   A country name the mapping does not list stops the run with its line: add it to the
   mapping's `country_values`.

## Things to know

- **Runs wait in a queue and run one at a time** (or up to four at once, in *Settings*). *Run* saves, validates and adds the config
  to the queue; the screen shows its place in line, then the seconds it has run. Runs of
  several screens line up in the order they were added.
  - Each run starts its own process, so it can be cancelled at once, whatever it is
    computing. One process waits with the libraries loaded, so a run starts at once (step 22.22); the
    next one is prepared while it works. It takes about 230 MB of memory: *Quick start of the
    analyses*, in *Settings*, turns it off, and each run then takes a few seconds to start.
  - *Cancel* (on the screen, or *Stop* in *Activity*) removes a waiting run, or ends a running
    one. The earlier results stay as they were; a cancelled run is not recorded and not
    counted as a configuration tried.
  - What was queued is what runs: a config that changed after it was queued is not run. Two
    runs that would write the same output folder cannot wait together.
  - The queue lasts for the session; *Done*, in *Activity*, is the lasting record. Closing the app, or
    opening another workspace, with runs waiting or running asks whether to cancel them. The
    language cannot change until the queue is empty.
- **Unsaved edits are never lost silently.** Changing config or portfolio, opening another
  workspace, changing language or closing the window first asks *Save / Discard / Cancel*. A
  portfolio that does not validate is not saved: the app stays on it and shows the problem.
- **Re-running a config** replaces its outputs after asking. The trial ledger keeps every run.
  Runs at the same time wait for each other to write it. If a line cannot be read, the app says which
  and offers to repair the list: the runs whose records are in `results/` are put back, and the old
  file is kept.
- **Language:** English or Italian. Numbers and dates on screen follow it; files on disk never
  change. The runner's own messages and identifiers (kinds, files, tables, columns) stay as
  recorded.
- **Settings** are stored in an INI file, never in the Windows registry:
  `%APPDATA%\qrlab\qrlab-app.ini` on Windows. It holds only the language, advanced mode, the recent
  workspaces, the last page, the window size and the choices of *Settings*. The only registry entries are the installer's `.qrlab` association,
  under your user's `Software\Classes`; uninstalling removes them.
- **Shortcuts:** `Ctrl+S` saves the config, `F5` refreshes the screen, `Ctrl+R` runs, and `Ctrl+1` to
  `Ctrl+9` open the sections of the side bar in their order. `Ctrl+PgDn` and `Ctrl+PgUp` go through the
  pages of a section.

## Self-test

`QuantResearchLab.exe --self-test WORKSPACE` (or `qrlab-app --self-test WORKSPACE`) runs every
config of a workspace through the real window and its queue, each in its own process, without
showing the window. Then it makes the example workspace in a temporary folder, opens its
example project the way a double click does, runs it all and checks that every row of the
comparison is current. It exits with code 0 only if every run succeeds and the comparison is
complete; a workspace without configs fails. The Windows build uses it in CI, also on an
installed copy.

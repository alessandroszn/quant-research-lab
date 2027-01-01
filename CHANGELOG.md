# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Stamp duty and IVAFE: 2027, cash, the foreign credit and the monthly rates** (steps 20.1 and
  20.2, design note `docs/design/20.1-wealth-taxes-2027-and-cash.md`).
  - **2027 is computed.** The testo unico D.Lgs. 123/2025 keeps the same rules for a natural
    person, and the published 2027 budget law (L. 242/2026) changes the duty of companies only. The
    report names its articles.
  - **Current accounts:** an optional `cash` in an account's `custody` computes the fixed €34.20
    a year, from the average balance of the ledger's daily cash. Nothing is due up to €5,000 with
    one bank. The report shows each average, to compare with the bank's.
  - **A wealth tax paid abroad:** an optional `foreign_wealth_tax` (year = euro) lowers the IVAFE
    of that account, before the €12 threshold.
  - **The IVAFE on securities now uses the monthly average rate,** as the tax return asks:
    `EcbConverter.at_monthly_average`, the mean of the ECB's daily rates. It changes past
    results by little (0.35 % for dollars in December 2025).
  - **`wealth_tax_years.csv` gains four columns at the end:** `stamp_duty_cash`, `ivafe_cash`,
    `credit` and `ivafe_net`. `ivafe_payable` is now after the credit. Without `custody` nothing
    changes. No new dependency.
  - **Fixed, by cents:** the stamp duty of quarterly and monthly statements, and of accounts
    opened during the year, divides by 366 in leap years, and is rounded to the cent before the
    €0.10. The examples of circolare 48/E of 2012 are now tests.
- **Faster runs, clearer pages, more data** (step 22.22, design note `docs/design/22.22-faster-clearer-richer.md`).
  - **A process waits, ready,** in the app: short analyses answer in 0.1 to 1.1 s instead of 3 to 5. The results are the
    same, byte for byte. A setting turns it off.
  - **Results start with the chart,** with the main numbers beside it. Four analyses that had none now have bars: what
    if, construction, the optimiser and the check of the methods. The side bar's sections fold, and a failed run says
    why, with a button to what helps.
  - **A new page, *Economy*:** houses, offices, commodities, currencies, debts, financial stress and what companies pay
    to borrow, by country, with the worst falls of a portfolio marked. It describes and proposes no signal.
  - **Factors by country:** the average return of the market and of 13 themes in 14 countries and areas, tested
    together, before and after a date. *Explain the results* can use one country's factors.
  - **New sources:** the World Bank's commodity indices, the Federal Reserve Board's excess bond premium, Global Factor
    Data, more series of the BIS and the ECB's indicators of stress. Their terms are in the data guide, and the page
    *Data* shows them in the app's language with the source's words underneath.
  - **In the library:** the kinds `economy` and `factor_premia`, `lab.economy`, `lab.premia`, `data.bis_economy`,
    `data.ecb_stress`, `data.world_bank`, `data.jkp`, `experiments.ledger` and optional `start` and `end` in
    `model_check`. Seven more cards (95 in all).
- **A few days without a price no longer refuse the report or the explanation** (step 22.21, design note
  `docs/design/22.21-holes-in-prices.md`).
  - **Days left out:** with the new optional setting `max_price_gap_days`, a day on which a fund held is in a hole of
    its prices is not a valuation date. The total return does not change. A day with a deposit or a withdrawal is
    still refused. My funds writes 14 in the analyses it makes.
  - **Months closed at the latest price,** no older than `max_price_age_days`, in the explanation and in the report
    against building blocks. When it is older, the explanation keeps the months after it.
  - The notes and the notice name the fund, the days and the months.
  - **In the library:** `portfolio.price_holes`, `days_without_prices` and `has_recent_prices`.
- **Prices in My funds: choose the file once, every analysis finds it** (step 22.20, design note
  `docs/design/22.20-prices-in-my-funds.md`).
  - **A new tab, *Prices*,** with a row per fund. The app recognises the downloaded file (Euronext, Amundi,
    Vanguard, iShares), shows its dates and says what is missing: prices that start too late, stop too early,
    have a hole, or are far from what you paid.
  - **A newer file continues the older ones** when they share a day and agree on every shared day. The files are
    kept as downloaded and never overwritten.
  - ***Explain the results* is ready to run,** and *Create report config* has the prices, the exchange rates and a copy
    of the example's thresholds, marked as examples.
  - **In the library:** `data.recognise_prices`, `price_layouts`, `join_prices` and `price_mapping_text`,
    `experiments.price_files`, the optional table `[states]` of a price mapping, and the mapping
    `amundi_etc_nav.toml`. The report and the explanation accept a fund in several price files of the same source.
- **"Explain the results" on the real portfolio, from its transactions** (step 22.19b, design note
  `docs/design/22.19b-explain-my-portfolio.md`).
  - **What does it depend on?** Twice: the portfolio as it was held, and today's funds at today's weights over
    all the prices they share.
  - **Why did it do better or worse?** Besides weights, choices and exchange rates: each fund against its blocks,
    what was bought and sold during the month, the costs and taxes paid. The parts add up exactly.
  - **Is the difference luck?** The test of 22.19 on the real monthly returns.
  - A question without enough history is left out, with the reason; the others are answered.
  - **In the app:** the button *Explain the results* in My funds, which fills in everything but the prices; one
    more card (88 in all); the answer in a sentence for each question.
  - **In the library:** the kind `explain_portfolio`, `portfolio.period_contributions`, `monthly_contributions`,
    `holding_returns` and `weights_held`, `attribution.attribute_holdings` and `said_in_blocks`. `Income` in
    the portfolio's ledger says its currency. New example `example_explain_portfolio.toml` on invented funds
    (`scripts/make_example_portfolio.py`).
- **"Explain the results": three questions on a portfolio against a reference** (step 22.19, design note
  `docs/design/22.19-explain-the-results.md`).
  - **What does it depend on?** The sensitivities to Kenneth French's share factors, turned from dollars into
    the investor's currency, and to bonds and gold; what stays unexplained, with its interval; and the same over
    moving windows.
  - **Why did it do better or worse?** The difference in return split exactly into weights, choices inside each
    class, exchange rates and yearly costs.
  - **Is the difference luck?** Ledoit and Wolf's test on two Sharpe ratios, its interval, the smallest difference
    these data could show and the years an answer would take.
  - **In the app:** a page of its own, three cards (87 in all), the answer in a sentence for each question.
  - **In the library:** the kind `explain_lab`, `qrlab.lab.explain`, `attribution` by class and currency,
    `stats.factors_in_currency`, `metrics.sharpe_difference_interval`, `metrics.detectable_difference` and
    `metrics.periods_to_detect`. New examples: `example_explain_lab.toml`, `example_explain_lab_attribution.toml`
    and `example_explain_lab_luck.toml`, with two more synthetic files.
- **"What can I do": every shipped analysis, to try with one click** (step 22.18, design note
  `docs/design/22.18-more-in-sight.md`).
  - **A page of 84 cards,** each with its question and a mark: ready, needs your funds, data to download
    or invented data. *Try* copies the analysis to the working folder and runs it. *New analysis…* opens
    the same page, filtered.
  - **On your files:** a copy reads the newest download of each dataset, over every month they share.
    Nothing is overwritten. The 21 studies are copied byte for byte.
  - **A banner** over the results of an analysis that reads made-up files. There was none before.
  - **In the library:** `qrlab.experiments.catalogue`.
  - **In the package:** the wheel and the Windows program carry the examples and the studies. An
    installed app had none, so *See the examples* was missing there too.
- **The results wholly in the app's language** (step 22.17, design note
  `docs/design/22.17-all-in-italian.md`).
  - **In the app:** the words that a run writes in its tables ("not recovered", `filtered_historical`,
    "hedged at 20 %, every 5 days"), the lines and the months of the charts, the single values and the
    names in the Italian answer. The codes read as words in English too.
  - **Only when shown:** the runs' files, the HTML reports and the command line are the same to the
    byte. A text the app does not know stays as recorded.
  - **Headers and titles** that some optional tables of `portfolio_report`, and the tables of loans,
    swaps, currency hedging and taxes, did not have.
  - **In the library:** `cell_words`, `is_known_cell` and `shown_value` in `qrlab.experiments.labels`.
    A test opens every example and fails on a text without words.
- **Stochastic local volatility, a model between local volatility and Heston** (step 21.6, design note
  `docs/design/21.6-stochastic-local-volatility.md`).
  - **In the library:** `calibrate_leverage` finds by particles the function that makes Heston
    reprice a surface, `mixed_parameters` scales its volatility of variance, and `leverage_values`
    values European options and single barriers on other paths. `repricing_errors` and `within_limit`
    check the result on the surface's own options. `heston_step` takes a leverage; without one its
    results are the same.
  - **In `vol_surface`:** the optional table `[parameters.stochastic_local]`, with several mixing
    weights in one run. The run adds the tables `mixing_prices`, `repricing` and `leverage`, a chart
    of the values against the weight, and the range in the answer. New example:
    `example_vol_surface_stochastic_local.toml`.
  - **Refused:** a value from a weight whose error on the surface, with two standard errors, is above
    the stated limit; the table without `[parameters.heston]` or without contracts.
- **Other ways to hedge, compared at the same cost** (step 21.5, design note
  `docs/design/21.5-hedging-with-costs.md`).
  - **In the library:** `leland_volatility`, `whalley_wilmott_band` and `hedge_paths`, which hedges
    with any target, a band around it and a `SecondOption`; `delta_hedge` now calls it, with the
    same results. For Heston, `heston_surface` (value, delta and slope in the variance at many
    points at once), `minimum_variance_delta` and `vega_neutral_hedge`. `simulate_world` also
    returns the variance of each path, and `HedgeOutcome` the number of trades.
  - **In `hedging_lab`:** the optional table `[parameters.compare]`. The run adds the table
    `hedgers`, with each hedge beside the fixed dates that cost the same, a chart of the width
    against the cost, and the checks for every hedge. New examples:
    `example_hedging_lab_costs.toml` and `example_hedging_lab_heston_hedgers.toml`.
  - **Refused:** Heston's hedges in a world without Heston, a second option that does not expire
    later, a band by risk aversion with no costs, and Leland's volatility below zero.
- **Double and partial-time barriers** (step 21.4, design note
  `docs/design/21.4-double-partial-barriers.md`).
  - **In the library:** `DoubleBarrier` (a level on each side of the spot) and `BarrierWindow` (a
    barrier watched only until or only from a date), valued by `exotic_value`, `pde_value` and
    `exotic_monte_carlo_value`. The formulas, each with a second one that checks it:
    `double_barrier_images` and `double_barrier_sines`, `partial_barrier_formula` and
    `partial_barrier_integral`.
  - **In `option_pricing`:** the types `double_knock_out` and `double_knock_in` with `lower` and
    `upper`, and `watched_until`, `watched_from` and `at_start` on a single barrier. A barrier
    watched from a date must say what a price already beyond it does that day. New example:
    `example_option_pricing_double_barriers.toml`.
  - **Refused:** rebates and American exercise on these barriers, and Heston and the trees with them.
- **Jumps in the price on Heston, the model of Bates** (step 21.3, design note `docs/design/21.3-bates.md`).
  - **In the library:** `qrlab.derivatives.PriceJumps` (jumps a year, the average jump as a share of the
    price, the deviation of its logarithm), taken by every Heston function of the characteristic
    function and by `heston_monte_carlo`. A barrier watched continuously has its bridge cut at every
    jump's time.
  - **In `option_pricing`:** the optional table `[parameters.jumps]` with `model = "heston"`, by formula
    or on paths. The run adds the value and the smile without the jumps, the derivatives in the
    three parameters and a table of the jumps by expiry. New example:
    `example_option_pricing_bates.toml`.
  - **Refused:** jumps on the grid, with American options, or more than 200 expected on paths.
- **American options under Heston** (step 21.2, design note `docs/design/21.2-heston-american.md`).
  - **On the grid:** `heston_grid` and `heston_pde_value` take American calls and puts, exercised at any
    time or on equal dates (`exercise_dates`), and give the critical spot over time.
  - **On paths:** `qrlab.derivatives.heston_least_squares` gives a low and a high estimate, each with
    its standard error. Its parts, `fit_exercise_rule` and `dual_payoffs`, can be used on their own.
  - **In `option_pricing`:** `style = "american"` with `model = "heston"`, by `method = "adi"` or, with
    `[parameters.monte_carlo.american]`, `method = "monte_carlo"`. Each method checks the other, so a
    grid with an American option now needs a seed. New example:
    `example_option_pricing_heston_american.toml`.
  - **Refused:** with a barrier, with cash dividends, or under a rate curve that is not flat.
- **Heston on a grid, with barriers** (step 21.1, design note `docs/design/21.1-heston-grid.md`).
  - **In the library:** `qrlab.derivatives.heston_grid` and its dated version `heston_pde_value` solve
    Heston's equation in the spot and the variance by the Douglas, Craig-Sneyd or
    Hundsdorfer-Verwer scheme. They give the value, delta, gamma, theta and the sensitivity to
    today's variance, for European vanillas and for barriers watched continuously.
  - **In `option_pricing`:** `method = "adi"` with `model = "heston"`, and `variance_steps` and
    `scheme` in `[parameters.grid]`. Every value has a measured error, and a vanilla is checked
    against COS within it. New example: `example_option_pricing_heston_grid.toml`.
  - **Barriers on Heston's paths now have a second method.** Watched continuously and under a flat
    rate, they are checked against the grid; before, they were marked "not checked". In the
    existing example that row passes; no value of any example changes.
- **What the funds hold: the issuers' files in the app** (step 20.6, design note
  `docs/design/20.6-issuer-holdings.md`).
  - **In the app:** a tab *What the funds hold* in *My funds*. You choose the file you downloaded;
    the app recognises the issuer, shows its date, the number of holdings, their total weight and
    the five largest, and a new report looks through the fund. The file is copied unchanged.
  - **In the library:** `qrlab.instruments.recognise_holdings` finds the issuer (Vanguard or iShares
    today) and accepts a file only when one layout reads all of it. The layouts are now part of the
    package.
  - **The date comes from the file.** A holdings mapping can say where the file states it
    (`date_row`, `date_column`, `date_prefix`, `date_format`), as Vanguard's and iShares' now do.
    A different `as_of` stops the report.
  - **Whose holdings they are:** `describes = "fund"` or `"index"` in
    `[parameters.holdings.<ISIN>]`. The report says when they are the index's, and when it could not
    check how a fund follows its index.
  - **The issuers' terms were read again** on 2026-12-23 (`docs/guides/data-sources.md`). None allows
    automatic downloads: `qrlab fetch` does not change. Xtrackers and SPDR stay out.

- **Which units a sale takes: FIFO, LIFO and specific lots** (step 20.5, design note
  `docs/design/20.5-cost-basis-methods.md`).
  - **The configurable tax model** has two new optional keys: `cost_basis` (`average`, also when
    absent, `fifo`, `lifo` or `specific`) and `lots`, the units each sale takes of each purchase.
    With lots, the exemption by holding period is exact: each lot has its own age and gain.
  - **A new table,** `tax_lots.csv`, lists the lots of every sale.
  - **In the library:** `qrlab.tax.sale_costs`, `CostMethod`, `SaleCost` and `LotUsed`. The ledger
    and the profit and loss stay at average cost.
- **The portfolio report checks its expected shortfall** (step 20.4, design note
  `docs/design/20.4-es-backtest-in-the-report.md`).
  - **The Basel zone** of the VaR backtest, green, amber or red: always shown with the backtest, and
    written to `traffic_light.csv`. No existing number changes.
  - **Acerbi and Székely's Z1 and Z2,** only with the new `expected_shortfall = { draws, seed }` in
    `[parameters.risk.backtest]`: a table in the report, `es_backtest.csv`, an `es` column in
    `var_backtest.csv`, and the scalars `es_z1_pvalue` and `es_z2_pvalue`.
  - **No p-value for Z1 when it would mislead:** with the historical model and fewer than 10
    returns in the tail, a right model gives a false alarm up to four times in ten. The report
    gives the reason in its place.
- **A composite benchmark, and capture ratios, in the portfolio report** (step 20.3, design note
  `docs/design/20.3-composite-benchmark.md`).
  - **Several components** with stated weights, a rebalancing rule (`never`, `monthly`,
    `quarterly`, `yearly`: none is assumed) and new weights from a date. The report lists them, and
    `benchmark_weights.csv` holds the weights before and after every rebalancing.
  - **From your files or from building blocks.** Blocks are compared month by month; the months
    left out are named with their reason. New input groups: `extra_benchmark`,
    `extra_benchmark_mapping` and `benchmark_data`.
  - **Up and down capture** for every benchmark on monthly returns, with the number of months behind
    each and a warning below 12. New scalars: `up_capture`, `down_capture`, `up_months`,
    `down_months` and `compared_total`. No existing number changes.
  - **In the app:** a *Benchmark* tab in *My funds*, saved as `benchmark.toml`, which a new report's
    config takes over with the stored data it needs. The report's sentence compares the two returns.
- **More data: 82 new building blocks, and results in euros from 1974** (step 22.16, design note
  `docs/design/22.16-more-data.md`).
  - **A euro before 1999,** `euro_before_1999`, in every analysis on blocks and in a project
    (`[portfolio]`, project format 4): the ECU, the mark or the lira, back to June 1974, with the
    BIS's month-end exchange rates and consumer prices. It is off unless asked for, and every
    result that uses it says so.
  - **Shares:** large value, small, quality and momentum in developed markets, Europe and emerging
    markets; four US styles; eight US sectors; eleven more countries, and Japan from 1975.
  - **Bonds, prices and cash:** US company bonds at 5, 10 and 20 years, the first in the lab; UK
    inflation-linked gilts; inflation in Italy, Germany, France and Spain; cash in six currencies.
    Francs and yen can now be hedged.
  - **Ten more countries** of the annual history since 1870.
  - **In the app:** the blocks by region, style, sector and class; the easy version keeps its short
    list. *Data* names the new sources, and says which classes only a fund's file can fill.
  - **New sources** for `qrlab fetch`: BIS, Eurostat, US Treasury, Bank of Japan, Bank of Canada,
    and SARON from the Swiss National Bank.
  - **New dependency, `xlrd`** (BSD licence): the US Treasury publishes its corporate bond curve
    only as old `.xls` files, which `openpyxl` cannot read.
- **A clear app, in two versions** (step 22.15, design note `docs/design/22.15-clear-app.md`).
  - **Simple and Nerd,** a switch at the bottom of the side bar, remembered. Simple lists seven pages
    and hides files, runs and tables; Nerd has everything. Both show the same results, and the
    warnings stay in both. The app starts in Simple.
  - **A new Home:** the project's portfolios on one chart, a small table, three things to do. Without
    a folder it says what a working folder is and how to begin.
  - ***How it works*,** a page with the parts of the app in plain words and a button to each.
    "Workspace" is now "working folder" in the whole app, with its own menu in the side bar.
  - **Flat pages:** an analysis is chosen from a drop-down list, and its settings open in place of its
    results. Pages are made ready while nobody clicks, so a first click no longer freezes the window.
  - **Charts** have lighter grids and, on the plain ones, the names next to the lines.
  - **Six starting mixes** instead of three, from cash to all shares (invented weights, not advice).

- **Projections that count what the window does not know** (step 22.14, design note
  `docs/design/22.14-honest-bands.md`).
  - **A setting, `estimation_uncertainty`,** for the methods `estimated` and `bootstrap` of
    `future_lab` and `model_check`: each path first draws its own estimate of the window, so the
    bands widen with the horizon. Missing means off, and old configs give the same numbers.
  - **A pre-registered study** (`configs/studies/bands_with_estimation_error.toml`) on six
    countries since 1871: with the setting the bootstrap's 90 % bands are better at ten years
    (exact p 0.0024). They hold 66 % of the outcomes against 57 %: **still far from 90 %.** New
    projects start with the setting on.
  - **How far to trust it, next to the projection:** how often the bands held, whether the check
    judges the projection's own method, and what the history is too short to check. A new check
    starts from the projection's method.
  - **A new kind, `model_check_panel`:** two methods compared over several countries of the annual
    history, with one exact test.
  - **`model_check` writes each band's interval score,** in new columns at the end of `origins`
    and `scores`. `qrlab.lab` gains `interval_score`, `sign_change_test` and `separate_dates`, and
    `qrlab.simulation` `draw_moments`. No new dependency.
- **A faster, clearer app** (step 22.13, design note `docs/design/22.13-faster-clearer-app.md`).
  - **Speed:** the first usable screen comes in 2.9 s instead of 6.3 s (medians, the owner's
    1,864 data files), and a small start window shows after 0.2 s. Pages are built at their
    first visit and redrawn only when something changed; provenance files are read once; heavy
    libraries load where they are used.
  - **Answers within reach:** Home's questions and latest results open the page that has the
    answer. The analysis pages list the lab projects' runs too, read-only, with a button to the
    project.
  - **One page to compare,** with three views: in brief, every analysis, the project.
  - **Words instead of codes:** `classico_60_40` reads "Classico 60/40", an analysis has its
    page's name, times are local (UTC in the tooltip and in the files).
  - **Charts higher on the page:** no repeated title, buttons as icons, the legend above the
    drawing.
  - **A goal that tells nothing apart is said,** with a goal to try instead.
  - **Data page:** one folded line per source with its terms, a curve's maturities under one
    line, and a column with the blocks that read each dataset.
- **`scripts/run_tests.py`** runs every test over several processes (250 s instead of more than
  half an hour) and fails if a test file was missed.

- **A side bar of six sections, and ten app bugs fixed** (step 22.12, design note
  `docs/design/22.12-app-audit-and-navigation.md`, option A).
  - **Side bar:** six sections (Home; My portfolios; Try and compare; Past, future, crises;
    Build and research; Data) instead of 21 lines in five groups, which did not fit a
    1300×830 window. A section's pages are tabs over the page; Activity and Settings sit at the
    bottom. Ctrl+1 to Ctrl+8 and Ctrl+PgDown/PgUp move between them.
  - **Newer data is not a changed project:** a run whose config differs only in its input
    files has the new status `newer data`, said as such, instead of "the project changed".
  - **One window:** a second start of the app brings the first window to the front and hands
    it its project (`qrlab_app/single.py`: a lock file claimed before the window is built, and a
    local socket). A window that does not answer is said.
  - **Plan periods say their unit:** settings in periods are written in months or years, from
    the blocks, and the flows show their sums before the run (`qrlab.experiments.plan_summary`).
  - **Smaller fixes:** a growth index axis reads `×2,5`, no longer `2,500`; the config lists no
    longer cut their text; the workspace pill shows the folder's name; a broken link to the
    data is said on Home and Data; "Try a portfolio" no longer fails to open when a data file
    is missing.

- **A more polished look in the app** (step 22.11, design note
  `docs/design/22.11-one-folder-one-launcher-polish.md`). Every screen and setting stays as it
  was; only the look changes.
  - **Sidebar:** the app's name at the top. The selected screen is a filled, rounded row, and
    the focus box is gone.
  - **Home:**
    - the question cards have heading-size titles, no longer the size of a headline number;
    - their buttons sit at the bottom right, at their own width, as do the three workspace
      buttons;
    - the workspace is shown in a pill;
    - the list of recent workspaces is as tall as its rows.
  - **Tables of results:** striped rows and numbers on the right. The row numbers are lighter,
    and the corner cell is coloured like the headers.
  - **Empty screens** are centred.
  - **The status text** has room from the edge, and the primary button darkens under the
    mouse.
  - **Contrast:** every text colour meets WCAG AA (4.5 : 1) in both themes, checked by a new
    test.
    - The muted grey failed it in the light theme (3.0 to 3.6), so it is darker.
    - In the dark theme the accent is lighter, and the text on it is dark.
- **Backtests of expected shortfall, the library** (step 19.1a, design note
  `docs/design/19.1-es-backtests.md`).
  - **`qrlab.risk.es_backtest`:** Acerbi and Székely's (2014) Z1, the size of the losses beyond
    the VaR, and Z2, their number and size together. P-values are simulated from each
    forecast's own tail, with an explicit number of draws and generator.
  - **`TailLaw`**, a forecast's VaR, ES and tail quantiles, with a constructor for every method:
    historical, normal, Cornish-Fisher, filtered historical, EVT (also filtered and on GARCH
    residuals), GARCH and GARCH filtered historical. `rolling_tail_laws` and `garch_tail_laws`
    give one per date, from the returns before it.
  - **`qrlab.risk.traffic_light`:** the Basel zones (MAR99.17) of a number of VaR exceptions,
    for any number of forecasts.
  - **Checked against** the paper's Table 4 (critical values) and Table 1 (power), MAR99's
    Table 2, an exact binomial p-value and hand examples.
  - No new dependency. Existing functions and reports do not change.
- **Expected shortfall backtested in the kind `risk_report`** (step 19.1b).
  - **Basel zones, always:** a table `traffic_light` with the zone of all the forecasts and,
    with more than 250, of the latest 250. Every existing config gains this table and one
    sentence in its notice; its other tables and numbers do not change.
  - **ES tests, optional:** `[parameters.backtest]` takes
    `expected_shortfall = { draws = 10000, seed = 20261215 }`. It adds the table `es_backtest`,
    the headline numbers `es_z1_pvalue` and `es_z2_pvalue`, and each date's ES in `var_backtest`
    and its chart.
  - **`filtered_historical`** is now a backtest `model` too.
  - **A new example,** `example_risk_report_es.toml`: a normal model on fat-tailed synthetic
    returns passes the VaR tests and fails Z1.
  - **A methodology page** on what the ES tests can and cannot say, with their simulated
    rejection rates (`scripts/es_backtest_rejections.py`).

- **Twenty-eight more building blocks** (step 22.1, design note
  `docs/design/22.1-more-equity-markets.md`), all from the Ken French Data Library and usable
  wherever the present ones are.
  - **Regions:** Japan, Asia-Pacific without Japan, North America, and the developed markets
    without the US, from 1990.
  - **Countries:** Italy, Germany, France, Spain, Switzerland, the United Kingdom, Canada and
    Australia, from 1975 or 1977 to December 2025.
  - **US stocks:** ten industries, small caps, and large and small value and growth, from 1926.
  - **US dollar cash:** one-month Treasury bills, from 1926.
  - **`qrlab.data.ken_french_countries`:** a strict parser of the country file, which has its own
    format.
  - `qrlab fetch` and the app download the eight new files. Suggestions for your funds, existing
    configs and their results do not change. No new dependency.
- **US, UK and Swiss government bonds, and pound cash** (step 22.2a, design note
  `docs/design/22.2-bonds-cash-inflation.md`): twelve more building blocks.
  - **Bonds:** the United States and the United Kingdom at 2, 5, 10 and 20 years, Switzerland at
    2, 5 and 10, on the bond model of the euro and German blocks. They start between 1961 and
    1992.
  - **Pound cash:** SONIA compounded ACT/365, from February 1997.
  - **Parsers:** `qrlab.data.federal_reserve`, `qrlab.data.bank_of_england` and
    `qrlab.data.snb`. The Swiss rates are published annually compounded and are converted.
  - `closed_month_bond_returns` counts a month only when the curve holds a day of the next one, for
    a file updated once a week.
  - `qrlab fetch` and the app download the four new files. Existing configs and their results do
    not change. No new dependency.
- **US and UK inflation, real terms in dollars and pounds, and US inflation-linked bonds** (step
  22.2b, design note `docs/design/22.2-bonds-cash-inflation.md`): five more building blocks, 77 in
  all.
  - **Inflation:** `us_inflation` (BLS CPI-U, from February 1921) and `uk_inflation` (ONS CPI
    D7BT, from February 1988).
  - **TIPS:** `us_tips_5y`, `_10y` and `_20y`, from February 1999: a real zero-coupon bond on the
    Federal Reserve Board's TIPS curve, its principal indexed to the Treasury's reference CPI
    (`reference_cpi`, `tips_returns`). The floor at maturity is left out. A new group in the app,
    *Inflation-linked bonds*.
  - **Real terms by currency:** euros deflate by the HICP, dollars by the CPI-U, pounds by the UK
    CPI (`PRICE_INDICES`, `real_currency`). Other currencies still raise. `request_inflation` now
    takes the currency.
  - **October 2025:** the US CPI was not published; qrlab uses 325.604, the US Treasury's value,
    and every run that covers the month says so.
  - **Parsers:** `qrlab.data.bls` (one POST request and one raw file per decade; the fetcher gains
    `Poster` and `UrlFetcher.post`) and `qrlab.data.ons`; `parse_us_real_curve` for the TIPS curve.
  - `qrlab fetch` and the app download the thirteen new files. Runs that use the BLS data cite it
    with the date of access. Euro runs give the same numbers to the bit. No new dependency.
- **Gold** (step 22.3, design note `docs/design/22.3-gold.md`): one more building block,
  `gold_implied`, 78 in all, in US dollars from January 2000.
  - **The month-end price of a fine ounce implied by central banks' reserves:** the Eurosystem's
    (ECB, dataflow RA6) to December 2010, the Swiss National Bank's (cube `snbimfra`) from January
    2011, each return within one source (`implied_gold_price`, `gold_returns`, `GOLD_SWITCH`).
  - **Parsers:** `qrlab.data.snb.parse_gold_reserves` and `qrlab.data.ecb.parse_eurosystem_gold`;
    `Unit.AMOUNT` for stocks of money or gold. The ECB parser now checks each series' `UNIT_MULT`.
  - **The name** is `gold_implied`, not `gold`: the example `example_asset_history_own.toml` and
    any config may name an own series `gold`.
  - **A notice:** the price is not a fund, and the banks value gold at the LBMA Gold Price, a
    licensed benchmark; the price series is for private research and is not published.
  - A new group in the app, *Gold*. `qrlab fetch` and the app download the three new files.
    Existing configs and their results do not change. No new dependency.
- **Belgian and Japanese government bonds** (step 22.4, design note
  `docs/design/22.4-european-and-japanese-bonds.md`): seven building blocks, 85 in all,
  `belgium_gov_{2,5,10,20}y` in euros from January 1994 and `japan_gov_{2,5,10}y` in yen from
  September 1980 (10 years from August 1986).
  - **From published par curves:** the National Bank of Belgium's OLO curve and Japan's Ministry of
    Finance's JGB curve, taken as par yields, bootstrapped to zero-coupon rates
    (`qrlab.blocks.par_yields.par_to_zero`, annual or semi-annual coupons) and rolled as the other
    bond models (`curve_bond_returns`).
  - **The error measured on Germany** (`scripts/bond_error_germany.py`, on the Bundesbank's curve):
    the bootstrap is within 0.01 % a year of the zero model at 2 to 20 years with Belgium's
    rounding. With Japan's grid it is within 0.01 % at 2 to 10 years, but +0.21 % at 20 years, so
    there is no `japan_gov_20y`.
  - **Spain and Italy are not blocks.** A par bond priced at the next month's yield of the same
    maturity (`par_bond_returns`, `yield_bond_returns`) is 0.4 % to 0.6 % a year below the exact
    price on the German curve, beyond the note's bound. The Banco de España's table is downloaded
    and read (`qrlab.data.bde`). The Bank of Italy's site was down for maintenance.
  - **Parsers and downloads:** `qrlab.data.nbb`, `qrlab.data.mof_japan` (two files, the history and
    the current month, `combine_jgb_curves`) and `qrlab.data.bde`. `qrlab fetch` downloads all
    four files. The run's notice carries each source's citation.
  - The shock lab moves the new blocks by their maturity. The app shows them in its existing
    bond groups. Existing configs and their results do not change. No new dependency.
- **Own series in four more labs** (step 22.5a, design note
  `docs/design/22.5-own-series-everywhere.md`): `future_lab`, `construction_lab`, `model_check`
  and `shock_lab` take `[inputs.own_series]` as `asset_history` and `backtest_lab` do.
  - **Future, construction and trust labs:** an own series is a column beside the blocks, cut to
    the common window or continued by its `before` blocks. A notice says the fund carries its
    costs and its tracking and a block does not. Own series need the run's currency, not
    `native`; the typed method of the future lab takes none.
  - **The shock lab** shocks a fund through the blocks of its `against`, at its shares:
    `qrlab.lab.FundFacts` and `shocked_returns(..., funds=...)`. A fund without `against` takes
    only a typed or a propagated move. `hedged_to` is refused there: the blocks are not hedged.
  - **The reverse stress test** refuses, with a clear message, blocks that move together exactly
    (an own series equal to a block), instead of overflowing on a singular covariance.
- **The risk report from price files** (step 22.5b, same design note).
  - **`qrlab.blocks.aligned_returns`** builds the returns of several price files (`PriceFile`) on
    the days they all hold, with nothing filled, converted at the ECB rate of the same day through
    the euro, daily, weekly (the last common day of each week) or monthly. A day repeating the
    previous price is kept or dropped as asked. The result counts the days lost to calendars and
    to missing rates, and gives a coverage row per file.
  - **The kind `risk_report`** takes either its returns file, as before, or own series with
    `[parameters.prices]`: `frequency`, `currency` and `repeated_prices`, and the input `ecb_fx`
    when a file is in another currency. The price type comes from the series. A new table
    `coverage`, the headline `common_days` and a notice on what was left out and on prices struck
    at different times.
  - **A new example,** `example_risk_report_prices.toml`, on two synthetic daily files
    (`scripts/make_example_own_prices.py`).
- **A mapping for Euronext Milan's price files** (step 22.5c, same design note):
  `configs/csv_mappings/euronext_prices.toml` reads the closing price of the xlsx that a fund's
  or a share's *Historical data* page on live.euronext.com exports. Written from 24 files the
  owner downloaded by hand on 2026-12-19, tested on a synthetic workbook in the same layout.
- **Mappings for Amundi's NAV files** (step 22.5c): `amundi_nav.toml` reads the official NAV
  and `amundi_nav_reinvested.toml` the NAV with the distributions reinvested, for distributing
  funds. Written from 16 files the owner downloaded by hand, tested on a synthetic workbook.
  - **A file format `xlsx_values`** (`qrlab.data.sheets.read_xlsx_values_rows`) reads an xlsx's
    cell values with the standard library and ignores its styles: openpyxl refuses Amundi's
    workbooks, whose stylesheet writes colours as `0xffffff`. A DOCTYPE or entity declaration
    and a part over 100 MB unpacked are refused. A date stored as a number is refused in a
    date column, since it cannot be told from a number without the styles.
  - **A mapping key `end_at_blank_row`**, false by default: the table ends at its first empty
    row, and the rows after it (an issuer's source line and notices) are counted in a note.
  - Existing mappings and their results do not change.
  - Existing configs and their results do not change. No new dependency.
- **Short positions and leverage: a margin account** (step 22.7, design note
  `docs/design/22.7-short-positions.md`).
  - **In the engine:** `run_backtest_targets(..., financing=Financing(...))`. Weights may be
    negative and add up to anything; the rest is the account's cash, which earns a cash block's
    return less a credit spread, or pays it plus a debit spread. Shorts pay a borrowing fee.
    An initial margin bounds the targets' gross exposure; a maintenance margin closes every
    position when the equity falls below its share of the exposure, and an account that ends
    below zero records what is owed. The result gains a `FinancingRecord`.
  - **In `history_lab` and in `backtest_lab`'s `fixed` rule:** `[parameters.financing]`. The
    path or summary gains the exposure, the cash, fees, interest, margin call and debt;
    `borrow_sensitivity` reruns every portfolio with a short at the fees times 0, 1, 2 and 4,
    since the fee is an assumption. Refused together with a plan, option protection or trade
    limits. The other rules of `backtest_lab`, and the kind `backtest`, stay long only.
  - **Shorts and taxes:** a short's cost basis is the value it was opened at, and a trade that
    turns a long into a short closes it first. Ongoing fees are charged on longs only. With long
    positions only these rules give the same numbers as before, to the last digit.
  - Existing configs and their results do not change. No new dependency.
- **Study 5's drawdown test with longer blocks** (step 19.5, pre-registered in design note
  `docs/design/19.5-study-5-longer-blocks.md` before any run with other blocks).
  - **Two study configs,** `configs/studies/study5_blocks_8.toml` and `study5_blocks_12.toml`:
    Study 5's main one with mean bootstrap blocks of 8 and 12 quarters instead of 4.
  - **A new §4.6 in `docs/studies/05-protection.md`.** H4, that the put makes the deepest fall
    shallower, is robust to the block length: the 90 % interval is [+1.2, +17.3] points at 8
    quarters and [+2.6, +16.8] at 12, both above zero. The margin is thin and rests on one
    crisis. Study 5's published verdicts do not change.
  - No code change and no new dependency.
- **Study 1 out of sample on Developed and Europe** (step 19.4, pre-registered in design note
  `docs/design/19.4-study-1-international.md` before any number on these files was computed).
  - **Two study configs,** `configs/studies/volatility_managed_developed.toml` and
    `volatility_managed_europe.toml`, on the Ken French files of the 202610 vintage, from 1990,
    with the US study's settings unchanged and their own trial ledger (N = 108).
  - **A new §8 in `docs/studies/01-volatility-managed.md`.** The pre-specified test of the US
    exception is replicated in Europe, the primary sample: real-time volatility-managed
    momentum at cap 5× and 10 bp has a net Sharpe ratio higher by 0.67 a year (z 3.10,
    p 0.002). The other five factors again gain nothing in real time.
  - No code change and no new dependency. Sections 1–7 of the study are unchanged, apart from one
    dated sentence pointing to §8.
- **Fama-MacBeth on unbalanced panels and lagged characteristics** (step 19.3, design note
  `docs/design/19.3-fama-macbeth-unbalanced.md`).
  - **`qrlab.stats.characteristic_premia`:** one cross-section a period on the assets with a
    return and every characteristic `lag` periods before. The lag is required and at least 1,
    against look-ahead. Periods with fewer than `min_assets` assets, or collinear
    characteristics, are left out and listed. The premia carry Fama-MacBeth errors with
    Newey-West lags, which refuse a period left out between kept ones. Each asset's pricing
    error comes with its number of periods. There is no Shanken correction: characteristics
    are observed, not estimated.
  - **Checked against** the note's hand example in exact fractions, statsmodels one period at
    a time, 13.2's `cross_sectional_premia` on a balanced panel, and a seeded simulation of a
    known premium with assets entering and leaving (unbiased, 95 % coverage in [93 %, 97 %]).
  - **A new kind, `fama_macbeth_characteristics`,** on the 49 industries (new in
    `qrlab.data.ken_french`, with their missing early years), the 10 industries or the 25 size
    and book-to-market portfolios. The characteristic is log size, from the files' average firm
    size. Tables `premia`, `per_period`, `cumulative`, `assets` and `skipped`, all in sample.
  - No new dependency. `fama_macbeth` and `cross_sectional_premia` do not change.
- **Joint tests of the pricing errors** (step 19.2, design note
  `docs/design/19.2-joint-pricing-tests.md`).
  - **`qrlab.stats.grs_test`:** Gibbons, Ross and Shanken's F test that every time-series
    intercept on traded factors is zero, exact for normal iid errors, with the asymptotic Wald
    form beside it, each asset's alpha and t-value, and the largest Sharpe ratios of the factors
    alone and with the test assets.
  - **`qrlab.stats.pricing_error_tests`:** the Fama-MacBeth χ² of the cross-sectional pricing
    errors, with Fama-MacBeth's covariance (explicit Newey-West lags) and with Shanken's. The
    singular covariance is handled by projecting on the space orthogonal to the regressors,
    with no tolerance to choose.
  - **Checked against** two hand examples in exact fractions, statsmodels, a pseudo-inverse, the
    Sharpe-ratio reading, an exact identity between the two χ², and the tests' size in seeded
    simulations.
  - **In the kind `fama_macbeth`:** a table `joint_tests`, the headline numbers `grs`,
    `grs_pvalue`, `fm_chi2_pvalue` and `fm_chi2_shanken_pvalue`, and each portfolio's
    time-series alpha and its t-value in `assets`. A test that cannot be computed (too few
    months for GRS, or a singular covariance) is a row of NaN with its reason, and the run goes
    on. Every existing config gains these outputs and one sentence in its notice; its other
    tables and numbers do not change.
  - No new dependency.
- **Interest-rate swaps and currency hedging** (step 22.8, design note
  `docs/design/22.8-swaps-and-hedging.md`).
  - **`qrlab.derivatives.swaps`:** a plain fixed-for-floating swap on one zero curve, payer or
    receiver, with 1, 2, 4 or 12 fixed payments a year: its annuity, par rate, value and DV01.
    Checked against QuantLib's `VanillaSwap` to 1e-8 and against hand examples.
  - **Five curves, `qrlab.blocks.curves`:** the ECB's AAA curve, the Bundesbank's, the Federal
    Reserve's, the Bank of England's, and EIOPA's euro risk-free curve, read from its monthly
    files by `qrlab.data.parse_eiopa_curve` (annually compounded rates, converted to continuous
    ones). A curve is the last day on or before `as_of` with every maturity of 1 to 30 years.
  - **In `shock_lab`:** `[[parameters.swaps]]` holds swaps next to the candidates, with a
    notional as a share of the value; a swap moves with `rates_bp` only, and its change joins
    the shocks, the contributions and the coverage. A table `swaps` gives each swap's par rate,
    value and DV01, and `curve_check` compares EIOPA's par rates with the ECB's when EIOPA's
    curve is used. Swaps are refused with a reverse stress test, and in another currency than
    the portfolio's.
  - **Currency hedging with forwards:** `[parameters.hedging]` in `history_lab`, `backtest_lab`
    and `shock_lab` hedges chosen blocks into the portfolio's currency. The forward premium is
    the same month's difference of the two cash blocks (EUR, USD or GBP), which a forward
    signed at the month's start would know; a cost a year is stated. A table `hedging` gives
    each block's forward premium, hedge result, cost and hedged return and volatility. In the
    shock lab a hedged block loses the stated share of the currency move.
  - **`qrlab.blocks.hedge_parts`**, the parts of a hedged return, and `block_returns(...,
    hedged=...)`.
  - Existing configs and their results do not change. No new dependency.
- **One settings page for every analysis** (step 22.10a, design note
  `docs/design/22.10-advanced-workbench.md`), in place of the app's two forms.
  - Folding sections, and a name in English and Italian for every setting, with its unit and
    explanation.
  - A calendar, percentages, buttons, small boxes for lists, portfolios side by side, correlations
    typed once, and data files by name with their dates.
  - A side panel that says what will be computed and what is missing; search, *changed only*, undo,
    back to the example's value, and presets saved in the workspace.
  - **`qrlab.experiments.setting_names` and `run_facts`:** the names, the sections and the panel's
    lines, with no screen.
  - Configs do not change: every example survives the page value by value. No new dependency.
- **The backtest lab** (step 22.10b, design note `docs/design/22.10b-backtest-lab.md`): a new kind
  `backtest_lab`, beside the old `backtest`, which does not change.
  - **Up to six strategies and a benchmark** on building blocks and own series, over one common
    window, with the same costs, fees, taxes and lag.
  - **Eleven rules:** fixed weights, volatility target, trend, momentum, dual momentum, inverse
    volatility, risk budgets, minimum variance, maximum diversification, HRP and maximum Sharpe
    with shrunk means.
  - **Limits** per block, class and named group; relative bands, a cap on trades and a smallest
    trade; costs and yearly fees per block; a monthly saving or withdrawal.
  - **Checks:** sub-periods, sensitivity to each number, a grid judged on the months after the
    choice, the deflated Sharpe ratio over every run, and Holm-corrected tests against the benchmark.
  - **`qrlab.lab.strategies` and `qrlab.lab.strategy_runs`:** the rules and the runs, as pure
    functions. `qrlab.backtest` and `qrlab.optimization` gain the new trade settings, off by default.
  - **In the app:** blocks picked by name, each rule explained in a sentence, and a chart of what
    each strategy held.
  - The app's tests no longer keep a table's header item across a redraw, which crashed the suite now
    and then (the fix of `e03afc5`, also seen on Windows).
  - No new dependency.
- **The options lab** (step 22.10c, design note `docs/design/22.10c-options-lab.md`): a new kind
  `options_lab`, beside the old `option_pricing`, which does not change.
  - **A strategy of up to twelve options** and the underlying. A strike is a price, a percentage or a
    delta; an expiry is a date or a number of days, and the options may end on different dates; each
    option may have its own volatility, typed or taken from its price.
  - **Results:** cost, best and worst result and break-evens, before and after fees; Greeks by option;
    the profit at every price; what if the price and the volatility move, or the days go by.
  - **Every model and method:** Black-Scholes, Black-76 and Heston; formulas, trees and
    Crank-Nicolson, with American exercise. Every value is checked a second way.
  - **In the app:** thirteen ready strategies to start from, and a chart, figures and what-if tables
    that follow what is typed.
  - **`qrlab.derivatives.strategies`** and **`qrlab.experiments.option_builder`:** the calculations
    and the ready shapes, with no screen.
  - The *Explore* tab of the options page is no longer shown: the lab replaces it.
  - No new dependency.
- **The construction lab takes views, risk budgets and a turnover limit** (step 22.10d, design note
  `docs/design/22.10d-construction-and-settings.md`). Existing configs and their tables do not change.
  - **Black-Litterman expected returns:** `expected = { source = "black_litterman", market, risk_aversion,
    tau, views }`. Views are absolute ("A returns 3 %") or relative ("A beats B by 2 %"), with He and
    Litterman's uncertainty. A table `black_litterman` gives the prior and the posterior of every block
    and view; the stability resamples recompute both.
  - **Risk budgets:** a method `risk_budgeting` with `risk_budgets`, each block's share of the risk.
  - **Turnover:** `turnover = { from, most }` binds minimum variance and the frontier. The other
    methods are computed without it, and the portfolios table gives every turnover and names a limit
    broken.
  - **`qrlab.lab`:** `black_litterman_returns`, `black_litterman_table`, `View`, `turnover` and the
    method `risk_budgeting` in `construct`. Checked against hand examples.
  - **A new example,** `example_construction_lab_views.toml`.
- **The app's own settings** (step 22.10d): theme, text size and spacing, significant digits, chart
  colours and height, up to four runs at once, the first folder for reports, and starting values
  (currency, tax on gains, cost per trade, starting sum, window) that a new analysis copied from an
  example takes, saying which. **`qrlab.experiments.starting_values`** maps each value to the settings
  of every kind. No new dependency.
- **Two quick pages in the app** (step 22.9, design note `docs/design/22.9-simple-mode.md`).
  - **Try a portfolio:** sliders, three invented starting mixes, one button and four questions: how
    did it do, how much could I lose, what if markets crash, will I reach my goal.
  - **Compare:** up to four portfolios side by side.
  - Both write a lab project and run it with the command line's runner: byte-identical tables.
  - **`qrlab.experiments.simple` and `simple_answers`:** the numbers, the sentences in English and
    Italian, the starting mixes and the standard analyses, with no screen.
  - **`qrlab.experiments.block_groups`:** every building block in one named group, with a search.
  - No new dependency.

### Changed

- **"What do today's funds depend on?" counts more months** (step 22.21). A month whose last price is up to
  `max_price_age_days` old now counts, where the limit was three days. Only funds with such a month are affected: their
  history is longer and their sensitivities change slightly.
- **One advanced mode, on by default** (step 22.18). A tick in *Settings* replaces the two buttons of the
  side bar, and every page is in the side bar under its section's name. The app opens with every page
  also where the simple version was stored; turning the tick off is remembered.
- **Activity:** cards for what runs now, with the usual time after three runs, and the finished runs by
  day with their duration and their answer, a search, filters and a menu.
- **Settings** in six groups, each with a line of explanation for every choice, and *Restore…*.
- `qrlab.experiments.labels` is now a package, and the app's `screens.py` gives the names of one
  module per page. Every import stays as it was.
- `list_configs` can also list the lab projects' configs (`projects=True`) and only some kinds
  (`only=`); `ConfigEntry` has the new field `project`.
- **The app never opens on an empty page** (step 22.9). An analysis opens on its newest result, the
  lab on its comparison or its weights, and a page never used says what to do first.
- **Building blocks** are chosen in a grouped list with a search field, their currency and first year.
- **The Data screen** lists the data in words, grouped by source.
- **The page *Portfolios*** is now called *My funds*.

### Fixed

- **A second click on the app's shortcut could go unanswered** (note 22.12, B8). When it reached
  the first window in the very moment that window began to listen, its connection was dropped:
  after 15 seconds the second start said that the app was not answering, and the project it was
  given did not open. Found by a test that failed once on GitHub's Windows.
- **Two differences between Windows and Linux.** A price or holdings file named by hand with a backslash was refused on
  Windows only. Lab projects written in the same instant, like the examples, now open by name on every system.
- **Two runs at the same time could damage the list of the configurations tried** (`trials.jsonl`): one line was cut
  and every later run of that folder stopped. One writer at a time now; a damaged line is named, and the app offers to
  repair the list from the runs' records (step 22.22).
- **Six cards on the annual data since 1870 always failed on the real file.** Five now start in 1922, after the last
  hole in Italy's bill rate; the comparison of two methods accepts up to 40 separate dates instead of 20 (step 22.22).
- **A failed run showed an empty box:** the reason is now where the chart would be (step 22.22).
- **Money paid in or taken out on a day without prices stopped the report and the explanation** ("flow on
  2023-03-05 is not on a valuation date"). Those days are now valuation dates, at the latest price known
  within `max_price_age_days`. A run that was accepted gives the same numbers.
- **A report made from My funds is named after its file:** two of them had the same folder of results, and the
  second was refused.
- **"Latest price … is from …" names its fund.**
- **Activity and Settings jumped to Home** when the window was left and used again: with no line chosen
  in the side bar, Qt chose the first one.
- **Two texts of the app's results:** an empty cell in a column of text showed `nan` (now a dash), and a
  tab's title lost its "&" ("PL" for "P&L").
- **The app's details charts named their lines and axes by the tables' columns** (`local_volatility`,
  `mixing`), beside a table whose headers were translated. They now have the headers' words in the
  app's language, and percentages and money in their unit when every line has the same one. Names from
  a config (`least_risk`) read as words, in the main chart too, and a group that is a number is
  written as one.
- **A barrier with a negative rate stopped with a raw error** (step 21.4). `barrier_value` took a root
  that only a rebate paid at the hit needs. Without that rebate it now works at any rate; with it, a
  rate too negative is refused with a clear message.
- **A price within 0.1 % of a barrier was refused** (step 21.4). The formula's Greeks moved the spot
  across the barrier, and one such point on the profile's grid stopped the whole run. The step is now
  half the distance from the barrier; every other value is unchanged.
- **`call_line` ignored a barrier** (step 21.4) and answered as for a vanilla call. It now refuses it.
- **The far end of Heston's smile could show rounding** (step 21.3). Where an option is worth less than a
  hundred-millionth on a forward of 100, its implied volatility came from COS's last digits: 7.9 %
  in a case where the smile was near 7.2 %. Those points are now left empty.
- **A swap fund's collateral was read as its exposure** (step 20.6). The file such a fund publishes
  lists the shares its bank left as a guarantee, not what you are exposed to. The look-through now
  refuses it for a fund marked `synthetic` and asks for its index's holdings, for example from a
  physical fund on the same index. A report that used such a file now stops.
- **Two errors in the Italian tax section** (step 20.5). They change the tax shown for sales with
  several purchases or with charges on funds.
  - ***Dichiarativo* used the average cost.** For shares, bonds and ETCs the law sells the units
    bought last first (TUIR art. 67, comma 1-bis; from 2027 D.Lgs. 117/2026, art. 76, comma 2).
  - **Charges were taken off the capital income of funds.** They are now a loss under other income
    (Circolare 21/E of 10 July 2014), so a fund's sale can take two rows in `tax_events.csv`.
- **No small windows flash at a click in the app** (step 22.15, design note
  `docs/design/22.15-clear-app.md`): parts of a page were shown before the page took them, and
  Windows opened each as a window of its own. A test opens every page and tab and finds none.
- **Histories that end in different months are compared** on the months they share, and the page says
  so; one month more in a portfolio used to leave the comparison without a chart.
- **With the largest text the app fits a 1280×800 screen,** and no chart, caution or sentence is cut.
- "Confronta" no longer fails to open when a project's data file is missing.
- The short comparison chart draws every portfolio chosen; it drew only the first two.
- A portfolio ticked in one project is no longer ticked in another.
- **Two defects found with the first real data** (design note
  `docs/design/data-2026-12-unfinished-month.md`).
  - **The Bundesbank's one-year curve** was refused, because its title says *1.0 year*. The block
    `german_gov_2y` can now be built.
  - **A month still running no longer counts as a whole month.** With an ECB file downloaded on
    16 December, the euro bond blocks and the currency conversion gave a return for December.
    The last month now counts only if at most one TARGET2 business day is missing at its end
    (`qrlab.blocks.unfinished_month`), and the notice names the month left out. A run repeated
    on a file downloaded mid-month can end one month earlier than before. Published results and
    examples do not change.
- **Percentages are converted exactly.** In the app's form a percentage could come back as a neighbour
  of the number in the file (one unit in the sixteenth digit) when it was typed again.
- **Removing a block or an asset** also removes its line from the correlation matrix typed next to it,
  so the correlations left stay with their assets.
- **The shock lab moved only euro and German bonds with `rates_bp`** (step 22.5a). US, UK and
  Swiss government bonds, added in 22.2a, now move with it too; inflation-linked bonds are left
  untouched, with a note, since a nominal rate move is not a real-rate move.
- **Opening a folder inside a workspace** made a second, empty workspace in it. It now opens the
  workspace, and a folder that is not a workspace is never changed without asking.

## [1.4.0] - 2027-01-02

Milestone M13, *deeper research* (phases 13.2 to 13.4), and Level 18, *release quality* (18.1
to 18.4).

- **Cross-sectional tests:** Fama-MacBeth regressions with Shanken's correction, and the kind
  `fama_macbeth`.
- **International factors:** daily Developed and Europe factors, and Study 1's kind on those
  regions.
- **The factor zoo's second round** (Study 3, section 7): Romano-Wolf across the predictors,
  the post-publication decay under a trend and month effects, and the decay by category.
- **Release files:** one `SHA256SUMS.txt` for the wheel, the sdist and the Windows files, with
  LF endings, checked on Linux and Windows.
- **Downloads that retry** a busy server, a stated number of times.

Every change to the public API since 1.3.0 is an addition: no name is removed, 16 names are new,
and four existing signatures gain parameters with defaults. The one narrowing: `FetchError`
now takes a single message.

### Added

- **Downloads that retry a busy server** (step 18.3, design note
  `docs/design/18.3-download-retry.md`).
  - **`FetchError` says whether another attempt may help** (`transient`), and gives the wait
    a server asked for (`retry_after`). `UrlFetcher` sets both.
    - Transient: HTTP 429, 502, 503 and 504, timeouts, and dropped or truncated connections.
    - Not transient: other statuses (HTTP 500 included), an unreachable host, and a refused
      URL.
  - **`RetryingFetcher`** wraps any fetcher. It retries transient errors only, with
    exponential delays capped and `Retry-After` honoured up to the cap. Every parameter is
    explicit, and the final error lists every attempt.
  - **`qrlab fetch` and the app** use it: 3 attempts, waits of 2 s and then 4 s, a cap of
    30 s (`DOWNLOAD_ATTEMPTS`, `FIRST_RETRY_DELAY_SECONDS`, `MAX_RETRY_DELAY_SECONDS`).
    `qrlab fetch` prints each retry on stderr, and `qrlab.cli.main` takes `sleep` for tests.
  - **Unchanged:** only the bytes of the attempt that succeeded are stored, and the
    provenance format is the same.
  - **Fixed on the way:** a truncated body (`http.client.IncompleteRead`) used to escape as a
    traceback. It is now a `FetchError`.
  - The IDEAS row is removed. No new dependency.

- **One `SHA256SUMS.txt` for every release file** (step 18.2, design note
  `docs/design/18.2-release-checksums.md`).
  - `packaging/checksums.py` writes and checks the file in the format of GNU `sha256sum`:
    sorted names, lowercase hashes, LF line endings. It uses the standard library only.
  - The release workflow now lists the wheel and the sdist with the Windows files, and checks
    the file with `sha256sum -c` before it creates the draft. Until now the file listed only
    the two Windows files, though the wheel is the install path.
  - The Windows build writes its own file with the script and checks each line with
    `Get-FileHash`.
  - The installation guide shows how to check the wheel on Linux and macOS.
  - The IDEAS row said the Windows line endings made `sha256sum -c` fail on Linux; GNU
    coreutils 9.4 (Ubuntu 24.04) reads them, so the gap was only the missing files. The row is
    removed.
  - v1.3.0, prepared before this step, keeps the Windows-only file. No new dependency.

- **Study 3's second round, run and written up** (step 13.4c, same design note): section 7 of
  `docs/studies/03-factor-zoo.md`, run on 2026-12-11 with the stored OSAP files and seed
  20261210. The trial ledger of `study3-factor-zoo` now counts 4 configurations.
  - **H4 (descriptive):** Romano-Wolf passes 59 of 160 "clear" predictors in sample (36.9 %),
    fewer than Holm's 83, a subset of them. The bootstrap finds the far tail of the
    t-statistic heavier than the normal that Holm assumes. After publication the count is 0 by
    construction: one 14-month window's thin draws put a floor of 0.054 under every adjusted
    p-value.
  - **H5 supported** under both controls. With a linear trend the post-publication decay is
    −52 % (−58 % without); with month effects it halves to −27 %, p = 0.012. The extra
    decline at publication beyond the end of the sample does not survive either control.
  - **H6:** equal post-publication coefficients across Accounting, Price, Analyst and Other
    are rejected in the main universe (F(3, 1193) = 2.75, p = 0.042) but not in the
    robustness universe (p = 0.092); mostly a difference of level, not of proportion.
  - The two round-2 configs now point to section 7 (they said section 8; the study has six
    numbered sections). A row in `docs/IDEAS.md` records better treatments of short windows
    in the unbalanced Romano-Wolf.
- **The factor zoo's second round, the kind and configs** (step 13.4b, same design note).
  - **`study_factor_zoo` gains three optional parameters,** each off when absent:
    - `romano_wolf = { block_length, n_resamples }`:
      - adds the tables `romano_wolf_in_sample` (in sample) and
        `romano_wolf_post_publication` (out of sample);
      - adds a *Romano-Wolf* row to both counts tables;
      - adds the scalar `romano_wolf_thin_draws`;
      - requires `[experiment] seed`, which is refused otherwise.
    - `time_effects` (`"trend"`, `"month"`):
      - adds the table `decay_time_effects`, with one row per specification: the first
        round's, then the trend, then month effects;
      - adds the scalars `H5_trend_supported` and `H5_month_supported`.
    - `category_groups`, the `Cat.Data` values that get a group of their own, with the rest
      pooled as `Other`:
      - adds the table `decay_by_category`;
      - adds the scalars `category_wald_f` and `category_wald_p`.

      A value that no selected predictor has is refused, and so is the name `Other`.
  - **The report** gains a *Second round* line, with the Romano-Wolf settings when present,
    and the sections *Calendar time (H5)* and *Decay by data category (H6)*.
  - **New configs:** `configs/studies/factor_zoo_clear_round2.toml` and
    `factor_zoo_broad_round2.toml`.
    - They keep the experiment name `study3-factor-zoo`, so the trial ledger will count four
      configurations.
    - Their settings, pre-registered: block length 6, 2000 resamples, seed 20261210, trend and
      month effects, and the groups Accounting, Price and Analyst.
    - They were validated in 13.4b and run in 13.4c.
  - **Without the new parameters,** the first-round configs give byte-identical tables and
    report to `main`. This was checked on synthetic files.
  - **Tests:**
    - each parameter alone and all three together, through the CLI and the runner;
    - tags and labels;
    - the seed rule;
    - reproducibility with the seed;
    - the refusals.
- **The factor zoo's second round, the library** (step 13.4a, design note
  `docs/design/13.4-factor-zoo-again.md`, approved 2026-12-10, which pre-registers H4-H6).
  - **`qrlab.stats.romano_wolf_panel_means`:** Romano-Wolf on an unbalanced panel.
    - Each column is tested on its own rows.
    - One circular block bootstrap of the whole index draws the rows jointly. Each column
      keeps the drawn rows where it has a value, studentized by their Bartlett HAC error.
    - A draw that keeps fewer than `min_rows` rows, or has zero variance, counts against
      rejection. `RomanoWolfTest.thin_draws` reports such draws per column.
  - **`qrlab.stats.two_way_fixed_effects_ols`:** entity and time fixed effects by alternating
    projections, with errors clustered.
    - The absorbed effects are counted as entities + times − connected components.
    - `PanelResult` gains `n_times` and `n_components`, which stay `None` for one-way fits.
  - **`qrlab.stats.wald` and `WaldTest`:** a joint test of Rβ = r on the clustered covariance,
    F with (q, G − 1) degrees of freedom.
  - **`qrlab.studies.factor_zoo`:**
    - `romano_wolf_counts`;
    - `decay_with_trend` (a linear calendar trend in decades from 1926, returning `Trend`);
    - `decay_with_month_effects`;
    - `decay_by_category` (`CategoryDecay`: a row per group and the Wald test).

    `decay_regression` is unchanged in what it returns.
  - **Tests:**
    - hand examples 1-10 of the note;
    - two-way effects, Wald F, the trend and category regressions cross-checked against
      statsmodels with dummies;
    - a disconnected panel;
    - a size check of the unbalanced Romano-Wolf (300 replications, 8 correlated columns with
      staggered windows: any rejection at 10 % in 0.10 of them).
  - No kind, config or study result yet: those are 13.4b and 13.4c. No new dependency.
- **Study 1's kind on Developed and Europe** (step 13.3b, same design note).
  - **`study_volatility_managed`** takes an optional `region`: `us`, `developed` or `europe`.
    It picks whose Ken French files the six inputs must be, checked through their provenance
    sidecars.
  - **Momentum:** the factor is still called `Mom`; in the international files the kind reads
    the `WML` column.
  - **The report** gains a *Region* line when `region` is set. It names the data, USD over the
    US T-bill, the momentum column, and the weekday calendar of the international files.
  - **Absent `region`** means the US files. The pre-registered Study 1 configs are unchanged,
    as are their hashes, results and report.
  - **No real international run:** that would need its own pre-registration; it is in IDEAS.
  - **Tests:**
    - the dataset table by region;
    - hand example 13.3b (daily WML of +1 % and −1 %, then +2 %, 0 and −2 %: realised
      variances 0.0002 and 0.0008, signals 5000 and 1250);
    - a Europe run equal, table for table, to the US run on the same numbers;
    - the US region named or absent;
    - a Developed file in a Europe run refused;
    - an unknown region refused.
  - No new dependency.
- **Daily Developed and Europe factors** (step 13.3a, design note
  `docs/design/13.3-daily-international-factors.md`, approved 2026-12-08).
  - **`qrlab.data.ken_french`** parses six more files:
    - `Developed_3_Factors_Daily`, `Developed_5_Factors_Daily` and
      `Developed_Mom_Factor_Daily`;
    - the same three for `Europe_`.

    They come out in decimals and USD; momentum keeps its published name, `WML`.
  - **Downloads:** `qrlab fetch` and the app's downloads offer them under the terms already
    recorded for the source, re-checked 2026-12-08.
  - **A new note:** these files have a row for every weekday, holidays included, unlike the
    US daily files. The parsed dataset's notes say so.
  - **Checked against the real files** (202610 vintage, descriptive only, recorded in the
    design note): every weekday is present from 1990-07-02, or 1990-11-01 for momentum, with
    no missing values. Each month's compounded daily market return is within 0.20 percentage
    points of the monthly file's.
  - **Tests:** the hand-calculated example, momentum as `WML`, the five-factor columns, and the
    refusals: wrong frequency, six-digit dates, an impossible date, unsorted and duplicated
    days.
  - No new dependency.
- **The kind `fama_macbeth`** (step 13.2b, details approved 2026-12-08). It runs the
  Fama-MacBeth test from a config on Ken French files.
  - **Test assets:** the 25 size and book-to-market portfolios or the 10 industries,
    value- or equal-weighted.
  - **Models:** CAPM, FF3, FF5, and FF3 or FF5 with momentum. The momentum file is required
    exactly when the model has momentum.
  - **Excess returns:** each portfolio less RF from the factor file, in the same month.
    A window outside a file, a missing month or a missing value inside it is refused, with
    the file, column and month named. Nothing is trimmed or filled.
  - **Outputs,** all in sample, per month, not annualised:
    - the premia with both sets of errors;
    - per portfolio, the mean, fitted and pricing error and the betas;
    - the monthly coefficients and their running sums, the main chart;
    - the cross-sectional R², the mean absolute pricing error, c, the months and the
      portfolios.
  - **The app:** a screen *Factor premia* / *Premi dei fattori* in Advanced research, with
    guided questions, headline numbers and an answer in a sentence.
  - **Examples:**
    - `configs/experiments/example_fama_macbeth.toml`, on a synthetic
      `25_Portfolios_5x5_CSV.zip` added to `scripts/make_example_blocks.py`, on which FF3
      holds exactly;
    - `configs/studies/fama_macbeth_ff3_25.toml` on the real files, reported as
      descriptive in the methodology page.
  - **Tests:** hand example 8 (the excess-return step); the kind's tables equal the
    library's exactly for every model; the refusals; the synthetic example's premia within
    three Shanken standard errors of the factor means.
  - No new dependency.
- **Fama-MacBeth regressions with Shanken's correction** (step 13.2a, design note
  `docs/design/13.2-fama-macbeth.md`, approved 2026-12-07).
  - **`qrlab.stats.fama_macbeth`:** the two passes, with full-sample betas. It reports the
    premia with Fama-MacBeth standard errors (explicit Newey-West lags; 0 gives the classic
    ones) and Shanken's (1992) errors side by side, plus `c`, the factor means, each asset's
    pricing error and the cross-sectional R². The result is `FamaMacBethResult`.
  - **`qrlab.stats.cross_sectional_premia`:** the second pass on exposures the caller gives.
    The result is `CrossSectionResult`.
  - Balanced panels only. Collinear betas or factors, a factor with zero variance, too few
    assets or periods, and a coefficient that does not vary over time are refused.
  - **Tests:** the note's seven hand examples; statsmodels for every regression and for the
    errors with 0, 1, 3 and 6 lags; `factor_exposures` for the betas; Shanken's identity with
    the Fama-MacBeth variance; and seeded simulations. With known exposures the premium is
    unbiased and its 95 % coverage was 95.0 %; with c = 4 the Fama-MacBeth errors were 0.69
    and Shanken's 1.08 times the premium's spread; the attenuation bias fell from −0.058 at
    T = 240 to −0.007 at T = 2,400.
  - **Docs:** a methodology page, *Errors in variables in cross-sectional tests*, a row in
    the risk register, and four entries in IDEAS (rolling betas, unbalanced panels and
    characteristics, Jagannathan-Wang and misspecification-robust errors, a joint test of
    the pricing errors).
  - No new dependency.

### Changed

- **IDEAS triaged at M18** (step 18.4, design note `docs/design/18.4-ideas-triage.md`):
  `docs/IDEAS.md` has two tables, *Open* and *Moved into the roadmap*. The 21 ideas that
  Levels 19 to 21 took are listed with their phase, two ideas already done are removed and
  four out-of-date rows are corrected.

## [1.3.0] - 2027-01-02

Milestones M14, *the Portfolio Lab* (phases 14.1 to 14.6), M15, *your portfolio in the lab*
(15.1 to 15.4), M16, *deeper risk* (16.1 to 16.5), and M17, *derivatives* (17.1 to 17.7 and
Study 5), with phase 13.1 of Level 13.

- **The Portfolio Lab:**
  - building blocks of asset classes with their monthly history, JST's annual history since
    1870 and your own series;
  - a history lab with episodes, plans and cohorts;
  - a future lab on shared simulated paths;
  - checks of the simulators against history;
  - what-if shocks and construction under bounds;
  - the Lab screen, with projects saved as one `.qrlab` file.
- **Your portfolio in the lab:** your funds in building blocks, next to the alternatives, and
  compared with and continued by those blocks.
- **Deeper risk:**
  - extreme value theory;
  - GARCH and DCC;
  - copulas;
  - regimes;
  - reverse and factor stress tests.
- **Derivatives pricing:**
  - Black-Scholes and the Greeks, checked against trees, finite differences and Monte Carlo;
  - exotic options;
  - volatility surfaces (SVI) and Dupire's local volatility;
  - Heston's model, priced, simulated and calibrated;
  - delta hedging with costs, protective puts and collars in the labs, and the *Options*
    screen.
- **Study 5, *What protection would have cost*,** pre-registered and run on public data.
- **Inference across many strategies** (phase 13.1): Ledoit and Wolf's studentized bootstrap
  test of a Sharpe difference, and Romano and Wolf's stepdown.
- **The app was redesigned**, and downloads its data itself.
- **Fixed:** the CI failures of 2026-12-02 on Linux and with NumPy's stubs on Python 3.11, and
  SLSQP stops now accepted by a first-order check.

The macOS build planned as 14.7 was dropped by the owner's decision (no paid Apple
signing): the app stays Windows-only and the macOS build is back in `docs/IDEAS.md`.
Mappings for issuers other than Vanguard and iShares (15.3b) are written when a fund of
theirs is held, from its own files. Level 13 continues: 13.2 to 13.4 go into the next minor
release.

Every change to the public API is an addition (docs/compatibility.md):
- new names in `qrlab.blocks`, `qrlab.lab`, `qrlab.risk` and other packages;
- new parameters with defaults on twelve existing signatures, such as `flows` on
  `run_backtest_targets`, `constraints` on `maximum_sharpe`, `source` on the price and
  holdings mappings and `verified_stop` on `OptimizationResult`;
- new experiment kinds and optional config keys;
- Portfolio Lab projects in format 3 (`[protection]`); formats 1 and 2 are read as before.

Released on GitHub only, like 1.0.0 to 1.2.0. `tomli-w` became a dependency of the library
(it was the app's).

### Added

- **Romano and Wolf's stepdown across many strategies** (step 13.1b, design note
  `docs/design/13.1-inference-across-strategies.md`, details approved 2026-12-04).
  - **`qrlab.stats.romano_wolf`:** the generic step. It takes statistics, their null draws on
    shared resamples and an explicit alternative, and gives adjusted p-values by Romano and
    Wolf's (2016) formula. The result is `StepdownResult`.
  - **`qrlab.stats.romano_wolf_means`:** each column's mean against a null. It uses Bartlett
    HAC standard errors on the sample and the natural block variance on each circular block
    resample, with one index array for every column.
  - **`qrlab.metrics.romano_wolf_sharpe`:** each column's Sharpe ratio less a benchmark's,
    with 13.1a's statistic and draws. With one column it equals
    `sharpe_difference_studentized_bootstrap` for the same seed.
  - Both return `RomanoWolfTest`, with one table row per column.
  - Results agree with Romano and Wolf's 2005 algorithm and with `arch`'s `StepM` (already a
    dev dependency).
  - On 4,000 null samples of five correlated strategies, the family-wise error was 4.2 % at
    5 %.
  - The Italian report catalog translates the new messages; a message wrapped with a column's
    label translates the inner message through the same catalog.
  - No new dependency.
- **Ledoit and Wolf's (2008) studentized bootstrap test of a Sharpe difference** (step 13.1a,
  design note `docs/design/13.1-inference-across-strategies.md`, approved 2026-12-02).
  - **`qrlab.stats`:** `circular_block_bootstrap_indices` (Politis and Romano 1992, fixed
    block length), `natural_block_covariance` (the block-sum covariance inside a resample),
    `studentized_bootstrap_pvalue` (two-sided, greater or less) and `ALTERNATIVES`.
  - **`qrlab.metrics.sharpe_difference_studentized_bootstrap`:** the HAC test's statistic on
    the sample, the delta method with the natural covariance on each circular block resample,
    an explicit alternative, null, block length and lags; result `SharpeDifferenceTest`. On
    300 null samples of 120 months with t(5) shocks and GARCH(1, 1) volatility it rejected
    5.7 % at 5 %, against 7.3 % for the HAC test on the same samples.
  - `sharpe_difference_hac`'s Bartlett covariance moved to a shared private helper; its
    results are unchanged.
  - No new dependency.
- **Study 5, *What protection would have cost*: the run and the report** (step (b)): four
  configs in `configs/studies/` (`study5_protection`, `study5_balanced_put`,
  `study5_balanced_collar`, `study5_future`, one experiment name) and the report
  `docs/studies/05-protection.md`, on Ken French and ECB data of 2026-12-01. Of the five
  pre-registered hypotheses, H2 (lower volatility), H4 (a shallower deepest fall) and H5 (the
  collar costs less than the put) are supported; H1 (the put costs return) and H3 (a lower
  Sharpe ratio) are not. The break-even volatility ratio is 0.966. A re-run from a clean clone
  gave byte-identical tables. No new dependency.
- **Study 5, *What protection would have cost*: the machinery** (step (a), design note
  `docs/design/17.7-study-5-protection.md`, pre-registered and approved 2026-12-01). No real
  data has been downloaded or run.
  - **`qrlab.studies.protection`:** the paired sample of whole roll periods, the five
    hypotheses' statistics (the mean return difference per roll period, the volatility ratio,
    the Sharpe ratio difference, the drawdown difference), one-sided p-values by a stationary
    bootstrap of roll periods, Holm's correction, and a break-even search by bisection.
  - **The kind `study_protection`:** European equities in euros unprotected, with a rolled put
    and with a zero-cost collar priced by 17.7b's rule; the tables `hypotheses`, `measures`,
    `path`, `rolls`, `sensitivity` (one choice changed at a time) and `break_even`, and an HTML
    report. Its put equals `history_lab`'s protected sleeve on the same data to 1e-12. It is on
    the app's *Backtests and studies* screen.
  - No new dependency.
- **Protection on a Portfolio Lab project** (phase 17.7, step 17.7d, design note
  `docs/design/17.7c-options-explorer-and-lab-protection.md`).
  - **Project format 3:** `[protection]` holds up to three protected sleeves, and a candidate
    holds a sleeve by name like a block. A project's volatility rule is `constant` or
    `scaled` (the block's own volatility times a ratio, over a window), which each config
    carries as its kind's rule: `realised` in the history, `assumed` in the future
    (`kind_protection`). `read_project` checks the sleeves' names, blocks and rates, and the
    kinds' own checks; a program that reads format 2 says *update the program*.
  - **The configs:** a history run holds only the sleeves its candidate holds, on its blocks
    and the blocks under them; the future run every sleeve some candidate holds. The model
    check, the shock lab and the construction lab leave out a candidate holding a sleeve, and
    the comparison gives it the status `not applicable` with the reason; an analysis with no
    candidate left writes no config.
  - **The comparison:** for a protected candidate, the history's return and deepest fall
    without protection and the differences (`protection.csv`); for every candidate, the
    future's median deepest fall and chance of a fall beyond 30 % (`drawdowns.csv`); and
    `periods.csv` (`lab_periods`), each history run's first and last date and its number of
    periods, copied from its path. The cards show the new numbers, the *not applicable*
    reason and, when the history runs cover different periods, a notice that names them
    (`lab_questions(..., periods=...)`).
  - **The Lab screen:** a *Protection* box under the blocks with *Add*, *Edit* and *Remove*
    and a dialog that writes a sleeve's table (the library checks it on *Check*); a row per
    sleeve in the weights table.
  - **A second example project,** `examples/lab/example-protection.qrlab`: a balanced
    portfolio with and without a 90 % put on its equities, through the history and the
    future.
  - No new dependency.
- **The options explorer** (phase 17.7, step 17.7c, design note
  `docs/design/17.7c-options-explorer-and-lab-protection.md`).
  - **Positions in `option_pricing`:** `[parameters.position]` combines the run's contracts
    (a quantity each, above 0 bought, below 0 sold) and units of the underlying; one expiry,
    European calls and puts, the Black-Scholes and Black-76 closed forms only. Two new
    tables: `position` (across the profiles' spots and every strike: the value today, the
    payoff and the profit at expiry, delta, gamma, vega, theta) and `position_summary` (the
    cost and the Greeks at the spot; the largest gain and loss and the break-evens at expiry,
    exact from the payoff's linear pieces). The profit is at face value (the cost not carried
    at the rate, no dividends), as the tables' notes say. Two checks join the run's: the
    position against its legs' profiles, and the synthetic forward. A run without the table
    writes exactly what it wrote before.
  - **`qrlab.derivatives.positions`:** `Leg`, `payoff_at_expiry`, `expiry_profile` and
    `ExpiryProfile`.
  - **`qrlab.experiments.explorer`:** ten strategy presets and `strategy_config`, which turns
    a preset and its inputs into an ordinary `option_pricing` config.
  - **The *Explore* tab of the *Options* screen:** a strategy's controls, two charts over the
    spot and the readout. Each change runs the config with the runner's `run_experiment` in
    the app's process, on a worker thread, into a temporary folder (0.13 to 0.14 s); *Keep as
    an analysis* writes the same config to the workspace. The results' details chart a
    `position` table over the spot.
  - **An example** (`example_option_pricing_position.toml`, a collar on a synthetic index) and
    the options guide's section *Positions and the explorer* with a figure.
  - No new dependency.
- **Protection in the Portfolio Lab** (phase 17.7, step 17.7b, design note
  `docs/design/17.7-hedging-and-protection.md`).
  - **`qrlab.derivatives.protection`:** `protected_returns` holds a block with a put, or a
    collar, rolled every h months and marked monthly at mid, vectorised over paths; the price
    is a stated rule (an at-the-money volatility per date, a skew, a spread in volatility
    points, a rate per date); `zero_cost_strike` solves a collar's call so that its bid pays
    the put's ask; `trailing_volatility` and `cash_rate` give the history's volatility and
    rate from the months before each date; `bsm_values`, Black-Scholes vectorised.
  - **Protected sleeves in `history_lab` and `future_lab`** (`[parameters.protection]`, up to
    three): a derived block that weights and candidates hold by its name. In `history_lab`
    the run starts at the first roll and writes `protection` (with and without, each sleeve
    replaced by its block: returns, falls, worst windows, episodes, the cost a year), `rolls`
    and `protection_sensitivity` (the volatility ratio 0.2 lower and higher, and no skew);
    the path gains the value without protection. In `future_lab` the sleeves share the
    candidates' paths and the sensitivity recomputes them on the changed paths.
  - **`drawdowns` in every `future_lab` run:** per candidate, the percentiles of the deepest
    real fall over the horizon and the chance of a fall beyond 20 % and 30 %, of one unit
    invested without flows or taxes. The other tables are unchanged.
  - **`qrlab.lab.sensitivity_table`** takes an optional `derive`, which adds derived blocks
    to each changed scenario.
  - **Two examples:** `example_history_lab_protection.toml` and
    `example_future_lab_protection.toml`; the options guide gains *Protection on a building
    block* with a figure.
  - No new dependency.
- **Delta hedging simulated** (phase 17.7, step 17.7a, design note
  `docs/design/17.7-hedging-and-protection.md`).
  - **`qrlab.derivatives.hedging`:**
    - `delta_hedge` hedges one European vanilla option, sold or bought, with Black-Scholes
      deltas at a stated hedge volatility, every k days on a grid of equal days, with a
      proportional cost on each trade's value; it returns each path's P&L and costs,
      discounted, and its turnover;
    - `world_paths` moves the spot by geometric Brownian motion (`GbmWorld`) or Heston's
      model (`HestonWorld`, QE-M by default) at a stated real-world drift; `hedge_times`
      gives the grid;
    - `leading_width` and `leading_cost`, the leading order in the step by quadrature
      (Derman and Kamal's width at the money), shown beside a simulation, never a check;
    - `bs_delta`, Black-Scholes's delta vectorised.
  - **A new kind, `hedging_lab`:** each hedge volatility and frequency on the same paths, with
    three tables:
    - `frontier`, the P&L's mean, width, percentiles and expected shortfall, the mean cost,
      and the leading order where it applies;
    - `distribution`, each hedge's P&L as a density on shared bins;
    - `checks`, the identity (with the drift equal to the rate and no costs, the mean P&L
      is the premium less the world's value), the costs path by path, and COS against
      Lewis for a Heston world's value.
  - **Two examples:** `example_hedging_lab.toml` (sold at 20 % in a world at 25 %, hedged
    at both) and `example_hedging_lab_heston.toml` (a Black-Scholes hedger in a Heston
    world, whose width stops falling at about 2.35).
  - **The options guide** gains a section *Delta hedging* with two figures; the validation
    page gains the width against its leading order and Derman and Kamal, and the
    identities; the app lists the kind on the *Options* screen.
  - No new dependency.
- **Heston calibrated and in the lab** (phase 17.6, step 17.6c, design note
  `docs/design/17.6-heston.md`).
  - **`calibrate_heston`** in `qrlab.derivatives.heston`:
    - fits the model's Black-76 implied volatilities to `HestonQuotes` by least squares,
      within stated bounds, from a fixed grid of starts (`heston_starts`), with the Feller
      condition reported, not imposed;
    - returns every start's end point and the condition number of J'J at the best fit;
    - refuses fewer than five quotes, one expiry, and a start outside the bounds;
    - `heston_model_volatility` gives the model's implied volatility at each quote.
  - **`option_pricing` gains `model = "heston"`** with `[parameters.heston]`, and no
    `volatility`:
    - by COS (`method = "closed_form"`): values, Greeks, the implied volatility, COS's
      errors, Lewis's check, the parameters' derivatives, and a new `smile` table;
    - on paths (`method = "monte_carlo"`, with `scheme` and `steps` in
      `[parameters.monte_carlo]`): vanillas checked against COS, barriers, and a new
      `step_bias` table, the chosen scheme against full-truncation Euler as the step
      shrinks.
  - **`vol_surface` gains an optional `[parameters.heston]`:** Heston calibrated to the same
    quotes as the surface, with three new tables:
    - `heston`, the fit;
    - `heston_fit`, each quote against the model;
    - `heston_stability`, the starts, each redraw of the quotes within their spread, and the
      redraws' percentiles.
    - Each contract is also valued under Heston beside local volatility, with the gap between
      the two models.
  - **Three examples:** `example_option_pricing_heston.toml` (Fang and Oosterlee's benchmark),
    `example_option_pricing_heston_mc.toml` (Andersen's case I on paths) and
    `example_vol_surface_heston.toml` (the SSVI example's quotes, with an up-and-out call
    where the two models part by 39 %).
  - **The options guide** gains a section on Heston with three figures. **The validation
    page** gains the calibration's identity and QuantLib's own calibration on the same
    quotes.
  - `check_heston_contract` refuses, without simulating, what `heston_monte_carlo` refuses.

### Changed

- **`history_lab` with protection and a `start`** (17.7d): the sleeves' volatility window and
  rate read the months before `start` (past data only), so the run begins at `start` whenever
  those months suffice; before, the window counted from `start`, and a protected run began a
  window's length after an unprotected one. A run without `start` is unchanged, and so are
  all the examples' outputs.
- **Every Portfolio Lab comparison** gains, per candidate, the future's `max_drawdown_p50` and
  `p_deeper_30` rows (from `drawdowns.csv`, written by every `future_lab` run since 17.7b), and
  `periods.csv` when there are history runs. The earlier rows are unchanged, byte for byte and
  in their order.
- **`stored_inputs`** adds EONIA and €STR for a `history_lab` sleeve priced at the euro cash
  rate, so the guided form and a project find them in the workspace's store (*Download missing
  data* offers them).

- `option_pricing`'s `volatility` is optional in the schema: it is still required by
  `black_scholes` and `black76`, and refused by `heston`.

- **Heston's model on paths** (phase 17.6, step 17.6b, design note
  `docs/design/17.6-heston.md`), in a new module `qrlab.derivatives.heston_monte_carlo`.
  - Three schemes, each one step of every path in `heston_step`:
    - **QE**, Andersen's quadratic-exponential scheme, which matches the variance's exact
      conditional mean and variance on every step;
    - **QE-M**, QE with the martingale correction, refused where it is undefined;
    - **full-truncation Euler**, the baseline whose bias QE is measured against.
  - `heston_paths`, paths of the spot and the variance on a grid, from given normals.
  - `heston_monte_carlo` values a dated European vanilla or barrier contract:
    - the bias measured on every run, by halving the step on the same numbers;
    - barriers watched on dates, or continuously with the Brownian bridge on each step;
    - a control variate: the terminal spot for a vanilla, the vanilla by COS for a barrier;
    - the estimate with and without the control.
  - Two misprints in Andersen's working paper are corrected, checked against its own proofs
    and QuantLib: the mass at zero is missing from eq. (42), and the summary of K0* is
    garbled.
  - **The validation page** reproduces Andersen's Table 2, within two combined standard
    errors, and sets the paths beside QuantLib's `MCEuropeanHestonEngine` and its
    `FdHestonBarrierEngine`.

- **Heston's model priced by its characteristic function** (phase 17.6, step 17.6a, design
  note `docs/design/17.6-heston.md`), in a new module `qrlab.derivatives.heston`.
  - `HestonParameters`, with the Feller gap reported and the average variance.
  - The characteristic function in the "little trap" form, written without cancellation, so
    it is continuous down to a volatility of variance of zero, where it is the Gaussian of
    the average variance.
  - **COS** (Fang and Oosterlee 2008) over many strikes at once:
    - its range from the cumulants c2 and c4;
    - its terms doubled until two values agree;
    - two numerical errors with every value: the series' last change, and the change on a
      range half as wide again. The second catches a range too narrow, which more terms
      never fix.
  - **Lewis's integral** as the second route, by adaptive quadrature.
  - Delta and gamma from the series; sensitivities to the five parameters and the rates by
    finite differences, labelled; the model's smile in Black-76 implied volatility.
  - `heston` values a dated European contract with both routes. Barriers, American exercise,
    exotic payoffs and cash dividends are refused.
  - **The validation page** sets the values beside Fang and Oosterlee's printed benchmark and
    QuantLib's analytic and COS engines.

- **The kind `vol_surface`** (phase 17.5, step 17.5c, design note
  `docs/design/17.5-volatility-surfaces.md`). It fits an implied-volatility surface, raw SVI
  per expiry or SSVI, to quotes on one date.
  - **The quotes:** synthetic (a stated SSVI surface with seeded noise, labelled so), or a CSV
    the owner imports as the input `quotes`. That file must sit in the git-ignored `data/`
    folder; a file elsewhere is refused.
  - **For each expiry:** forwards and discount factors by put-call parity, or from a stated
    rate and yield; the out-of-the-money quotes at their mids; every refused quote with its
    reason.
  - **The tables:**
    - `quotes`, `forwards` and `fit`;
    - `checks`: butterfly, calendar, and the forwards on synthetic quotes, each violation
      marked inside or beyond the quoted strikes;
    - `surface` and `local_volatility`, the latter with the reason wherever Dupire is not
      defined;
    - `round_trip`: each quote valued back under local volatility, on the grid and by Monte
      Carlo;
    - `prices`: contracts under local volatility, beside Black-Scholes at the at-the-money and
      at the strike's volatility.
  - A surface with arbitrage is reported, not repaired, and the run does not stop.
  - **Two examples on the same synthetic quotes:**
    - `example_vol_surface.toml`, fitted by SSVI: free of arbitrage, with its contracts
      valued;
    - `example_vol_surface_svi.toml`, fitted by raw SVI: its wings have arbitrage beyond the
      quoted strikes, and the contracts are refused.
  - **The options guide** gains a section *Volatility surfaces* with three figures.
  - **The app** shows the kind on the Options screen, with its charts across log-moneyness.

### Fixed

- **The Windows program lacked SciPy's table of Sobol points**, found by comparing the built
  program with the source before the release; no released version is affected.
  - Without the file SciPy returns points that are all zero and only prints a warning, so
    option values computed with Sobol points were wrong in the program, never in the library.
  - The program now carries the file, and `sobol_normals` checks SciPy's first points
    against values worked out by hand: if they are wrong the run stops with an error.
- **The app could crash after a weight or a block was typed** (design note
  `docs/design/app-2026-12-redraw-in-signal.md`).
  - The Lab's weights table and the Portfolio screen's blocks table were redrawn inside the
    edited cell's own `itemChanged` signal. The redraw's `clear()` deleted that cell while Qt
    was still using it: undefined behaviour, seen once as a segmentation fault in the Linux
    3.11 suite.
  - The edit still reaches the model at once; the redraw now waits for the next turn of the
    event loop, and a burst of edits redraws once.
  - Regression tests check that the edited cell outlives its signal on both screens.
- **The CI failures of 2026-12-02** (run 46895886551, design note
  `docs/design/ci-2026-12-portability.md`). No study result or formula changes.
  - **mypy on both numpy versions.** On Python 3.11 the lock resolves numpy 2.4.6, whose
    stubs rejected five lines that 2.5.4 accepts; explicit conversions fix them. The local
    gate now runs mypy on 3.11 too.
  - **The example zips are the same on every system.** `zipfile` records the creating
    system (0 on Windows, 3 elsewhere); the generators now fix it at 0. The committed files
    are unchanged.
  - **The derivatives validation page prints a gap below 1e-12 as `< 1e-12`.** Gaps of
    1e-14 differed in their last bits between Windows and Linux. The checks keep their
    tolerances; the page is regenerated.
  - **The option figures are compared byte for byte on Windows only.** Elsewhere zlib
    compresses the same pixels into other bytes; there the decoded images must have the same
    size and an RMS difference of at most 0.1 of 255 levels.
  - **`fit_svi` survives a singular KKT system.** At a degenerate sigma the design's third
    column equals the constant one to the last bit, and one batched solve failed for all
    the active sets. A singular system is now left out of the candidates; every other
    system is solved by the same LAPACK call, so the fits are unchanged.
  - **SLSQP stops in exit mode 8 or 9 are checked, not refused**, in `qrlab.optimization`.
    `ftol` is at the rounding level of the objective, so SLSQP can stop at its optimum
    without certifying it; a restart (the first fix) did not always help. Such a stop is now
    accepted when the point meets every constraint and its first-order (KKT) residual,
    relative to the largest gradient component, is at most 1e-5; otherwise it is refused
    with that residual. `OptimizationResult` gains `verified_stop` (default `False`).
    Mode-0 results are unchanged; the construction lab's stability table no longer counts
    these stops as failed resamples.
  - No new dependency.

- **`fit_svi` on a flat smile** (found in 17.5c). Rounding in the inner least squares could
  leave c at −1.6e-17, so b was negative and `SviSlice` refused the fit. c and |d| are now
  restored to their constraints before the slice is built. A regression test holds the case.

- **Local volatility: Dupire, its grid and its Monte Carlo** (phase 17.5, step 17.5b, design
  note `docs/design/17.5-volatility-surfaces.md`), in a new module
  `qrlab.derivatives.local_volatility`.
  - **Dupire in total implied variance** (`LocalVolatility`): the surface's exact
    derivatives over its density factor g. A point with calendar or butterfly arbitrage is
    refused by name, never clipped. The carry is piecewise between the expiries, from a
    discount factor and a forward at each.
  - **The grid** (`local_vol_grid`): 17.2's Crank-Nicolson with coefficients by node and by
    step, a time node on every expiry (`time_nodes`), barriers and digitals. Vega is a
    parallel shift of the implied surface, labelled. On a flat surface it is 17.2's grid, to
    rounding.
  - **Monte Carlo** (`local_vol_monte_carlo`): log-Euler, with its bias measured in the same
    run by halving the step on the same increments.
  - **The validation page** gains a section *Local volatility*: local volatility against
    QuantLib's `LocalVolSurface`, and one-year contracts against QuantLib's local-volatility
    engines, the exact round trip and Monte Carlo.

- **Volatility surfaces: SVI, SSVI and their static arbitrage** (phase 17.5, step 17.5a,
  design note `docs/design/17.5-volatility-surfaces.md`), in a new module
  `qrlab.derivatives.surface`.
  - **The slices:** raw SVI with its derivatives in closed form (`SviSlice`); SSVI with the
    modified power law, under the conditions that keep it free of static arbitrage
    (`SsviParameters`, `ssvi_slice`).
  - **The checks:**
    - `butterfly_check`: Gatheral and Jacquier's g on a stated grid, refined, with the wings
      exact;
    - `calendar_check`: consecutive slices on the grid, with their crossings, and the wings'
      asymptotes exact;
    - `check_surface`: both, over a surface.
  - **The surface** (`VolSurface`): linear in total variance between expiries, the first
    slice scaled before it, refused after the last; `variance_derivatives` gives w, its
    derivatives in k and T, and g, for Dupire in 17.5b.
  - **The fits:**
    - `fit_svi`: the quasi-explicit method, the inner problem solved exactly over its active
      constraints;
    - `fit_ssvi`: theta from each expiry's quotes, (rho, eta, gamma) jointly.
  - **From quotes:** forwards and discount factors by put-call parity (`parity_forward`), and
    `black76_implied_volatility` on the quote's own forward and discount factor.
  - **Synthetic quotes** from an SSVI surface with seeded noise and a bid-ask spread
    (`synthetic_quotes`), labelled as such.
  - **The validation page** gains a section *Volatility surfaces*: three SVI slices against
    QuantLib's `SviSmileSection`, with their butterfly checks.
  - **No data source:** no option quotes with clear free terms were found (the data-sources
    guide records the search), so none is fetched.

- **Exotic options in `option_pricing`** (phase 17.4, step 17.4c, design note
  `docs/design/17.4-exotic-options.md`).
  - **New keys:** a contract's `payoff` (digital, Asian, lookback, compound) and a barrier's
    `rebate` and `monitoring` (`"continuous"` or a number of dates). A floating-strike
    lookback has no `strike`: its running extreme is the strike.
  - **The method matrix:**
    - the closed forms and Monte Carlo value every exotic payoff they can;
    - Crank-Nicolson takes digitals beside continuous barriers;
    - trees refuse exotics;
    - a run values exotic contracts or vanilla ones, not both.
  - **Checks, a second route for every value:**
    - in closed form, each payoff's identities (in + out, the digital parities, the Asian
      and compound parities, the lookback and compound bounds);
    - by Monte Carlo, the exact closed form within the 99.99 % band, the continuous value as
      a bound for a payoff watched on dates, and BGK beside, shown but not passed or failed.
  - **Monte Carlo tables:** `variance_reduction` sets the arithmetic Asian's geometric control
    beside the terminal price, about 1,300 against 3. `profiles` gives the estimate and delta
    on 11 spots with the closed form beside.
  - **Two examples:** `example_option_pricing_exotics.toml` (closed forms) and
    `example_option_pricing_exotics_mc.toml` (Monte Carlo).
  - **The options guide** gains a section *Exotic options* with three figures.
  - **In the library:** `path_dimensions` and `exotic_monte_carlo_value(...,
    terminal_control=...)`.

- **Exotic options by Monte Carlo and on the grid** (phase 17.4, step 17.4b, design note
  `docs/design/17.4-exotic-options.md`).
  - **New module `qrlab.derivatives.exotic_monte_carlo`:** `exotic_monte_carlo_value` values
    every exotic payoff of 17.4a on 17.3's numbers, each value with its standard error:
    - continuous barriers and lookbacks by the Brownian bridge (`bridge_survival`,
      `bridge_extreme`), without bias;
    - barriers and lookbacks watched on dates, exactly, a knock-out's rebate paid on the date
      of the hit;
    - arithmetic Asian options with the geometric average as control;
    - compound options in two stages.

    Delta and vega come by bumps on common random numbers, or by the likelihood ratio for a
    payoff that jumps (a digital, a barrier watched on dates).
  - **Crank-Nicolson values digital options:** the cell that holds the strike is averaged.
    For a digital, the vega bump keeps the grid's nodes fixed.
  - **The validation page** gains BGK against exact Monte Carlo for barriers watched on
    dates. BGK is within the error for a down-and-out call, and 22 standard errors off for an
    up-and-out call struck below its barrier, at 12 dates.

- **Exotic options in closed form** (phase 17.4, step 17.4a, design note
  `docs/design/17.4-exotic-options.md`).
  - **Contracts:** an optional `payoff` on `OptionContract`, one of:
    - `Digital` (cash or asset);
    - `Asian` (geometric or arithmetic, with its fixings);
    - `Lookback` (fixed or floating strike);
    - `Compound`.

    `Barrier` gains `rebate` and `monitoring` (continuous, or a number of dates). The other
    methods refuse a payoff they cannot value, naming `exotic_value`.
  - **New module `qrlab.derivatives.exotics`:**
    - digitals; geometric Asians on discrete fixings along the curve, and Kemna-Vorst;
    - the four lookbacks (Goldman-Sosin-Gatto, Conze-Viswanathan), with their limit at zero
      carry;
    - Geske's four compound options, with our own bivariate normal (Genz 2004);
    - barriers watched on dates by Broadie-Glasserman-Kou's shift, labelled an approximation;
    - `exotic_value` for dated contracts, with Greeks by bumps of the formula.
  - **Tested** against Haug's printed values, the formulas' special cases and identities, an
    independent quadrature (Geske) and QuantLib's engines. The validation page gains seven
    rows.

- **Monte Carlo in `option_pricing`** (phase 17.3, step 17.3b, design note
  `docs/design/17.3-monte-carlo.md`).
  - **New keys:** `method = "monte_carlo"` with `[parameters.monte_carlo]`:
    - `paths` and `generator` (`pseudo` or `sobol`);
    - `antithetic` and `control_variate`;
    - with Sobol, `replications`.

    All are required with the method, and the run needs `[experiment] seed`.
  - **Tables:**
    - `prices`: every value and Greek with its standard error;
    - `checks`: on a fixed 99.99 % band against the closed form;
    - `greeks`: pathwise against likelihood ratio;
    - `variance_reduction`: six techniques at the same count of numbers;
    - `convergence`: with its 95 % band;
    - `profiles`: with the value's standard error.
  - **Two examples:** `example_option_pricing_monte_carlo.toml` and
    `example_option_pricing_sobol.toml`.
  - **A seed for some parameters only:** `ExperimentKind` gains `seed_needed` and
    `seed_when`. The runner requires the seed when the parsed parameters need it, and refuses
    it otherwise. The CLI, the kinds guide and the new-config template say so.
  - **In the app:** `convergence` is drawn over a logarithmic axis (`LOG_AXES`,
    `ChartModel.log_x`), for trees and grids too.
  - **In the guide:** a *Monte Carlo* section with three figures.

- **Monte Carlo done properly** (phase 17.3, step 17.3a, design note
  `docs/design/17.3-monte-carlo.md`).
  - **New module `qrlab.derivatives.monte_carlo`:**
    - numbers: pseudo-random normals from a seeded generator, and scrambled Sobol points as
      randomised QMC (`pseudo_normals`, `sobol_normals`); `contract_seed` gives each contract
      a stream from the run's seed and its name;
    - paths: exact geometric Brownian motion on any time grid, following the curve, with
      escrowed cash dividends and the Brownian bridge (`brownian_paths`, `gbm_paths`);
    - estimators with honest standard errors: plain, antithetic (on the pairs), a control
      variate, both (`sample_estimate`, `control_variate`);
    - Greeks on the same paths: pathwise delta, vega, theta and rho, the mixed gamma, and the
      likelihood-ratio delta, gamma and vega (`european_estimators`);
    - `monte_carlo_value`, returning a `MonteCarloValue` whose every number is an `Estimate`:
      value, standard error, interval and the variance ratio measured against plain
      pseudo-random numbers.
  - **Tested against the note's exact values:** the plain standard error, the control
    variate's and the antithetic pairs' variance ratios (6.88 and 2.00 on the call), the
    estimators' variances, the bridge's covariance; Sobol's error measured falling about as
    N^(-1.05).
  - **QuantLib's `MCEuropeanEngine`** checks our standard errors (within 5 %), and the
    validation page gains six Monte Carlo rows.

- **American and barrier options in `option_pricing`** (phase 17.2, step 17.2c, design note
  `docs/design/17.2-trees-and-finite-differences.md`).
  - **New optional keys:**
    - `method` (`binomial`, `trinomial` or `crank_nicolson`), with `steps` or
      `[parameters.grid]`;
    - in a contract, `style = "american"` and, on the grid, `barrier`.

    Without them a run is the closed forms', as before.
  - **New tables:** `convergence` (the value as the steps grow, beside the closed form) and
    `exercise_boundary` (the critical spot over time).
  - **The checks:** a European value against the closed form; an American one against the
    other method and against its European value. Each is within a tolerance measured on the
    method's own values: three times its largest change from a quarter to twice the steps.
  - **Two examples** on Hull's American put, `example_option_pricing_american.toml` (on the
    grid, with a down-and-out call) and `example_option_pricing_trees.toml` (on a tree).
  - **In the app:** the results' details chart `convergence` and `exercise_boundary` over a
    numeric axis (`LONG_CHARTS`, `ChartModel.for_table`).
  - **In the guide:** three figures (the convergence, the boundary, American against European).

- **Crank-Nicolson and barrier options** (phase 17.2, step 17.2b, design note
  `docs/design/17.2-trees-and-finite-differences.md`).
  - **New module `qrlab.derivatives.pde`:** `crank_nicolson` on the Black-Scholes equation in
    log-spot, with:
    - a Rannacher start;
    - American exercise solved exactly by policy iteration;
    - knock-out barriers as the grid's edge, and knock-ins by in-out parity;
    - cash dividends by the escrowed model;
    - the early-exercise boundary.

    `pde_value` values a dated contract, with vega and rho by bumps.
  - **New module `qrlab.derivatives.barriers`:** `barrier_value`, Reiner and Rubinstein's
    formulas as Haug writes them, with a rebate; and `Barrier`, `BarrierKind` and an optional
    `barrier` on `OptionContract`. The closed forms and the trees refuse a barrier.
  - **Checked three ways:**
    - Haug's table of 24 barrier values;
    - QuantLib's analytic barrier engine (to 1e-10) and its finite-difference grids, for
      barriers and American options;
    - the identities: second-order convergence measured (the error falls by 4.00 at every
      halving), in + out = vanilla, an American call without dividends equals the European
      one, and the grid agrees with the trees.
  - **The validation page** has Haug's eight barrier kinds.

- **Binomial and trinomial trees, European and American** (phase 17.2, step 17.2a, design note
  `docs/design/17.2-trees-and-finite-differences.md`).
  - **New module `qrlab.derivatives.lattice`:** `binomial_lattice` (stated up and down
    factors), `crr_value` (Cox-Ross-Rubinstein) and `trinomial_value` (Hull's), with American
    exercise, the early-exercise boundary, Greeks from the tree, and cash dividends by Hull's
    known-dividend method. `tree_value` values a dated contract, with vega and rho by bumps.
  - **Checked three ways:**
    - Hull's two-step tree, his American put at 5, 30, 50 and 100 steps, and his put with a
      known dividend;
    - QuantLib's finite differences on a fine grid, within 5e-4;
    - the identities: an American call without dividends equals the European one, American
      is at least European, and the errors shrink like 1/N, measured.
  - **The validation page** has Hull's seven tree cases.

- **The app's charts over the spot** (phase 17.1, step 17.1c, design note
  `docs/design/17.1-foundations-and-black-scholes.md`).
  - **A numeric x axis** beside the dates, with the same toolbar, cursor, readout and copied
    data. `ChartModel.from_long` turns a long table (a row per spot and contract) into one
    line per contract and column, only regrouping the cells.
  - **The results page of an `option_pricing` run** opens on the value today and the payoff
    at expiry across the spot: one colour per contract, the payoff dashed, the first two
    contracts shown and the others one tick box away.
  - **The `profiles` table's own chart** in the details gives delta, gamma and vega the same
    way.

- **Option pricing as an analysis: the kind `option_pricing`** (phase 17.1, step 17.1b,
  design note `docs/design/17.1-foundations-and-black-scholes.md`).
  - **What it values:** European options on a spot (Black-Scholes-Merton) or a futures price
    (Black-76), with a flat rate or a typed zero curve, and a dividend yield or cash dividends.
  - **What it writes:**
    - `prices`: the values and the Greeks in stated units;
    - `checks`: every value recomputed a second way in the run (put-call parity,
      finite-difference Greeks, the implied volatility's round trip), with the difference
      and the tolerance;
    - `profiles`: value, payoff at expiry, delta, gamma and vega across the spot;
    - `implied`: market prices inverted into volatilities;
    - and the sentence "6 contracts valued; all 39 checks are within their tolerance".
  - **Two examples,** `example_option_pricing.toml` (an index option chain) and
    `example_option_pricing_futures.toml` (Black-76 on a zero curve), on made-up numbers.
  - **In the app:** an *Options* screen under *Advanced research*, with its form, its guided
    questions and its own icon.
  - **To show:**
    - a guide, `docs/guides/options.md`, with two figures drawn from the example's run by
      `scripts/options_figures.py`;
    - a validation page, `docs/guides/derivatives-validation.md`, written by
      `scripts/derivatives_validation.py`: eleven of Hull's printed values against ours and
      QuantLib's.

    Every case rounds to the printed digits and is within 1e-12 of QuantLib.

- **Option pricing: Black-Scholes-Merton, Black-76 and the implied volatility** (phase 17.1,
  step 17.1a, design note `docs/design/17.1-foundations-and-black-scholes.md`).
  - **New subpackage `qrlab.derivatives`:**
    - contracts as data (`OptionContract`, `OptionType`, `ExerciseStyle`) and day counts
      (`DayCount`, `year_fraction`);
    - the market: `FlatRate`, `ZeroCurve` (continuously compounded, linear in the rate,
      with an explicit choice below its first maturity), `DividendYield` and `CashDividends`
      (the escrowed model);
    - `bsm_value`, `black76_value` and `bsm_implied_volatility` on plain numbers, and
      `black_scholes`, `black76` and `implied_volatility` on contracts, with the Greeks in
      stated units.
  - **Checked three ways in the tests:** against Hull's worked examples, against QuantLib,
    and against put-call parity and finite-difference Greeks.
  - **New test-only dependency: QuantLib** (BSD-3-Clause) in the `dev` group, to cross-check
    prices against an independent implementation. The library never imports it, and a test
    of the architecture checks that.

- **A fund continued by its blocks** (phase 15.4, step 15.4b, design note
  `docs/design/15.4-real-funds-against-their-blocks.md`).
  - **New in `qrlab.blocks`:** `splice` returns a fund's monthly returns continued backwards
    by its blocks' mix, as a `Splice` that says where the blocks end and the fund begins;
    `MIN_OWN_MONTHS` (36) is how many months of its own a fund needs.
  - **In `asset_history` and `history_lab`, an own series may give `before = "blocks"`**
    with `against`. Before the fund's first month the series is its blocks' mix, from it on
    the fund's own, with nothing adjusted in the blocks' months (no fund costs, no measured
    difference). The run says so: an `own_from` column in `asset_history`'s `coverage`, a
    `source` column (`fund`, `blocks` or `both`) in `history_lab`'s `episodes`, and a
    sentence in the notice. Runs without a splice keep their tables, columns and bytes.
  - **In `history_lab`, `against` is read only with `before`**; its blocks need their
    inputs, not a place in `blocks`.
  - **A new example**, `example_history_lab_funds.toml`: the 60/40 of
    `example_history_lab.toml` with the synthetic world fund in place of its equity block.
    No new data file, no new dependency.
- **A fund against the blocks it is mapped to** (phase 15.4, step 15.4a, design note
  `docs/design/15.4-real-funds-against-their-blocks.md`).
  - **New module `qrlab.blocks.compare`:** `mix_returns` (the blocks' mix, rebalanced
    monthly to the shares), `against_blocks` (the *block difference*, the *block tracking
    error*, the TER beside them), `fit_against_blocks` (beta and correlation) and
    `years_against_blocks` (complete calendar years); `check_shares` applies the 15.2
    mapping's rules to one fund.
  - **In `asset_history`, an own series may give `against`, `ter` and `hedged_to`.** With
    `against`, the run adds `against_blocks` and `against_blocks_years` (`descriptive`) and
    `against_blocks_fit` (`in_sample`), each fund over its own months, on nominal returns in
    the run's currency. Price returns and hedged share classes are refused, since the
    dividends or the hedge would read as a difference. The comparison is with the blocks,
    not the fund's index, so it is never called a tracking difference.
  - **A new example**, `example_asset_history_funds.toml`, on two synthetic funds priced by
    `scripts/make_example_blocks.py` from the example's own blocks. The existing example
    files and outputs are unchanged. No new dependency.
- **Every result names the source of its price and holdings files** (phase 15.3, step
  15.3a, design note `docs/design/15.3-fund-price-sources.md`).
  - **The terms of four more issuers and of the exchanges and price websites** were read
    on 2026-11-22 and recorded in `docs/guides/data-sources.md`. Amundi, Invesco, Euronext
    (Borsa Italiana) and Deutsche Börse allow files downloaded by hand for personal use.
    Xtrackers (conflicting terms), SPDR (no site for private investors in Italy), justETF,
    Morningstar, Yahoo Finance and Investing.com are recorded as not used. None allows an
    automated download, so `qrlab fetch` is unchanged.
  - **New module `qrlab.data.hand_sources`:** `HAND_SOURCES`, one `HandSource` per
    source whose files may be read, with the date its terms were read, the `Decision` and
    one line of terms; `hand_source(key)` raises on an unknown key.
  - **An optional `source` key in price and holdings mappings.** With it, the file's
    provenance, and so the report's *Sources* table, gives the source's key and line of
    terms instead of `user`. Without it nothing changes. `CsvMapping` and
    `HoldingsCsvMapping` gain a `source` field (default `None`).
  - **The Vanguard and iShares mappings name their source.** The example mappings do not,
    and the examples' outputs are unchanged.

- **A double click on a project opens it** (phase 14.6, step 14.6c, design note
  `docs/design/14.6c-double-click-on-a-project.md`).
  - **`qrlab-app PROJECT.qrlab`** opens the app on that project. A project in a workspace's
    `lab/` folder opens that workspace on the Lab screen.
  - **A project anywhere else** can be copied, byte for byte, into the open workspace's `lab/`
    or into one you choose. The file itself is never moved or changed, and nothing in `lab/`
    is ever overwritten: a name already taken asks for another one.
  - **The installer** associates `.qrlab` with the program for your user only. It is a task,
    ticked by default, and uninstalling removes the association. The portable zip associates
    nothing.
  - **`--self-test`** now also opens the example project the way a double click does, runs it
    all and requires every row of the comparison to be current. The Windows build checks the
    registry entries after installing and after uninstalling.
  - **New function `qrlab.experiments.lab_projects.lab_workspace`:** the workspace a project
    file belongs to, without reading it.

- **Your portfolio as a Portfolio Lab candidate** (phase 15.2, step 15.2b, design note
  `docs/design/15.2-your-portfolio-in-the-lab.md`).
  - **`qrlab lab PROJECT --add-portfolio RUN --name NAME`** copies a portfolio report's block
    weights into a project as a candidate, exactly as written. It adds the blocks the project
    lacks and records `[sources.NAME]`: the report's run, its date and its config hash.
  - **What is refused:** anything unmapped (the funds are named) and negative weights.
  - **Project format 2** reads `[sources]`; format-1 projects are read as before. The
    comparison writes `sources.csv` beside it.
  - **New functions in `qrlab.experiments.lab_projects`:** `portfolio_candidate` and
    `add_portfolio_candidate`.
  - **In the app:**
    - a *Building blocks* table on the Portfolios screen, typed in place, with each fund's
      suggestion beside it, never applied. It is saved as `portfolios/<name>/blocks.toml` and
      given to the report config;
    - *Add my portfolio…* on the Lab screen. The portfolio's weights and blocks are read-only
      there.
  - **A new example project,** `examples/lab/example-my-portfolio-lab.qrlab`.

- **Your funds in building blocks** (phase 15.2, step 15.2a, design note
  `docs/design/15.2-your-portfolio-in-the-lab.md`).
  - **A `blocks` input in the portfolio report:** the owner's TOML file says each held fund
    (by ISIN) and the cash in each currency in building blocks of the Portfolio Lab.
  - **On the last valuation date**, to the report's own values, the run writes the block
    weights, with an `(unmapped)` row so nothing is dropped, and what is not mapped.
  - **A suggestion per holding** from its asset class and benchmark, shown, never applied. It
    never gives a split or a maturity the source does not give.
  - **What each block leaves out of each holding:** fund costs, currency hedging, tracking, the
    index, taxed distributions, single securities, the currency of cash. Also the
    value-weighted TER.
  - **New functions in `qrlab.blocks`:** `parse_block_mapping`, `block_weights`,
    `suggest_blocks`, `fund_left_out`, `cash_left_out`, `fund_ter`.
  - **A new example,** `example_portfolio_report_blocks.toml`; the other examples are
    unchanged.

- **Reverse stress tests and shocks that spread** (phase 16.5, design note
  `docs/design/16.5-reverse-and-factor-stress.md`).
  - **In the shock lab, a shock with `propagate = true`** spreads to the blocks it does not
    touch, through betas estimated on a stated window (`[parameters.history]`), each move with
    its standard error, residual volatility and R².
  - **`[parameters.reverse]`:** for each candidate and stated loss, the most likely move of
    the blocks that produces it under a normal model of the window. It comes with its
    distance, its probability by FORM, and the count of such losses in the window.
  - **New functions:** `qrlab.lab.propagate` and `qrlab.lab.reverse_stress`.
  - **A new example,** `example_shock_lab_stress.toml`; the other examples are unchanged.
  - **Checked** by hand, against statsmodels' OLS, against a second optimiser and against a
    Monte Carlo of the same model.

- **The regime method in the future lab** (phase 16.4, step 16.4b, design note
  `docs/design/16.4-regimes.md`).
  - **`assumptions = { method = "regimes", regimes = ..., starts = ... }`:** a Markov-switching
    model fitted to the window. The paths start from the window's last regimes and switch
    between them, so bad months come in runs. The regime tables are added to the outputs.
  - **The model check** accepts the same method, so it is judged out of sample against the
    others.
  - **New example data with known regimes,** `examples/data/blocks_regimes/`, written by
    `scripts/make_example_regime_blocks.py`, and two examples:
    `example_future_lab_regimes.toml` and `example_model_check_regimes.toml`. On them the
    regime method is a little better calibrated than estimated moments, not significantly.
  - **New functions:** `qrlab.lab.simulate_regimes`, `qrlab.risk.regimes.simulate_states` and
    `draw_regime_returns`.
  - **Fixed:** a regime fit on the boundary of its chain, and one on data with no regimes (both
    found by the new examples, each with a regression test).

- **Regimes in the risk report** (phase 16.4, step 16.4a, design note
  `docs/design/16.4-regimes.md`).
  - **New module `qrlab.risk.regimes`:**
    - a two- or three-state Markov-switching normal model of one or several series;
    - fitted by EM from several starts and BFGS on the exact likelihood;
    - standard errors from the observed information, and the AIC and BIC against one regime
      (no p-value for the number of regimes);
    - the filtered and smoothed probability of each regime.
  - **In the risk report,** the optional `[parameters.regimes]` (`regimes`, `starts`,
    `series`, `seed`) adds six tables and two headline numbers.
  - **A new example,** `example_risk_report_regimes.toml`; the other examples are unchanged.
  - **Checked** by hand, against statsmodels' `MarkovRegression`, on simulated regime models
    over several seeds, and against the true volatility of the example's data.

- **The copula method in the future lab** (phase 16.3, step 16.3b, design note
  `docs/design/16.3-copulas.md`).
  - **`assumptions = { method = "copula", family = ... }`:** each block's and inflation's own
    values in the window, drawn by their empirical distribution (nothing beyond them can
    happen), tied by a Gaussian, Student-t or Clayton copula fitted to the window's ranks.
    Each period is drawn independently, and the notice says so.
  - **New outputs:** `copula_fit` and `copula_tail`.
  - **The model check** accepts the same method, so it is checked beside the others.
  - **New functions:** `qrlab.lab.simulate_copula`, `qrlab.lab.empirical_quantiles` and
    `qrlab.risk.copula.copula_uniforms`.
  - **A new example,** `example_future_lab_copula.toml`; the other examples are unchanged.

- **Copulas in the risk report** (phase 16.3, step 16.3a, design note
  `docs/design/16.3-copulas.md`).
  - **New module `qrlab.risk.copula`:**
    - Gaussian, Student-t and Clayton copulas, fitted to ranks;
    - their standard errors, said to understate the uncertainty (in simulations about 1.3
      times for the Gaussian and the t, twice for Clayton), log-likelihoods and AIC;
    - Kendall's tau, tail dependence, and the joint crash at a stated level, counted and
      implied.
  - **In the risk report,** the optional `[parameters.copula]` (`families`,
    `margins = "garch"` or `"returns"`, `tail_quantile`) adds `copula_fit`,
    `copula_correlation`, `copula_tail` and two headline numbers.
  - **A new example,** `example_risk_report_copula.toml`; the other examples are unchanged.
  - **Checked** by hand, against statsmodels, on simulated copulas over several seeds, and
    against the true joint crashes of the example's data.

- **DCC correlations** (phase 16.2, step 16.2b, design note `docs/design/16.2-garch-and-dcc.md`).
  - New module `qrlab.risk.dcc`: Engle's two-step dynamic conditional correlations on top of
    each asset's GARCH fit, with the second step's standard errors (said to understate the
    uncertainty), the gain over constant correlations (no p-value on the boundary), every
    pair's correlation through time and the next period's correlation and covariance.
  - In the risk report, `[parameters.garch]` gains the required key `dcc`; with it the report
    adds each asset's GARCH row, `dcc_fit`, `dcc_correlations`, `dcc_forecast` and the
    portfolio volatility DCC implies. The GARCH example turns it on.
  - Checked by hand, on simulations over several seeds, and against the true correlations of
    the example's synthetic data.

- **Data downloaded from inside the app** (phase 14.6b, step R7b; owner's request).
  - On the Data screen, *Download what the analyses miss* and *Update the downloaded data*
    fetch the datasets from the official sites (Kenneth R. French, the ECB, the Bundesbank),
    each stored with its provenance as `qrlab fetch` stores it.
  - On the Lab screen, *Download the missing data* fetches everything a project lacks in one
    go, then checks the project again.
  - Downloads run in the background, one dataset at a time; a failure is said with its reason
    and the others still arrive. Nothing is downloaded without a click, and no source is added.
  - New in the library: `qrlab.experiments.downloads` and `project_missing`.

- **The Lab screen** (phase 14.6b, step R7a of the redesign; design note 14.6).
  - A new screen, *Confronta i candidati*, to compare up to six candidate portfolios across
    the five Portfolio Lab analyses: the building blocks from the catalogue, the candidates'
    weights with the library's sums, the analyses ticked with their short forms, and the
    project file. *Run all* puts every run in the queue.
  - **The comparison as cards,** one group per question (the past, the future, trust in the
    models, what if, construction), each number copied with its tag, a stale or failed run
    said on its card, the candidates' history paths on one chart, the full table under
    *Details*. New module `qrlab.experiments.lab_cards`.
  - New in the library: `candidate_totals` and `block_facts`.

- **The Portfolios screen made usable** (phase 14.6b, step R6 of the redesign).
  - Transactions and funds are read-only lists in the user's language; a row is added or
    changed in a form.
  - **A form per transaction kind** (*Acquisto*, *Vendita*, *Dividendo*, *Cambio valuta*, …)
    with only the fields that kind uses, each amount next to its currency, a calendar for the
    date and the fund chosen by name.
  - **A form per fund,** grouped (identity, the fund, where the facts come from), with the
    library's values as choices and the TER typed in percent.
  - A problem with the row just entered is said at once; saving checks everything, as before.
  - Nothing a run writes has changed.

- **Finish and accessibility** (phase 14.6b, step R11 of the redesign).
  - **Easier to read:** larger headline numbers; card labels in a darker grey, at body size.
  - **Keyboard:** `Ctrl+1`…`Ctrl+9` for the first nine screens, `Ctrl+R` to run, `F1` for help,
    and a visible focus.
  - **Screen readers:** cards, charts, the sentence and the help button have accessible names.
  - **A Windows notification** when a run ends while the window is in the background (Qt's
    tray icon, no new dependency).
  - **The last session comes back:** the app reopens the last workspace, if its folder is still
    there, on the screen shown last.
  - **The Data screen in plain words:** each dataset by its name, how long ago it was updated,
    its source and terms of use, and what each analysis still misses; the files, sizes and
    SHA-256 are under *Details*. New module `qrlab.experiments.dataset_names`.
  - **Help on every screen** (*?* or `F1`): what the screen answers, what to keep in mind, and
    the related methodology pages, which now ship with the Windows program.
  - Checked at 100, 150 and 200 % screen scaling. Nothing a run writes has changed.

- **Runs as a history** (phase 14.6b, step R10 of the redesign).
  - **Earlier runs are kept.** When a run replaces an analysis's results, the runner now
    moves the earlier ones to `results/.history/<folder>/<finished>/` instead of deleting
    them, and keeps the newest 20 per analysis (`KEEP_EARLIER_RUNS`). If they cannot be moved
    (a locked file), they are deleted as before; the new run is never put at risk. The same
    for the command line and the app. New module `qrlab.experiments.history`.
  - **Analyses by their names:** the list shows each config by its name, with the time and
    status of its last run; the file name is in the tooltip.
  - **Earlier runs can be opened** from a picker above the results, under a banner that
    says they are not the latest. Nothing is run again.
  - **Compare two runs:** their sentences, their headline numbers side by side with the
    differences B − A (percentages in points; the only numbers computed, and labelled so),
    and what changed between them: parameters, input data, seed and code. It says when
    nothing changed, or when only the seed did (simulation noise).
  - Nothing a run writes has changed.

- **The answer in a sentence** (phase 14.6b, step R9 of the redesign).
  - Every results page now opens with one sentence that says the result in words, above the
    headline numbers, in the app's language. For example: *growth raggiunge l'obiettivo nel
    54,4 % dei futuri simulati, balanced nel 50,0 % e cautious nel 16,2 %.*
  - One sentence per kind, for the twelve kinds with headline numbers, declared in the
    library (`qrlab.experiments.answers`) as templates in English and Italian. They are
    filled only with values the run wrote (scalars, parameters, table cells), and the tests
    check that on every kind: no number is computed for the sentence.
  - Time- and money-weighted returns are named as such and never mixed; the optimiser's
    figures are said to be in sample.
  - `qrlab run` prints the sentence after a successful run.
  - Nothing a run writes has changed.

- **Home, the first run and empty lists** (phase 14.6b, step R5 of the redesign).
  - **Home asks "Cosa vuoi capire oggi?":**
    - four question cards (my goal, the past, how much I could lose, what if markets fall),
      each leading to its screen;
    - the latest results, each opening its screen and config;
    - the state of the building blocks' data: how many datasets and how old, and what is
      not in the workspace yet;
    - the recent workspaces.
  - **Open the examples:** makes a ready-to-open workspace, from the examples shipped with
    the program, in a folder you choose, and opens it. It holds one config of every
    analysis, the synthetic data, a raw store of the synthetic block files and the example
    Lab project. Every number in it is made up, and its README and its terms say so.
    *Run the examples* puts the ones without results in the queue.
  - New in the library: `qrlab.experiments.examples`, with `create_example_workspace`
    (every config is validated in its new place) and `workspace_data`.
  - **The Windows program ships the examples** (`packaging/qrlab.spec`, about 0.7 MB).
  - **Every empty list says what to do next:** an analysis screen without configs, Data,
    Activity and Portfolios.
  - Nothing a run writes has changed.

- **GARCH volatility** (phase 16.2, step 16.2a, design note `docs/design/16.2-garch-and-dcc.md`).
  - New module `qrlab.risk.garch`: GARCH(1,1) and GJR-GARCH(1,1,1) with normal or Student-t
    innovations and a constant or zero mean, by maximum likelihood (SLSQP on returns scaled to
    unit variance, from the best of a grid of starts), with robust standard errors
    (Bollerslev-Wooldridge). Each fit gives persistence, the half-life of a volatility shock,
    the long-run and next-period volatility, and notes at the boundaries.
  - Diagnostics before and after the fit: Ljung-Box on levels and squares, and ARCH-LM
    (statsmodels), with approximate p-values said to be so.
  - Three VaR and ES methods from a fit: parametric (`garch`), filtered historical simulation
    with GARCH in place of EWMA (`garch_filtered_historical`), and EVT on the GARCH residuals
    (`evt_garch`, McNeil and Frey 2000). A rolling forecaster re-estimates every stated number
    of forecasts and filters in between.
  - `qrlab.risk.scaled_evt`: the 16.1 tail fit on standardised returns, rescaled and shifted;
    filtered EVT now goes through it with the same numbers.
  - `risk_report` takes an optional `[parameters.garch]` (`model`, `distribution`, `mean`,
    `diagnostic_lags`, `refit_every`, all required inside it): the rows `garch`,
    `garch_filtered_historical` and, with `[parameters.evt]`, `evt_garch`; the tables
    `garch_fit`, `garch_diagnostics` and `garch_volatility` (a chart); the scalar
    `garch_next_volatility_annual`; and the three as backtest models. Without it the report is
    as before, byte for byte.
  - A new example, `example_risk_report_garch.toml`, on the daily returns of 16.1.
  - The checks: hand calculations of the recursions, likelihoods and VaR/ES formulas; the
    `arch` package on the same data (log-likelihoods within 4e-7, parameters within 0.001
    standard errors, standard errors within 0.03 %); recovery of simulated parameters; a
    backtest where GARCH passes and historical VaR's exceedances cluster.
  - **New test-only dependency `arch` (9.0.0, NCSA licence)**, in the `dev` group. Reason: an
    independent implementation of GARCH to check ours against, as design note 16.2 decided.
    The library does not import it.

- **Charts made for reading** (phase 14.6b, step R8 of the redesign).
  - A kind's main chart now declares, in `qrlab.experiments.headlines`:
    - the bands around its lines;
    - reference lines whose values come from the run (the goal from the config, the year
      the money ran out from the scalars);
    - rows to mark;
    - lines drawn with their sign changed.
    `chart_plan` resolves a chart on one run, and the app only draws what it says.
  - **The future lab and projections** show each median with its 25–75 % and 5–95 % bands
    and the goal as a dashed line.
  - **The history lab** marks the year the money ran out.
  - **The risk report** gains a main chart: the returns, the VaR drawn as the loss it is a
    threshold for (labelled with a minus sign), and the exceedances as dots.
  - **Values in their unit** on the axis and in the readout under the mouse, which also
    gives the widest band.
  - **Colours** from the Okabe-Ito set, told apart with every common colour blindness.
  - **A small toolbar in words** (Zoom, Pan, Whole chart, Save image…, Copy data) in place of
    Matplotlib's eight icons. *Copy data* copies the dates and the lines as drawn.
  - Nothing a run writes has changed.

- **Guided inputs** (phase 14.6b, step R4 of the redesign).
  - Every analysis screen now opens a config in an *Essentials* tab: the kind's few
    questions in plain words, as declared by the library in the new
    `qrlab.experiments.guided` (the four studies have none and open in *Advanced*).
  - **Building blocks** are ticked from the catalogue by name, with the chosen ones listed.
    **Weights** are typed as percentages, with their total. **Candidate portfolios** form a
    table of blocks by portfolios, with each portfolio's total, and can be added and removed.
    Shares such as taxes and costs are typed as percentages too (`26` for `0.26`).
  - **The full form** of the schema is now the *Advanced* tab, and the file is the *TOML* tab:
    the three edit the same text.
  - **Example values are marked:** a value equal to the example's is labelled *esempio* until
    it is changed. *New analysis…* can start from any of the workspace's examples of the kind,
    with its own name and its own results folder, or from the empty template.
  - **Data from the workspace:** for analyses on building blocks, a line says how many of the
    workspace's stored files the analysis reads and which datasets are missing. Ticking
    blocks, or changing the currency or *real*, sets those files as the config's inputs;
    *Use this workspace's data* does it on request. There is no file picker for block data
    any more.
  - `qrlab.experiments.guided.stored_inputs` is the one rule for which stored files an
    analysis reads; the Portfolio Lab's projects now use it too, with the same configs byte
    for byte.
  - Nothing a run writes has changed.

- **Extreme value theory for tail risk** (phase 16.1, design note
  `docs/design/16.1-extreme-value-theory.md`).
  - New module `qrlab.risk.evt`: peaks over threshold with a generalised Pareto tail, fitted
    by maximum likelihood from probability-weighted moment starting values; standard errors
    from the observed information; VaR and ES (McNeil, Frey and Embrechts 2015) with
    delta-method standard errors; the Hill estimator as an independent check of the shape;
    conditional EVT (McNeil and Frey 2000) on returns standardised by the EWMA filter; the
    fit across thresholds and the mean excess.
  - Refused with the reason: fewer exceedances than stated, a confidence not beyond the
    threshold, a shape at or below -1/2, a fit that does not converge. ES is left empty when
    the shape is 1 or more, and a VaR rarer than one in the history says so. The refusals
    have their Italian form in `qrlab.reporting.messages`.
  - `qrlab.risk.ewma_standardise`: the EWMA filter of filtered historical simulation, now
    public and shared by both methods. Filtered historical simulation gives the same numbers.
  - `risk_report` takes an optional `[parameters.evt]` (`threshold_quantile`,
    `min_exceedances`, both required inside it). With it, the VaR and ES table gains the rows
    `evt` and `evt_filtered` with their standard errors, three tables are added (`evt_tail`,
    `evt_stability`, `evt_mean_excess`), the VaR backtest takes the models `evt` and
    `evt_filtered`, and the app shows EVT's VaR and ES as headline numbers. Without it the
    report is as before, byte for byte.
  - A new example, `example_risk_report_evt.toml`, on synthetic daily returns with fat tails
    and clustered volatility (`scripts/make_example_daily_returns.py`, checked by a test).
    On it the filtered EVT 99 % VaR is exceeded 20 times in 2000 one-step forecasts, against
    20 expected (Kupiec p = 1.00, conditional coverage p = 0.82). The data are made up for
    the example; this is not evidence about real markets.
  - No new dependency: SciPy's optimiser and NumPy only.

### Fixed

- **A project file that is not UTF-8 text** in `lab/` no longer raises an unhandled error when
  clicked on the Lab screen; the screen says it cannot be read (found in 14.6c). Regression test.
- **`check_weights` refused a candidate with no weights with a NumPy `TypeError`** instead of
  its own message (found in R7a; no run could reach it, the Lab's sums can). Regression test.
- **The results' old cards no longer linger over the new ones** when the results shown
  change (from step R3): they are hidden at once instead of when the event loop deletes them.
- **A tail fit that could stop outside its support** (found in 16.2a, regression test added).
  When the probability-weighted-moment start of the GPD fit had a negative shape and a support
  shorter than the largest exceedance, every point of the first simplex had zero likelihood:
  SciPy raised a warning, or the fit would have stopped at the start. The start now leaves
  room for twice the largest exceedance, and a fit that ends outside the support is refused.
  Every 16.1 output is unchanged, byte for byte.

### Changed

- **The app's typeface is Helvetica,** or Arial where Helvetica is not installed (Windows),
  drawn to the same widths; the charts use it too. Neither font is shipped: Helvetica's
  licence does not allow it. The library's report figures are unchanged (owner's request).

- **The answer first** (phase 14.6b, step R3 of the redesign).
  - A finished run's results open with its headline numbers as cards (each with its tag) and
    its main chart, then the notice in points. Every table, the full notice and the files
    are under *Details*.
  - The headline numbers and main charts are declared per kind in the new
    `qrlab.experiments.headlines`. They are copies of scalars or table cells; where a rule
    picks a row (each candidate's worst shock, the worst scenario), the number is that row's
    own cell. Nothing is computed.
  - On every analysis screen the results take the whole width; the form and the TOML are in
    a *Settings* tab next to them.
  - Charts follow the app's light or dark palette, and the theme now sets Qt's palette too.
    Before this, a light window on a dark Windows had dark scroll areas; this was caught on
    the screenshots and has a test.
  - The four studies' tables and scalars have labels and units as well, and their
    end-to-end tests require them.

- **Words and units in the app's results** (phase 14.6b, step R2 of the redesign).
  - Every table and scalar that the examples write now has a title or label in Italian and
    English and a unit, declared in the new `qrlab.experiments.labels`. A column name can mean
    different things in different tables, so labels are declared per table, with rules for
    columns named after blocks, candidates, percentiles and bands.
  - The app shows the labels as headers and the values in their unit: `2,9 %` instead of
    `0,0287213`, `199.889` instead of `199888.518`, block names instead of their ids, Sì/No.
  - Each kind's notice is shown as short points in the app's language. The full notice of
    the run, in English as recorded, is one click away.
  - A plain row count (0, 1, 2, …) is no longer shown as a column; on the frontier it had
    been formatted as a block's weight, 0 % to 600 %. This was caught on the screenshots
    before the commit and has a regression test.
  - Nothing a run writes has changed.

- **The app's look and navigation** (phase 14.6b, step R1 of the redesign).
  - A theme: a light and a dark palette that follow Windows' setting, a type scale, primary
    and secondary buttons, cards and badges, all in `qrlab_app.theme`.
  - The side bar is grouped (*My portfolios*, *Portfolio Lab*, *Advanced research*, *Other*)
    with an icon per screen. Each screen opens with its name and the question it answers.
  - Risk and Scenarios are one screen; Queue and History are one *Activity* screen; a status
    bar says what is running and what waits.
  - Screen names in plain words: *The past*, *The future*, *Trust in the models*, *What if*,
    *Construction*.
  - Icons: Tabler's outline icons 3.19.0 (MIT licence), shipped in
    `qrlab_app/resources/icons` with their licence, which `packaging/notices.py` adds to the
    third-party notices.

### Added

- **Portfolio Lab projects** (phase 14.6a).
  - A project is one `.qrlab` file in a workspace's `lab/` folder. It holds the blocks, the
    currency, real terms and up to six candidates once, and, per analysis, the rest of that
    kind's parameters.
  - `qrlab.experiments.lab_projects`:
    - `read_project` checks the file;
    - `project_configs` and `write_project_configs` give the ordinary configs it stands for,
      deterministically, with every input the newest file of the raw store and every config
      validated by the runner before any is written;
    - `lab_comparison` and `write_comparison` copy the analyses' key numbers with their tags,
      sources and status (`current`, `stale`, `not run`, `failed`) without computing
      anything.
  - `qrlab lab PROJECT.qrlab`, with `--write-only` and `--summary`.
  - An example project, `examples/lab/example-portfolio-lab.qrlab`.

### Changed

- **`tomli-w` is now a dependency of the library**, no longer of the `app` extra only.
  - The reason: `qrlab.experiments.lab_projects` writes the configs a project stands for as
    TOML, and a hand-written serialiser would be a new source of errors.
  - It is a small, pure-Python package by the author of `tomli`, MIT-licensed, and was already
    in the lockfile and in the Windows program.
- `qrlab.experiments.kinds._blocks.source_of` names the raw-store source of each block
  dataset; `load` uses it (no change in behaviour).

- **Risk contributions and construction on building blocks** (phase 14.5b).
  - A new experiment kind `construction_lab` and its *Construction lab* screen. On one stated
    window (sample or Ledoit-Wolf covariance, nominal or real), for each candidate and each
    method (`minimum_variance`, `risk_parity`, `maximum_diversification`, `hrp`,
    `maximum_sharpe`):
    - each block's contributions to volatility (Euler) and to historical expected shortfall,
      which add up, and the effective number of bets;
    - per-block bounds and group bounds (by asset class or a named list), imposed on the
      methods that take them and checked on the others;
    - the constrained efficient frontier;
    - the 5th, 50th and 95th percentiles of every method's weights over stationary-bootstrap
      resamples of the window (at least 100, the same for every method).
  - Expected returns are the window's means, shown with their standard errors, or typed per
    block. With typed returns the tables are descriptive; otherwise everything is in-sample.
  - `qrlab.lab.construction`: `estimate_covariance`, `window_moments`, `construct`,
    `risk_table`, `constraint_breaks`, `constraint_binding`, `frontier_table`,
    `stability_table`, `excess_returns`.
  - An example, `configs/experiments/example_construction_lab.toml`.
- **Maximum Sharpe and maximum diversification under bounds and groups.**
  - `qrlab.optimization.maximum_sharpe` and `maximum_diversification` take an optional
    keyword `constraints`: long-only bounds and groups, solved exactly by the Charnes-Cooper
    change of variables with the constraints made homogeneous
    (`qrlab.optimization.constraints.solve_ratio`).
  - Without it, or with plain long-only constraints, the result is exactly that of the call
    without `constraints`.

- **What-if shocks on building blocks** (phase 14.5a).
  - A new experiment kind `shock_lab` and its *What-if shocks* screen: up to six candidate
    allocations and named shocks, each setting any of `equity` (a return for every equity
    block), `rates_bp` (a parallel move applied to the zero-coupon bond models through their
    maturity, `exp(-Δz·T) - 1`), `currencies` (a move against the portfolio's currency),
    `inflation` (one year's, for the real result) and `blocks` (a return for named blocks,
    overriding every rule). Outputs, all descriptive: per candidate and shock the nominal and
    real return and the change in value; per block the weight, shocked return and
    contribution, which add up; and the coverage of every shock, with each block it left
    unshocked and why. No data are read: class, currency and maturity come from the catalogue.
  - `qrlab.lab.shocks`: `BlockFacts`, `block_facts`, `Shock`, `shocked_returns`,
    `shock_candidate`.
  - The candidates' parser, shared by the future lab and the shock lab, moved to the kinds'
    common blocks module (no change in behaviour).
  - An example, `configs/experiments/example_shock_lab.toml`.

- **How far to trust the models** (phase 14.4).
  - A new experiment kind `model_check` and its *Model check* screen: one portfolio of
    building blocks (a constant mix) and the future lab's methods (`estimated`, `bootstrap`,
    `typed`), each calibrated at every origin on a window that ends one period before it
    (the library's walk-forward splits with an embargo of one period) and compared with the
    realised outcome over each horizon. Outputs: per origin, the PIT, the bands the outcome
    fell in and the CRPS; coverage of each band and a PIT histogram, with an exact binomial
    test and a Kolmogorov-Smirnov test on the **non-overlapping** origins only, Holm-adjusted
    over every test of the run; mean CRPS and its paired difference between methods.
    History methods are tagged out-of-sample; a run with typed assumptions descriptive.
  - `qrlab.lab.check`: `origins`, `independent`, `portfolio_log_outcome`, `pit`,
    `band_hits`, `crps`, `coverage_test`, `pit_test`.
  - Two examples, on the synthetic JST and monthly files.

- **Bands and sensitivity in the future lab** (phase 14.3b).
  - `qrlab.simulation.Plan` gains `rebalance_band` and `band_to`: a path is rebalanced when a
    weight is more than the band from its target, back to the target or to the band's edge
    (the residual to the weights inside the band), as the backtest's threshold policy does.
    Without a band nothing changes.
  - `future_lab` takes the band in its plan (instead of `rebalance_every`) and an optional
    `sensitivity = true`: per candidate, the goal probability and median real wealth with
    every block's mean 1 point a year lower, volatility 25 % higher, inflation 1 point a year
    higher or costs 0.5 point a year higher, one at a time, **on the same draws** (the paths
    are transformed, which equals drawing again with the same seed). The bootstrap has no
    volatility change and says so.
  - `qrlab.lab`: `SENSITIVITY`, `shifted_scenario`, `sensitivity_table`;
    `Scenario.period_means`.

- **The future lab** (phase 14.3a): candidate allocations projected on the same simulated
  paths.
  - A new experiment kind `future_lab` and its *Future lab* screen: up to six candidates over
    the chosen building blocks, one plan (contributions, withdrawals, costs, taxes, Italian
    loss rules), and assumptions from exactly one method: `estimated` (the log moments of a
    stated window, normal or Student-t draws), `bootstrap` (the window resampled in
    stationary blocks) or `typed` (the owner's annual moments and a constant inflation; no
    files needed). Outputs: the assumptions with the standard error of each mean, the
    correlations, the real fan chart of every candidate, a candidate table (terminal
    percentiles, goal and depletion probabilities with their Monte Carlo errors, sequence
    risk) and a paired comparison against the first candidate, path by path.
    `estimated` and `bootstrap` results are tagged in-sample, `typed` ones descriptive.
  - `qrlab.lab.future`: `simulate_estimated`, `simulate_bootstrap`, `simulate_typed`,
    `typed_moments`, `project_candidates`, `summaries`, `candidate_table`, `fan_table`,
    `paired_table`.
  - Inflation by path: `qrlab.simulation.project(..., inflation_paths=)` deflates each path
    with its own price index and grows its indexed flows with it; with `estimated` and
    `bootstrap` inflation is simulated jointly with the blocks. Without it nothing changes.
  - Three examples, one per method.

- **Plans and cohorts in the history lab** (phase 14.2b).
  - The backtest engine takes optional cash flows (`run_backtest_targets(..., flows=)`): a
    contribution buys at the target weights, a withdrawal sells pro rata and pays tax on its
    realised gains (Italian loss rules included), both pay the proportional cost. A
    withdrawal larger than the value depletes the portfolio; the gross ledger keeps its own
    flows and rebalancing until it runs out too. With flows the returns are time-weighted,
    V(t) / (V(t-1) + c(t)) - 1; without flows nothing changes. `BacktestResult` gains
    `flows` and `depleted`.
  - `qrlab.lab.plans`: `Plan` (a flow per period, optionally indexed to the price index),
    `plan_flows`, `money_weighted` (the investor's IRR, nominal or real, from the library's
    `xirr`), `cohorts` and `cohort_summary` (the plan from every start date, overlapping and
    described as such), `plan_records`, `period_starts`.
  - `history_lab` gains `[parameters.plan]` (`flow`, `indexed`, `cohort_years`): the path
    shows each flow, the summary chains the time-weighted returns, the money-weighted
    returns are reported apart, and the tables `flows`, `cohorts` and `cohort_summary`. A
    third example withdraws 4 % of the starting value a year, indexed, from every 30-year
    start of the synthetic JST data.

- **The history lab** (phase 14.2a): an allocation of building blocks through history.
  - A new experiment kind `history_lab` and its *History lab* screen: blocks and weights
    (long only, adding up to 1), buy and hold or rebalancing on a calendar or a band,
    proportional and fixed costs and capital-gains tax, held by the library's backtest
    engine; gross and net side by side, nominal and real (the HICP, or a JST country's own
    CPI). Outputs: the path, a summary, the worst, 5th percentile, median and best return
    over every rolling window of 1, 3, 5, 10 and 20 years, the named episodes with each
    block's return, every drawdown deeper than 10 %, and the trades.
  - `qrlab.lab`, a new package: the library of 12 named episodes (1929, 1973, 1987, 2000,
    2007, 2011, 2020, 2022, the two world wars, the 1970s inflation, Japan after 1990),
    fixed in the design note before any result and dated from cited sources, and the lab's
    computations (`hold`, `price_index`, `rolling_table`, `episode_table`,
    `episode_block_returns`, `deep_drawdowns`, `check_weights`).
  - `qrlab.blocks.request_inflation`: the inflation that real terms use for given blocks.
  - Two examples: a 60/40 euro allocation and an Italian JST allocation, on the synthetic
    files.

### Changed

- The building-block kinds share their inputs, own series, rules and notices
  (`qrlab.experiments.kinds._blocks`); `asset_history`'s behaviour and outputs are unchanged.

- **Long annual history from JST** (phase 14.1c).
  - `qrlab.data.jst`: the Jordà-Schularick-Taylor Macrohistory Database, release 6 (annual,
    1870 to 2020), read from its Excel workbook with the header pinned to release 6's 59
    columns. Equity, government bond and bill returns per country, inflation from JST's CPI,
    and JST's own interpolation flags. Its licence (CC BY-NC-SA 4.0, non-commercial) and both
    citations are recorded; the workbook is downloaded by hand and imported on the Data
    screen as `JSTdatasetR6` (`import_jst`; `import_local_file` takes optional `terms`).
  - 18 annual blocks `jst_<equity|bonds|bills>_<iso>` for Italy, Germany, France, the
    United Kingdom, the United States and Japan: nominal, in each country's currency of the
    time, real terms with the same country's CPI; never converted, never mixed with monthly
    blocks. `asset_history` then reports in years (`years`, `first_year`, `last_year`; the
    worst year as *worst 12 months*) and lists the years JST interpolated.
  - A third example, `configs/experiments/example_asset_history_jst.toml`, on a synthetic
    workbook. `.gitignore` keeps ignoring every `*.xlsx` except that one synthetic file.

- **German government bonds since 1972, and your own series as blocks** (phase 14.1b, after a
  search for sources whose results are in `docs/guides/data-sources.md`).
  - `qrlab.data.bundesbank`: the Bundesbank's monthly term structure of listed Federal
    securities (zero-coupon, Svensson, 1 to 30 years, from September 1972), with its terms
    recorded; added to `qrlab fetch`. Checked against the source: the monthly values are
    month-end values, and the rates are continuously compounded (the published rates equal
    Svensson's formula on the published parameters).
  - Blocks `german_gov_{2,5,10,20}y`: the same zero-coupon model on the German curve, from
    1972-10 (20 years from 1986-07), Deutsche Mark before 1999.
  - Own series in `asset_history`: `[inputs.own_series]`, `[inputs.own_series_mapping]` and
    `[parameters.own_series.<key>]` turn a price file you downloaded by hand into a block for
    that run (gold, credit or inflation-linked ETFs). Month-end prices must fall in the
    month's last week; a file's running last month is left out and said. `blocks` may be
    empty when own series are given. A second example,
    `configs/experiments/example_asset_history_own.toml`.

- **Building blocks and their history** (phase 14.1a, the first step of the Portfolio Lab).
  - `qrlab.blocks`: a catalogue of asset-class building blocks, each with its sources, how it
    is built and its first month: US, developed, Europe and emerging equities (Ken French
    markets, Mkt-RF + RF, USD total returns), euro government bonds at 2, 5, 10 and 20 years
    (a **model**: a constant-maturity zero-coupon bond on the ECB AAA curve, rolled monthly),
    euro cash (EONIA to September 2019, then €STR, compounded over each month's calendar
    days) and euro inflation (HICP). `block_returns` gives their monthly returns over the
    months they share, in their own currency or converted with the ECB's month-end reference
    rates, nominal or deflated with the HICP. A missing month is never filled: it raises.
  - A new experiment kind `asset_history`: returns, growth of 1, coverage and a summary
    (annualised return and volatility, worst drawdown, worst 12 months), all *descriptive*,
    with a notice that blocks are index proxies or models, not funds. An *Asset classes*
    screen in the app, and an example (`configs/experiments/example_asset_history.toml`) on
    synthetic files in the real formats, written by `scripts/make_example_blocks.py`.
  - `qrlab fetch DATASET ... --data-dir DIR` (and `--list`): downloads Ken French and ECB
    files into the raw store with provenance; any other dataset is refused before anything is
    downloaded. `qrlab.cli.main` takes an optional `fetcher` and clock, for tests.
  - Data: EONIA (`parse_eonia`; available the same day before the October 2019 reform, the
    next TARGET2 business day after), every AAA spot maturity from 1 to 30 years, and the Ken
    French emerging-markets five factors (`Emerging_5_Factors`).

### Changed

- Study 4's month-end sampling and zero-coupon bond model moved to `qrlab.blocks.series`;
  `qrlab.studies.rebalancing` still exports them, and the study's outputs are unchanged.

## [1.2.0] - 2026-11-17

Milestone M12, *a usable app* (phases 12.1 to 12.4): a form for each analysis from parameter
schemas, a run queue with Cancel and interruption-safe outputs, interactive charts, and PDF
export with an icon. Every change to the public API is an addition (docs/compatibility.md):
the schemas, `staging_dir`, the CLI's exit code 130 and two more portfolio-report tables.
Released on GitHub only, like 1.0.0 and 1.1.0.

### Added

- **PDF export of a report, and an icon** (phase 12.4).
  - *Export PDF…* next to *Open report* prints the run's `report.html` to an A4 PDF where
    the user chooses (never into the output folder), with Qt's own text engine: no new
    dependency. A print adapter changes only the layout: the report's browser style sheet is
    replaced by one Qt reads, figures fit the page, tables get a cell padding, and a report
    with a table wider than 6 columns prints in landscape. The first line says it is a print
    of that run's report and when it was exported. A test checks that every table cell of
    the example reports is in the printed document.
  - An original icon, drawn by `packaging/make_icon.py` with Pillow (already installed with
    Matplotlib): on the window and the taskbar, on both programs and on the installer.
  - The self-test exports a PDF of every report, into a temporary folder it deletes, so the
    Windows build's CI check covers the export in the frozen program.
- **Interactive charts in the app** (phase 12.3b): every output table indexed by ISO dates
  gets a Chart view next to its Table view, on Matplotlib's Qt canvas.
  - Matplotlib's toolbar (zoom, pan, back and forward, reset, save); a line that follows the
    cursor, with the nearest date's values in the app's language; tick boxes to show or hide
    the lines, eight shown at first.
  - Nothing is computed: each numeric column is drawn as written. Row numbers, times,
    unsorted or duplicated dates are never taken for a time series.
  - The chart is drawn when first shown. The self-test draws every chart, so the Windows
    build's CI check proves that Matplotlib's Qt backend, no longer excluded from the build,
    is bundled.
  - No new dependency: Matplotlib is the library's own. The app may now import it, and the
    chart widget is the one module where mypy allows calls to its untyped functions.
- **The portfolio report writes the data behind its figures** (phase 12.3a): `value.csv`
  (the value in the base currency on each valuation date, column `value_<currency>`) and
  `twr.csv` (`cumulative_twr` and `drawdown` per period), the series its "value over time",
  TWR and drawdown figures draw. Every other output is byte-identical; the records list the
  two new files. They let the app draw these charts without computing anything (12.3b).
- **Parameter schemas** (phase 12.1a): every experiment kind describes its inputs and every
  key of its `[parameters]`, at every level, as data (`qrlab.experiments.schema`: `Field`,
  `FieldKind`, `Help`, `InputSpec`, `KindSchema`, `check_parameters`).
  - Each key has its type, whether it is required, its unit, choices or range, and a help
    text in English and Italian. There are no defaults: an absent optional key switches its
    feature off.
  - `ExperimentKind` gains the optional `schema`; every registered kind has one (277 fields).
  - `validate_experiment` checks the parameters against the schema after the kind's own
    `parse`, whose messages stay the first; the schema check names the full path of a wrong
    key (for example `[parameters.risk.backtest] window`).
  - `docs/guides/kinds.md` is generated from the schemas by `scripts/kinds_guide.py`, with
    every nested key; a test keeps it equal to the generated text.
- **A form for each analysis in the app** (phase 12.1b): each analysis screen has a *Form*
  tab, built from the kind's schema, next to the *TOML* tab. Both edit the same config.
  - Every key is a field with its unit in the label and its help as the tooltip, in the app's
    language. Optional tables and lists have a tick box; a variant shows the fields of the
    option chosen; lists, records and maps have *Add* and *Remove*; a matrix is a grid; an
    input has *Choose…*, which writes the path relative to the config.
  - Scalars are typed as text, so a value can always be left blank: nothing is filled in.
    Text that does not read as the field's type is kept as typed, and the schema check names
    it. After every change the check runs and the field it names is marked.
  - A config the form cannot show exactly (an unknown key, or a value whose text would not
    read back as the same value) stays in the *TOML* tab, with the key's path.
  - The form writes TOML without comments. Saving, validating or running a config whose file
    has comments asks first, when the form wrote the text.
- **A run queue in the app, with Cancel** (phase 12.2b).
  - *Run* adds the config to a queue; runs go one at a time, in order, each in its own process
    (`multiprocessing`, *spawn*). A running run is cancelled by ending its process, at once;
    the runner's staging folder (12.2a) keeps the earlier results.
  - A *Cancel* button on each analysis screen, and a new *Queue* screen with every run of the
    session, its state, time and note.
  - A config that changed after it was queued is not run; two runs that would write the same
    output folder cannot wait together.
  - Closing the app or opening another workspace with runs waiting or running asks whether to
    cancel them (before, closing during a run was refused).
  - The Windows program calls `multiprocessing.freeze_support()` first, so a run's child
    process runs the run instead of opening a window; the self-test runs every config through
    the queue and child processes.
- New dependency **tomli-w** (MIT), in the `app` extra, and in the `dev` group for the app's
  tests. Reason: the form writes the config back as TOML, and escaping strings, dates and
  nested tables correctly is easy to get subtly wrong; `tomli-w` is the writing half of
  `tomllib` (the same author's `tomli`), small and pure Python.

### Changed

- **Interruption-safe outputs** (phase 12.2a): a run writes into the staging folder
  `.<name>.partial` and replaces the output folder with it only once its record is written.
  - Before, a re-run deleted the earlier outputs first, so an interrupted run left a folder
    without a record and no earlier results. Now an interrupted run (Ctrl+C, its process
    ended) leaves the earlier outputs unchanged and is not counted as a configuration tried.
  - The trial ledger gets its line after the outputs are in place; the count in the record is
    the same as before.
  - A failed run is still recorded and replaces the earlier outputs, as before.
  - `qrlab.experiments.staging_dir` and `STAGING_SUFFIX` name the staging folder; the
    workspace's run listing skips folders whose name starts with a dot.
  - `qrlab run` exits with code 130 on Ctrl+C, saying that the earlier outputs are unchanged.
  - The outputs are byte-identical to before.

### Fixed

- **`backtest` declares its optional `losses`** (phase 12.1a): `parse` accepted it since 11.5,
  but the registry did not list it, so `config_template` refused it.
- **Wrong types that `parse` let through are now refused at validation** by the schema check,
  for example a text instead of a list for the momentum strategy's `assets` (read before as
  its characters), or a text percentile in a projection.

## [1.1.0] - 2026-11-17

Milestone M11, *a complete portfolio report* (phases 11.1 to 11.5): total returns for risk
and the checks, a benchmark, the Italian stamp duty and IVAFE, a VaR backtest and factor
proxies, and the small open items. Every change to the public API is an addition with a
default (docs/compatibility.md). Released on GitHub only, like 1.0.0.

### Added

- **Loss rules in the configs** (phase 11.5): `[parameters.losses]` in `backtest` and
  `[parameters.plan.losses]` in `projection` (`carry_years`, `fund_assets`), and
  `[parameters.projection.losses]` in the report (`carry_years`; the held ETFs and funds of
  the instruments file are the fund assets, and the projection section names them).
- **The income tax in the `projection` kind** (phase 11.5): `income_tax_rate` and
  `taxable_yield` in `[parameters.plan]`, both or neither, as in the report.
- **Italian country names** (phase 11.5): `country_format = "name_it"` in holdings mappings,
  with `qrlab.instruments.country_code_it`, `COUNTRY_NAMES_IT` (Unicode CLDR 49.0.0, Unicode
  License v3, generated by `scripts/country_names_it.py`) and `COUNTRY_ALIASES_IT`. The
  iShares Italian mapping uses it and keeps only "Unione Europea" in `country_values`.

- **A VaR backtest and factor proxies in the portfolio report** (phase 11.4), both optional in
  `[parameters.risk]`.
  - **The backtest** (`[parameters.risk.backtest]`, `window` and `model`): the VaR model on
    today's weights over the common history, one-step forecasts from earlier returns only,
    with the Kupiec, independence and conditional-coverage tests. Outputs:
    `var_backtest.csv` and the scalars named as in `risk_report`, tagged `out_of_sample`, and
    a table in the risk section. It says when fewer than 5 exceedances are expected, and that
    today's weights carry hindsight.
  - **The proxies** (`[parameters.risk.proxies]`, ISIN = factor = beta, with the `factors`
    input of total-return factor levels): a position without its own returns over a
    historical scenario's window, or under a hypothetical factor shock, is mapped to the
    factors and labelled as a proxy. The betas are listed in the risk section.
- `qrlab.scenarios.RiskSummary` gains the optional `backtest`, `backtest_window`,
  `backtest_model` and `proxies`.

- **Italian stamp duty and IVAFE** (phase 11.3): an optional `custody` key in the Italian
  `[parameters.tax]` says where each account is held.
  - **Italy** (`where = "italy"`, with its `statements` periods): the *imposta di bollo* at 2
    per mille a year of the value at each statement end, by days over 365, rounded to €0.10,
    at least €1.
  - **Abroad** (`where = "abroad"` or `"abroad_privileged"`, with the owner's `share`): the
    IVAFE at 0.20 % (0.40 % from 2024 in privileged tax states) per holding, by days held,
    units matched LIFO, with the €12 payment threshold.
  - **Years:** complete calendar years from 2014 to 2026; later years wait for the testo unico
    D.Lgs. 123/2025 to be checked.
  - **Outputs:** two tables in the tax section (English and Italian, with sources and the
    date checked), `wealth_tax_items.csv`, `wealth_tax_years.csv` and two scalars.
- `qrlab.tax.wealth_taxes`, `Custody`, `Where`, `Statements`, `WealthItem`, `WealthYear`,
  `WealthTaxes`; the optional `prices` and `max_price_age_days` of `TaxInputs`, the optional
  `custody` of `ItalianSettings` and the optional `wealth` input of `italian_tax_report`.

- **A benchmark in the portfolio report** (phase 11.2): the optional `benchmark` input (one
  total-return column) with its mapping and `[parameters.benchmark]` (`name`).
  - **How it is valued:** in the base currency with the ECB rate of each valuation date.
  - **What it is compared with:** the TWR, on the periods between two valuation dates.
  - **The measures:** the cumulative returns always; with monthly returns also the tracking
    error, the information ratio, and beta and alpha with their standard errors. These are on
    excess returns over the €STR when an `estr` input is given.
  - **The outputs:** a new "Benchmark" section in English and Italian, `benchmark.csv` and
    the relative scalars. The `risk.beta` health check now applies.
- `qrlab.reporting.BenchmarkSummary` and the optional `benchmark` input of
  `build_portfolio_report`.

- **Total returns in the portfolio report** (phase 11.1). Risk and the diversification checks
  read returns, which can now include the income a fund pays out; valuation keeps the market
  prices. Per fund, optionally:
  - a total-return series: the `total_returns` input and its mapping;
  - or its distributions: `[parameters.distributions]`, ISIN = list of
    `{ ex_date, per_unit, currency }`.

  With risk, the report shows the source of each position's returns ("Returns used for
  risk") and the run writes `return_sources.csv`.
- `qrlab.core.distribution_adjusted(prices, distributions)`: the total-return index of a price
  series and its distributions, (P_t + D_t) / P_{t-1} - 1 per period.
- `qrlab.checks.CheckContext.return_levels` (optional, default `None`): the series the
  diversification checks read in place of a position's prices.
- `qrlab.reporting.ReturnSource`, and the optional `return_sources` input of
  `build_portfolio_report`. Inputs added after the 1.0 freeze default to `None`, so every
  earlier call stays valid.

### Changed

- **The notice about price returns is corrected** (phase 11.1). It used to name every
  position whose price file said `price`, including accumulating funds, whose price already
  holds their income, and to skip distributing funds priced by NAV, which fall by each
  distribution. It now follows the distribution policy: it names distributing funds, funds of
  unknown policy, stocks and bonds, each with the reason. It is given whenever risk or a
  diversification check reads returns, not only with risk. No number changes.
- **Country names ignore typographic apostrophes** (phase 11.5): `normalise_name` treats
  U+2018 and U+2019 as the plain apostrophe, in English and Italian names alike.
- **The report has a "Benchmark" section** after the charts (phase 11.2). Without a benchmark
  it says that none was given.

## [1.0.0] - 2026-11-16

The first stable version: the code of 1.0.0rc1, released on GitHub. It is not on PyPI yet,
because the owner has no PyPI account so far; it is installed from the wheel attached to the
GitHub release. A later version goes to PyPI.

### Changed

- Version 1.0.0, development status *Production/Stable*.
- The install instructions (README, *Installation*) use the wheel of the GitHub release.
- Archived on Zenodo with a DOI: `10.5281/zenodo.24289229` for every version,
  `10.5281/zenodo.24289230` for 1.0.0. `CITATION.cff` and the README cite it.

## [1.0.0rc1] - 2026-11-16

Release candidate of version 1.0. It was prepared on 2026-11-13 for milestone M6 but not
published; it now also holds Levels 7 to 10. It brings:

- the desktop app, the Windows program and installer, a frozen public API with a
  compatibility policy, the documentation site and the release automation (M6, phases 6.1 to
  6.3c);
- the working paper on the four studies (6.3d);
- the gap closing of Level 7: frequency checks, output notices, the returns price type;
- the report on a portfolio built in the app from public data, with its risk, projection and
  Italian tax position (M8);
- tax regimes for Switzerland and a configured country (M9);
- the local Linux check and the audit before publication (10.1, 10.2).

It was released on GitHub only, as a pre-release; 1.0.0 follows with the same code. The
entries for Levels 7 to 10 come first, then those for M6.

### Added

- **The history audit reads the commits and tags too** (phase 10.2): author, committer and
  tagger e-mail addresses, and messages checked like file contents. It still reports hashes
  and paths only, never values.
- **The CI checks, run locally** (phase 10.1): `scripts/ci_local.sh` runs the steps of
  `ci.yml` in order on a fresh clone, on Linux (WSL) or on Windows (Git Bash). A test keeps
  its commands, Python versions and the guide's system libraries equal to the workflow's.
  Guide: *Running the CI checks locally*.
- **iShares files as published** (phase 8.2c), on the owner's decision about the website's
  terms. There are two committed mappings:
  - `ishares_holdings_it.toml`, for the holdings CSV of the Italian website, with Italian
    numbers and country names listed explicitly;
  - `ishares_nav.toml`, for the NAV history of the fund-data file.
- **XML spreadsheets** (SpreadsheetML 2003, which iShares serves as `.xls`) are a third
  `file_format`, `"spreadsheetml"`, for price and holdings mappings
  (`qrlab.data.read_spreadsheetml_rows`). They are read with the standard library, with no
  new dependency. A file with a DOCTYPE or an entity declaration is refused.
- **A configurable tax model for other countries** (phase 9.3), `country = "custom"` in
  `[parameters.tax]`, from `qrlab.tax.custom`.
  - **What you state:**
    - the gains and income rates;
    - losses ignored, or netted and carried N years;
    - an exemption after N months of holding;
    - a yearly gains allowance;
    - a wealth-tax rate;
    - a description.
  - **How it is applied,** per calendar year and in a stated order:
    1. each sale at average cost;
    2. the exempt part, with units matched first in, first out;
    3. losses;
    4. the allowance;
    5. the rates.

    Tax withheld on income is shown, not credited.
  - **Labelled as yours.** The section, its title and the run's notice say "a simplified
    model you configured, not a country's law".
  - **Outputs:** `custom_years.csv`, `custom_losses.csv` (with netted losses), and the
    scalars of the latest complete year.
  - **Projections:** a `custom_tax_model` preset.
- **Shared first-in, first-out lots** (`qrlab.tax.lots`), now used by Switzerland and the
  configurable model. `TaxReport.notice` adds a sentence to the run's notice.
- **Swiss tax analytics of a private investor** (phase 9.2), `country = "ch"` in
  `[parameters.tax]`, which needs `base_currency = "CHF"`. They come from
  `qrlab.tax.switzerland`, with the rules checked on 2026-11-15 against LIFD, LAID, LIP,
  ESTV Circulars 25 and 36 and BGE 151 II 418.
  - **Gains.** Realised gains are tax-free as private wealth. The five ESTV Circular 36
    criteria are checked per year:
    - the holding period, first in, first out;
    - the volume against 5 times the value at the start;
    - the gains against 50 % of the net income you state;
    - debt financing;
    - derivatives.

    The conclusion is "safe haven met", "professional trading not excluded" or "incomplete".
  - **Income:** dividends and interest gross, plus accumulating funds' yearly income from
    the ESTV price-list values you give, with the tax estimated at your marginal rate.
  - **Withholding tax:** the 35 % Swiss withholding tax is shown as refundable.
  - **Wealth:** the year-end wealth, with the tax at your cantonal rate.
  - **Outputs:** `ch_years.csv`, `ch_safe_haven.csv`, `ch_income.csv`, and the scalars of the
    latest complete year.
- **A yearly income tax in projections** (phase 9.2). `TaxModel` gains `income_tax_rate` and
  `taxable_yield`, whose product is paid each year as a fraction of value. The report's
  `[parameters.projection]` takes both keys or neither. `qrlab.tax.swiss_tax_model` is a
  preset with no gains tax.
- **The tax shape** (9.1) gains the `NUMBER` column kind and a per-column `none_label`.
  `TaxRegime` declares the `base_currency` it needs, checked when the config is validated.
- **Tax regimes as a common shape** (phase 9.1), so that countries can be added beside Italy.
  - `qrlab.tax.TaxRegime` is the interface of a country. It reads its own keys of
    `[parameters.tax]` and returns a `qrlab.tax.TaxReport`.
  - The report describes the result: sentences with typed values, tables with typed columns
    (date, year, holding, label, text, money, share), sources in each report language, the
    date the rules were checked, and the run's scalars.
  - The report kind writes the CSV tables and scalars, and the HTML report renders the
    section, from that description alone.
  - `qrlab.tax.REGIMES` lists the countries; Italy is `"it"` (`qrlab.tax.ITALY`,
    `italian_tax_report`). Italian outputs are byte-identical to before.
- **Vanguard files as published** (phase 8.2b), read with three committed mappings:
  `vanguard_holdings.toml`, `vanguard_prices_market_eur.toml` and
  `vanguard_prices_nav_usd.toml`. The mappings follow the exports of a Vanguard Europe fund
  page, read on 2026-11-15.
  - **Price files can be xlsx with a preamble.** `CsvMapping` gains `file_format`, `sheet`
    and `skip_rows`, and `qrlab.data.FileFormat` and `qrlab.data.read_xlsx_rows` are shared
    with the holdings parser.
  - **Symbols next to numbers** (`%`, `$`, `€`) are removed only where a mapping declares
    them, in `value_affixes`; any other character still raises.
  - **Dates may use `%b`,** English month abbreviations read the same on every machine.
  - **iShares:** no mapping. The terms of its Italian website require BlackRock's approval
    for any copy of data. The decision is in `docs/guides/data-sources.md`.
- **A Portfolios screen in the desktop app** (phase 8.8b). It describes a portfolio in two
  tables, transactions and instruments, without a broker export.
  - **Editing.** Each transaction's kind is picked from a list, and only the cells it uses can
    be edited. A *Starting position* helper adds a deposit and one transfer in per instrument.
  - **Validate and save.** It reads the rows as the report will and points at the row with a
    problem. It writes nothing until both tables are valid.
  - **Create report config.** It writes a `portfolio_report` config with the portfolio's files
    and opens it.
  - **Data screen.** *Import a downloaded file* copies a file into the raw store, unchanged,
    with its provenance.
  - **No financial logic in the app.** Everything it calls is in the library:
    - `qrlab.experiments.portfolios`: `read_portfolio`, `check_portfolio`, `write_portfolio`
      and `import_downloaded_file`;
    - `qrlab.instruments`: `INSTRUMENT_FIELDS`, `instrument_from_fields`, `instrument_fields`
      and `write_instruments_toml`;
    - `qrlab.portfolio`: `kind_columns` and `check_transactions`, the replay rules that need
      no rates;
    - `config_template` with `inputs` and `parameters` filled in.
- A native transactions file (phase 8.8a), so that a portfolio can be described without a
  broker export: `qrlab.portfolio.native`, with `NATIVE_COLUMNS`, `NATIVE_MAPPING`,
  `parse_native_csv` and `write_native_csv`.
  - **Layout:** one fixed CSV, with ISO dates, dot decimals and never-negative numbers.
  - **Reading:** it goes through the same validated path as a broker export.
  - **Charges:** fees and taxes are always written with their currency, so none is assumed.
  - **Writing:** the writer sorts by date and keeps ties in order.
- **An original cost on transfers in** (phase 8.8a). `Transaction.cost`, optional and allowed
  only on `transfer_in`, is the cost per unit; brokers and native files map it as
  `cost`/`cost_currency`.
  - **Cost basis.** It becomes the cost basis, so realised gains and the Italian tax use it.
    The external flow stays at market value, so TWR and MWR do not see gains made before the
    transfer.
  - **Gain carried in or out.** Each transfer's gain, market value minus cost basis, is
    recorded (`qrlab.portfolio.TransferGain`, `LedgerHistory.transfers`). The P&L shows it
    apart, as `PnlBreakdown.transfers` and as a report row when it is not zero, so the
    breakdown still reconciles.
- The `portfolio_report` kind reads either format, through the required parameter
  `transactions_format` (`"mapped"` or `"native"`). A declared original cost adds a sentence
  to the run's notice.
- Italian losses in projections and backtests (phase 8.6b). `TaxModel` has an optional
  `losses`, a new `qrlab.simulation.LossRules` (`carry_years`, `fund_assets`):
  - gains on funds are taxed in full and use no losses;
  - every realised loss joins a balance by year;
  - other gains use the losses of the same sale, then the balance, oldest first, for
    `carry_years`.

  Projections keep a balance per path, backtests one by calendar year. Withdrawals still
  pay the stated net amount, solved in closed form. The default, `None`, keeps the old
  behaviour, and for funds only the rules change no number: the examples and the four
  studies are byte-identical. The rules are a library option; the configs do not set them
  yet.
- A report entirely in Italian (phase 8.7). `qrlab.reporting.messages` gives the Italian
  form of every library message a report can show:
  - import notes;
  - why a health check does not apply, including the metric errors it passes on;
  - measurement-detail keys and fixed phrases;
  - the reason a Sharpe ratio is missing.

  Values captured in a message are kept, with the Italian decimal comma.
  - **Only whole messages are translated,** so text you write is never touched.
  - **Guard test.** `tests/unit/reporting/test_messages.py` scans the library's source for
    every message template and detail key, and fails if one has no Italian form. A rendered
    Italian report is also checked for English library phrases.
  - **Tax sources** have an Italian version (`qrlab.tax.italy.SOURCES_IT`).
  - **English reports are unchanged.** Italian reports change only where library text was in
    English, and they drop the "reasons are in English" footnote when every reason is
    translated.
- The Italian tax position of a real account (phase 8.6a), as analytics, not tax advice: the
  new package `qrlab.tax` (`italian_tax_position`).
  - **Categories:** gains on ETFs and funds are *redditi di capitale*; losses on them, and
    results on shares, bonds and ETCs, are *redditi diversi*.
  - **The losses balance (*zainetto*):** losses are kept by year, used oldest first, and
    expire on 31 December of year + 4.
  - **Rates:** 26 %. The share due to government bonds counts for 48.08 %, for bonds and
    funds alike.
  - **Regimes:** amministrato, where each sale is taxed when it happens and compared with the
    tax withheld, and dichiarativo, where the year is netted and the tax is an estimate.
  - **Non-harmonised funds** (domiciled outside the EU and EEA) are flagged, not computed.
  - **Taxable gain:** the ledger's gain is net of the tax withheld on the sale, so the engine
    adds that tax back.
  - **Sources:** the rules carry them and their date (checked 14/11/2026), with the TUIR
    1986 and D.Lgs. 117/2026 article numbers. Sales outside 1/7/2014–31/12/2027 raise.
- **In the `portfolio_report` kind:** an optional `[parameters.tax]` (`regime`,
  `public_share`) adds a "Tax position (analytics, not tax advice)" section, `tax_events.csv`,
  `losses_balance.csv` and the scalars `tax_due`, `tax_withheld` and `losses_remaining`.
  Without it, outputs are byte-identical.
- **Hand-checked:**
  - a five-year sequence with tax due of 572 and 400 of losses expired;
  - the example of Circolare AdE 19/E/2014 (base 258.72, tax 67.27);
  - a government bond (125.01);
  - a bond fund's loss entering the balance at 792.32;
  - dichiarativo netting within a year.
- **Coverage.** Tests close the coverage gaps left by phases 8.2–8.5, mostly validation
  messages and the Cornish-Fisher case. Coverage is back to 100 %.

### Changed

- **The history was rewritten before publication** (phase 10.3). Every commit and tag now
  carries the owner's GitHub `noreply` address, three personal passages in old versions of
  design notes 8.2, 8.6 and 8.7 are replaced by their current wording, and the subjects of the
  66 pull-request merges read `Merge pull request N` without `#`. So every commit hash changed;
  the commit the studies ran on is now `f8ee46c`, with the same files.
- **`risk_report` writes a notice** (phase 10.2): "Risk estimates from past returns under the
  stated model. Future losses can be larger." followed by the not-advice line, in `NOTICE.txt`
  and the record. It was the only kind whose outputs never said they are not advice, because
  it writes no HTML report.
- **Price mappings need `missing_tokens`** (phase 8.2c): cell values that mean "no price",
  besides an empty cell. Add `missing_tokens = []` to an existing price mapping.
- **Holdings mappings may use the same character as delimiter and decimal separator** (phase
  8.2c), because numbers are quoted. An unquoted one changes the field count and is rejected
  per row.
- **`[parameters.tax]` needs `country`** (phase 9.1): add `country = "it"` to an existing
  Italian tax table. A missing or unknown country raises with the list of countries.
- **`build_portfolio_report(tax=...)` takes a `TaxReport`** instead of a `TaxPosition`. Use
  `qrlab.tax.italian_tax_report(position)` to turn an Italian position into one.
- **Price and holdings mappings need new keys** (phase 8.2b):
  - price mappings: `file_format`, `skip_rows` and `value_affixes`, plus `sheet` for xlsx
    (where `delimiter` and `encoding` are then left out);
  - holdings mappings: `value_affixes`.

  Add `file_format = "csv"`, `skip_rows = 0` and `value_affixes = []` to an existing price
  mapping, and `value_affixes = []` to a holdings mapping. A missing key raises with its name.
- **Workspaces have a fourth folder, `portfolios/`** (phase 8.8b). It is created when a
  workspace is opened. The app's *Portfolio* screen is now called *Portfolio report*.
- **`Dialogs` has a new field, `pick_file`** (desktop app).
- **`portfolio_report` configs need `transactions_format`** (phase 8.8a). Add
  `transactions_format = "mapped"` to `[parameters]` of an existing config;
  `transactions_mapping` is now an optional input, refused with `"native"`. A missing key
  raises with this hint.
- **`PnlBreakdown` has a new field, `transfers`,** before `residual`. A transfer out at a market
  value different from its cost basis used to leave that difference in the residual; it now
  appears under `transfers`, and the residual is zero.
- `build_portfolio_report` takes the required keyword `tax` (pass `None` for none).
- A risk-free rate and the Sharpe ratio in the portfolio report (phase 8.5).
  - **`qrlab.core.overnight_returns`** compounds an overnight rate over periods: simple
    interest over weekends and holidays, compounding between business days, as in the ECB's
    compounded €STR averages. `day_count` is explicit (360 or 365). A business day without a
    fixing raises.
  - **The `portfolio_report` kind takes an optional `estr` input** (the ECB €STR file), with
    `return_frequency = "monthly"`. Each monthly TWR period gets the €STR compounded over
    exactly its dates.
  - **In the summary:** the risk-free return and the Sharpe ratio of the excess returns, with
    its Mertens standard error and `n` (e.g. `0.85 ± 0.40 (n = 24)`). If the Sharpe ratio is
    undefined, the report says why.
  - **New outputs:** `risk_free.csv` and the scalars `risk_free_total`, `sharpe_ratio` and
    `sharpe_ratio_se`.
  - **Hand-checked:** a Friday-to-Monday weekend at 3.6 % (0.03 % exactly), the Easter
    five-day fixing, a Sharpe ratio of 4.0249 on (1, 2, 0, 3) %, and the accrual of a whole
    month.
  - **`qrlab.reporting.RiskFreeSummary`** is new. `build_portfolio_report` takes it as the
    required keyword `risk_free` (pass `None` for none): every report input is explicit.
- Projection and savings plan in the `portfolio_report` kind (phase 8.4), with an optional
  `[parameters.projection]`. Without it, outputs are byte-identical.
  - **Starting point:** today's portfolio, its value, weights and date. The kind does not ask
    for them.
  - **Return assumptions:** stated, never estimated from the history. There is one table per
    held position and one for cash. Every pair of risky assets needs a correlation, and none
    defaults.
  - **Plan:** flows (a savings plan), rebalancing, inflation and taxes. Costs are a number or
    `"ter"`, the TER of the instruments file weighted by today's weights.
  - **Seed:** the projection has its own `seed`.
  - **Sensitivity:** always computed, and it cannot be switched off in the report.
  - **Outputs:** the report's projection section, `fan_real.csv`, `terminal.csv`,
    `sensitivity.csv` and the fan chart. The scalars are `projection_p_goal`,
    `projection_p_goal_se`, `projection_terminal_mean_real` and `projection_annual_cost`.
  - **Notice:** "not a forecast", the notice of 7.2.
  - **Hand-checked:**
    - a deterministic plan (zero volatility) ending at 11,856.50 EUR, to the cent;
    - the log-normal median within four Monte Carlo standard errors;
    - a weighted TER of 0.16 %;
    - cash compounding on its own without rebalancing.
  - **Shared code:** the `projection` kind now shares its plan code with the report
    (`run_plan`, `parse_engine`, `parse_flows`). Its outputs are byte-identical.
- Risk and stress tests in the `portfolio_report` kind (phase 8.3), with an optional
  `[parameters.risk]`: `frequency` (`weekly`/`monthly`), `window`, `confidence`, `covariance`.
  There is also an optional `scenarios` input. Without them, outputs are byte-identical.
  - **Returns:**
    - built from the report's own price files, including dates before the first purchase;
    - the last price per period, converted with the ECB rates of `fx`;
    - foreign cash returns its currency's return;
    - nothing is filled, and a position that lacks the window fails the run and is named.
  - **Weights:** today's, applied to past returns: what this portfolio would have done, not
    the TWR.
  - **What is computed:** volatility contributions, VaR and ES (historical, normal,
    Cornish-Fisher) and stress tests, in the report's risk section.
  - **Undefined methods:** a method that is undefined, such as historical VaR on too few
    returns, is listed with its reason instead of being forced.
  - **New outputs:** `risk_returns.csv`, `risk_contributions.csv`, `var_es.csv` and
    `scenarios.csv`, plus the scalars `volatility_period`, `volatility_annual` and the
    historical VaR and ES.
  - **Notice:** when the prices are price-only, it says that return levels exclude dividends.
  - **Hand-checked:** a 0.70711 % monthly volatility with contributions of 0.58926 % and
    0.11785 %; a USD fund at +25 % in EUR (+10 % in USD); USD cash at +13.64 %; a −30 % shock
    on a fund at 50 % giving −15 %.
- Issuer holdings files as published (phase 8.2a: the reading layer; the iShares and Vanguard
  mapping files follow in 8.2b, from the real downloads).
  - **Country names.** `qrlab.instruments.countries` maps one ISO 3166-1 short name per code,
    plus listed aliases ("Korea (South)", "Taiwan", "Turkey"…), to alpha-2 codes. Matching
    ignores case, accents and spacing. An unknown name raises with its line; it is never
    guessed. The names were checked against `pycountry` 26.2.16, which is not a dependency.
  - **Holdings mappings** gain three keys:
    - `country_format`: `"iso_alpha2"` or `"name"`;
    - `country_values`: the file's own wording mapped to a code or `"unknown"`, such as
      "European Union" or a cash line;
    - `file_format`: `"csv"` or `"xlsx"`, with `sheet` for a workbook.
  - **`parse_holdings_file`** reads CSV and xlsx files alike. Numeric cells are read as numbers.
  - **Overlap matched by name.** Where a fund lists a security without an ISIN, the overlap
    between funds also matches by normalised name (`qrlab.lookthrough.names.name_key`). This
    part is reported on its own (`Overlap.by_name`) and labelled approximate in the report.
    Two ISINs are never matched by name, and cash lines never are.
  - **Issuer maps.** `load_issuer_map` reads a CSV `isin,issuer`; the `portfolio_report` kind
    takes it as an optional `issuers` input, with holdings files. Example: two share classes of
    one company count as one issuer.
- New runtime dependency **openpyxl** (MIT). Reason: Vanguard publishes holdings as Excel
  workbooks. Converting them to CSV by hand would be an unrecorded transformation of a raw
  file, and it can change numbers and dates. It is used only to read xlsx holdings. New dev
  dependency `types-openpyxl`, for mypy.

### Changed

- **Breaking against the M6 code** (never published), **for holdings mappings:**
  `country_format` and `file_format` are now required, with `delimiter` and `encoding` for CSV
  and `sheet` for xlsx. Add `file_format = "csv"` and `country_format = "iso_alpha2"` to keep
  the old behaviour. 1.0.0 is not released yet.
- The report's overlap table has a new column, "Of which by name", and a note.
- Look-through and tracking in the `portfolio_report` kind (phase 7.4b), all optional. Without
  them, the existing configs run with byte-identical outputs.
  - **Holdings:** the groups `holdings` and `holdings_mapping`, keyed by fund ISIN, with
    `[parameters.holdings.<ISIN>]` (`as_of`, `weight_basis`, `sector_taxonomy`).
    `lookthrough_treatment` is required with holdings and refused without them.
  - **Tracking:** the groups `tracking` and `tracking_mapping`, two-column price files with the
    fund's NAV or total return and its index's total return, with
    `[parameters.tracking.<ISIN>] index_hedged_to`.
  - **What it feeds:** the look-through on the last valuation date goes to the report's
    look-through section and to the nine look-through, tracking and stale-holdings checks.
  - **New outputs:** `exposures.csv` and the scalars `lookthrough_funds` and
    `unexplained_weight`.
  - **What is refused:** holdings or tracking for a fund not held, and holdings dated after the
    report.
  - **Hand-checked:** 24.0 / 15.0 / 12.0 / 8.4 % and 0.6 % unexplained for a fund at 60 %, and a
    tracking difference of -0.09 %. The kind's exposures equal `look_through` called directly.
  - **Full example:** `example_portfolio_report_full.toml` now includes look-through and
    tracking, and the app's smoke test runs it. Its USD fund now has its own made-up ISIN,
    `US0000001000`, distinct from a security in the world fund's holdings.
- Several currencies in the `portfolio_report` kind (phase 7.4a). All of it is optional:
  existing configs run unchanged, with byte-identical outputs.
  - **`fx` input:** the ECB `eurofxref-hist` zip. Its provenance comes from the raw store's
    sidecar, checked against the file's SHA-256. With it, amounts and prices are converted with
    the reference rate of their date, through EUR for a non-EUR base. The report lists every
    rate carried forward.
  - **`fx_max_age_days`:** required with `fx` and refused without it.
  - **`[inputs.extra_prices]` and `[inputs.extra_prices_mapping]`:** one more price file per
    currency, under the same key. An ISIN in two price files raises.
  - **New example:** `configs/experiments/example_portfolio_report_full.toml`, with a USD fund,
    USD cash and synthetic rates in the ECB format. A test checks it against a hand calculation
    (15,482 EUR).
- Groups of input files in experiment configs (phase 7.4a). An input may be a table of files
  with free keys, e.g. `[inputs.extra_prices]`. Each file is flattened to `<group>.<key>` and
  hashed and recorded like any other input.
  - **New `ExperimentKind` fields:** `input_groups`, `optional_parameters`, and
    `check_inputs`, a validation hook for rules that tie parameters to the inputs given.
  - **New method:** `RunContext.group`.
  - **Where they show:** `qrlab kinds` and the config templates list the groups and the
    optional parameters.
- Notices that travel with the outputs (phase 7.2). The `projection`, `optimisation`,
  `scenario_analysis` and `backtest` kinds now state what their outputs are not: a forecast, a
  recommendation or a probability of loss. Each notice ends with "Research analytics, not
  investment advice."
  - **Where it appears:** `NOTICE.txt` in the output folder (tagged `descriptive`), a new
    `"notice"` field in `record.json` (`null` for the other kinds), the `qrlab run` output and
    the app's results panel. `RECORD_FORMAT` stays 1: the field is an addition.
  - **In the figure:** the projection fan chart carries a footer, "Scenarios from stated
    assumptions, not a forecast.", through the new `line_figure(note=...)` parameter. Without a
    note, figures are byte-identical to before.
  - **Sensitivity off:** a projection run with `sensitivity = false` says so in its notice.
  - `ExperimentOutput` gains `notice: str | None = None`.
- `qrlab.core.require_periods_per_year` (phase 7.1): a `periods_per_year` that contradicts the
  dates' frequency now raises, with the value to use. For example, 252 on monthly data raises
  with "use 12".
  - **Where it applies:** every annualising metric, `factor_exposures`, the tracking error,
    `summarize_backtest`, and the `risk_report` and `optimisation` kinds.
  - **When it does not:** series whose dates have no recognisable frequency are not checked.

### Changed

- **Breaking against the M6 code** (never published), **for configs:** the returns files of
  four kinds must declare whether they include dividends (phase 7.3).
  - **The new required key:** `returns_price_type` in `backtest`, `optimisation` and
    `risk_report`, and `position_returns_price_type` in `scenario_analysis`. A config without
    it fails validation and names the key.
  - **Values:** `"total_return"` or `"price"`. `"nav"` is refused, because a NAV return
    includes the income of an accumulating fund but not of a distributing one; the message
    says which to declare.
  - **What it does:** the declaration changes no number. With `"price"`, the run's notice says
    that return levels are understated by about the dividend yield. `risk_report` has a notice
    only in that case.
  - **Why required:** a default would be the silent assumption this removes. 1.0.0 is not
    released, so it is not a 2.0 change. The example configs declare `"total_return"`.

### Fixed

- The beta health check passed `periods_per_year=1` whatever the frequency of the returns. Its
  result was unaffected, because only the unused alpha is scaled; it now passes the value that
  matches the dates (regression test).

### Added

- The working paper (phase 6.3d), *What survives? Four reproducible studies of portfolio rules
  under real-time implementation, costs and multiple testing*, in `docs/paper/` and on the
  documentation site.
  - **Numbers come from the records.** `scripts/paper_values.py` generates every number and
    table from the study records, as declared in `docs/paper/values/*.toml`; the text uses MyST
    substitutions only.
  - **Checks.** `--check` regenerates from the records and fails on any difference, and a test
    requires every generated value to be used and every substitution to be defined.
  - **Reproducibility appendix.** Run dates, versions, commits, seeds, configurations tried and
    the exact data files with their hashes.

### Changed

- The four studies were re-run from a clean checkout of commit f8ee46c, with the same data
  files and trial ledgers: all nine runs gave byte-identical outputs. The paper's reproducibility
  appendix now cites these records, and the reports note the re-run.

### Fixed

- Last-digit figures in the study reports, found while generating the paper from the records:
  - **Study 1:** RMW z 1.46, Holm 0.71, mean weight 0.77; CMA z −0.66; momentum at 2× and
    25 bp 0.78.
  - **Study 2:** the HRP CEQ gap is 0.6–0.9 % a year. Sample maximum Sharpe on D1 is below 1/N
    everywhere, but BL maximum Sharpe is as low, so it is not "the lowest".
  - **Study 3:** 87 % of clear predictors are positive after publication, not 86 %.
  - **Study 4:** five shares that end in exactly 5 are now rounded half-up, as everywhere else.

### Changed

- The Windows build no longer runs on every push to `main`, nor on PRs that change only
  `pyproject.toml`. It still runs for every release, on PRs that change the packaging, its
  workflow or `uv.lock`, and by hand. This saves Actions minutes: a run takes 6-7 minutes on
  Windows runners.

### Added

- Release preparation (phase 6.3c):
  - **Licence:** the BSD-3-Clause `LICENSE`; documentation and study reports under CC BY 4.0.
  - **Citation:** `CITATION.cff` and `.zenodo.json`.
  - **Community files:** `CONTRIBUTING.md` and `SECURITY.md`.
  - **Release workflow:** on a version tag, `release.yml` checks the tag against the version,
    builds and tests the sdist, the wheel and the Windows program, drafts a GitHub Release, and
    publishes to TestPyPI (release candidates) or PyPI by trusted publishing, after the owner's
    approval.
  - **Docs deployment:** `docs-pages.yml` publishes the documentation to GitHub Pages on final
    tags.
  - **Release guide:** `docs/project/releasing.md`.
- `scripts/audit_history.py`: scans every file version in the git history for private data
  files, spreadsheets, secrets, IBANs, e-mail addresses and the ISINs of the real portfolio
  (read locally from a git-ignored folder). It reports paths and counts only.
- `scripts/readme_figures.py`: the README figures, drawn from the study records.

- Documentation site (phase 6.3b), built with Sphinx, MyST-Parser and pydata-sphinx-theme:
  - getting started, and guides to experiments, the experiment kinds, the desktop app,
    reproducing the studies and the data sources;
  - one methodology page per risk in the risk register, each with its limits; the register in
    `ARCHITECTURE.md` is corrected where it promised more than the code does;
  - the four studies;
  - the API reference generated from the docstrings;
  - the changelog, the architecture, the roadmap and the design notes.

  A new `docs` job in CI builds it with warnings as errors and runs the guides' examples as
  doctests, without network access.
- `qrlab.data` now exports the Open Source Asset Pricing functions used by study 3:
  `download_osap`, `parse_long_short_returns`, `parse_signal_doc`, `OSAP_FILES` and
  `OSAP_REVISION`.
- New dependency group `docs` (Sphinx, myst-parser, pydata-sphinx-theme). Reason: the
  documentation tool chosen in design note 6.3 (D3); not a runtime dependency.

- The public API is frozen for 1.0 (phase 6.3a):
  - `docs/api/public-api.txt` lists every public name with its signature, and
    `tests/unit/test_public_api.py` fails on any change that is not reflected there;
  - `docs/compatibility.md` states the Semantic Versioning promise, what is and is not public,
    and the deprecation rule.
- `qrlab.experiments.RECORD_FORMAT`: every `record.json` now has `"format": 1`.

- Windows build (phase 6.2), in `packaging/`, built by the new workflow
  `.github/workflows/app-build.yml`:
  - **Contents:** a PyInstaller one-folder build holding `QuantResearchLab.exe` (the app) and
    `qrlab.exe` (the command line), with `build-info.json`, `THIRD_PARTY_NOTICES.txt` and the
    LGPL/GPL texts.
  - **Deliverables:** a per-user Inno Setup installer that needs no administrator rights and
    never touches workspaces or settings, a portable zip, and `SHA256SUMS.txt`, uploaded as
    workflow artifacts.
  - **CI checks:** the six examples run from source and from the frozen `qrlab.exe` must give
    byte-identical outputs. The frozen app's self-test must pass, both from the build folder
    and after a silent install. Uninstalling must remove the program and keep the workspace.
- `QuantResearchLab.exe --self-test WORKSPACE` (`qrlab_app.selftest`): runs every config of a
  workspace through the real window, without showing it. It exits with 0 only if all runs
  succeed; an empty workspace fails.
- New dependency group `build` (`pyinstaller` 6.22). Reason: the roadmap's packaging tool. It
  is GPL-2.0 with the bootloader exception, and it is not a runtime dependency.

- The app in Italian and English (phase 6.1c):
  - every app string, error message, sample tag and run status is in both languages;
  - numbers and dates on screen follow the language (`0,0317`, `1.234.570`, `12/11/2026`);
    missing values show as `—`, and the files on disk never change;
  - the runner's messages and all identifiers (kinds, files, tables, columns, scalars) stay as
    recorded.
- The app's Settings screen: language (applied at once by rebuilding the window, never during a
  run), recent workspaces, version information and where the settings file is. Settings live in
  an INI file (`%APPDATA%/qrlab/qrlab-app.ini` on Windows), not in the registry.
- Recent workspaces on the Home screen (at most 8; missing folders are marked and cannot be
  opened). The window title shows the open workspace, and the window size is remembered.
- `reporting.formatting.format_significant`: significant figures with the language's
  separators, half-up on the decimal value, scientific notation outside `[1e-4, 1e12)`.

- Experiment kinds for the app's Risk, Scenarios and Optimiser screens (phase 6.1b), thin
  adapters over tested library functions, each with a synthetic example config:
  - `risk_report`: covariance (sample, EWMA, Ledoit-Wolf), contributions to volatility and to
    historical and normal ES, VaR/ES by four methods (Cornish-Fisher left empty with its
    reason when not a quantile), and a VaR backtest with Kupiec and Christoffersen tests;
  - `scenario_analysis`: phase 3.2 stress tests from a holdings CSV, with optional position
    returns, factors, betas and FX;
  - `optimisation`: 1/N, minimum variance, mean-variance, maximum Sharpe, risk parity,
    maximum diversification and HRP, in sample, with bounds.
- Optional inputs for experiment kinds (`ExperimentKind.optional_inputs`); the CLI and config
  templates list them.
- The app's Risk, Scenarios and Optimiser screens.
- Desktop app `qrlab_app` (phase 6.1a, PySide6), started with `qrlab-app`:
  - Home (open or create a workspace), Portfolio, Projections, Backtests & studies, Data and
    History screens;
  - a TOML editor with Validate and Run;
  - runs in a worker thread, one at a time, with confirmation before outputs are replaced;
  - results with their sample tags, scalars and figures;
  - the report and folder open in the system browser.

  There is no financial logic in the app: a test enforces that it imports only
  `qrlab.experiments` and `qrlab.reporting`. Qt-free view-models are unit-tested; an off-screen
  smoke test runs an experiment end to end.
- `experiments.workspace`: `create_workspace`, `list_configs` (with validation status),
  `list_runs`, `list_raw_files` (provenance and age) and `config_template`.
- Optional extra `app` (`PySide6-Essentials`, also in the dev group). Reason: the roadmap's GUI
  toolkit; "Essentials" avoids the large add-ons such as QtWebEngine.

### Changed

- The README is rewritten for the public release: status, features, the four studies with two
  figures, install, quality, data and privacy, citation and licence. Its links are absolute,
  so they also work on PyPI.
- `pyproject.toml` declares the licence (PEP 639), keywords, classifiers and project URLs, and
  no longer blocks uploads.
- The Windows build is reusable (`workflow_call`): release tags now build it through
  `release.yml`.
- **Breaking:** `qrlab.stats.FactorModel` is renamed to `qrlab.stats.FactorSet`, so it is no
  longer confused with the factor risk model `qrlab.risk.FactorModel`. It is the only rename
  from the review of the 341 public names before the API freeze.
- Run records gain `code.frozen`. In a frozen program the commit comes from the bundled
  `build-info.json`, with the build time in `code.built`, and `git` is never started. A missing
  or incomplete file refuses the run before anything is written.
- CI installs the Qt system libraries on Linux for the off-screen app tests.
- The app no longer loses unsaved edits: changing config, creating or duplicating one, opening
  another workspace, changing language or closing the window first asks *Save / Discard /
  Cancel*. Closing the window during a run is refused, because runs cannot be cancelled.
- App editor: monospace font without line wrapping; `Ctrl+S` saves and `F5` refreshes the
  screen.

## [0.4.0] - 2026-11-12

Milestone M5 (Research): phases 5.1 to 5.3. There are four reproducible studies with written
reports in `docs/studies/`, each run on real data through the experiment runner:

- volatility-managed factors;
- 1/N against optimised portfolios;
- the factor zoo;
- rebalancing for a EUR ETF investor.

### Added

- Study 4 report, `docs/studies/04-rebalancing.md`, and its two configs in `configs/studies/`
  (60/40 and 80/20), run on Ken French and ECB data of 2026-11-12, October 2004 to September
  2026:
  - monthly rebalancing ends with about €14k less after tax than annual over 20 years (worse in
    99.9 % of paths);
  - buy-and-hold ends richer in 84 % of paths, but drifts to about 86 % equity with more
    volatility and deeper drawdowns;
  - a 5-point band trades far less than quarterly but tracks the target like annual
    rebalancing, so H1 is not supported.
- Study 4 (phase 5.3), rebalancing rules for a EUR ETF investor after costs, Italian tax and
  currency:
  - `qrlab.studies.rebalancing`:
    - world equity converted to EUR at ECB month-end rates;
    - a rolled 7-year AAA zero-coupon bond built from continuously compounded ECB spot rates;
    - seven policies (buy-and-hold, three calendars, three bands) run through the backtest
      engine;
    - after-tax wealth with liquidation tax, and path metrics;
    - stationary-bootstrap paths shared by all policies, paired comparisons and hypothesis
      shares;
    - an HTML report;
  - experiment kind `study_rebalancing`, tested end to end on synthetic files.
- `data.ecb`: AAA euro-area spot rates at 6 and 7 years (`yc_aaa_spot_6y`, `yc_aaa_spot_7y`)
  and `parse_yield_curve`.
- `backtest.BacktestResult.final_basis`: net-ledger cost basis per asset at the end.

- Study 3 report, `docs/studies/03-factor-zoo.md`, and its two configs in `configs/studies/`
  ("clear" and "clear and likely" predictors), run on OSAP release 2026.10:
  - in their original samples, 92.5 % of "clear" predictors pass a single test, 63 % pass
    t > 3 and 52 % pass Holm;
  - returns are 35 % lower after the sample and 58 % lower after publication;
  - the post-publication composite is still positive (0.68 % per month, t = 6.0).
- `studies.factor_zoo.gap_shares`; the factor-zoo kind excludes and lists predictors with more
  than 1 % missing months (approved deviation).
- Study 3 (phase 5.3), the factor zoo (Harvey, Liu and Zhu 2016; McLean and Pontiff 2016) on
  Open Source Asset Pricing data:
  - `qrlab.studies.factor_zoo`:
    - phases of each predictor (original sample, post-sample, post-publication);
    - per-predictor Newey-West tests and counts under single-test, t > 3, Holm, BH and BY
      rules;
    - the McLean-Pontiff decay regression;
    - equal-weighted composites by phase;
    - an HTML report;
  - experiment kind `study_factor_zoo`, tested end to end on synthetic files.
- `data.open_asset_pricing`: pinned downloads into the raw store and strict parsers for the
  predictor long-short returns (Parquet) and `SignalDoc.csv`. The terms (CC BY 4.0) are
  recorded in the data-source table.
- `stats.panel`: fixed-effects OLS with cluster-robust errors and linear contrasts,
  cross-checked against statsmodels with dummies.
- Optional extra `parquet` (`pyarrow`), also in the dev group. Reason: OSAP publishes returns
  only as Parquet.

- Study 2 report, `docs/studies/02-one-over-n.md`, and its two configs in `configs/studies/`
  (main run and paper period), run on the Ken French data of 2026-11-12:
  - no optimised strategy has a significantly higher net Sharpe ratio than 1/N after Holm
    (H1 supported);
  - shrinkage and Black-Litterman do not significantly improve on sample estimates (H2 not
    supported).
- `data.ken_french.AVERAGE_MARKET_CAP`: the 25 size/BM file names its size section
  "Average Market Cap".

- Study 2 (phase 5.3), 1/N against optimised portfolios (DeMiguel, Garlappi and Uppal 2009),
  extended with Ledoit-Wolf shrinkage, risk parity, HRP and Black-Litterman:
  - `qrlab.studies.one_over_n`:
    - rolling-window targets for eight long-only strategies;
    - execution through the backtest engine on daily returns, one trading day after each
      month-end decision;
    - net excess returns, Sharpe ratio, CEQ, turnover and drawdown;
    - Ledoit-Wolf HAC and Jobson-Korkie-Memmel tests against 1/N, with bootstrap intervals of
      the Sharpe and CEQ differences;
    - Holm and BH corrections, the deflated Sharpe ratio and an HTML report;
  - experiment kind `study_one_over_n` (tested end to end on synthetic files).
- `optimization.maximum_sharpe`: the long-only maximum Sharpe ratio (Cornuejols-Tutuncu change
  of variables).
- `data.ken_french`:
  - the 10 industry and 25 size and book-to-market portfolio files, daily and monthly;
  - sections selected by their exact title;
  - `parse_ken_french_table` for the number of firms and the average firm size.
- Study 1 report, `docs/studies/01-volatility-managed.md`, and its three configs in
  `configs/studies/` (main run, paper sample, demeaned variance), run on the Ken French data of
  2026-11-12:
  - in sample, Mkt-RF, RMW and Mom have significant positive alphas after Holm;
  - in real time and after costs, only momentum with a 2x or 5x leverage cap has a
    significantly higher net Sharpe ratio;
  - SMB and CMA become significantly worse at 25 bp.
- `qrlab.studies` (phase 5.3) with study 1, volatility-managed factors (Moreira and Muir 2017
  against Cederburg et al. 2020):
  - monthly realised variance from daily returns, the lagged inverse-variance signal (shifted
    by calendar months), full-sample and real-time scales, leverage caps and turnover costs;
  - the in-sample spanning regression with Newey-West errors and the real-time comparison of
    net Sharpe ratios (Ledoit-Wolf HAC test, stationary-bootstrap interval);
  - Holm and Benjamini-Hochberg corrections across factors, and the deflated Sharpe ratio of
    the best variant with the number of trials taken from the trial ledger;
  - an HTML report that keeps in-sample and out-of-sample results apart.
- Experiment kind `study_volatility_managed`, which runs study 1 on the six Ken French factor
  files (tested end to end on synthetic files), and `experiments.configurations_tried`.
- `qrlab.experiments` and the `qrlab` CLI (phase 5.2):
  - TOML experiment configs, with strict keys and hashed inputs;
  - a `record.json` per run (config, inputs, outputs with sample tags, code version,
    status);
  - a trial ledger that counts the distinct configurations tried;
  - the commands `qrlab run`, `validate` and `kinds`.
- Experiment kinds `portfolio_report`, `backtest` and `projection`, with example configs in
  `configs/experiments/` and synthetic inputs in `examples/data/`.
- `stats.multiple_testing` (phase 5.1): Holm, Benjamini-Hochberg and Benjamini-Yekutieli
  corrections, cross-checked against statsmodels.
- `metrics.sharpe_inference` (phase 5.1):
  - probabilistic and deflated Sharpe ratios;
  - Jobson-Korkie-Memmel and Ledoit-Wolf HAC tests of Sharpe-ratio differences;
  - a stationary-bootstrap interval for the difference.

### Fixed

- `data.open_asset_pricing.parse_signal_doc` refused the real release 2026.10: it has a "Drop"
  category, "indirect" predictability and missing signs for non-predictors. Only predictors
  are strict now. Regression test added.
- `optimization.maximum_sharpe` accepted only a solver success. SLSQP can stop at the optimum
  with a line-search status: this happened in 2 of about 4,000 real Black-Litterman inputs.
  The function now also accepts a feasible point that meets the KKT conditions of the convex
  problem, which makes it the global optimum. Regression tests added.
- The 25 size/BM portfolio file was read with the wrong size-section title; the strict parser
  refused it, and no data was misread. Regression test added.

## [0.3.0] - 2026-11-12

Milestones M3 (Risk & Planning) and M4 (Construction & Backtest): phases 3.1 to 4.4.

### Added

- `qrlab.risk` (phase 3.1):
  - covariance estimators: sample, EWMA (explicit decay and demeaning) and Ledoit-Wolf
    shrinkage, each checked to be positive semi-definite;
  - risk contributions to volatility, historical ES and normal ES, which sum to the totals;
  - Meucci's effective number of bets;
  - a factor risk model with factor and specific contributions;
  - Cornish-Fisher VaR and ES (refused when the expansion is not a quantile);
  - filtered historical simulation with an EWMA filter;
  - VaR forecasts that use only earlier data, with Kupiec and Christoffersen backtests.
- Check `diversification.effective_bets` (37 checks in total).
- `qrlab.scenarios` (phase 3.2):
  - historical replays: direct from a position's own history, by factor proxy compounded
    period by period, or reported as not covered;
  - an explicit currency effect;
  - hypothetical shocks to factors, positions and currencies;
  - scenario files in TOML (`configs/scenarios/example.toml`, example definitions).
- `qrlab.attribution` (phase 4.4):
  - Brinson-Fachler by segment (allocation, selection, interaction), linked over periods
    with Carino or reported with its residual;
  - factor attribution, with alpha and its standard error;
  - one-period currency attribution (local, currency, cross).
  - Every method adds up exactly to the active return.
- `examples/attribution_example.py`.
- `qrlab.backtest` (phase 4.3):
  - strategies see only the history up to their decision date, and an execution lag of
    at least 1 is required;
  - precomputed targets use the same lag;
  - weights drift between trades, and the 4.2 policies (or `TradeOnSignal`) decide the
    trades;
  - costs and capital-gains tax hit the net ledger, with the gross ledger alongside;
  - `summarize_backtest` reports gross and net statistics side by side.
- `examples/backtest_strategies.py`: trend and momentum strategies on synthetic data, gross
  against net.
- `qrlab.optimization` (phase 4.2):
  - explicit constraints (long-only, bounds, groups, turnover), with a feasibility check
    and a post-solve check of every constraint;
  - methods: 1/N, minimum variance, mean-variance and the efficient frontier, risk
    budgeting and ERC, maximum diversification, hierarchical risk parity, and
    Black-Litterman;
  - calendar and threshold rebalancing policies, and trade costs.
- `examples/portfolio_construction.py`: methods compared out of sample on walk-forward
  splits.
- `qrlab.validation` (phase 4.1): walk-forward splits, expanding and rolling, with
  purging of overlapping labels and an embargo. Every split checks that each training label
  ends before the first test time. A property test covers 500 random configurations.
- `qrlab.simulation` (phase 3.3):
  - Monte Carlo engines: normal and Student-t on log returns, and a block bootstrap of
    history; an explicit Generator and cell limit are required;
  - plans with contributions and net withdrawals (fixed or indexed), explicit timing,
    costs, inflation, capital-gains and wealth taxes on an average cost basis, rebalancing
    and depletion;
  - outcomes: fan charts, terminal percentiles (real, nominal, after tax), goal and
    depletion probabilities with Monte Carlo errors, sequence-of-returns risk, and a
    sensitivity table on common random numbers.
- Report section "Projection" with a fan chart, and `examples/projection_plan.py`.
- Report section "Risk and stress tests": volatility contributions, VaR and ES by method,
  and scenario results with coverage and the dates used (`RiskSummary`).
- `examples/risk_models.py`, with an integration test.
- Dev dependency `scikit-learn`, used only in tests to cross-check Ledoit-Wolf.

### Changed

- Layering: `risk` may import `core`, `stats` and `metrics`; `checks` and `reporting` may
  import `risk`. `scenarios` may import `core`, `data`, `instruments`, `metrics`, `risk`
  and `portfolio`; `reporting` may import `scenarios`.
- `build_portfolio_report` requires a `risk` argument (a `RiskSummary` or `None`) and a
  `projection` argument (a `ProjectionResult` or `None`).
- Layering: `simulation` may import `core`, `stats` and `metrics`; `reporting` may import
  `simulation`. `optimization` may import `core`, `stats`, `metrics` and `risk`.
  `backtest` may also import `optimization` and `simulation`. `attribution` may import
  `core`, `stats` and `metrics`.

## [0.2.0] - 2026-11-11

Milestones M1 (Analytics core) and M2 (Portfolio X-ray): phases 1.1 to 2.5.

### Added

- `qrlab.core` (phase 1.1):
  - `errors`: exception hierarchy (`QrlabError`, `ValidationError`, `AlignmentError`,
    `CurrencyError`, `CurrencyMismatchError`).
  - `series`: validation of time-indexed series and frames with an explicit `NanPolicy`;
    unsorted or duplicated indexes raise; `require_same_index` refuses silent alignment.
  - `calendar`: `Frequency`, a reference table of conventional periods per year (never a
    default), diagnostic `infer_frequency`, Gregorian Easter and the TARGET2 calendar.
  - `returns`: `ReturnKind`, prices to returns, simple/log conversion, excess returns,
    compounding, wealth index and aggregation with required `min_periods` and per-bucket counts.
  - `money`: `Currency`, exact `Decimal`-based `Money`, dated `FxRate` and explicit `convert`.
- `qrlab.data` (phase 1.2):
  - `store`, `provenance`, `fetch`: append-only raw store with SHA-256-verified vintages and
    JSON provenance; HTTPS-only fetcher; `Dataset` with unit, frequency, currency and
    point-in-time availability.
  - `ken_french`: FF3, FF5 and momentum factors (monthly, annual, daily), strict parser.
  - `ecb`: euro reference FX rates (with a no-forward-fill bridge to `FxRate`), €STR and
    euro-area HICP from the ECB Data Portal.
  - `user_csv`: user price files read through explicit TOML mappings
    (`configs/csv_mappings/example_prices.toml`).
- `qrlab.instruments` (phase 1.3):
  - `identifiers`: `Isin` with ISO 6166 check digits; ISO 3166-1 alpha-2 country codes.
  - `master`: `Instrument` master data (TER as a bounded fraction, fund-only fields) and
    `master_data_issues` for missing, stale, future and duplicated records.
  - `holdings`: `HoldingsSnapshot`, `holdings_issues` (weight gaps, duplicates, unknown shares,
    staleness) and the explicit `normalised_weights`.
  - `io`: TOML master data and issuer holdings CSVs through a declared mapping
    (`configs/instruments/example.toml`, `configs/csv_mappings/example_holdings.toml`).
- `qrlab.metrics` (phase 1.4):
  - `performance`: arithmetic and geometric annualised return, volatility, Sharpe ratio with
    Lo (2002) or Mertens (2002) standard errors, Sortino, downside deviation, hit rate,
    gain/loss ratio.
  - `drawdown`: drawdown series and episodes from initial wealth, maximum drawdown, Ulcer
    index, Calmar ratio.
  - `moments`: bias-corrected skewness and excess kurtosis.
  - `risk`: historical (Acerbi-Tasche ES) and normal VaR and ES, as positive one-period losses.
  - `relative`: tracking error, information ratio, CAPM regression with OLS standard errors,
    up/down capture, active share.
  - `UndefinedMetricError` instead of silent NaN or infinity.
- `qrlab.portfolio` (phase 2.1):
  - `transactions` and `ledger`: validated transactions per kind; replay into positions and
    cash per account and currency with average cost including charges (Italian "costo medio
    ponderato"); realised gains, income, costs (including FX conversion spreads), external
    flows; impossible states raise.
  - `valuation`: valuation in the base currency with explicit staleness limits for prices
    and ECB FX rates (`EcbConverter`); total-return prices refused.
  - `performance`: TWR with explicit flow timing, MWR (XIRR) with every root reported, exact
    P&L decomposition with the cash FX effect, money contribution by position, currency
    effect.
  - `broker_import`: broker exports through explicit TOML mappings
    (`configs/csv_mappings/example_broker.toml`).
- `qrlab.reporting` v1 (phase 2.3): Italian/English formatting and labels, tables,
  deterministic PNG figures, self-contained HTML rendering, and `build_portfolio_report`
  (summary with TWR and MWR kept apart, positions, cash, P&L breakdown, income and costs,
  charts, data sources and assumptions, visible warnings, "not investment advice").
- `examples/portfolio_report.py` (writes to the git-ignored `results/`), with health checks.
- `qrlab.checks` (phase 2.4): a health-check engine and 27 checks:
  - checks by category: concentration, diversification, risk, costs, ETF quality,
    currency, drift and data quality;
  - each check has a fixed direction, configurable warning and critical thresholds with
    strict comparisons, and findings that carry the numbers;
  - a missing input makes a check not applicable, with the reason; it never passes;
  - the config must list every check (`configs/checks/example.toml`, example values,
    not recommendations).
- `instruments.Instrument.fund_size` (TOML key required, `"unknown"` allowed) and
  `portfolio.TradeCharge` / `LedgerHistory.trade_charges` for the cost checks.
- `qrlab.lookthrough` (phase 2.5):
  - exposures through fund holdings by country, sector, currency (after hedging and
    underlying), security and issuer;
  - explicit buckets for unknown values, weight the holdings do not explain, funds without
    holdings, and cash;
  - pairwise fund overlap and duplicated exposure;
  - tracking difference (annualised only over a year or more, complete calendar years),
    tracking error, and TD + TER;
  - `LookThroughInputs` for checks and reports.
- Nine checks through holdings and tracking series (36 in total): country, sector and
  issuer concentration, fund overlap, duplicated exposure, tracking difference, tracking
  error, costs beyond the TER, stale holdings.
- Report section "Look-through" with holdings dates, exposures, overlap and tracking.
- Report section "Health checks" / "Controlli di salute", with names and explanations of
  every check in Italian and English (`reporting.check_labels`).
- `qrlab.stats` (phase 2.2): `ols` with classical, White and Newey-West standard errors
  (statsmodels, cross-checked with an independent implementation), `rolling_ols` without
  look-ahead, `factor_exposures` (CAPM, FF3, FF5, momentum), `stationary_bootstrap`.
- `core.returns.convert_return_currency` and the Developed/Europe Ken French factor files.
- `examples/factor_exposures.py`, with an integration test.
- `examples/portfolio_toy.py`: the hand-reconciled toy portfolio end to end, with an
  integration test.
- `data.user_csv.parse_decimal` for exact money and quantities.
- `examples/m1_analytics_core.py`: end-to-end M1 example on synthetic data, with an
  integration test.
- Dev dependency `scipy-stubs`.
- `data.user_csv.parse_number`, shared by the CSV readers.
- Design notes `docs/design/1.1-core.md`, `1.2-data.md` and `1.3-instruments.md`;
  `docs/IDEAS.md` for out-of-scope ideas.
- Dev dependency `pandas-stubs`, so mypy strict type-checks pandas code.

### Changed

- Roadmap: FRED dropped (its terms prohibit storing or caching data); ECB Data Portal used for
  rates and inflation. Broker transaction import moved from 1.2 to 2.1.
- Layering: `instruments` may import `data` (documented exception); `portfolio` may import
  `core`, `data`, `instruments` and `metrics`.
- Test helpers live in `tests/support` (pytest `pythonpath` and mypy path include `tests/`).
- CSV mappings accept a thousands separator equal to the delimiter (quoted numbers).
- pytest uses `--import-mode=importlib`, so test files in different folders may share names.
- `build_portfolio_report` requires `checks` (a `CheckResult` or `None`) and `lookthrough`
  (a `LookThroughInputs` or `None`).
- `CheckContext` requires a `lookthrough` input (`None` makes those checks not applicable).
- Layering: `lookthrough` may import `core`, `data`, `instruments`, `metrics` and
  `portfolio`; `checks` may also import `lookthrough`; `reporting` may import `checks` and
  `lookthrough`.

## [0.1.0] - 2026-11-10

### Added

- Project skeleton with `src/` layout and the `qrlab` package: documented stubs for `core`,
  `data`, `stats`, `metrics`, `validation`, `backtest` and `reporting`.
- Layering test (`tests/unit/test_architecture.py`) enforcing downward-only dependencies.
- Package and installation smoke tests; seeded `rng` fixture for deterministic tests.
- Tooling: uv with `uv.lock`, Ruff (lint and format), mypy (strict), pytest with warnings as
  errors and coverage; LF line endings enforced by `.gitattributes`.
- `.gitignore` that excludes everything under `data/` except its README.
- GitHub Actions CI on Linux and Windows for Python 3.11 and 3.13.
- Project documentation: `CLAUDE.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`.

[Unreleased]: https://github.com/alessandroszn/quant-research-lab/compare/v1.4.0...HEAD
[1.4.0]: https://github.com/alessandroszn/quant-research-lab/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/alessandroszn/quant-research-lab/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/alessandroszn/quant-research-lab/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/alessandroszn/quant-research-lab/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/alessandroszn/quant-research-lab/compare/v1.0.0rc1...v1.0.0
[1.0.0rc1]: https://github.com/alessandroszn/quant-research-lab/compare/v0.4.0...v1.0.0rc1
[0.4.0]: https://github.com/alessandroszn/quant-research-lab/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/alessandroszn/quant-research-lab/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/alessandroszn/quant-research-lab/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/alessandroszn/quant-research-lab/releases/tag/v0.1.0

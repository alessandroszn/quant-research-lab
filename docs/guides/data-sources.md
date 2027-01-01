# Data sources and their terms

Quant Research Lab reads public data and your own files. Its rules for data:

- **Raw files are never modified.** Every download is stored byte for byte with its provenance:
  source, dataset, URL, download time, SHA-256, size and terms of use.
- **Parsers are strict.** They never guess formats: dates, separators, units and currencies
  are declared.
- **Downloading and parsing are separate.** Downloading is an explicit step; runs and parsers
  never use the network.
- **Terms are checked first.** The terms of use of a source are checked and recorded before it
  is added. The decisions are below.

## Public sources

| Source | Data | Terms (as recorded with every download) |
|---|---|---|
| Kenneth R. French Data Library | Fama-French factors, momentum, portfolios, international factors (developed, Europe, from phase 14.1 emerging markets and, from step 22.1, Japan, Asia-Pacific, North America and the developed markets without the US), the markets of single countries (22.1) | Copyright Eugene F. Fama and Kenneth R. French; no licence published. Used locally for research with citation; raw files are not redistributed. |
| European Central Bank (ECB Data Portal) | Euro reference FX rates, €STR, EONIA (from 1999, for the cash history before €STR; phase 14.1), euro-area HICP, AAA government yield curve (spot rates at 1 to 30 years), the Eurosystem's monetary gold in euros and in fine ounces (`eurosystem_gold_value`, `eurosystem_gold_ounces`, dataflow RA6), December 1999 to February 2023 (22.3) | Free reuse if reproduced accurately, with the ECB cited as source. |
| Deutsche Bundesbank (time-series API) | Term structure of listed Federal securities: monthly zero-coupon rates (Svensson, continuously compounded) at 1 to 30 years, from September 1972 (1 to 10 years) or later (phase 14.1b) | May be saved, forwarded and reproduced for personal or professional use, unaltered, with "Source: Deutsche Bundesbank"; the free reuse of statistics does not cover third-party data. The term structure is the Bundesbank's own estimate. |
| Federal Reserve Board | Daily zero-coupon curve of US Treasuries (`feds200628`; Gürkaynak, Sack and Wright), from June 1961 (step 22.2), and of TIPS (`feds200805`; Gürkaynak, Sack and Wright), real rates from January 1999 (22.2b) | Public domain unless stated otherwise; cite the Board. A staff research product, not an official statistical release: it can be revised without notice. |
| Bank of England, yield curves | Monthly nominal zero-coupon curve of UK government bonds (`glcnominalmonthedata`), from January 1970 (22.2) | Personal use or internal non-commercial use; storing it electronically is allowed. Raw files are not redistributed. |
| Bank of England, real yield curve | Monthly zero-coupon curve of UK inflation-linked gilts (`glcrealmonthedata`) (22.16) | As the nominal curve. |
| Bank of England, database | SONIA, daily from January 1997 (22.2) | UK Open Government Licence v3.0, with the statement "SONIA data licensed under the Open Government Licence v3.0 and copyright the Governor and Company of the Bank of England". |
| Swiss National Bank (data portal) | Month-end zero-coupon rates of Confederation bonds (`confederation_spot_rates`), from January 1988 (22.2); gold reserves in dollars and fine ounces (`snbimfra_gold`, cube `snbimfra`), from June 1999 (22.3) | May be saved, transmitted and used for non-commercial purposes, with reference to the source. |
| National Bank of Belgium (NBB.Stat, SDMX API) | Daily reference rates of OLOs at fixed residual terms of 1 to 30 years (`nbb_olo_curve`, dataflow `BE2:DF_IROLOBE2`, type F), from December 1993 (22.4) | May be freely reused for non-commercial purposes, citing "National Bank of Belgium (NBB.Stat)"; integrity and accuracy kept. The blocks built from it are marked as our own calculation. |
| Ministry of Finance Japan | Daily constant-maturity yields of coupon JGBs at 1 to 40 years (`jgbcme_all`, the history, and `jgbcme`, the current month), from September 1974 (22.4) | Public Data License 1.0 (5 July 2024), commercial use included: cite "Source: Ministry of Finance Japan, Interest Rate" with the licence, and say that derived series were created by editing it. |
| Banco de España | Daily weighted average yields of Spanish State bonds by residual maturity (table TI_1_3, `bde_ti_1_3`), each term starting between 1987 and 1993 (22.4); stored and read, not yet a block | May be reused, also automatically, without altering it and without implying endorsement; cite "Source: Banco de España website (www.bde.es)", and our own series "Source: own elaboration based on data from the Banco de España website". |
| U.S. Bureau of Labor Statistics (public API v1) | CPI-U, all items, US city average, not seasonally adjusted (`CUUR0000SA0`), monthly from January 1921; one request and one raw file per decade, by POST (22.2b) | Public domain. Cite BLS with the date of access, and show the sentence "BLS.gov cannot vouch for the data or analyses derived from these data after the data have been retrieved from BLS.gov." Every run that uses it does. |
| Office for National Statistics | UK CPI, all items, 2015 = 100 (`D7BT`), monthly from January 1988 (22.2b), and RPI, all items, January 1987 = 100 (`CHAW`) (22.16) | Open Government Licence v3.0, with the line "Contains public sector information licensed under the Open Government Licence v3.0. Source: Office for National Statistics". |
| Bank for International Settlements (BIS), bulk downloads | Month-end exchange rates against the dollar (`WS_XRU`), used from June 1974; policy rates, daily (`WS_CBPOL`), for cash in Canadian and Australian dollars and Swedish and Norwegian kronor; long series of consumer prices (`WS_LONG_CPI`) (22.16) | Download and redistribution allowed for non-commercial purposes, with the BIS cited as source. |
| Eurostat | Harmonised consumer prices by country (`prc_hicp_minr`), all items, from 1996: Italy, Germany, France, Spain (22.16) | Reuse authorised (CC BY 4.0) if the source is acknowledged. |
| US Department of the Treasury | High Quality Market corporate bond curve, end-of-month spot rates, nine files of five years (`hqm_end_of_month_…`), from January 1984 (22.16) | No condition stated on the data pages or in the site's policies; the supplier of the bond prices is not named. Used for private research; the curve is not republished. |
| Swiss National Bank, SARON | The overnight rate of the franc (`saron`, cube `zirepo`), daily from June 1999 (22.16) | The SNB's terms above. SIX, which owns SARON, asks no licence for values at least one business day old. |
| Bank of Japan (Time-Series Data Search) | The uncollateralised overnight call rate (`boj_call_rate`), daily from January 1998 (22.16) | May be copied for non-commercial purposes, with the source credited; no excessive requests. |
| Bank of Canada (Valet API) | CORRA, the overnight rate of the Canadian dollar (`corra`), from 12 June 2020, when the Bank took it over (22.16) | May be used, copied and distributed free of charge, naming the source. |
| Bank for International Settlements (BIS), the economy page | House prices (`WS_SPP`), commercial property prices (`WS_CPP`, one declared series for each of 19 areas), effective exchange rates (`WS_EER`), credit (`WS_TC`) and debt service (`WS_DSR`) by country (22.22) | The BIS's terms above. |
| European Central Bank, indicators of stress | The composite indicators of systemic stress of markets and of government bonds (`ciss`), daily (22.22) | The ECB's terms above. |
| World Bank, Commodity Price Data (*The Pink Sheet*) | Monthly indices of commodity prices in dollars (`pink_sheet`), from January 1960 (22.22) | CC BY 4.0, except data marked as belonging to others. The app reads only the World Bank's own indices. |
| Federal Reserve Board, excess bond premium | The spread of US companies' bonds and the part expected defaults do not explain (`ebp`; Gilchrist and Zakrajšek), monthly from January 1973 (22.22) | The Board's terms above. |
| Global Factor Data (Jensen, Kelly and Pedersen) | Monthly returns of the market and of 13 themes of factors, capped value weights, in 14 countries and areas (`jkp_…_market`, `jkp_…_themes`) (22.22) | CC BY-NC 4.0: not for commercial use; cite Jensen, Kelly and Pedersen (2023), *Journal of Finance*. Raw files are not redistributed. |
| Jordà-Schularick-Taylor Macrohistory Database, release 6 (July 2022) | Annual equity, government bond and bill returns and CPI of 18 countries, 1870 to 2020 (phase 14.1c); downloaded by hand from macrohistory.net and imported on the Data screen as `JSTdatasetR6` | CC BY-NC-SA 4.0: non-commercial use; cite Jordà, Schularick and Taylor (2017) and, for rates of return, Jordà, Knoll, Kuvshinov, Schularick and Taylor (2019); share only under the same licence; commercial data providers may not integrate or resell it. |
| Open Source Asset Pricing (Chen and Zimmermann) | Long-short returns of published predictors and their documentation, release 2026.10 at a pinned revision | CC BY 4.0. Cite Chen and Zimmermann (2022), *Critical Finance Review*. Raw files are not redistributed. |
| Unicode CLDR 49.0.0 (npm `cldr-localenames-full`, `main/it/territories.json`) | Italian country names, for `country_format = "name_it"` (phase 11.5) | Unicode License v3: use, copy and distribution allowed with the copyright and permission notice, which ships as `src/qrlab/instruments/CLDR-LICENSE.txt`. The file was read once to generate the table; it is not downloaded at run time. |

The terms were checked on 2026-11-10 (Kenneth R. French, ECB), 2026-11-12 (Open Source
Asset Pricing) and 2026-11-17 (Unicode CLDR, Deutsche Bundesbank, JST), 2026-12-16
(Federal Reserve Board, Bank of England, Swiss National Bank), 2026-12-17 (Bureau of Labor
Statistics, Office for National Statistics), 2026-12-18 (the Swiss National Bank and the ECB
again, for gold), 2026-12-19 (National Bank of Belgium, Ministry of Finance Japan, Banco de España;
the Bank of Italy, the Italian Treasury and the Belgian Debt Agency, below), 2026-12-22 (US
Treasury, SARON, Bank of Japan, Bank of Canada), 2026-12-31 (World Bank, Global Factor Data and
the Federal Reserve Board's excess bond premium), and the sources of files downloaded
by hand on 2026-11-15 and 2026-11-22, and the issuers' again on 2026-12-23 (below). Terms change: check them again before
relying on a source for something new.

**Automated downloads.** `qrlab fetch` (phase 14.1) downloads into the raw store, with
provenance, only the datasets of the sources above whose terms allow it for local research:
the Kenneth R. French Data Library, the central banks (the ECB, the Deutsche Bundesbank, the
Federal Reserve Board, the Bank of England and the Swiss National Bank), from 22.2b the US
Bureau of Labor Statistics and the UK Office for National Statistics, from 22.4 the National
Bank of Belgium, Japan's Ministry of Finance and the Banco de España, and from 22.16 the BIS,
Eurostat, the US Treasury, the Bank of Japan and the Bank of Canada, and from 22.22 the World
Bank and Global Factor Data. `qrlab fetch --list`
names them. Everything
else, your issuers' files above all, is downloaded by hand and imported on the Data screen.

**A file downloaded mid-month.** The ECB's curves and exchange rates are daily, so a file can end
inside a month. That month is left out until at most one TARGET2 business day is missing at its
end. The run's notice names it when it is the reason the window stops.

**When a download fails.** `qrlab fetch` and the app's downloads try each file up to three
times, but only after a failure that another attempt may cure:

- the busy-server answers HTTP 429, 502, 503 and 504;
- a timeout (60 s per attempt);
- a dropped or truncated connection.

They wait 2 s and then 4 s, or the server's `Retry-After` up to 30 s
(`qrlab.data.fetch.RetryingFetcher`, design note 18.3). Any other failure stops at once: a
refused or missing file, HTTP 500, or no network. `qrlab fetch` prints each retry, and the
final error lists every attempt. Only the bytes of an attempt that succeeded are stored, with
its provenance, so a failed attempt leaves nothing behind.

**More equity markets and dollar cash** (step 22.1). Twenty-eight blocks from the Ken French Data
Library, in US dollars:

- four regions, from July 1990;
- eight countries, from 1975 (Canada 1977): Italy, Germany, France, Spain, Switzerland, the
  United Kingdom, Canada and Australia;
- ten US industries, five US size and value portfolios, and one-month Treasury bills
  (`us_cash`), from July 1926.

What they are not:

- **The country file is updated about once a year.** The copy of December 2026 ends in December
  2025, so any run with a country block ends there.
- **The countries are not MSCI indices.** They hold the firms with book-to-market data. Their
  compounded monthly returns, which qrlab uses, are 0.05 to 0.20 points a year above the annual
  returns in the same file, and the library does not say why.
- **Industries** follow SIC codes, not the GICS sectors of sector ETFs. Banks and insurers are in
  `us_industry_other`.
- **Small stocks** (`us_small_equity`) are smaller than those of the usual small-cap ETFs.
- **Value and growth** are sorted on book-to-market alone, unlike index providers' styles.
- **Blocks overlap.** Japan is inside `world_ex_us_equity`, and the ten industries together are
  `us_equity`. Weights on overlapping blocks count the same stocks twice.
- **More blocks make a lucky combination easier to find.** A good past result among many tries
  says little about the future.

**US, UK and Swiss government bonds, and pound cash** (step 22.2a). Twelve blocks:

| Blocks | Currency | First month |
|---|---|---|
| `us_gov_2y`, `us_gov_5y` | USD | July 1961 |
| `us_gov_10y`, `us_gov_20y` | USD | September 1971, August 1981 |
| `uk_gov_5y`, `uk_gov_10y` | GBP | February 1970 |
| `uk_gov_2y`, `uk_gov_20y` | GBP | January 1973, March 1992 |
| `swiss_gov_2y`, `swiss_gov_5y`, `swiss_gov_10y` | CHF | February 1988 |
| `uk_cash` | GBP | February 1997 |

- **The bonds are a model,** like the euro and German blocks: a zero-coupon bond rolled each month.

**Belgian and Japanese government bonds** (step 22.4). Seven blocks, from published par curves
bootstrapped to zero-coupon rates:

| Blocks | Currency | First month |
|---|---|---|
| `belgium_gov_2y`, `belgium_gov_5y`, `belgium_gov_10y`, `belgium_gov_20y` | EUR | January 1994 |
| `japan_gov_2y`, `japan_gov_5y` | JPY | September 1980 |
| `japan_gov_10y` | JPY | August 1986 |

- **The published yields are taken as par yields.** Neither source says whether they are par or
  zero-coupon yields. On the Bundesbank's curve, par yields rounded as Belgium publishes them and
  bootstrapped back differ from the zero model by less than 0.01 % a year on average.
- **Japan at 20 years is not a block.** The bootstrap must interpolate between the 15- and 20-year
  yields, and on the Bundesbank's curve that missed the bound (+0.21 % a year).
- **Spain and Italy are not blocks yet.** With one yield per maturity, a par bond priced at the
  next month's yield of the same maturity missed the bound on the Bundesbank's curve (0.4 % to
  0.6 % a year too low: it misses the roll down the curve). Design note 22.4 has the numbers.
  A zero has a longer duration than a coupon bond of the same maturity, so the 20-year blocks move
  much more than a long-bond fund.
- **In euros they start in 1999,** with the ECB's exchange rates.
- **United States:** the curve leaves out bills and the newest issues. The file is updated once a
  week, so a month counts only once the file holds a day of the next one.
- **United Kingdom:** the file has no 1-year rate in October and November 1972 and no 20-year rate in
  79 months between June 1979 and January 1992. The 2-year and 20-year blocks start after their last
  gap. From 18 December 2026 the Bank uses another supplier of bond prices; it measured average
  differences of 0.5 to 2 basis points.
- **Switzerland:** the bank publishes annually compounded rates, and qrlab converts them to continuous
  ones. It uses prices of 11 in the morning, and a new method since August 2025. There is no 20-year
  block, because the 19-year rate starts that month.
- **Pound cash** takes the days SONIA was published as business days. A gap of more than five
  calendar days raises; a single missing fixing would pass as a holiday.

**A euro before 1999** (step 22.16). Results in euros start in 1999, with the ECB's rates. An
analysis on blocks, or a whole project, may ask for more with `euro_before_1999`:

| Value | What a euro is before 1999 | Prices before 1996 | Real results from |
|---|---|---|---|
| `"none"` (the default) | nothing: conversions start in 1999 | not needed | 1999 |
| `"ecu"` | the ECU, which became the euro one to one | the euro area's | 1990 |
| `"mark"` | the Deutsche Mark at 1.95583 | Germany's | July 1974 |
| `"lira"` | the Italian lira at 1,936.27 | Italy's | July 1974 |

- **Nobody held a euro then,** so every result that uses it says which choice was made. From 1999 on
  the months are the same with every choice.
- **The choice matters.** The lira lost value, so what was abroad looks better in lire. For 60 % US
  shares and 40 % ten-year Treasuries from July 1974 to October 2026, net of costs and taxes: 9.2 % a
  year in marks, 10.2 % in ECU, 12.0 % in lire.
- **How it was checked.** The BIS's rates agree with the ECB's in all 335 months from 1999. Its
  euro-area series equals the ECU's published baskets from September 1984; before, the two differ by
  0.03 % on average and by 0.41 % at most.

**Styles, sectors, countries, company bonds and more cash** (step 22.16). Eighty-two blocks:

| Blocks | Currency | First month |
|---|---|---|
| `developed_…`, `europe_…`, `emerging_…` with `large_value`, `small_equity`, `quality`, `momentum` | USD | 1989 to 1991 |
| `us_quality`, `us_momentum`, `us_low_volatility`, `us_high_dividend` | USD | 1927 to 1963 |
| `us_sector_…`: banks, insurance, drugs, software, chips, oil, food, gold miners | USD | 1926 to 1965 |
| eleven more countries, and `japan_equity_1975` | USD | 1975 to 1991 |
| `us_corp_5y`, `us_corp_10y`, `us_corp_20y` | USD | February 1984 |
| `uk_linker_5y`, `uk_linker_10y`, `uk_linker_20y` | GBP | February 1997, May 1987, March 1996 |
| `italy_inflation`, `germany_inflation`, `france_inflation`, `spain_inflation` | EUR | February 1996 |
| `swiss_cash`, `japan_cash` | CHF, JPY | July 1999, February 1998 |
| `canada_cash`, `australia_cash`, `sweden_cash`, `norway_cash` | CAD, AUD, SEK, NOK | January 2000 |
| ten more countries of the annual JST history | their own | 1870 to 1900 |

- **Styles and sectors are not funds.** They have no costs, and momentum changes its shares every
  month. They are famous because they did well: that is selection, and every run says so.
- **Small companies by region** are three published portfolios put together, weighted by the number
  of firms and their average size in the same month. The same method on the US file gives a
  correlation of 0.987 with `us_small_equity`, which cuts at another size (12.1 % against 11.7 % a
  year since 1926).
- **Company bonds are a model,** like the government ones: a zero-coupon bond of companies rated
  AAA, AA or A, rolled each month. No default is subtracted. Their yield was above the Treasury's
  by 1.07 points on average at ten years (1984 to 2026) and by up to 4.11 in 2008.
- **UK linkers follow retail prices** (RPI). The curve has gaps, so each maturity starts after the
  last one. There is no block under five years.
- **Cash in four currencies is approximate:** it earns the central bank's policy rate, not a market
  rate, so it does not price currency hedges. Canada changes to CORRA in July 2020. Against market
  rates the policy rate paid 0.17 points a year more in francs (at worst 0.97, in 2008) and 0.04 less
  in yen since October 2016.
- **Francs and yen can be hedged,** because their cash earns a market rate.

**Gold** (step 22.3). One block, `gold_implied`, in US dollars from January 2000: the month-end
price of a fine ounce implied by central banks' reserves, their value over their fine ounces.

- **Two sources, each where it is monthly.** To December 2010 the Eurosystem's (ECB), in euros and
  converted at the ECB's last dollar rate of each month; from January 2011 the Swiss National
  Bank's, in dollars. The SNB valued its gold at market prices only at quarter ends until 2010,
  and the ECB's file stops in February 2023. Each return compares two prices of one source, so the
  switch adds no jump.
- **How well they agree** where both are monthly (146 months, 2011 to February 2023): monthly
  returns correlate at 0.993 and differ by 1.9 % a year; the prices differ by 0.37 % on average
  (at most 2.0 %).
- **It is not a fund:** no income, no storage or fund costs, and the price of the banks' balance
  sheet, not an exchange's.
- **The decision on the terms (approved by the owner on 2026-12-18).** Both banks allow the use
  of their statistics for non-commercial purposes, with the source named. They value gold at the
  LBMA Gold Price, a licensed benchmark: converted back to dollars, the Eurosystem's figures give
  it to the cent. The terms say that rights in data clearly taken from outside sources stay with
  their owners. So qrlab reads only what the two banks publish, uses the result for private
  research, and **never publishes the price series**; results built on it (returns, risk,
  portfolios) are derived figures, as for every other block. Every run with gold says so.
- **The World Bank's monthly averages are not used:** averages hide part of the volatility.

**Read for step 22.2 and not used:** the Bank of Canada's zero-coupon curves. The terms allow them,
but the page refuses qrlab's downloader and does not say how the rates are compounded.

**Stored, not yet read by qrlab** (2026-12-17, at the owner's request). These files are in the local raw
store, each with its address, date, hash and terms. No analysis uses them until a design note adds a
parser:

| Source | Data | Terms, read 2026-12-17 |
|---|---|---|
| Kenneth R. French, Open Source Asset Pricing | the rest of the library; daily and alternative portfolios. Firm-level files are still left out. Styles, 49 industries and regional portfolios are read from 22.16 | as above |
| Federal Reserve Board | interest rates (H.15), exchange rates (H.10), excess bond premium; the inflation-linked curve (`feds200805`) is read from 22.2b | public domain unless stated otherwise |
| Bank of England | inflation and overnight curves, and the daily ones (the monthly real curve is read from 22.16); *A millennium of macroeconomic data* | personal or internal non-commercial use |
| Federal Reserve Bank of New York | EFFR, OBFR, SOFR, BGCR, TGCR; term premia | may be downloaded, stored and used, also automatically, with its attribution line |
| Bank for International Settlements | property prices, credit, debt securities and others; exchange rates, consumer prices and policy rates are read from 22.16 | download and redistribution allowed for non-commercial purposes |
| Eurostat | interest rates and house prices by country; consumer prices are read from 22.16 | free reuse, source acknowledged |
| EIOPA | monthly risk-free curves | reproduction allowed, source acknowledged |
| Bureau of Labor Statistics | US consumer prices since 1921; read from 22.2b | public domain; date of access and the Bureau's sentence |
| Office for National Statistics | nothing left: the CPI (`D7BT`) is read from 22.2b, retail prices (`CHAW`) from 22.16 | Open Government Licence v3.0 |
| CFTC | commitments of traders | public domain |

**Read on 2026-12-17 and not downloaded:** AQR's data sets (its terms forbid any copy without written
consent); the q-factors of global-q.org (no terms of use found); the US Energy Information
Administration's spot prices (the rights of the price supplier are not clear). The Reserve Bank of Australia's zero-coupon
curve is CC BY 4.0, but the site refuses qrlab's downloader (error 403).

**Read on 2026-12-19 and not used:** the Bank of Italy's benchmark BTP yields (BDS, table
BMK0200) are allowed with "Fonte: Banca d'Italia", but the site was down for maintenance and its
export was not tried on a real file; the Italian Treasury's auction yields (its terms ask written
permission for profit and are silent on the rest); the Belgian Debt Agency's daily curve (its terms
say nothing on reuse, and the NBB publishes the same values with history). France's Agence France
Trésor stays out: its terms forbid derived data without permission.

**Excluded:** FRED. Its terms prohibit storing or caching data without written consent, and
the raw store keeps every vintage.

**Searched for and not used (2026-11-17, design note 14.1b).** Each may be revisited when its
terms change. (JST, found in the same search, is used: see the table above.)

| Candidate | Why not |
|---|---|
| LBMA Gold Price (ICE Benchmark Administration); gold prices republished by the Bundesbank or the World Bank | Third-party benchmark data: a licence from IBA for commercial use, a declared non-commercial use for access; the Bundesbank's free reuse excludes it. Not downloaded by qrlab; your own file, for personal use, can be an own series. |
| World Bank Commodity Price Data ("Pink Sheet") | No licence found for this dataset, on its page or in the data catalogue; its prices come from third parties. |
| OECD long-term interest rates | Monthly averages of daily yields at one maturity: returns built on them would be smoothed. |
| Damodaran (NYU) annual returns | No terms of use found. |
| Corporate credit and inflation-linked bond indices (iBoxx, Bloomberg, ICE, FTSE, MSCI) | Licensed. Your own ETF histories can be own series. |

**Own series** (phase 14.1b): a price file you downloaded by hand, read through a price
mapping, can be a building block of an `asset_history` run (`[inputs.own_series]`). It stays
your file: qrlab neither checks nor redistributes it, and every result says so. Since 15.4a,
`against` compares a fund's own NAV history with the blocks it is mapped to (the *block
difference* and *block tracking error*, with the TER beside them): a NAV mapping is the
better input, since exchange prices add the spread and the premium to NAV. Since 15.4b,
`before = "blocks"` continues a fund with at least 36 months of its own backwards by those
blocks, in `asset_history` and `history_lab`, labelled in every result that uses it.

## Your own files

Your files are read only through explicit mappings, so nothing about their format is guessed:

- transactions in qrlab's own layout, the native file, with no mapping
  ({py:func}`qrlab.portfolio.parse_native_csv`; phase 8.8). You can write it by hand or let
  qrlab write it ({py:func}`qrlab.portfolio.write_native_csv`). A starting position is one
  `transfer_in` per fund, at the market price on the start date, with your original cost per
  unit in `cost`;
- broker exports (transactions), through {py:func}`qrlab.portfolio.load_broker_mapping`;
- price files, through {py:func}`qrlab.data.load_csv_mapping`;
- fund holdings, through {py:func}`qrlab.instruments.load_holdings_mapping`, as CSV or Excel
  (xlsx), with country codes or country names
  ({py:func}`qrlab.instruments.parse_holdings_file`). The files of the issuers with a mapping are
  recognised by {py:func}`qrlab.instruments.recognise_holdings`, which the app's *My funds* uses;
- issuer maps (`isin,issuer`), through {py:func}`qrlab.instruments.load_issuer_map`;
- your mapping of funds to building blocks (phase 15.2), a TOML file typed by you, read by
  {py:func}`qrlab.blocks.parse_block_mapping`: one table per fund ISIN of `block = share`,
  adding up to 1, and a `[cash]` table of `currency = { block = share }` (see
  `examples/data/blocks_mapping.toml`). It is your own approximation; the portfolio report
  says what each block leaves out.

**Files downloaded by hand** (an issuer's holdings and price history, an exchange's price
history) are downloaded by you, for your own analysis.

- **qrlab never downloads them** and has no code that does.
- **They are never redistributed.** They stay in `data/` or in your workspace, and the tests
  use synthetic files with the same layout.
- **Terms first.** A source's terms are read in full before a mapping for its layout is added
  to `configs/csv_mappings/`, and a mapping is written only from a real file, never guessed.
- **The app recognises the price files** of the four sources below that have a mapping (step 22.20): the same
  mappings are shipped inside the program. A mapping may say in `[states]` where the file names its fund's ISIN,
  currency and name; a file in another currency than its mapping's is refused.
- **Every result names the source** (design note 15.3). A price or holdings mapping may say
  `source = "<key>"`, a key from the table below
  (`qrlab.data.HAND_SOURCES`). The report's *Sources* table then shows the key and
  the recorded line of terms instead of `user`. A mapping without it is your own file, as
  before. An unknown key raises, so no mapping can name a source that is not in the table.

The sources whose files qrlab may read:

| Source | Key | Read | Terms | Decision |
|---|---|---|---|---|
| Vanguard (Europe) | `vanguard` | 2026-11-15 | The Irish/Dutch and Swiss websites give a licence "to view, store, download and print" pages for personal, informational and non-commercial use; repeated automated access is forbidden. | **Allowed.** Mappings for the holdings and price-history exports (phase 8.2b): `vanguard_holdings.toml`, `vanguard_prices_market_eur.toml`, `vanguard_prices_nav_usd.toml`. |
| iShares (BlackRock) | `ishares` | 2026-12-23 | The Italian website has two texts, neither dated, and they disagree. The *Termini e condizioni* page for private investors allows downloads for private, non-commercial use. The text shown at the entrance wants BlackRock's prior approval for any copy. | **Your decision of 2026-11-16,** which stands: go ahead, with files downloaded by hand for personal analysis (phase 8.2c). Mappings: `ishares_holdings_it.toml`, `ishares_nav.toml`. Whether the terms allow your use is your call. |
| Amundi ETF | `amundi` | 2026-12-23 | amundietf.it, "Note legali" of 01/12/2025: pages and sections may be downloaded or printed "per usi strettamente personali", keeping the copyright notices; reproduction, redistribution and public or commercial use need written consent; Morningstar's data may not be copied or redistributed. | **Allowed.** Mappings `amundi_nav.toml` (official NAV), `amundi_etc_nav.toml` (the same in an ETC's file, step 22.20) and `amundi_nav_reinvested.toml` (NAV with distributions reinvested), step 22.5c, for the xlsx that a fund page's *Performance passate* chart exports (series *NAV ufficiale*, period *TUTTO*). The export holds at most ten years; before a fund's merger date the NAV is the absorbed fund's. |
| Invesco | `invesco` | 2026-12-23 | invesco.com/it, terms of 29 June 2022: single sections may be downloaded or printed "solo per uso personale e a scopo informativo", keeping the copyright notices; any public or commercial use needs written permission; MSCI ESG data is for internal use only. | **Allowed.** No mapping yet. No NAV-history file was found on the fund pages, only a holdings export and a performance report. |
| Euronext (Borsa Italiana) | `euronext` | 2026-12-19 | Euronext's terms of 29 April 2021, which cover borsaitaliana.it and live.euronext.com, allow "a single, unaltered, permanent copy" for personal, non-commercial use, and forbid robots and systematic retrieval. Borsa Italiana's own conditions (version of 9/10/2026) allow use for personal needs (research, study, processing), forbid automatic download software, and forbid copying, recording or reproducing their data, wholly or in part (3g); an earlier reading here called that "occasional downloads allowed", which was too generous (corrected 2026-12-19, design note 22.5). | **Allowed.** From live.euronext.com only, by hand only. The ETFplus page of a fund on live.euronext.com offers its historical prices as csv, xls or txt; a file saved from borsaitaliana.it is not used. Keep one copy: the one the Data screen stores in the workspace. Mapping `euronext_prices.toml` (step 22.5c) for the xlsx of the page's *Historical data* window, closing price; the window's calendar went back only to January 2025 when tried on 2026-12-19. |
| Deutsche Börse (Xetra, Frankfurt) | `deutsche_boerse` | 2026-11-22 | live.deutsche-boerse.com, "Download Price History: Terms of Use": a free, non-transferable right for non-commercial use; a paid licence for commercial use. Automated access is neither allowed nor forbidden. | **Allowed.** By hand only, if the download is offered: none was seen while logged out. No mapping yet. |

**Not used (read on 2026-11-22; Xtrackers and SPDR again on 2026-12-23).** Each is recorded, not worked around, and may be revisited
when its terms change.

| Source | Why not |
|---|---|
| Xtrackers (DWS), etf.deutsche-am.com | The footer terms allow a permanent copy for personal use, but the conditions a private investor accepts to see the data need DWS's prior written permission to copy or use the content, with no personal-use exception, and the footer says that the more specific conditions prevail. robots.txt disallows the export paths. Not added unless you decide otherwise, as for iShares. |
| SPDR (State Street), ssga.com/it | There is now a section for private investors, but its page forbids any reproduction without consent, and the general terms are still for qualified investors only. |
| justETF | Its terms (18/05/2026) forbid automated price inquiries, and it offers no price-history file. |
| Morningstar | Its Italian terms (26/08/2024) allow viewing and printing only; systematic copying, including saving to disk, and scraping are forbidden. |
| Yahoo Finance | No commercial use; robots, spiders and scrapers are forbidden "for any purpose", which includes the `yfinance` library. The csv download needs a paid plan and its terms of use are not stated. |
| Investing.com | Its terms (August 2026) forbid storing market data without written consent, and any automated extraction. |

**Automated downloads** of fund or exchange prices: none of these terms allows them expressly,
so `qrlab fetch` downloads none.

## Option quotes

Searched for on 2026-11-26 (design note 17.5). None has free terms that allow its use here:

| Source | Why not |
|---|---|
| Eurex and Deutsche Börse | End-of-day and historical option data are sold, through the Deutsche Börse Data Shop. |
| Databento, EODHD | Paid; EODHD's top tier is for personal use. |
| Deribit | Its exchange membership terms limit market data and derived data to personal use. Its options are crypto options settled in the coin, which would need a model of their own. |

**Decision:** qrlab fetches no option quotes. A volatility surface is built from one of two
sources:

- **synthetic quotes**, labelled as such wherever they are shown. The examples, tests and
  figures use only these;
- **quotes you import:** a file you download by hand from a source whose terms allow your use,
  kept in the git-ignored `data/` folder. Runs on them stay local.

{py:func}`qrlab.data.import_local_file` copies a file into the raw store with its provenance.

Real portfolio data belongs only in the git-ignored `data/` folder, or in a desktop-app workspace
you choose. It never goes into tests, examples or published reports. The examples in
`examples/data/` are synthetic, and their ISINs are invented.

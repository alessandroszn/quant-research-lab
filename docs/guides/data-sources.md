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
| Kenneth R. French Data Library | Fama-French factors, momentum, portfolios, international factors (developed, Europe and, from phase 14.1, emerging markets) | Copyright Eugene F. Fama and Kenneth R. French; no licence published. Used locally for research with citation; raw files are not redistributed. |
| European Central Bank (ECB Data Portal) | Euro reference FX rates, €STR, EONIA (from 1999, for the cash history before €STR; phase 14.1), euro-area HICP, AAA government yield curve (spot rates at 1 to 30 years) | Free reuse if reproduced accurately, with the ECB cited as source. |
| Deutsche Bundesbank (time-series API) | Term structure of listed Federal securities: monthly zero-coupon rates (Svensson, continuously compounded) at 1 to 30 years, from September 1972 (1 to 10 years) or later (phase 14.1b) | May be saved, forwarded and reproduced for personal or professional use, unaltered, with "Source: Deutsche Bundesbank"; the free reuse of statistics does not cover third-party data. The term structure is the Bundesbank's own estimate. |
| Jordà-Schularick-Taylor Macrohistory Database, release 6 (July 2022) | Annual equity, government bond and bill returns and CPI of 18 countries, 1870 to 2020 (phase 14.1c); downloaded by hand from macrohistory.net and imported on the Data screen as `JSTdatasetR6` | CC BY-NC-SA 4.0: non-commercial use; cite Jordà, Schularick and Taylor (2017) and, for rates of return, Jordà, Knoll, Kuvshinov, Schularick and Taylor (2019); share only under the same licence; commercial data providers may not integrate or resell it. |
| Open Source Asset Pricing (Chen and Zimmermann) | Long-short returns of published predictors and their documentation, release 2026.10 at a pinned revision | CC BY 4.0. Cite Chen and Zimmermann (2022), *Critical Finance Review*. Raw files are not redistributed. |
| Unicode CLDR 49.0.0 (npm `cldr-localenames-full`, `main/it/territories.json`) | Italian country names, for `country_format = "name_it"` (phase 11.5) | Unicode License v3: use, copy and distribution allowed with the copyright and permission notice, which ships as `src/qrlab/instruments/CLDR-LICENSE.txt`. The file was read once to generate the table; it is not downloaded at run time. |

The terms were checked on 2026-11-10 (Kenneth R. French, ECB), 2026-11-12 (Open Source
Asset Pricing) and 2026-11-17 (Unicode CLDR, Deutsche Bundesbank, JST), and the sources of files downloaded
by hand on 2026-11-15 and 2026-11-22 (below). Terms change: check them again before
relying on a source for something new.

**Automated downloads.** `qrlab fetch` (phase 14.1) downloads into the raw store, with
provenance, only the datasets of the sources above whose terms allow it for local research:
the Kenneth R. French Data Library, the ECB and the Deutsche Bundesbank. `qrlab fetch --list`
names them. Everything
else, your issuers' files above all, is downloaded by hand and imported on the Data screen.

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
  ({py:func}`qrlab.instruments.parse_holdings_file`);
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
- **Every result names the source** (design note 15.3). A price or holdings mapping may say
  `source = "<key>"`, a key from the table below
  (`qrlab.data.HAND_SOURCES`). The report's *Sources* table then shows the key and
  the recorded line of terms instead of `user`. A mapping without it is your own file, as
  before. An unknown key raises, so no mapping can name a source that is not in the table.

The sources whose files qrlab may read:

| Source | Key | Read | Terms | Decision |
|---|---|---|---|---|
| Vanguard (Europe) | `vanguard` | 2026-11-15 | The Irish/Dutch and Swiss websites give a licence "to view, store, download and print" pages for personal, informational and non-commercial use; repeated automated access is forbidden. | **Allowed.** Mappings for the holdings and price-history exports (phase 8.2b): `vanguard_holdings.toml`, `vanguard_prices_market_eur.toml`, `vanguard_prices_nav_usd.toml`. |
| iShares (BlackRock) | `ishares` | 2026-11-15 | The Italian website is for "personal and internal use", but any copy of information or data needs BlackRock's prior approval, and copying and distribution are forbidden. Downloading for personal use is not expressly allowed. | **Your decision of 2026-11-16:** go ahead anyway, with files downloaded by hand for personal analysis (phase 8.2c). Mappings: `ishares_holdings_it.toml`, `ishares_nav.toml`. Whether the terms allow your use is your call. |
| Amundi ETF | `amundi` | 2026-11-22 | amundietf.it, "Note legali" of 01/12/2025: pages and sections may be downloaded or printed "per usi strettamente personali", keeping the copyright notices; reproduction, redistribution and public or commercial use need written consent; Morningstar's data may not be copied or redistributed. | **Allowed.** No mapping yet: one is written from a real file of yours. The fund pages offer holdings and NAV history as xlsx. |
| Invesco | `invesco` | 2026-11-22 | invesco.com/it, terms of 29 June 2022: single sections may be downloaded or printed "solo per uso personale e a scopo informativo", keeping the copyright notices; any public or commercial use needs written permission; MSCI ESG data is for internal use only. | **Allowed.** No mapping yet. No NAV-history file was found on the fund pages, only a holdings export and a performance report. |
| Euronext (Borsa Italiana) | `euronext` | 2026-11-22 | Euronext's terms of 29 April 2021, which cover borsaitaliana.it and live.euronext.com, allow "a single, unaltered, permanent copy" for personal, non-commercial use, and forbid robots and systematic retrieval. Borsa Italiana's conditions (version of 9/10/2026) allow occasional downloads for personal needs and forbid automatic download software. | **Allowed.** By hand only. The ETFplus page of a fund on live.euronext.com offers its historical prices as csv, xls or txt. Keep one copy: the one the Data screen stores in the workspace. No mapping yet. |
| Deutsche Börse (Xetra, Frankfurt) | `deutsche_boerse` | 2026-11-22 | live.deutsche-boerse.com, "Download Price History: Terms of Use": a free, non-transferable right for non-commercial use; a paid licence for commercial use. Automated access is neither allowed nor forbidden. | **Allowed.** By hand only, if the download is offered: none was seen while logged out. No mapping yet. |

**Not used (read on 2026-11-22).** Each is recorded, not worked around, and may be revisited
when its terms change.

| Source | Why not |
|---|---|
| Xtrackers (DWS), etf.deutsche-am.com | The footer terms allow a permanent copy for personal use, but the binding conditions a private investor accepts to see the data need DWS's prior written permission to copy or use the content, with no personal-use exception. robots.txt disallows the export paths. Not added unless you decide otherwise, as for iShares. |
| SPDR (State Street), ssga.com/it | The Italian website is for qualified investors only and asks a private investor to leave; its content is for the user's business purposes. |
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

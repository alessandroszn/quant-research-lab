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
Asset Pricing) and 2026-11-17 (Unicode CLDR, Deutsche Bundesbank, JST), and the issuers' on
2026-11-15 (below). Terms change: check them again before
relying on a source for something new.

**Automated downloads.** `qrlab fetch` (phase 14.1) downloads into the raw store, with
provenance, only the datasets of the sources above whose terms allow it for local research:
the Kenneth R. French Data Library, the ECB and the Deutsche Bundesbank. `qrlab fetch --list`
names them. Everything
else, your issuers' files above all, is downloaded by hand and imported on the Data screen.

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
your file: qrlab neither checks nor redistributes it, and every result says so.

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

**Issuer files** (holdings and price history) are downloaded by you, for your own analysis, from
the issuer's website.

- **qrlab never downloads them** and has no code that does.
- **They are never redistributed.** They stay in `data/`, and the tests use synthetic files
  with the same layout.
- **Terms first.** The terms of each issuer's website are read in full before a mapping for
  its layout is added to `configs/csv_mappings/`.

The decisions, read on 2026-11-15:

| Issuer | Terms | Decision |
|---|---|---|
| Vanguard (Europe) | The Irish/Dutch and Swiss websites give a licence "to view, store, download and print" pages for personal, informational and non-commercial use; repeated automated access is forbidden. | Mappings for the holdings and price-history exports (phase 8.2b): `vanguard_holdings.toml`, `vanguard_prices_market_eur.toml`, `vanguard_prices_nav_usd.toml`. |
| iShares (BlackRock), Italian website | The website is for "personal and internal use", but any copy of information or data needs BlackRock's prior approval, and copying and distribution are forbidden. Downloading for personal use is not expressly allowed. | **The owner's decision of 2026-11-16:** go ahead anyway, with files downloaded by hand for personal analysis (phase 8.2c). Mappings: `ishares_holdings_it.toml`, `ishares_nav.toml`. qrlab still never downloads from iShares and never redistributes its data; whether the terms allow your use is your call. |

**Exchange prices** (Borsa Italiana, Xetra): no free history download with clear terms was
found, so none is added. A fund's prices come from its issuer's NAV history, downloaded by
you.

{py:func}`qrlab.data.import_local_file` copies a file into the raw store with its provenance.

Real portfolio data belongs only in the git-ignored `data/` folder, or in a desktop-app workspace
you choose. It never goes into tests, examples or published reports. The examples in
`examples/data/` are synthetic, and their ISINs are invented.

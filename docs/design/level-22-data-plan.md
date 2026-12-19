# Plan for Level 22 — More data, short positions and swaps

Status: **approved 2026-12-16** by the owner, with the order proposed below. Each step still gets
its own design note, approved before any code.

## What the owner asked for (2026-12-16)

Many more data: dollars, yen and other currencies, more ETFs, single stocks, Italian and European
bonds, gold; then options, short selling and swaps.

**Order:** the owner wants to use the lab now, so this level comes before 19.2. Levels 19 to
21 stay as approved and follow it.

## What exists

- **Currencies:** the ECB file holds 41, 30 of them still published every day. Any block can
  already be shown in any of them.
- **Blocks:** four equity markets in dollars; euro and German government bonds; euro cash and
  inflation; annual JST series for six countries.
- **ETFs:** files the owner downloads, as own series, in `asset_history` and `history_lab` only.
- **Options:** pricing, surfaces, hedging and protection, on synthetic or imported quotes.
- **Short positions:** the backtest engine takes negative weights, at no borrowing cost. The kinds
  `backtest` and `history_lab` are long-only.
- **Swaps:** nothing.

## The steps

### 22.1 More equity markets, and the dollar's own cash
- Japan, Asia-Pacific without Japan and North America; US industries; US small and value stocks.
- US Treasury bills, from the risk-free rate of a file already stored.
- **Source:** the Kenneth R. French Data Library, already in use.

### 22.2 Government bonds, cash and inflation in other currencies

| Country | Curve | First year | Source |
|---|---|---|---|
| United States | zero-coupon, daily | 1961 | Federal Reserve Board |
| United States, inflation-linked | zero-coupon, daily | 1999 | Federal Reserve Board |
| United Kingdom | zero-coupon, daily and monthly | to be read | Bank of England |
| Switzerland | zero-coupon, daily | 1988 | Swiss National Bank |
| Canada | zero-coupon, daily | to be read | Bank of Canada |

- They feed the bond model the library already has. No new method.
- Cash: EFFR and SOFR (New York Fed), SONIA (Bank of England). Inflation: the US and UK
  statistics offices.
- Australia (from 2017) and Norway (from 2015) are short; they come last, if wanted.

### 22.3 Gold
- Central banks publish their gold reserves each month end, in value and in ounces. Value over
  ounces is an **implied month-end price**.
- **Source:** the Swiss National Bank, from March 2000; the ECB's Eurosystem figures as a check.
- It is labelled *implied*, never *the gold price*: the bank calls its value approximate.
- The World Bank's prices go back to 1960 but are monthly **averages**. Averages understate
  volatility, so they are not a block.

### 22.4 Italian and other European bonds
- **Italy has no official zero-coupon curve.** The Bank of Italy publishes daily yields of the
  benchmark BTPs at 3, 10 and 30 years (table BMK0200).
  - The table did not open for us. The step starts with the owner opening it in a browser.
  - The benchmark bond changes over time, and returns from a yield are an approximation. Its
    error would be measured on Germany, where both the yield and the curve exist.
- **Belgium and Spain** publish daily yields with open terms, and Japan's Ministry of Finance
  too. They would use the same approximation.
- **France is out:** its terms forbid derived data without permission.

### 22.5 Your ETFs and stocks everywhere in the lab
- Own series in the Portfolio Lab, the future lab and the shock lab, next to the blocks.
- The daily returns of your price files as input of the risk report, without a hand-made file.
- A mapping for Amundi and others, each from a real file of yours.

### 22.6 An optional paid source for ETF and stock prices
- **EODHD is the only service found whose terms allow keeping the data**, also after cancelling.
  Its personal plan for daily prices costs 19.99 euros a month, and one month may be enough for the
  history.
- It lists Xetra, Amsterdam, Paris and Zurich, not Milan or London. Most UCITS ETFs also trade
  on Xetra, to be checked fund by fund on the free plan before paying.
- Results built on it stay private: publishing them is another licence.
- **The owner decides**, opens the account, pays and keeps the key. The key never enters the
  repository, a config or a record.
- Tiingo, Financial Modeling Prep, Twelve Data and Massive ask for the data to be deleted. qrlab
  keeps every version, so they are out.

### 22.7 Short positions
- Short and leveraged weights in `backtest` and `history_lab`, off unless stated.
- A stated borrowing fee, the interest on the short sale's cash, and a margin rule that closes
  the position when the capital is gone.
- No free history of borrowing fees was found: the fee is the owner's assumption, with its
  sensitivity shown.
- Consob's net short positions on Italian shares can be stored. They are context, not a cost.

### 22.8 Interest-rate swaps and currency hedging
- A discount curve from the stored curves; a fixed-for-floating swap's value, par rate and
  sensitivity, checked against QuantLib.
- A swap as an overlay in the shock lab: what it does to a portfolio when rates move.
- A block hedged into euros through forwards, from the two cash rates.
- **The limit:** no free history of market swap rates was found. Swaps are valued on government or
  overnight curves, so the swap spread is missing, and every result says so. EIOPA's monthly
  curves, built from euro swaps, can serve as a check.

### Options: no new data
No free history of option quotes with clear terms was found, again. The VIX file may be kept in
one copy, by hand, for personal use. Level 21 stays as planned.

## Order and why

1. **22.1, 22.2, 22.3:** clear terms, existing methods, the most new choices at once.
2. **22.5:** your funds next to all of them.
3. **22.4:** needs the table opened by hand and an approximation to be measured.
4. **22.7, 22.8:** new methods, on the data above.
5. **22.6** at any time, when the owner decides.

## Rules that stay

- A source's terms are read again, in full, when its step starts, and the decision goes into
  `docs/guides/data-sources.md`. This plan rests on a first reading of 2026-12-16; the pages of the
  Federal Reserve, the Swiss National Bank, the Bank of England, the Bank of Italy and EODHD
  were read twice.
- Raw files are stored unchanged, with their provenance. Downloads are explicit, and each new set
  waits for the owner's OK.
- Tests use synthetic files in the real layout. Since 2026-12-16 each parser is also tried on the
  real file before its step is called done: the Bundesbank defect came from skipping that.
- More blocks mean more combinations to try. The trial count in every record stays, and a good
  past result among many is not evidence.

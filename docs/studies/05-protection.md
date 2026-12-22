# Study 5 — What protection would have cost

Run on 2026-12-01 with Ken French and ECB data of the same day. The design note was
pre-registered and approved before any run on real data:
[`docs/design/17.7-study-5-protection.md`](../design/17.7-study-5-protection.md).

*Research analytics, not investment advice. There are no option quotes: the options are
hypothetical and priced by a stated rule, and the answer moves with that rule (section 4.3).*

*Re-run on 2026-12-01 from a clean clone of commit 8cf8f76 with the four configs and the same
data: every table, path and report was byte-identical. Only the records differ, in their
paths, times and trial counts.*

## 1. Question and hypotheses

A euro investor holds European equities. They could roll protective puts on those equities, or
zero-cost collars. What would that have cost, and what would it have saved? Was the saving worth
the cost, once the option prices include a premium over realised volatility, a skew and a
bid-ask spread?

The five hypotheses were fixed before the run. All are on the main specification (section 3)
and on the historical path, against the same equities unprotected. Each is one-sided, with
Holm's correction over the five at a family-wise level of 5 %.

- **H1, the cost.** The 90 % quarterly put lowers the mean quarterly return.
- **H2, the risk.** The put lowers the volatility of monthly returns (put / unprotected < 1).
- **H3, risk-adjusted.** The put lowers the Sharpe ratio.
- **H4, the deepest fall.** The put makes the maximum drawdown shallower.
- **H5, the collar.** The zero-cost collar costs less return than the put.

## 2. Data and assumptions

**Equities:** the Ken French *Europe* market (Mkt-RF + RF, in USD, monthly), converted to euros
at the ECB's last reference rate of each month.

- It is a total-return proxy for European large and mid caps.
- It includes the UK, Switzerland and the Nordics, so its euro return carries their currencies.

**The options' rate:** euro cash (EONIA to September 2019, then €STR). At each roll the rate is
the return of the month just ended, as a continuous annual rate.

**Inflation:** the euro-area HICP, used for the real terms only.

**Bonds:** the 10-year AAA zero, built from the ECB's 9- and 10-year spot rates. They are used
in the balanced portfolio only.

**Files**, downloaded on 2026-12-01 and stored unchanged in the git-ignored raw store (Ken French
and ECB, used with citation and not redistributed):

| File | Bytes | SHA-256 |
|---|---:|---|
| `Europe_3_Factors_CSV.zip` (Ken French) | 5,000 | `a8615ddb136af22e47608f1f01249cc369878b2d6f3556427fa63e05d6ca782f` |
| `eurofxref-hist.zip` (ECB reference rates) | 644,269 | `a38f07dbc8fe467f8be0b93a5518e07193dbe2f1f7846f17af242e1355d99401` |
| `EON/D.EONIA_TO.RATE` (ECB, CSV) | 2,543,761 | `e3dab718d57b468346ac7639480d47800fc73215cc6575fb840308dc14481cd8` |
| `EST/B.EU000A2X2A25.WT` (ECB, CSV) | 570,025 | `44341feda59a048b60009fcaf311b773b3ec630fa57b47770cb2176bcc0221cc` |
| `HICP/M.U2.N.000000.4D0.INX` (ECB, CSV) | 159,835 | `31d69203fcf4e29189e1655f28499a69dbe2aabe405797be669729735e41a7ed` |
| `YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_9Y` (ECB, CSV) | 3,167,291 | `c5cb40955d05f6849301bc8ee8a89b93a113158faa93a14503a1eef5b68fbf57` |
| `YC/B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y` (ECB, CSV) | 3,189,860 | `0ec9abd8c352b8d14fce3d1c245eaa1db32b64e301c256e094bef4babc2bb65d` |

**The sample:**

- The first roll is at the end of January 2002, the first month end with 36 months of euro
  returns before it.
- The tests run from February 2002 to October 2026, the last month of the Ken French file.
- That is 297 months, or 99 whole quarters. No month is left after the last whole quarter.
- Nothing is forward-filled.

**Not counted:**

- taxes;
- the cost of selling units of the equities to pay the premium (small beside the option's
  spread).

## 3. Specification

**The options:** hypothetical, on the equities' total-return value. They are priced by
Black-Scholes with the euro cash rate and no dividend yield, since the returns already include
dividends. They are bought at each roll on the sleeve's value, held to the next roll and marked
monthly at mid. The premium is paid by selling units of the equities.

**The main specification:**

| | |
|---|---|
| Put | strike at 90 % of the value at the roll |
| Collar | put at 90 %, and a call sold at the strike that makes the collar cost nothing |
| Roll | every 3 months, the options' term |
| At-the-money volatility | 1.2 times the realised volatility of the 36 months before the roll |
| Skew | 0.15: σ(K) = σ_atm − 0.15 ln(K/F) |
| Spread | 1 volatility point, half paid on each side |
| Rate | the euro cash return of the month just ended |

**No look-ahead:** the volatility and the rate at a roll use only the months before it, and the
strikes use the value at the roll.

**Inference:**

- A stationary bootstrap of whole quarters: mean block 4 quarters, 10,000 resamples, seed
  20261201. The months of each quarter stay in order.
- **p-value** for *below* θ₀: (1 + #{θ* − θ̂ ≤ θ̂ − θ₀}) / (B + 1), and the mirror image for
  *above*.
- **Interval:** the 5th and 95th percentiles of θ*.

**Descriptive parts, not tested:**

- the pricing and contract grids, one choice changed at a time;
- the break-even volatility ratio;
- a balanced 60/40 portfolio in `history_lab`;
- 20-year projections in `future_lab`.

**Trial ledger:** 6 configurations were recorded under `study5-protection`.

- 4 are the configs below.
- 2 are a variant of the two balanced configs with `start = 2004-10-01`. It gave the same
  window, because the bond curve already starts there, so the configs were restored.

**Reproduce:**

```bash
uv run qrlab run configs/studies/study5_protection.toml
uv run qrlab run configs/studies/study5_balanced_put.toml
uv run qrlab run configs/studies/study5_balanced_collar.toml
uv run qrlab run configs/studies/study5_future.toml
```

## 4. Results

### 4.1 The three series, February 2002 to October 2026

| Series | Return p.a. | Volatility p.a. | Sharpe | Max drawdown | Real return p.a. | Real max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Unprotected | 6.88 % | 14.56 % | 0.44 | −53.5 % | 4.57 % | −54.8 % |
| 90 % put | 5.84 % | 12.25 % | 0.42 | −39.4 % | 3.56 % | −41.2 % |
| Zero-cost collar | 7.41 % | 11.02 % | 0.59 | −37.3 % | 5.09 % | −39.2 % |

All three reached their deepest point in February 2009.

**The put:**

- Premiums came to about 2.8 % of the sleeve a year, including 0.19 % of spread.
- Payoffs came to about 1.6 % a year.
- It paid off in 7 of 99 quarters. The largest payoffs were the quarters from July 2008
  (12.3 %), April 2002 (8.9 %), October 2007 (7.1 %) and January 2020 (6.3 %).

**The collar:**

- Its call strike averaged 108.8 % (from 107.3 % to 110.6 %).
- Its calls were exercised in 12 % of quarters and gave away about 1.5 % a year.
- It paid about 0.4 % a year in spread.

### 4.2 Hypotheses

| | Estimate | 90 % interval | p-value | Holm | Verdict | Economic size |
|---|---:|---:|---:|---:|---|---|
| **H1** put − unprotected, mean quarterly return | −0.325 % | [−0.677 %, +0.067 %] | 0.070 | 0.140 | **not supported** | −1.30 % a year (quarterly × 4); −1.04 points of annualised return |
| **H2** put / unprotected, monthly volatility | 0.841 | [0.798, 0.896] | 0.0001 | 0.0005 | **supported** | 14.56 % → 12.25 %, −2.3 points |
| **H3** put − unprotected, Sharpe ratio | −0.022 | [−0.144, +0.077] | 0.416 | 0.416 | **not supported** | 0.44 → 0.42 |
| **H4** put − unprotected, max drawdown | +14.2 points | [−0.2, +17.1] points | 0.0003 | 0.0012 | **supported** | −53.5 % → −39.4 % |
| **H5** collar − put, mean quarterly return | +0.346 % | [+0.092 %, +0.603 %] | 0.011 | 0.033 | **supported** | +1.39 % a year |

The deepest fall avoided was 14.2 points for 1.04 points of annual return given up: 13.6
points per point.

**A caution on H4.** H4 is supported by the pre-registered rule, but its interval reaches below
zero. The two disagree because the bootstrap distribution of a drawdown difference is not
centred on the estimate.

- Resampling quarters in blocks of about four breaks up the 2008–2009 fall, which lasted about
  six quarters.
- So the resampled crises are shallower, and so is the put's advantage: the median θ* is
  9.9 points against the 14.2 estimated.
- Read off the resampled values directly, 5.4 % of them are at or below zero.

That check was not pre-registered and does not change the verdict, but H4's support is weaker
than its p-value suggests. In this history the put's whole drawdown advantage comes from a few
crisis quarters.

*Added on 2026-12-22: a later pre-registered step repeated H4 with blocks of 8 and 12 quarters;
see section 4.6.*

### 4.3 How the answer depends on the pricing rule

**The break-even ratio is 0.966.** Below it the put would have added return on average; above
it, the put cost return. The ratio has to be below 1, so the options would have had to be
priced *under* the volatility realised before each roll for the put to pay. Index option
implied volatility has usually exceeded realised volatility (the variance risk premium, Carr and
Wu 2009). At any ratio in that range, the put cost return.

Annualised return difference against the unprotected equities, with one choice changed at a
time and the rest as in the main specification:

| Change | Put | Collar |
|---|---:|---:|
| Ratio 0.8 / 1.0 / 1.2 / 1.4 / 1.6 | +1.07 / +0.14 / −1.04 / −2.41 / −3.91 % | +0.06 / +0.33 / +0.53 / +0.68 / +0.80 % |
| Skew 0 / 0.15 / 0.30 | −0.41 / −1.04 / −1.73 % | +1.43 / +0.53 / −0.52 % |
| Spread 0 / 1 / 2 points | −0.84 / −1.04 / −1.25 % | +0.86 / +0.53 / +0.16 % |
| Put strike 80 / 85 / 90 / 95 % | −0.30 / −0.40 / −1.04 / −2.53 % | |
| Roll every 1 / 3 / 6 / 12 months | −0.48 / −1.04 / −1.15 / −0.65 % | |
| Collar at 90/110 | | +0.52 % |

The volatility ratio and the drawdown change much less across these rows than the return does:

- the put's volatility ratio stays between 0.82 and 0.87 over the pricing grid;
- its drawdown advantage stays between 12.5 and 14.9 points.

The contract matters in both directions:

- **A 95 % put** protected more (26.9 points of drawdown) and cost more (−2.53 % a year).
- **A 12-month roll** also protected more (22.5 points), but cost less than the quarterly one
  (−0.65 % a year). Its Sharpe ratio was 0.06 above the unprotected equities'. That is one
  descriptive row among 39, not a finding.

The collar's lead over the unprotected equities depends on the skew:

- A zero-cost collar sells a call to pay for the put.
- When both are priced above realised volatility, the investor is a net seller of overpriced
  options, and the collar earned more.
- With a skew of 0.30, the put costs more relative to the call. The collar's call strike then
  falls and it gave up more upside: −0.52 %.

### 4.4 A balanced portfolio: 60 % European equities and 40 % euro government bonds

This is `history_lab`, rebalanced every 12 months, with 0.1 % of the amount traded as costs.
The window is October 2007 to October 2026. The bond curve starts in September 2004, and the
first roll needs 36 months of returns.

| | Unprotected | With the put | With the collar |
|---|---:|---:|---:|
| Return p.a. | 5.23 % | 5.04 % | 5.29 % |
| Volatility p.a. | 9.18 % | 8.28 % | 7.16 % |
| Max drawdown | −30.7 % | −22.6 % | −21.5 % |
| Worst 1 year | −24.1 % | −19.4 % | −18.6 % |
| 2008 crisis, return | −28.2 % | −21.0 % | −19.9 % |
| 2020, return | −13.6 % | −5.7 % | −5.7 % |
| 2022, return | −17.6 % | −19.6 % | −18.6 % |

This window starts just before 2008. The put cost less than in the full sample: −0.19 points a
year here, against −1.04 for the equities alone from 2002. Part of that is the window and part
is the 40 % in bonds.

Neither option helped in 2022:
- the fall came from bonds as much as from equities;
- no quarter of 2022 fell far enough for the put to pay.

### 4.5 The future: 2,000 paths of 20 years

This is `future_lab`. The assumptions are estimated on the tests' months: European equities at
6.65 % a year (log) with a volatility of 14.7 %, and euro cash at 1.25 %. The engine is a
Student-t with 5 degrees of freedom. The options are priced at 1.2 times the *assumed*
volatility, there are no fund costs, and €100,000 is invested once.

These are consequences of the assumptions, not evidence.

| | Unprotected | With the put | With the collar |
|---|---:|---:|---:|
| Median real final wealth | €238,499 | €164,834 | €163,191 |
| Median deepest fall | −36.7 % | −38.9 % | −33.6 % |
| Chance of a fall beyond 30 % | 74 % | 81 % | 65 % |

In the model, the put makes the median deepest fall *deeper*, not shallower. The model's
returns are independent from month to month: a long fall builds up from many moderate quarters,
which a 90 % put rarely covers. Meanwhile the put lowers median wealth by about 1.8 % a year.

The history had a 2008, whose single quarters fell more than 10 %. That is where the put paid,
and the model has few such quarters. So the projection says how much the protection depends on
crashes, not that the put deepens falls in general.

### 4.6 H4 with longer blocks (step 19.5)

Run on 2026-12-22, after the rest of this page. The design note was pre-registered and approved
before any run with blocks other than 4 quarters:
[`docs/design/19.5-study-5-longer-blocks.md`](../design/19.5-study-5-longer-blocks.md).

**Question.** The caution in section 4.2 blames the short blocks. Does H4 hold when the blocks
are long enough to keep the 2008–2009 fall whole? Only the mean block changes. Data, window,
pricing rule, resamples and seed are the main specification's.

**Rule, fixed before the runs.** At each length H4 is *robust* if its Holm p-value (across the
two lengths) is at most 5 % **and** the 90 % interval stays above zero. It is robust to the
block length only if it is robust at both.

| Mean block | Estimate | 90 % interval | p-value | Holm (two lengths) | Median θ* | Share of θ* ≤ 0 | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| 4 quarters (section 4.2) | +14.2 points | [−0.2, +17.1] | 0.0003 | | +9.9 | 5.4 % | |
| 8 quarters | +14.2 points | [+1.2, +17.3] | 0.0005 | 0.0005 | +11.4 | 3.4 % | **robust** |
| 12 quarters | +14.2 points | [+2.6, +16.8] | 0.0001 | 0.0002 | +12.7 | 2.0 % | **robust** |

**H4 is robust to the block length.** As the blocks grow, the resampled histories keep more of
the crisis: the median advantage moves towards the estimate, and fewer resamples show none.
H4's published verdict, *supported*, does not change.

How much this says, and how much it does not:

- **The margin is thin.** The interval clears zero by 1.2 points at 8 quarters. The lower end is
  above zero exactly when fewer than 5 % of the resamples show no advantage: 3.4 % here, against
  5.4 % at 4 quarters.
- **It is still one crisis.** Longer blocks keep 2008–2009 whole more often. They cannot add a
  second one.
- **Few blocks.** With a mean of 12 quarters, a resample of 99 quarters holds about 8 blocks, so
  the resamples are alike and the bootstrap's own spread is less reliable.
- **The price rule still applies.** The options are hypothetical (section 4.3).

**The other hypotheses, descriptive only:** p-values, with Holm over the five in brackets. No
verdict of section 4.2 would change.

| Mean block | H1 | H2 | H3 | H5 |
|---|---:|---:|---:|---:|
| 4 quarters | 0.070 (0.140) | 0.0001 (0.0005) | 0.416 (0.416) | 0.011 (0.033) |
| 8 quarters | 0.055 (0.110) | 0.0001 (0.0005) | 0.404 (0.404) | 0.012 (0.037) |
| 12 quarters | 0.041 (0.082) | 0.0001 (0.0005) | 0.387 (0.387) | 0.009 (0.028) |

**Checks.** The value paths, measures, pricing grids, rolls and break-even ratio are
byte-identical to the main run's, so nothing but the bootstrap moved. A separate script, written
without the library, gave the same estimate, p-values and intervals from the value paths, at 4,
8 and 12 quarters. With another seed and another way to draw the blocks, H4's lower end was +1.4
and +2.8 points at 8 and 12 quarters.

**Trial ledger:** 2 configurations under `study5-longer-blocks`.

```bash
uv run qrlab run configs/studies/study5_blocks_8.toml
uv run qrlab run configs/studies/study5_blocks_12.toml
```

## 5. Conclusions

- **The cost.** Over these 25 years the 90 % quarterly put cost about 1 point of return a year.
  H1 is *not supported*: the interval reaches +0.07 % a quarter. With 99 quarters, a cost of
  this size cannot be told apart from zero at the pre-registered level. That does not mean the
  put was free: its estimate is negative and its interval mostly below zero. At the break-even
  ratio of 0.97, the put pays only if options are priced below the volatility realised before
  them.
- **The risk.** The put lowered volatility by 2.3 points (H2, supported). It cut the deepest
  fall from −53.5 % to −39.4 % (H4, supported, with the caution in section 4.2).
- **Risk-adjusted.** The Sharpe ratio barely moved, 0.44 to 0.42, and H3 is *not supported*.
  The put lowered return and risk in about the same proportion.
- **The collar.** It cost 1.4 points a year less than the put (H5, supported). Over this
  history it also beat the unprotected equities, with a lower volatility and a shallower fall.
  That depends on selling overpriced calls, and it reverses at a skew of 0.30 (section 4.3).
- **Overall.** The put made the history of European equities smoother and shallower in its
  worst crisis. That was paid for in return, at about the rate the risk went down. The
  answer's largest assumption is the price of the options, and the break-even ratio sums it
  up.

## 6. Limitations

- **Hypothetical options.** There are no quotes, so the premiums come from a stated rule.
  Listed European index options are on price indices (Euro Stoxx 50, eurozone only). This
  option is on a total-return index that includes non-euro countries and their currencies.
- **One history.** 99 quarters with few crises (2002, 2008, 2011, 2020). The tests have little
  power, and H4 rests on a few quarters.
- **Monthly marks.** A fall inside a month, or inside a quarter that recovers by expiry, does
  not show.
- **Not counted:** taxes on the options' gains and losses, and the cost of selling units for
  the premium.
- **The projection's model** has independent months, so it has no long crashes. The options'
  price there is tied to the assumed volatility, not to the volatility realised along the
  path.

## References

- Kenneth R. French Data Library: Europe market factors.
- European Central Bank: euro foreign exchange reference rates; EONIA; euro short-term rate;
  euro-area HICP; euro area yield curves (AAA, Svensson model, continuous compounding).
- Carr, P. and Wu, L. (2009). Variance risk premiums. *Review of Financial Studies* 22(3).
- Israelov, R. (2019). Pathetic protection: the elusive benefits of protective puts. *Journal
  of Alternative Investments* 21(3).
- Israelov, R. and Klein, M. (2016). Risk and return of equity index collar strategies.
  *Journal of Alternative Investments* 19(1).
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American
  Statistical Association* 89(428).

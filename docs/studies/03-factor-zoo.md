# Study 3 — The factor zoo: multiple testing and post-publication decay

Run on 2026-11-12 with Open Source Asset Pricing release 2026.10. The design note was approved
before any result was seen: [`docs/design/5.3-study-3-factor-zoo.md`](../design/5.3-study-3-factor-zoo.md).

*Research analytics, not investment advice. Gross long-short returns of paper portfolios.*

*Re-run on 2026-11-13 from a clean checkout of commit f8ee46c, with the same data: every
output was byte-identical.*

*A second round, pre-registered after these results were seen, was run on 2026-12-11:
section 7.*

Data: Chen, A. Y. and Zimmermann, T. (2022), *Open Source Cross-Sectional Asset Pricing*,
Critical Finance Review 11(2); Open Source Asset Pricing, licensed CC BY 4.0.

## 1. Questions and hypotheses

Hundreds of published characteristics are claimed to predict stock returns. Two papers ask how
much of this survives:

- **Harvey, Liu and Zhu (2016):** with so many tests, a t-statistic of 2 is too low a bar.
- **McLean and Pontiff (2016):** long-short returns fall after the original sample ends, and
  fall further after publication.

The hypotheses were fixed before running:

- **H1 (descriptive).** How many predictors are significant in their original sample under
  each rule:
  - single test at 5 %;
  - t > 3;
  - Holm, Benjamini–Hochberg (BH) and Benjamini–Yekutieli (BY) at 5 %.
- **H2.** Returns are lower after the original sample, and lower again after publication: a
  panel regression with predictor fixed effects and errors clustered by month.
- **H3.** The post-publication equal-weighted composite is still positive.

## 2. Data and assumptions

**Source:** Open Source Asset Pricing, Hugging Face `OpenSourceAP/CrossSection`, revision
`ad1dfba5a6d80c4ce53ce6b8127f5a949dda1e40` (release 2026.10). The files were downloaded on
2026-11-12, stored unchanged in the git-ignored raw store, and are not redistributed.

| File | Bytes | SHA-256 |
|---|---:|---|
| `Portfolios/Full Sets OP/PredictorLSretWide.parquet` | 1,439,671 | `fc01df25d4383153cb3ae9e0dd730cc34b6d15a5207abeff09f34beda45bca58` |
| `SignalDoc.csv` | 183,100 | `0ceb11020c2138c2477b732948beaac2e67ccaad8428753e3a79af2bb5ea0178` |

**Contents:**

- Monthly long-short returns of 212 predictors, January 1926 to December 2025.
- The returns are signed as in the original papers (the original papers' construction).
- The original publications span 1973–2016 (median 2006). Their original samples end between
  1968 and 2014.

**Universes, fixed in the design:**

- **Main:** the 165 predictors whose original result is "clear".
- **Robustness:** the 212 "clear" and "likely" predictors together.

**Phases of each predictor's months:**

- **In-sample:** the original sample years.
- **Post-sample:** from the January after the sample ends to the December of the publication
  year.
- **Post-publication:** from the following January on.
- Months before the original sample are excluded.

**Exclusions** (approved deviation):

- 6 predictors have more than 1 % of their months missing inside their series:
  - "clear": DivOmit 3.4 %, ChNAnalyst 3.4 %, MS 2.8 %, ExclExp 2.0 %, BetaLiquidityPS 1.5 %;
  - "likely": AdExp 12.5 %.
- The design said the run would stop in that case. You chose, before any result was seen, to
  exclude these predictors instead.
- That leaves 160 "clear" and 206 "clear and likely" predictors.
- Up to 10 other predictors have small gaps, under 1 % (8 in the "clear" universe). Those
  months are left out, never filled.

**Data checks:**

- Every predictor in the documentation has a return series.
- The documentation's extra categories, "Drop" (5 signals) and "indirect" predictability (100
  placebos), were not expected by the parser. The strict parser refused them; they are now
  accepted and are not used.

## 3. Specification

- **Per-predictor tests:**
  - mean long-short return of each phase, Newey–West t-statistic (6 lags), two-sided p-value;
  - a phase is tested only with at least 12 months.
- **Corrections:** Holm, BH and BY at 5 % across the predictors of the universe. BY is valid
  under any dependence between predictors.
- **Decay regression:**
  - $r_{it}=\alpha_i+\beta_{ps}\text{PostSample}_{it}+\beta_{pp}\text{PostPub}_{it}+\varepsilon_{it}$;
  - predictor fixed effects;
  - errors clustered by month, which covers cross-sectional correlation.
- **Decay:** the coefficient divided by the pooled in-sample mean.
- **Composites:** each month, the equal-weighted average of the predictors in a phase, with a
  Newey–West test of its mean.
- **Trial ledger:** 2 configurations.

**Reproduce:**

```bash
uv sync --extra parquet
uv run qrlab run configs/studies/factor_zoo_clear.toml
uv run qrlab run configs/studies/factor_zoo_broad.toml
```

## 4. Results

### H1 — How many predictors are significant in their original samples

| Rule | Clear (160 tested) | Clear + likely (206 tested) |
|---|---:|---:|
| Single test, p ≤ 0.05 | 148 (92.5 %) | 169 (82.0 %) |
| t > 3 (Harvey–Liu–Zhu) | 101 (63.1 %) | 111 (53.9 %) |
| Holm | 83 (51.9 %) | 88 (42.7 %) |
| Benjamini–Hochberg | 148 (92.5 %) | 166 (80.6 %) |
| Benjamini–Yekutieli | 113 (70.6 %) | 117 (56.8 %) |

**Observations:**

- All significant predictors have positive t-statistics, as expected: the signs come from the
  original papers.
- None of the "clear" predictors has a negative in-sample t-statistic.

**After publication**, the same tests on each predictor's later months give, for "clear":

- single test: 42 of 159 significant;
- t > 3: 17;
- Holm: 8; BH: 23; BY: 9.

These later periods are shorter: the median publication year is 2006. So these counts mix
lower returns with lower power; the decay regression below separates the two.

### H2 — Decay after the sample and after publication

| | Clear | Clear + likely |
|---|---:|---:|
| Pooled in-sample mean | 0.740 % / month | 0.672 % / month |
| $\beta_{post\text{-}sample}$ (s.e.) | −0.257 % (0.074 %) | −0.237 % (0.065 %) |
| p-value | 0.0006 | 0.0002 |
| Decay post-sample | **−34.7 %** | **−35.3 %** |
| $\beta_{post\text{-}publication}$ (s.e.) | −0.432 % (0.063 %) | −0.376 % (0.056 %) |
| p-value | < 0.0001 | < 0.0001 |
| Decay post-publication | **−58.4 %** | **−55.9 %** |
| Post-publication minus post-sample | −0.175 % (p = 0.039) | −0.139 % (p = 0.056) |
| Observations / predictors / months | 106,497 / 160 / 1,194 | 135,079 / 206 / 1,200 |

### H3 — Composites by phase

| Phase | Months | Predictors per month | Mean per month (clear) | t (HAC) |
|---|---:|---:|---:|---:|
| In-sample | 1,062 | 55.7 | 0.842 % | 10.18 |
| Post-sample | 540 | 16.0 | 0.509 % | 6.13 |
| Post-publication | 624 | 62.1 | 0.676 % | 5.97 |

- **Clear + likely, post-publication:** 0.531 % per month, t = 5.48.
- **Predictors with a positive post-publication mean:** 87 % (clear) and 83 % (broad).
- **Median monthly mean, clear predictors:** 0.65 % in sample against 0.26 % after publication.

The composites mix different predictors in each phase (different years, different numbers of
predictors), so their levels are **not** comparable across phases. The within-predictor
comparison is the decay regression.

## 5. Conclusions

- **H1:**
  - Most published predictors pass a single test in their original sample: 92.5 % of the
    "clear" ones.
  - Raising the bar matters. Under Harvey–Liu–Zhu's t > 3, 63 % survive; under Holm, 52 %;
    under BY, valid for any dependence, 71 %. For "clear and likely" these are 54 %, 43 % and
    57 %.
  - The factor zoo is not mostly false positives in its own samples. But a sizeable minority,
    roughly a third to a half depending on the rule, would not have cleared a multiple-testing
    bar.
- **H2 is supported:**
  - Returns are 35 % lower after the original sample and 58 % lower after publication, both
    highly significant.
  - This is very close to McLean and Pontiff's estimates of about 26 % and 58 %, on a
    larger set of predictors (160 here against their 97) and with more than a decade of
    additional data.
  - The extra decline at publication is significant for "clear" predictors (p = 0.039) and
    borderline for the broad set (p = 0.056).
- **H3 is supported:**
  - After publication, the average predictor still earns a positive gross long-short return:
    the composite earns 0.68 % per month (t = 6.0), and 87 % of predictors are positive.
  - Publication roughly halves the anomalies, but does not remove them, *before costs*.

## 6. Limitations

- **In-sample tests are biased upward by construction.** Each predictor was published because
  it worked in that sample, with that sign.
- **The publication year is a proxy.** Post-publication starts the January after it. Working
  papers circulate earlier, which biases against finding a decay at publication.
- **Calendar time is not controlled.** The post-publication months fall mostly in 2000–2025.
  Part of the decay may be a general decline of anomaly returns over time, not publication
  itself; there are no time fixed effects here. McLean and Pontiff address this with time
  trends; this is recorded as a possible extension. *Addressed in section 7: with a trend
  the decay hardly changes; with month effects it halves and remains significant.*
- **No trading costs.** These are gross paper-portfolio returns, and many anomalies are costly
  to trade. Net survival is a separate question (Chen and Velikov 2023), recorded in
  `docs/IDEAS.md`.
- **Overlap.** Predictors are correlated and overlap heavily. Month clustering and BY account
  for this statistically, but the counts are not counts of independent effects.
- **Exclusions.** 6 predictors with gaps were excluded and 10 have small gaps; results depend
  on this OSAP release (hashes above).

## 7. Second round (phase 13.4)

Run on 2026-12-11 with the same OSAP files (hashes in section 2), universes, exclusions and
settings as sections 2–3. Design note:
[`docs/design/13.4-factor-zoo-again.md`](../design/13.4-factor-zoo-again.md), approved
2026-12-10.

### 7.1 What was seen before

The second round is **not blind.** H1–H3 and every number in sections 4–6 were known when its
hypotheses were written. What was fixed before its own numbers existed:

- the hypotheses H4–H6 below;
- the settings: block length 6, 6 HAC lags, 2,000 resamples, α = 0.05, seed 20261210;
- the groups for H6, from the documentation's `Cat.Data` only.

No Romano-Wolf count, no decay with calendar controls and no decay by category had been
computed. The trial ledger of `study3-factor-zoo` now counts **4 configurations**: the two of
the first round and the two below.

### 7.2 Hypotheses (pre-registered)

- **H4 (descriptive).** How many predictors are significant in their original samples under
  Romano-Wolf's stepdown at 5 %, two-sided, next to Holm, BH and BY. Romano-Wolf uses the
  dependence between predictors, so it *may* reject more than Holm; no direction was claimed.
  The same count after publication is context, not part of H4.
- **H5.** The post-publication coefficient stays negative, with a two-sided p ≤ 0.05, under two
  controls for calendar time: (a) a linear trend, McLean and Pontiff's own check; (b) month
  fixed effects.
- **H6.** The post-publication coefficient is the same in every data category (Accounting,
  Price, Analyst, and the other five pooled as *Other*); a Wald test at 5 %, no direction
  claimed.

### 7.3 Specification

- **Romano-Wolf on an unbalanced panel:**
  - Calendar months are drawn jointly for all predictors by one circular block bootstrap,
    blocks of 6, which keeps their cross-sectional dependence.
  - Each predictor keeps the drawn months where it has a return; its draw is studentized with
    the same Bartlett HAC error (6 lags) as its sample statistic.
  - A draw that leaves a predictor fewer than 3 months is *thin*: it counts against rejection
    (+∞), a conservative rule fixed in advance.
  - The HAC error of a draw whose blocks are cut at the window's edge is an approximation.
- **Trend:** the decay regression of section 3 plus calendar time in decades, common to all
  predictors.
- **Month effects:** predictor and month fixed effects, by alternating projections; errors
  still clustered by month. β_pp is then identified only by comparing, within the same month,
  predictors in different phases.
- **By category:** one post-sample and one post-publication coefficient per group, predictor
  fixed effects, month clusters; H6 is the Wald F test of three restrictions with (3, G − 1)
  degrees of freedom.

**Reproduce** (about 40 seconds each):

```bash
uv sync --extra parquet
uv run qrlab run configs/studies/factor_zoo_clear_round2.toml
uv run qrlab run configs/studies/factor_zoo_broad_round2.toml
```

### 7.4 Results

#### H4 — Romano-Wolf

| Rule (in sample) | Clear (160 tested) | Clear + likely (206 tested) |
|---|---:|---:|
| Holm (section 4) | 83 (51.9 %) | 88 (42.7 %) |
| Benjamini–Yekutieli (section 4) | 113 (70.6 %) | 117 (56.8 %) |
| **Romano-Wolf** | **59 (36.9 %)** | **57 (27.7 %)** |

- **Romano-Wolf rejects fewer than Holm,** in both universes, and its rejections are a subset
  of Holm's.
- **Its bar is higher:** in "clear", every predictor with |t| ≥ 4.19 is rejected and none with
  |t| ≤ 4.12; in "clear and likely", 4.49 and 4.29. Holm's last rejection is near |t| = 3.5.
- **Why:** Holm turns each t into a p-value with the normal distribution, at levels near 1 in
  3,000. The bootstrap estimates that far tail from the data instead, and finds it heavier. A
  diagnostic on the same draws, recorded in the design note (13.4c results) rather than in the
  run's outputs, shows this: each predictor's bootstrap t is well calibrated in the body, but
  exceeds ±3.6 about five times as often as a normal variable would (long-short returns have
  a median excess kurtosis of 3.5). The dependence that Romano-Wolf exploits matters less here
  than this tail.
- **Thin draws:** none in sample for "clear"; 3 single cells for "clear and likely" (the three
  analyst recommendation predictors), too few to move any adjusted p-value.

**After publication (context):** **0** predictors in both universes, against 8 and 10 under Holm.
This zero is **forced by the thin-draw rule**, not by the data:

- Activism1 has only 14 post-publication months (Activism2 likewise in the broad universe).
  It is thin in 108 of the 2,000 draws ("clear"; 118 in "clear and likely").
- Each thin draw counts as +∞ for every step of the stepdown, so no adjusted p-value can fall
  below (108 + 1)/2,001 = 0.054. The smallest adjusted p-value is exactly that: 0.0545 (0.0615
  in the broad universe).
- Six "clear" predictors have post-publication |t| above 4; the zero says nothing about them.

The rule was fixed to be conservative and it was; for the post-publication period it makes the
count uninformative. A better treatment of very short windows is recorded in `docs/IDEAS.md`.

#### H5 — Decay with calendar time controlled

Coefficients in % per month, standard errors in brackets; decays as a share of the pooled
in-sample mean (0.740 % "clear", 0.672 % "clear and likely").

**Clear (main):**

| Specification | β post-sample (p) | β post-publication (p) | Decay post-sample | Decay post-publication | Post-pub minus post-sample (p) |
|---|---:|---:|---:|---:|---:|
| Predictor effects (section 4) | −0.257 (0.074), 0.0006 | −0.432 (0.063), < 0.0001 | −34.7 % | −58.4 % | −0.175, 0.039 |
| + linear trend | −0.229 (0.072), 0.0016 | −0.383 (0.088), < 0.0001 | −30.9 % | −51.8 % | −0.155, 0.103 |
| + month effects | −0.170 (0.065), 0.0084 | **−0.202 (0.080), 0.012** | −23.0 % | **−27.3 %** | −0.031, 0.62 |

**Clear and likely (robustness):**

| Specification | β post-sample (p) | β post-publication (p) | Decay post-sample | Decay post-publication | Post-pub minus post-sample (p) |
|---|---:|---:|---:|---:|---:|
| Predictor effects (section 4) | −0.237 (0.065), 0.0002 | −0.376 (0.056), < 0.0001 | −35.3 % | −55.9 % | −0.139, 0.056 |
| + linear trend | −0.209 (0.068), 0.0024 | −0.325 (0.089), 0.0003 | −31.0 % | −48.3 % | −0.116, 0.16 |
| + month effects | −0.204 (0.059), 0.0005 | **−0.212 (0.083), 0.011** | −30.4 % | **−31.6 %** | −0.008, 0.90 |

- **The trend itself is small and not significant:** −0.015 % per month per decade (s.e.
  0.023 %, p = 0.51) in "clear", −0.016 % (p = 0.50) in "clear and likely". Adding it barely
  moves the decay.
- **Month effects halve the post-publication coefficient,** from −0.43 % to −0.20 % per month
  in "clear": about half of the raw decline coincides with months in which all anomalies earn
  less. What is left is still negative and significant at 5 %.
- **The extra step at publication does not survive.** Beyond the end of the original sample,
  publication adds −0.175 % in section 4 (p = 0.039); with the trend p = 0.10, with month
  effects p = 0.62. Once calendar time is controlled, returns are lower after the sample and
  about as low after publication.
- **Reading (b) with care.** Month effects absorb everything common to a month, including any
  zoo-wide effect of publication itself (for example more capital arbitraging anomalies in
  general as the literature grows). So (b) is a strict control, which may also remove part of
  what it is meant to isolate; (a) and (b) answer different questions.

#### H6 — Decay by data category

**Clear (main):**

| Group | Predictors | In-sample mean | β post-sample (p) | Decay post-sample | β post-publication (s.e.) | p | Decay post-publication |
|---|---:|---:|---:|---:|---:|---:|---:|
| Accounting | 81 | 0.600 % | −0.121 (0.054) | −20.2 % | −0.319 (0.060) | < 0.0001 | −53.1 % |
| Price | 36 | 1.055 % | −0.357 (0.030) | −33.8 % | −0.665 (0.117) | < 0.0001 | −63.0 % |
| Analyst | 11 | 0.836 % | −0.361 (0.064) | −43.2 % | −0.497 (0.173) | 0.0040 | −59.5 % |
| Other | 32 | 0.593 % | −0.457 (0.0003) | −77.0 % | −0.412 (0.118) | 0.0005 | −69.5 % |

Wald test of equal post-publication coefficients: **F(3, 1193) = 2.75, p = 0.042.**

**Clear and likely (robustness):**

| Group | Predictors | In-sample mean | β post-sample (p) | Decay post-sample | β post-publication (s.e.) | p | Decay post-publication |
|---|---:|---:|---:|---:|---:|---:|---:|
| Accounting | 97 | 0.570 % | −0.113 (0.035) | −19.8 % | −0.303 (0.055) | < 0.0001 | −53.2 % |
| Price | 44 | 0.898 % | −0.375 (0.019) | −41.7 % | −0.558 (0.106) | < 0.0001 | −62.2 % |
| Analyst | 16 | 0.729 % | −0.156 (0.318) | −21.4 % | −0.446 (0.143) | 0.0019 | −61.1 % |
| Other | 49 | 0.566 % | −0.383 (0.0002) | −67.7 % | −0.296 (0.093) | 0.0016 | −52.3 % |

Wald test: **F(3, 1199) = 2.15, p = 0.092.**

- **Every group decays,** significantly, after publication: by 52–70 % of its in-sample mean.
- **In "clear" the equal-coefficient null is rejected at 5 %** (p = 0.042); in "clear and
  likely" it is not (p = 0.092).
- **The difference is in level more than in proportion.** Price predictors lose 0.67 % per
  month against 0.32 % for Accounting, but they also earned more in sample (1.06 % against
  0.60 %), and their relative decays are close (−63 % and −53 %). H6 tests the coefficients in
  return units, as pre-registered, not the relative decays.
- **Analyst is small** (11 predictors after the exclusions; 13 before) and its coefficients are
  the least precise.

### 7.5 Conclusions of the second round

- **H4:** Romano-Wolf is *stricter* than Holm here: 37 % of "clear" predictors pass, against
  52 %. The first round's statement that "roughly a third to a half" would not have cleared a
  multiple-testing bar widens: under Romano-Wolf, 63 % would not. Which bar is closer to right
  turns on the far tail of the t-statistic, which Holm takes as normal and the bootstrap
  estimates; this round does not settle it. The post-publication count is uninformative
  (section 7.4).
- **H5 is supported** under both controls, in both universes. With a trend the decay hardly
  changes (−52 % against −58 %). With month effects it halves (−27 %), and remains
  significant at 5 %. The *extra* decline at publication, beyond the end of the sample, does
  not survive either control.
- **H6:** weak evidence that decay differs by category: rejected at 5 % in the main universe
  (p = 0.042), not in the robustness universe, and mostly a difference of level, not of
  proportion.

**What changes in sections 4–6:**

- Section 5's H2 bullet *"the extra decline at publication is significant for 'clear'
  predictors (p = 0.039)"* does not hold once calendar time is controlled.
- The *Calendar time is not controlled* limitation is addressed: part of the decline is common
  to all anomalies in a month, and the rest survives.

**What does not change:**

- Returns are lower after the original sample and after publication, also within the same
  month.
- H1's counts and H3's composites: the second round does not revisit them.

### 7.6 Limitations of the second round

- **Not blind.** H1–H3 were known (section 7.1).
- **Approximate studentization.** HAC on drawn months with cut blocks is an approximation; the
  size check on synthetic data bounds it, it does not prove it. The block length, 6, is a
  choice, not a calibration (`docs/IDEAS.md`).
- **The thin-draw rule** makes the post-publication Romano-Wolf count uninformative.
- **Month effects may over-control,** as section 7.4 explains.
- **Still gross returns, no trading costs.**

## References

- Chen, A. Y. and Zimmermann, T. (2022). Open source cross-sectional asset pricing. *Critical
  Finance Review* 11(2).
- Harvey, C. R., Liu, Y. and Zhu, H. (2016). … and the cross-section of expected returns.
  *Review of Financial Studies* 29(1).
- McLean, R. D. and Pontiff, J. (2016). Does academic research destroy stock return
  predictability? *Journal of Finance* 71(1).
- Benjamini, Y. and Yekutieli, D. (2001). The control of the false discovery rate in multiple
  testing under dependency. *Annals of Statistics* 29(4).
- Chen, A. Y. and Velikov, M. (2023). Zeroing in on the expected returns of anomalies. *Journal
  of Financial and Quantitative Analysis* 58(3).

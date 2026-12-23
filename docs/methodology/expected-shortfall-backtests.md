# Backtests of expected shortfall

A value-at-risk (VaR) forecast says how often a loss should be exceeded. Expected shortfall (ES)
says how large the loss is, on average, when it is. Counting exceptions tests the first and says
nothing about the second: a model can be exceeded exactly as often as it should and still
understate every one of those losses.

## How it goes wrong

`configs/experiments/example_risk_report_es.toml` forecasts a synthetic portfolio with the normal
model, which is wrong by construction: the returns have fat tails (Student-t with 4 degrees of
freedom) and volatility that clusters. Over 2,000 one-day forecasts at 97.5 %:

| Check | Result |
|---|---|
| Losses beyond the VaR | 47, against 50 expected |
| Kupiec's test of that number | p-value 0.66 |
| Basel zone | green |
| Z1, the size of those losses | −0.27, p-value 0.0001 |
| Z2, their number and size | −0.19, p-value 0.09 |

The number of exceptions is right. Their size is not: they are about 27 % larger than the ES
forecast, and only Z1 sees it clearly.

## The two tests

Acerbi and Székely (2014). With returns $X_t$, forecasts $VaR_t$ and $ES_t$ (positive losses),
$\alpha = 1 - \text{confidence}$, hits $I_t = 1$ when $X_t < -VaR_t$, and $N = \sum I_t$ over $T$
dates:

$$Z_1 = \frac{1}{N}\sum_t \frac{X_t I_t}{ES_t} + 1, \qquad
Z_2 = \frac{1}{T\alpha}\sum_t \frac{X_t I_t}{ES_t} + 1.$$

- **Z1 asks whether the losses beyond the VaR are as large as the ES says.** It does not look at
  their number, and it is not defined when there is none.
- **Z2 asks whether they are as many and as large as forecast.** It does not say which of the two
  went wrong.
- **Both are 0 on average when the forecast is right**, and negative when the ES is too small.
  They are one-sided: an ES that is too large passes.

The p-value is simulated. Each simulated history draws every date's return from that date's
forecast, and the p-value is the share of histories with a statistic at least as low as the
observed one, $(1 + \#\{Z^{(i)} \le Z\})/(M + 1)$.

## The Basel zones

The report also gives the Basel traffic-light zone (MAR99.17) of the number of exceptions. With
$F$ the binomial distribution function, the zone is green while $F(x) < 95\,\%$, amber from
95 % and red from 99.99 %. At 99 % over 250 days, amber starts at 5 exceptions and red at 10.

- **The rule is Basel's for daily VaR at 99 %.** qrlab applies the same two thresholds to any
  number of forecasts and any confidence, and says so in the table and in the notice.
- **No capital multipliers:** they belong to a bank's capital.

## How often the tests reject

The p-value takes the forecast as given, but a forecast is estimated. This table is how often
each test rejects at the 5 % level, over 500 forecasts. A right model should give 5 %.
`uv run python scripts/es_backtest_rejections.py` reproduces it (1,000 repetitions, 999 draws; the
simulation error at 5 % is 0.7 points).

| Data | Forecast | Confidence | Window | Z1 | Z2 |
|---|---|---|---|---|---|
| normal | the true law | 97.5 % | – | 4.7 % | 4.7 % |
| normal | normal | 97.5 % | 250 | 5.6 % | 2.9 % |
| normal | historical | 97.5 % | 250 | 5.5 % | 3.2 % |
| normal | historical | 97.5 % | 1,000 | 8.0 % | 5.1 % |
| normal | historical | 99 % | 500 | **14.1 %** | 4.2 % |
| Student-t, ν = 4 | historical | 97.5 % | 250 | 9.2 % | 5.1 % |
| Student-t, ν = 4 | normal (wrong) | 97.5 % | 250 | **88.4 %** | 29.7 % |

- **Z2 stays close to its level, or below it,** with a suitable model.
- **Z1 can reject a historical ES too often:** in three of its four rows here. The fourth, 5.5 %,
  is within the simulation error of 5 %. The estimate averages the worst returns, and the last of
  them is the VaR itself, so it is too small on average. For an
  exponential tail the excess over the VaR is short by a fifth at 99 % with 500 returns (five in
  the tail), and by 4 % at 97.5 % with 1,000 (twenty-five). Z1 detects a real defect, but of the
  estimate, not of the idea behind the model. The report's notice gives the number of returns in
  the tail.
- **Z1 is the test that sees fat tails.** It catches the normal model on Student-t data far more
  often than Z2.

### On short histories

A personal portfolio may have 60 monthly forecasts instead of 500 daily ones. The same test, with
999 draws and 1,000 simulated histories, on normal returns with the historical model:

| Returns | Confidence | Returns in the tail | Z1 | Z2 |
|---|---|---|---|---|
| 60 months, then 60 forecasts | 95 % | 3 | **31.4 %** | 4.8 % |
| 60 months, then 120 | 95 % | 3 | **40.2 %** | 2.1 % |
| 104 weeks, then 156 | 95 % | 5.2 | 7.1 % | 5.3 % |
| 250 days, then 500 | 99 % | 2.5 | **23.6 %** | 6.6 % |

Z2 still works, and sees a risk one and a half times the forecast 86 % of the time in 60 months. Z1
does not. So the kind `portfolio_report` gives no p-value for Z1 when the historical model has fewer
than 10 returns in the tail, and says why.

## How qrlab prevents it

- **Only past data.** Every forecast uses the `window` returns before its date
  ({py:func}`qrlab.risk.rolling_tail_laws`, {py:func}`qrlab.risk.garch_tail_laws`), and the
  results are tagged `out_of_sample`.
- **The tests use the model's own tail,** for every method, also where the forecast is a set of
  past returns with atoms.
- **`draws` and `seed` are explicit,** with no default. Fewer than 999 draws are refused.
- **All the p-values are shown,** Kupiec's and Christoffersen's too, and none is picked.
- **Refusals instead of silent answers.** The ES tests do not run, and say why, when on any date:
  - the ES does not exist (an extreme-value tail with $\xi \ge 1$). Skipping those dates would
    drop the very ones on which the model sees the heaviest tail;
  - the VaR or the ES is not a loss.

## What guards it

- `tests/unit/risk/test_es_backtest.py`:
  - the design note's hand examples, with an exact binomial p-value;
  - every tail law against its method's VaR and ES, and against SciPy's integral of its tail;
  - the paper's critical values (Table 4) and powers (Table 1);
  - the tests' size when the law is true;
  - all of Basel's Table 2;
  - `test_a_return_never_moves_its_own_forecast`.
- `tests/unit/experiments/test_risk_report_es_backtest.py`: the report equals the library for all
  nine models, and the zones match a hand-calculated case.
- `tests/unit/experiments/test_portfolio_report_es.py`: the same in the portfolio report, with a
  hand-calculated report, two exact p-values and the rule for a short tail.

## What remains uncovered

- **Hits that cluster.** The simulated dates are independent. A model that misses volatility
  clustering has its hits in bunches, and the p-values are then too small. Christoffersen's
  independence test stays next to them for that reason: in the example above its p-value is 0.03.
- **Estimation error** is not in the p-values, as the table shows.
- **Several tests on one model** are several looks at it. Nothing corrects for that.
- **A large p-value is not proof** that the ES is right.

## Sources

- C. Acerbi and B. Székely (2014), *Backtesting Expected Shortfall*, MSCI.
- Basel Committee, *Basel Framework*, MAR99, version in force from 1 January 2023.
- P. Kupiec (1995) and P. Christoffersen (1998), for the tests of the VaR.

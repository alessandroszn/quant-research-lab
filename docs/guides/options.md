# Option pricing

`qrlab` values European options with Black-Scholes-Merton or, on a futures price, with
Black-76, gives their Greeks in stated units, and checks every value a second way inside the
run (design note `docs/design/17.1-foundations-and-black-scholes.md`). It is for research and
learning: **a model value is not a market quote, and nothing here is investment advice.**

## A run

An analysis is a config of the kind `option_pricing`. The example values six options on a
synthetic euro index:

```bash
uv run qrlab run configs/experiments/example_option_pricing.toml
```

```toml
[parameters]
model = "black_scholes"          # or "black76" on a futures price
underlying = "A euro equity index (synthetic)"
currency = "EUR"
valuation_date = 2026-01-02
spot = 4200.0
volatility = 0.18
day_count = "ACT/365F"           # or "ACT/360"

[parameters.rates]               # continuously compounded zero rates
type = "flat"
rate = 0.025

[parameters.dividends]           # optional: a yield, or cash amounts on dates
type = "yield"
rate = 0.03

[[parameters.contracts]]
name = "call_4200"
type = "call"
strike = 4200
expiry = 2026-12-18
market_price = 250.0             # optional: inverted into an implied volatility
```

A **rate curve** is typed by maturity, linear in the rate between maturities. Below its first
maturity it either refuses or holds the first rate flat, as you choose:

```toml
[parameters.rates]
type = "curve"
maturities = [0.25, 0.5, 1.0, 2.0]
rates = [0.040, 0.039, 0.037, 0.035]
below_first = "flat"
```

**Cash dividends** use the escrowed model: the spot minus their present value. Hull calls it
an approximation, and the run's notice says so.

```toml
[parameters.dividends]
type = "cash"
payments = [{ date = 2026-03-16, amount = 0.9 }, { date = 2026-09-15, amount = 1.1 }]
```

The same analysis is a form in the desktop app, on the *Options* screen under *Advanced
research*. Its results page opens on a chart of each contract's value today and payoff at
expiry across the spot, with a cursor that reads the values at any spot. The `profiles` table's
own chart gives delta, gamma and vega the same way.

## What a run writes

| Table | What |
|---|---|
| `prices` | per contract: the value, delta, gamma, vega, theta, rho, d1 and d2 |
| `checks` | each value recomputed a second way, with the difference and the tolerance |
| `profiles` | per contract: the value today, the payoff at expiry, delta, gamma and vega over 41 spots from half to one and a half times the spot |
| `implied` | when contracts give a `market_price`: the volatility that reproduces it, or why none does |

The run also prints one sentence: *6 contracts valued; all 39 checks are within their
tolerance.*

**The units of the Greeks** are written in every table:

- delta and gamma per unit of the underlying;
- vega per 1.00 of volatility, and `vega_per_point` per point (0.01);
- theta per year, and `theta_per_day` per calendar day of the day count. It is the change in
  value as the valuation date moves on, with the spot, the volatility and each cash flow's
  zero rate held;
- rho per 1.00 of a parallel shift of the zero rates.

## The value and its payoff

![Value today and payoff at expiry](../_static/options/value-and-payoff.png)

**The value today lies above the payoff near the strike: that gap is the time value.** Deep
in the money it can lie below.

- **The call:** with a dividend yield above the rate, as in this example (3 % against
  2.5 %), the call is worth about S e^(−qT) − K e^(−rT), less than S − K. A European option
  cannot be exercised early to collect that difference.
- **The put:** at low spots it is worth about K e^(−rT) − S e^(−qT), less than K − S while the
  rate is positive.

## Delta and gamma

![Delta and gamma across the spot](../_static/options/delta-and-gamma.png)

**The call's delta and the put's differ by e^(−qT) at every spot** (put-call parity), so their
gamma is the same. Gamma is highest a little below the strike and falls on both sides: the
value bends most where the option is closest to at the money.

## American options, barriers and numerical methods

With `method`, the same analysis values **American** options (`style = "american"`) and,
on the grid, **barrier** options, by the numerical methods of 17.2:

```toml
[parameters]
method = "crank_nicolson"        # or "binomial" / "trinomial" with steps = 200

[parameters.grid]
spot_steps = 100
time_steps = 100

[[parameters.contracts]]
name = "put_american"
type = "put"
style = "american"
strike = 50
expiry = 2026-06-01

[[parameters.contracts]]
name = "call_down_and_out_45"
type = "call"
strike = 50
expiry = 2026-06-01
barrier = { type = "down_and_out", level = 45 }
```

The examples `example_option_pricing_american.toml` (on the grid) and
`example_option_pricing_trees.toml` (on a tree) value Hull's American put. Besides `prices`,
`checks` and `profiles`, a numerical run writes `convergence`, the value as the steps grow,
and for American options `exercise_boundary`. The app draws both.

![The European put's value as the steps grow](../_static/options/convergence.png)

**A numerical value's error is part of the answer.** The tree's value jumps about at few
steps (the saw-tooth: the strike falls between the tree's nodes differently as the steps
change) before it settles. The grid's value rises smoothly, at second order. Both approach
Black-Scholes.

So every check's tolerance is measured on the method's own values: three times the largest
change between consecutive rungs from a quarter to twice the chosen steps. It is not a fixed
hope. On 312 European cases, a single doubling of the steps under-estimated the error. The
band of four rungs covered it everywhere, at most 73 % of the tolerance on the trees and 24 %
on the grid.

![American and European puts](../_static/options/american-and-european.png)

**The American put is worth more than the European one: the early-exercise premium.** Deep in
the money it lies on its payoff, where exercising now beats waiting. The European put lies
below its payoff there, as section *The value and its payoff* explains.

![The American put's early-exercise boundary](../_static/options/exercise-boundary.png)

**Below the critical spot, the put is exercised at once.** The boundary rises towards the
strike as expiry nears, but reaches it only at expiry: close to it, it moves like
K(1 − σ√(τ ln(1/τ))). On a grid of 100 spot steps it moves in the grid's steps.

## Monte Carlo

With `method = "monte_carlo"`, the same contracts are estimated by simulation (design note
17.3). Every technique is stated, none is a default, and the run needs a seed:

```toml
[experiment]
seed = 17

[parameters]
method = "monte_carlo"

[parameters.monte_carlo]
paths = 16384            # per scrambling with Sobol: a power of two
generator = "sobol"      # or "pseudo"
replications = 16        # Sobol only: independent scramblings
antithetic = false
control_variate = true
```

**A Monte Carlo value is an estimate, so every number has its standard error.** The prices
table gives each value and each Greek with its own, and the price's 95 % interval. Each
contract draws its own numbers from the seed and its name, so adding a contract changes no
other value.

The examples `example_option_pricing_monte_carlo.toml` (pseudo-random, with antithetic pairs
and a control variate) and `example_option_pricing_sobol.toml` (16 scramblings of Sobol
points, with the control) value the textbook call and put: spot and strike 100, one year,
rate 5 %, volatility 20 %. Besides `prices`, `checks` and `profiles`, a Monte Carlo run writes:

- `convergence`: the estimate and its 95 % band as the paths double;
- `variance_reduction`: the price six ways;
- `greeks`: each Greek by each estimator.

![The standard error against the numbers drawn](../_static/options/monte-carlo-error.png)

**Pseudo-random numbers fall as 1/√N; Sobol points fall faster.** The dashed line is the
plain estimator's exact error, 14.72/√N for the call. Antithetic pairs and the control put
the pseudo-random line about five times lower, at the same slope. On Sobol points the error
falls about as N^(−1.05).

A single scrambling of Sobol points has no error estimate. So the run draws several
independent scramblings, and their spread gives the standard error (Student-t, with one
degree of freedom fewer than the scramblings).

![What each technique saves](../_static/options/variance-reduction.png)

**What each technique saves is measured on the run, not assumed.** The variance ratio is how
many times fewer paths a technique needs than plain pseudo-random numbers, at the same count
of numbers. On the call:

| Technique | Variance ratio |
|---|---|
| antithetic pairs | about 2 |
| the control variate (the discounted terminal price) | about 7 |
| both | about 28 |
| Sobol, 16 × 4,096 points | about 8,000 |

On the put struck at 90, far less of the payoff moves with the terminal price, so the control
saves less. On Sobol points it even costs a little. A measured table shows that; an assumed
one would not.

![Pathwise against likelihood ratio](../_static/options/pathwise-and-likelihood.png)

**Two ways to a Greek, on the same paths.**

- **Pathwise** differentiates each path's payoff. Gamma uses the mixed estimator, which
  applies the likelihood ratio to the pathwise delta, because the payoff's kink has no second
  derivative.
- **The likelihood ratio** differentiates the density instead. It needs no derivative of the
  payoff, which digital options will need (17.4).

Plain, the likelihood ratio needs 6 to 13 times the paths. The variance reduction changes
the ranking for delta. With antithetic pairs and the control, a pair's likelihood-ratio delta
moves almost exactly with the control, which then removes nearly all its variance, about ten
times below the pathwise one. The `greeks` table gives each estimator's variance per path, so
the comparison is the run's own.

## Exotic options

A contract may carry an exotic `payoff`, and a barrier its `rebate` and `monitoring` (design
note 17.4):

```toml
[[parameters.contracts]]
name = "asian_call"
type = "call"
strike = 100
expiry = 2027-01-02
payoff = { kind = "asian", average = "arithmetic", fixings = 12 }

[[parameters.contracts]]
name = "down_and_out_weekly"
type = "call"
strike = 100
expiry = 2027-01-02
barrier = { type = "down_and_out", level = 90, monitoring = 52, rebate = 0 }

[[parameters.contracts]]
name = "lookback_floating"
type = "call"
expiry = 2027-01-02
payoff = { kind = "lookback", strike = "floating", extreme = 95 }
```

The payoffs are `digital` (`pays = "cash"` with an `amount`, or `"asset"`), `asian`
(`geometric` or `arithmetic`, on equally spaced `fixings`), `lookback` (`fixed` or `floating`
strike, with the running `extreme` seen so far) and `compound` (an option on a call or a put,
with its strike and expiry). A floating-strike lookback has no `strike`: its running extreme is
the strike. Without `monitoring` a path is watched continuously. A run values exotic
contracts or vanilla ones, not both.

**Which method values which payoff:**

| Payoff | Closed form | Trees | Crank-Nicolson | Monte Carlo |
|---|---|---|---|---|
| barrier, continuous | yes | — | yes, no rebate | yes (the Brownian bridge) |
| barrier, on dates | an approximation (BGK) | — | — | yes, exact |
| barrier, for part of the life | yes | — | yes | yes (the Brownian bridge) |
| double barrier, continuous | yes | — | yes | yes (the Brownian bridge) |
| double barrier, on dates | — | — | — | yes, exact |
| digital | yes | — | yes | yes |
| Asian, geometric | yes | — | — | yes |
| Asian, arithmetic | — | — | — | yes (geometric control) |
| lookback, continuous | yes | — | — | yes (the Brownian bridge) |
| lookback, on dates | — | — | — | yes, exact |
| compound | yes | — | — | yes (two stages) |

A cell with — is refused when the run is checked, naming the methods that can. The examples
are `example_option_pricing_exotics.toml` (every payoff in closed form, each parity with both
its sides) and `example_option_pricing_exotics_mc.toml` (by Monte Carlo, on the textbook
market).

![The down-and-out call watched on dates](../_static/options/monitoring-matters.png)

**Watched on dates, a knock-out is worth more.** Fewer dates can see the barrier. The
down-and-out call with its barrier at 90 is worth 8.67 watched continuously, and 9.55, 9.18
and 8.90 watched monthly, weekly and daily. Broadie, Glasserman and Kou's shift of the
barrier closes the gap here, within the estimates' error. It is an approximation, though, and
the validation page shows a case where it is off by 22 standard errors: an up-and-out call
struck below its barrier, watched on 12 dates. So a barrier watched on dates by the closed form
is labelled an approximation, and Monte Carlo, which watches the dates themselves, is the
exact value.

**Two levels, or part of the life** (design note 21.4). A double barrier has a level below the
spot and one above. A single barrier can be watched only until a date, or only from one:

```toml
barrier = { type = "double_knock_out", lower = 80, upper = 130 }
barrier = { type = "down_and_out", level = 90, watched_until = 2026-07-02 }
barrier = { type = "down_and_out", level = 90, watched_from = 2026-07-02, at_start = "beyond_knocks" }
barrier = { type = "down_and_out", level = 90, watched_from = 2026-07-02, at_start = "crossing_only" }
```

With `watched_from` the run must say what a price already beyond the level does on that date:
`beyond_knocks` ends (or starts) the option at once, `crossing_only` waits for a later crossing,
from either side. Real contracts use both, and there is no default, because they can be far
apart. For options struck at 100 with a barrier at 90, one year, rate 5 %, yield 2 % and
volatility 25 %, watched from July:

| Contract | Call | Put |
|---|---:|---:|
| Vanilla | 11.1238 | 8.2268 |
| Out below 90, whole life | 8.1388 | 0.0868 |
| Out below 90, until 2 July | 8.3502 | 1.3857 |
| Out below 90, from 2 July, beyond knocks | 10.1518 | 0.1315 |
| Out below 90, from 2 July, crossing only | 10.1518 | 3.3937 |
| Out at 80 and 130 | 1.8816 | 1.0813 |

Each value by formula is checked by a second one: the images against the sines for a double
barrier, one integral over the price on the window's date for the others. These barriers take no
rebate and no American exercise, and Heston and the trees refuse them. The example is
`example_option_pricing_double_barriers.toml`.

![The arithmetic Asian's controls](../_static/options/geometric-control.png)

**The right control is worth a thousand times the paths.** An arithmetic Asian option has no
closed form, but the geometric average on the same fixings has one, and the two move almost
together (a correlation of 0.9996). With the geometric payoff as control, the variance ratio
is about 1,300; with the terminal price, 17.3's control, it is 3. On Sobol points with the
geometric control it is about 27,000.

![A cash digital across the spot](../_static/options/digital-across-spot.png)

**A payoff that jumps needs the likelihood ratio.** A digital's pathwise delta is zero on every
path, since its payoff is flat on either side of the strike. The likelihood ratio
differentiates the density instead, and lies on the closed form's delta across the spot. The
same holds for a barrier watched on dates. Payoffs that are continuous in the spot (Asian,
lookback, compound, a continuous barrier) take central bumps on the same numbers. By Monte
Carlo an exotic run gives delta and vega, each with its error; gamma, theta and rho are not
estimated.

## Volatility surfaces

The kind `vol_surface` (design note 17.5) fits an implied-volatility surface to quotes on one
date. It checks the surface for static arbitrage, derives Dupire's local volatility from it
and values contracts under that.

**The quotes.** qrlab fetches none: no source with clear free terms was found (see
[the data-sources guide](data-sources.md)). A run takes one of two sources:

- **synthetic quotes:** a stated SSVI surface, Black-76 prices, a seeded noise and a bid-ask
  spread, labelled SYNTHETIC in the notice and the figures;
- **a CSV the owner imports,** with the columns expiry, strike, type, bid and ask. It must sit
  in the git-ignored `data/` folder (a file elsewhere is refused), and its hash goes in the
  run record.

**From each expiry's quotes,** the run takes:

- **the discount factor and the forward,** from put-call parity over the six strikes nearest
  the money; where fewer than two strikes have both a call and a put, from a stated rate and
  yield, and the notice names those expiries;
- **the out-of-the-money option at each strike,** at its mid, with Black-76's implied
  volatility on that forward. A quote with no bid, an ask below the bid, a mid outside its
  no-arbitrage bounds or a past expiry is refused, and the `quotes` table gives the reason. An
  expiry with fewer than five such quotes is left out: SVI has five parameters.

**The fit** is raw SVI per expiry (`fit = "svi"`) or one SSVI surface (`fit = "ssvi"`).

**The `checks` table:**

- **butterfly:** g on 6,001 points of log-moneyness from −3 to 3 in each expiry;
- **calendar:** total variance across each pair of expiries;
- **forwards:** on synthetic quotes, the forwards against the true ones;
- for each violation, whether it lies inside the quoted strikes.

A surface with arbitrage is reported, not repaired. Local volatility, the round trip and the
prices are then refused where Dupire is not defined, row by row, with the reason.

**Two examples, on the same synthetic quotes:** five expiries, eight strikes each, noise of 0.2
volatility points and a spread of 1 point.

![Synthetic quotes and their raw SVI fits](../_static/options/smiles.png)

**`example_vol_surface_svi.toml` fits raw SVI per expiry, and its wings have arbitrage.**

- Each expiry fits its quotes within 0.05 to 0.15 points, every fitted value inside the bid-ask
  range.
- Yet three checks fail, all beyond the quoted strikes:
  - at one year, g falls to −0.042 at k = 1.14: a negative density;
  - the one-year and two-year slices cross, and so do the first two expiries.
- So the contracts are refused, and so is the round trip for 16 of the 40 quotes, each naming
  the point and the condition.

![The butterfly check at one year](../_static/options/arbitrage-found.png)

**`example_vol_surface.toml` fits SSVI, which is free of static arbitrage by construction.**

- It recovers the true ρ, −0.603 against −0.6, and fits within 0.13 to 0.23 points.
- Every check passes, and the forwards are recovered to 2e-15.
- **The round trip:** each quote valued under local volatility on the grid returns the
  surface's own implied volatility, within 0.02 points; by Monte Carlo, within 2.5 standard
  errors.
- **The contracts, one year, strike 100:**
  - the vanilla call is 8.986 under local volatility, against 8.988 by Black-Scholes at the
    strike's implied volatility: a vanilla option is the surface's own;
  - the down-and-out call with its barrier at 85 is 8.083 under local volatility, against
    8.482 at the strike's volatility. The skew raises the volatility near the barrier, so
    knocking out is likelier, and the option is worth 0.40 less. That gap is what the smile
    costs, and a single volatility cannot show it.

![Local against implied volatility](../_static/options/local-and-implied.png)

**Local volatility is steeper than implied volatility** across the strike, about twice the
slope near the money, as Dupire's formula implies.

- **Across time** it follows the forward variance between expiries. Total variance is linear
  in T between them, so local volatility jumps at each expiry; the figure samples it at and
  between them.
- **Its denominator is g of the butterfly check,** so where the check fails, local volatility
  does not exist.

## Stochastic volatility: Heston

Local volatility reprices every vanilla option on a surface, but it fixes how the smile moves.
Heston's model (design note 17.6) lets the variance itself be random and correlated with the
spot:

dS/S = (r − q) dt + √v dW₁,  dv = κ(θ − v) dt + σ√v dW₂,  dW₁ dW₂ = ρ dt.

- v₀ is today's variance and θ the long-run variance;
- κ is the speed of mean reversion;
- σ is the volatility of variance;
- ρ is the correlation of the spot and the variance.

The Feller condition 2κθ ≥ σ² keeps the variance above zero. It is reported, never required:
it fails in every published test case and in every calibration below.

**In `option_pricing`,** `model = "heston"` with `[parameters.heston]` values European
contracts under the model. There is no Black-Scholes volatility, so `volatility` is left out.

- **By the characteristic function** (`method = "closed_form"`):
  - every value is by the COS method and checked by Lewis's integral, a second route from the
    same characteristic function;
  - delta and gamma come from COS's series, and are checked against differences of Lewis's
    value;
  - `prices` also gives each value's Black-76 implied volatility, COS's two numerical errors,
    and the derivatives in each of the five parameters and in the rates. Heston has no single
    vega: ∂V/∂v₀ and ∂V/∂θ are separate;
  - `smile` gives the model's implied volatility across strikes at each expiry.
- **On paths** (`method = "monte_carlo"`, with `scheme` and `steps` in
  `[parameters.monte_carlo]`):
  - by Andersen's QE scheme, with or without its martingale correction, or by full-truncation
    Euler;
  - every value has its standard error and its bias, measured by halving the step on the same
    numbers;
  - barriers are allowed here, watched on dates or continuously with the Brownian bridge;
  - `step_bias` shows each contract at an eighth, a quarter, half and all of the steps, by the
    chosen scheme and by Euler.
- **On a grid** (`method = "adi"`, with `spot_steps`, `variance_steps`, `time_steps` and `scheme`
  in `[parameters.grid]`; design note 21.1):
  - Heston's equation is solved in the spot and the variance by an alternating-direction
    scheme: Hundsdorfer-Verwer or Craig-Sneyd, of second order in time, or Douglas, of first;
  - barriers are allowed, watched continuously and with no rebate, under one constant rate; a
    knock-out ends the grid exactly at its barrier, and a knock-in is the vanilla less the
    knock-out;
  - `prices` also gives delta, gamma, theta, ∂V/∂v₀, the grid's range and its **measured error**:
    three times the largest change from a quarter to twice the steps, plus the change on a grid
    1.5 times wider;
  - `convergence` shows each value on those four grids, and `profiles` reads the value, delta
    and gamma across the spot from the one grid.

**COS needs a range wide enough.** COS sums a cosine series on a truncated range of the log
return. The range here is set from the second and fourth cumulants. With the second alone, as
QuantLib's COS engine does, the range cuts off the left tail, which a negative correlation
makes fat. That error does not fall as terms are added: the run measures it in every value,
by valuing again on a range 1.5 times wider.

![COS's error against its terms](../_static/options/cos-range.png)

**`example_option_pricing_heston.toml` is Fang and Oosterlee's benchmark** (v₀ = 0.0175,
κ = 1.5768, θ = 0.0398, σ = 0.5751, ρ = −0.5711).

- **The values:** 5.785155 at one year and 22.318946 at ten, the printed values to within
  2e-9.
- **The checks:** COS is 4.2e-10 from Lewis, and all 16 checks pass.
- **The smile:** at one year the at-the-money implied volatility is 14.5 %. The variance
  starts low, at 13.2 %, and its expected average over the year is a volatility of 16.9 %;
  the variance's own randomness lowers the at-the-money value below that.

**`example_option_pricing_heston_mc.toml` is Andersen's case I on paths:**

- the parameters: v₀ = θ = 0.04, κ = 0.5, σ = 1, ρ = −0.9, over ten years;
- the Feller condition fails by 0.96, so the variance often reaches zero, which is what QE is
  built for;
- 2¹⁶ paths in antithetic pairs, 80 steps, with a control.

![The schemes' bias as the step shrinks](../_static/options/scheme-bias.png)

**What the example shows:**

- **The schemes' bias, shown, not quoted:**
  - QE with the martingale correction is within 0.17 of COS's 13.0847 even at a step of a
    year, and within 0.02, its noise, from a quarter of a year;
  - full-truncation Euler is 6.6 above at a step of a year and still 1.1 above at an eighth.
    This is Andersen's finding, which the validation page reproduces from his Table 2.
- **The vanillas pass their checks** against COS.
- **The down-and-out call at 70 has no closed form under Heston,** so the grid checks it: 12.026
  on paths, 11.830 on the grid. The gap of 0.196 is within the check's tolerance of 0.468, which
  counts the paths' noise, their bias and the grid's own error.
- **Most of that gap is the paths' bias,** still −0.24 (0.04) by halving at 80 steps.
  - The bridge takes the variance as constant within a step, and with σ = 1 over ten years
    that leaves a visible bias.
  - Measured for this step on QuantLib's two-dimensional grid, at about 11.84, the value
    falls towards it as the steps grow, and is about two standard errors above it at 640
    steps.
  - The guide says so rather than tuning it away.

**`example_option_pricing_heston_grid.toml` is the benchmark on a grid** of 200 spot, 100 variance
and 100 time steps, by Hundsdorfer-Verwer, with two barriers beside the vanillas:

| Contract | Value | Measured error | COS | True error |
|---|---:|---:|---:|---:|
| Call, strike 100 | 5.7844 | 0.0281 | 5.7852 | −0.0008 |
| Put, strike 90 | 2.7090 | 0.0185 | 2.7095 | −0.0005 |
| Down-and-out call at 90, strike 100 | 4.7974 | 0.0087 | none | not known |
| Up-and-out call at 120, strike 100 | 3.5224 | 0.0711 | none | not known |

- **The measured error is cautious:** here about 35 times the true one. On the validation page's
  300 random options it covers the true error every time.
- **The up-and-out call has the largest error,** because its payoff jumps from 20 to nothing at
  the barrier. A finer grid is the answer: its last doubling moves the value by 0.004.
- **A finer grid costs time.** Doubling every step takes about ten times longer, and the run
  itself needs twice the steps you choose.

### American options under Heston

A contract with `style = "american"` has two methods (design note 21.2), and each checks the other.
Both need `[experiment] seed`, because both draw paths. The characteristic function values
European options only.

**On the grid** (`method = "adi"`), exercise is at any time. No setting changes.

- **`prices`** gives the value with its measured error, and beside it:
  - `european`: the same contract by COS. The difference is what early exercise is worth;
  - `on_dates`, `low_estimate` and `high_estimate`: the numbers of the check on paths.
- **`checks`** has two rows for each contract:
  - the value is not below the European one, within the measured error;
  - the grid, exercised on 25 dates, lies in the paths' range.
- **`exercise_boundary`** gives the spot at which the option is exercised, over time, at today's
  variance and at half and twice it. The higher the variance, the longer one waits.

**On paths** (`method = "monte_carlo"`), exercise is on equal dates, the last at expiry and none
today. That is worth a little less than exercise at any time.

```toml
[parameters.monte_carlo.american]
exercise_dates = 25   # the steps must be a multiple of them
outer_paths = 500
inner_paths = 200
```

- **The low estimate is the `price`.** A rule fitted by regression (Longstaff and Schwartz) decides
  when to exercise, and new paths show what it earns. No rule earns more than the best one, so
  on average this is at or below the value.
- **`high_estimate`** comes from the dual problem (Andersen and Broadie): on average it is at or above
  the value. The value lies between the two, within their errors.
- **The grid checks the range** on the same dates, and COS checks the same paths held to expiry.
- **The profile comes from the grid,** and `step_bias` leaves these contracts out.

**`example_option_pricing_heston_american.toml`** has the benchmark's parameters, a rate and a dividend
yield of 5 %, and two options at the money:

| Contract | Any time | Measured error | European | On 25 dates | Low (error) | High (error) |
|---|---:|---:|---:|---:|---:|---:|
| Put | 5.5690 | 0.0269 | 5.5030 | 5.5656 | 5.5339 (0.0077) | 5.5655 (0.0087) |
| Call | 5.5340 | 0.0291 | 5.5030 | 5.5309 | 5.5156 (0.0088) | 5.5575 (0.0100) |

- **The European put and call are worth the same,** because the rate equals the yield. The American
  ones are not: the put's right to exercise early is worth 0.066, the call's 0.031.
- **When to exercise today:** the put below about 80, the call above about 154.
- **The check on paths is not sharp.** Its range is about 1 % of the value wide: it finds gross
  errors, not small ones. The precise evidence is on the validation page: published values, exact
  limits and QuantLib.
- **It takes time:** about seven seconds for each contract, most of it on the paths.

**Refused:** American options with a barrier, since nothing here could check them; cash dividends; and a
rate curve that is not flat, since when to exercise depends on the rate's path.

### Jumps in the price (Bates)

Heston's price moves without gaps, so a month before expiry it gives almost no value to a put far below
the market. The optional table `[parameters.jumps]` adds sudden moves at random times (design note
21.3), the model of Bates:

```toml
[parameters.jumps]
intensity = 0.11    # jumps a year, on average
average = -0.12     # the average jump: a fall of 12 % of the price
volatility = 0.15   # how much jumps differ: the standard deviation of their logarithm
```

- **The average jump is a share of the price.** Many papers state the mean of the logarithm instead:
  the table `jumps` shows both, with the variance the jumps add in a year and, for each expiry,
  how many are expected and the chance of none.
- **By the characteristic function** the jumps are one more factor, so the value stays exact and
  Lewis's integral still checks it.
  - `prices` gains `without_jumps` and the derivatives in the three parameters.
  - `smile` gains the volatility without the jumps.
- **On paths** the jumps fall at their own times. For a barrier watched continuously, the bridge of
  each step is cut at every jump.
  - Vanillas are checked against the formula.
  - A barrier has no second method here and is marked not checked. The evidence for the method is on
    the validation page.
- **`without_jumps` keeps every other parameter.** The difference therefore mixes the jumps' shape with
  the variance they add.

**`example_option_pricing_bates.toml`** has the parameters Broadie and Kaya use for the S&P 500. Its
one-year call is worth 6.7578, the value they print:

| Contract | With jumps | Without | Implied volatility with |
|---|---:|---:|---:|
| Put, strike 90, one month | 0.0624 | 0.0039 | 19.7 % |
| Put, strike 100, one month | 1.0711 | 0.9999 | 10.3 % |
| Put, strike 90, one year | 1.3219 | 0.8988 | 14.8 % |
| Put, strike 100, one year | 3.6181 | 3.0452 | 12.8 % |

- **A month out, the jumps are the value of the far put:** without them it is worth 16 times less.
  The chance of a jump in that month is only 0.9 %.
- **The parameters are stated, not estimated.** Jumps and a high volatility of variance bend the smile
  in the same way, and different parameters can give almost the same prices.

**Refused:** jumps with `method = "adi"`, since a grid would need an integral over every price at each
step; American options with jumps, for the same reason; and more than 200 jumps expected before expiry
on paths.

**In `vol_surface`,** `[parameters.heston]` calibrates Heston to the quotes the surface fits.

- **The loss:**
  - the model's implied volatility less the quote's at every quote, with equal weights;
  - the model's implied volatility is an exact inversion of its COS value;
  - the loss is minimised by least squares within stated bounds.
- **The starts:**
  - a fixed grid of up to eight starts, so the result is deterministic;
  - the best fit wins, and every start's end point is shown.
- **The stability, three ways:**
  - **across the starts:** each start's end point and error;
  - **across the quotes redrawn within the spread:** each redraw draws every quote's
    volatility uniformly between its bid and its ask, then recalibrates from the best fit.
    The assumption, stated in the notice, is that any price inside the spread is as
    consistent with the quotes as the mid;
  - **locally:** the condition number of J'J at the best fit, J the Jacobian of the errors.
- **No standard errors from the Jacobian:** the errors are a model's misfit, not independent
  noise, so such standard errors would claim a precision the quotes do not have.
- **The contracts:** each is valued under Heston beside local volatility, a vanilla by COS and
  a barrier on paths, with the redraws' percentiles of its value.

![Heston calibrated to the synthetic quotes](../_static/options/heston-and-surface.png)

**`example_vol_surface_heston.toml` calibrates Heston to the SSVI example's synthetic
quotes:**

- **The fit:**
  - v₀ = 0.0533, κ = 3.22, θ = 0.0482, σ = 0.807, ρ = −0.639;
  - the same from all four starts;
  - 0.46 volatility points from the quotes on average, at most 1.11, and 68 % of the quotes
    inside their spread;
  - by expiry, from 0.25 points at one year to 0.55 at two: one set of five parameters
    cannot follow every expiry's skew.
- **What the quotes pin down:**
  - over 50 redraws, v₀, θ and ρ move by 3 to 4 % (5th to 95th percentile), but κ moves
    from 2.93 to 3.73 and σ from 0.75 to 0.88, and the two together: their correlation over
    the redraws is 0.76;
  - the condition number of J'J is 4.2e5, and the Feller condition fails by 0.34;
  - so a fitted κ is not a measured speed of mean reversion.
- **The contracts, one year, strike 100:**

  | Contract | Local volatility | Heston (error) | Heston over the redraws (5th–95th) |
  |---|---:|---:|---:|
  | Call | 8.986 | 8.951 (COS) | 8.889–9.001 |
  | Down-and-out at 85 | 8.083 | 8.053 (0.027) | 7.987–8.109 |
  | Up-and-out at 120 | 1.928 | 2.675 (0.032) | 2.594–2.779 |

  - The vanilla and the down-and-out call agree within 0.04: a barrier far below the spot
    depends little on the model.
  - The up-and-out call is 0.75, or 39 %, higher under Heston. That is far beyond its
    standard error and beyond the redraws' spread: two models that fit the same vanillas
    value the reverse barrier differently.
  - Neither number is the right one. The quotes do not say how the smile moves, which is
    what the barrier pays for.

## Between local volatility and Heston

Local volatility reprices the whole surface but gives the volatility no life of its own; Heston
gives it one but misses the surface. **Stochastic local volatility** (design note 21.6) has both: it
is Heston, multiplied by a **leverage** that depends on the price and the date and that puts the
surface back.

- **The leverage:** its square is the local variance over the average of Heston's variance among the
  paths at that price. The average is taken over particles, paths that move together while the
  leverage is being found.
- **The mixing weight:** it scales Heston's volatility of variance. At 0 the model is local
  volatility; at 1 it keeps all that the fit found. Every weight reprices the same surface.
- **The check:** every weight values the surface's own options on new paths. If one is wrong by more
  than the stated limit, two standard errors included, the weight gives a reason and no value.
  Extreme parameters do fail: nothing else in the run would say so.
- **What it values:** European options and single barriers, on paths. Use `calibrate_leverage` and
  `leverage_values` in the library, or `[parameters.stochastic_local]` in `vol_surface`, beside
  `[parameters.heston]`.

![Values between local volatility and Heston, and the leverage](../_static/options/mixing-and-leverage.png)

**`example_vol_surface_stochastic_local.toml`** values the same three contracts at three weights:

| Contract | Local volatility | Weight 0 | Weight 0.5 | Weight 1 | Heston alone |
|---|---:|---:|---:|---:|---:|
| Call | 8.986 | 9.004 (0.011) | 9.007 (0.016) | 8.982 (0.015) | 8.951 |
| Down-and-out at 85 | 8.083 | 8.093 (0.014) | 8.161 (0.018) | 8.086 (0.017) | 8.053 |
| Up-and-out at 120 | 1.928 | 1.926 (0.007) | 2.238 (0.009) | 2.604 (0.010) | 2.675 |

- **The surface is kept:** the largest error on its own options is 0.18 volatility points, against a
  limit of 0.5.
- **The call does not move,** as it must not: it is on the surface.
- **The up-and-out call at 120 gains a third** between a weight of 0 and 1. So most of its gap between
  local volatility and Heston is not Heston's bad fit: it is how the volatility moves.
- **The quotes do not say which weight is right.** Quoted barriers would. Without them, read the
  range and not one number.
- **The standard errors are the paths' alone.** Another seed for the particles moves these barriers by
  about 0.02 more. The [validation page](derivatives-validation.md) compares them with QuantLib.

## Delta hedging

Every value above assumes a hedge that is continuous and free. The kind `hedging_lab` (design
note 17.7) asks what happens when it is neither.

- **The trade:** one European option, sold (or bought) at a stated implied volatility, so the
  premium is Black-Scholes at it.
- **The hedge:** Black-Scholes deltas at a stated hedge volatility, rebalanced every k days
  on a grid of equal days, with a proportional cost on each trade's value; the cash earns the
  rate and the shares pay the dividend yield into cash; at expiry the shares are sold and the
  payoff paid.
- **The world**, which the hedger does not know: geometric Brownian motion, or Heston's model
  on QE-M paths, at a stated real-world drift.
- **The output:** for each hedge volatility and frequency, on the same paths, the P&L's
  mean, standard deviation, percentiles and expected shortfall, and the mean cost.

**The checks are identities, not approximations:**

- with the drift equal to the rate and no costs, the mean P&L of any self-financing hedge is
  the premium less the world's value, whatever the frequency and the hedge volatility; the
  run tests it within 4 standard errors in every hedge;
- the P&L without costs less the P&L with them is each path's costs, on the same paths;
- in a Heston world, the world's value by COS against Lewis's integral.

**The leading order** in the step, by quadrature, is shown beside the simulation where it
applies (a GBM world, hedged at its own volatility): the width, which for an option at the
money is close to Derman and Kamal's √(π/4) · vega · σ / √N, and the expected cost. They are
approximations, never checks.

**`example_hedging_lab.toml`:** an at-the-money call for one year, sold at 20 % in a world at
25 %, with a drift equal to the rate of 2 %, costs of 5 basis points each way, 20,000 paths.

| Hedged at | Every | Mean P&L | Width | Leading order | Mean cost |
|---|---|---:|---:|---:|---:|
| 20 % | quarter | −2.03 | 4.04 | — | 0.086 |
| 20 % | day | −2.27 | 1.08 | — | 0.332 |
| 25 % | quarter | −2.04 | 3.97 | 4.33 | 0.083 |
| 25 % | week | −2.11 | 1.18 | 1.22 | 0.169 |
| 25 % | day | −2.25 | 0.55 | 0.55 | 0.305 |

- **The loss is the price gap.** The premium is 8.92 and the world's value 10.87, so the
  seller loses 1.95 on average before costs, whatever the hedge: all 16 checks pass.
- **The right volatility narrows the loss, it does not remove it.** Hedged daily at the
  world's 25 %, the width is 0.55; at the implied 20 %, 1.08, and it stays near there as the
  dates grow, since the P&L then depends on each path's gamma.
- **Hedging more often trades width for cost.** At 25 %, from a week to a day the width
  halves and the cost nearly doubles.

![The width against the cost, and against the dates](../_static/options/hedging-frontier.png)

![The P&L's distribution, weekly and daily](../_static/options/hedging-distributions.png)

**`example_hedging_lab_heston.toml`:** the same call in a Heston world (v₀ = θ = 0.04, κ = 2,
σ = 0.5, ρ = −0.7), sold at Heston's own implied volatility of 18.5161 %, so the mean P&L is
zero, and hedged at it with no costs.

- The width falls from 4.02 at a quarter to 3.12 at a month and 2.55 at a week, then stops:
  2.35 at a day, more than a quarter of the premium of 8.34.
- This is model risk: the variance moves, and a Black-Scholes delta does not see it. No
  frequency removes it. The next section shows what does.

### Other ways to hedge

The optional table `[parameters.compare]` (design note 21.5) hedges in other ways on the same
paths and writes the table `hedgers`, one row for each. Every line is optional:

```toml
[parameters.compare]
leland = true                          # at every frequency
risk_aversions = [0.1, 1, 10]          # one band each, per unit of currency
fixed_bands = [0.05]                   # one band each, in shares
heston_deltas = ["model", "minimum_variance"]
bands_around = "minimum_variance"      # or "black_scholes"

[parameters.compare.second_option]
type = "call"
strike = 110
expiry = 2028-03-31                    # after the hedged option's
proportional_cost = 0.01
max_units = 3
```

- **Leland's volatility** puts the trading costs into the delta: a higher volatility for a seller,
  a lower one for a buyer.
- **A band around the delta** is looked at every day. Inside it the hedge is left alone; outside, it
  moves to the band's nearest edge. The width is Whalley and Wilmott's, from a risk aversion, or a
  number of shares.
- **Heston's deltas** need a Heston world. The model's own holds the volatility still while the
  price moves; the minimum-variance one also hedges the part of the volatility that moves with
  the price.
- **A second option** takes away the risk of the volatility, at its own trading cost.

**How to read the table.** *Fixed dates at the same cost* is the width that Black-Scholes on fixed
dates has for the same mean cost, read between the run's frequencies. A *ratio* below 1 means less
risk for the same money. It is empty when no frequency costs as much.

**`example_hedging_lab_costs.toml`:** the call above, sold and hedged at the world's own 20 %,
with costs of 0.05 % each way.

| Hedge | Mean cost | Width | Fixed dates at the same cost | Ratio |
|---|---:|---:|---:|---:|
| Fixed dates, every week | 0.169 | 0.95 | | |
| Fixed dates, every day | 0.305 | 0.45 | | |
| Leland's volatility, every day | 0.301 | 0.44 | 0.46 | 0.96 |
| Band, risk aversion 0.1 | 0.113 | 1.03 | 1.83 | 0.56 |
| Band, risk aversion 1 | 0.150 | 0.66 | 1.21 | 0.55 |
| Band, risk aversion 10 | 0.198 | 0.51 | 0.81 | 0.63 |
| Band of 0.05 shares | 0.132 | 0.90 | 1.49 | 0.60 |

- **The band leaves about 40 % less risk for the same cost.** It trades when the hedge has drifted,
  not when the calendar says so.
- **Leland's volatility hardly matters at this cost.** At 1 % each way it does: hedged every day,
  the width falls from 1.95 to 0.80.

**`example_hedging_lab_heston_hedgers.toml`:** the Heston world above, with costs of 0.05 % on the
shares and 1 % on a second option, a call at 110 that expires three months later.

| Hedge | Mean cost | Width |
|---|---:|---:|
| Black-Scholes, every week | 0.162 | 2.57 |
| Heston's delta, every week | 0.166 | 3.04 |
| Minimum-variance delta, every week | 0.160 | 2.25 |
| Band around it, risk aversion 1 | 0.142 | 2.13 |
| Second option, every quarter | 0.158 | 1.55 |
| Second option, every week | 0.296 | 0.57 |

- **Heston's own delta is worse than Black-Scholes's here.** The correlation is −0.7: when the
  price falls the volatility rises, and that delta assumes it does not.
- **Only the second option removes most of the risk,** and it costs more to trade often.
- **This is a best case.** The hedger knows the true parameters and each day's variance, and the
  second option trades at the model's value.

![Each hedger's width against its cost, in the two worlds](../_static/options/hedgers-compared.png)

## Protection on a building block

The Portfolio Lab can hold a block with an option overlay rolled on it, a **protected sleeve**
(design note 17.7, step 17.7b), in `history_lab` and in `future_lab`. A sleeve is a derived
block: weights and candidates hold it by its name, like any block.

```toml
[parameters.protection.equity_put90]
block = "developed_equity"
strategy = "put"                 # or "collar" with call_strike = 1.10, or "zero_cost_collar"
put_strike = 0.90                # a share of the value at the roll
roll_every = 3                   # months, also the options' term
volatility = { rule = "realised", window = 36, ratio = 1.2 }
skew = 0.15
spread_points = 1.0
rate = { source = "euro_cash" }  # or { source = "fixed", value = 0.02 }
```

- **The roll:** every `roll_every` months the expiring options pay their intrinsic value, and
  the sleeve's value buys the block with a new put (and sells a call, for a collar). The
  premium is paid out of the sleeve, so a put costs units of the block. Between rolls the
  sleeve is marked each month at mid.
- **The price is a stated rule, not a quote:** qrlab has no option quotes. The at-the-money
  volatility is `constant`, or `realised` (a ratio times the block's realised volatility over
  the months before the roll; history only), or `assumed` (a ratio times the block's
  volatility in the run's assumptions; future only). The ratio is the owner's assumption about
  how far options have been priced above the volatility that followed. The smile is
  σ(K) = σ_atm − skew · ln(K/F), floored at 1 %; the spread is paid half above mid when
  buying and half below when selling.
- **The rate** is fixed, or the euro cash block's return in the month ending at the roll, as a
  continuous rate: never the month that follows. In the future lab, the euro cash block must
  be among the blocks; at the start its assumed mean is used.
- **The contract is hypothetical.** The option is on the block's total-return value; listed
  index options are on price indices, and a block converted to another currency has no listed
  option at all. Every run with a sleeve says so.

**In `history_lab`** the run starts at the first roll, when the volatility window and the rate
have their months. With `start`, they read the months before it (17.7d), so the run begins at
`start` whenever the data before it fill the window. It writes three more tables:

- `protection`: the portfolio with its sleeves and with each sleeve replaced by its block,
  from the same month: the annualised return and volatility, the deepest fall, the worst
  window per horizon, each named episode, and each sleeve's premiums, payoffs and spread a
  year and the share of rolls that paid off;
- `rolls`: each roll's strikes, volatilities, rate, premiums and payoffs;
- `protection_sensitivity`: the same comparison with the volatility ratio 0.2 lower and 0.2
  higher, and with no skew. The pricing rule is the result's largest assumption.

The path also holds the value without protection (`net_without`, `net_real_without`).

**In `future_lab`** a protected and an unprotected candidate share the same paths, so the
`paired` table gives the protection's effect path by path. Every future lab run now also
writes `drawdowns`: per candidate, the 5th, 50th and 95th percentiles of the deepest fall over
the horizon and the chance of a fall deeper than 20 % and 30 %, of one unit invested without
flows or taxes, net of the annual cost, in real terms, so contributions do not hide a fall.

**`example_history_lab_protection.toml`:** developed-market equities in euros with a 90 % put
rolled every quarter, priced at 1.2 times the 36-month realised volatility, on the synthetic
example data (2018 to 2021, in real terms). The numbers show the mechanics, not a finding:

| | Without | With |
|---|---:|---:|
| Annualised return | 5.8 % | 3.2 % |
| Volatility | 14.1 % | 12.4 % |
| Deepest fall (monthly) | −17.5 % | −18.9 % |

- **The cost is certain, the payoff is not.** The premiums were 3.6 % of the sleeve a year and
  the payoffs 1.0 %; one roll in sixteen paid off.
- **Protection can make the deepest fall deeper.** The fall that mattered came and went
  inside a quarter: the put was not in the money at its expiry, and the premiums had already
  lowered the path. A put protects against a fall at its expiry, not between.
- **The rule moves the answer.** With the ratio at 1.0 the return is 4.6 % and the fall
  −17.6 %; at 1.4, 1.5 % and −20.4 %.

![A protected sleeve and its block through history](../_static/options/protection-history.png)

**`example_future_lab_protection.toml`:** the same equities unprotected, with a 90 % put and
with a zero-cost collar, both rolled every quarter at 1.2 times the assumed volatility, on the
same 2,000 paths over ten years (synthetic window):

| Candidate | Median deepest fall | Fall beyond 30 % | Chance of the goal |
|---|---:|---:|---:|
| Equity | −36.5 % | 69.7 % | 34.7 % |
| 90 % put | −38.5 % | 75.0 % | 18.6 % |
| Zero-cost collar | −32.1 % | 56.7 % | 15.9 % |

Rolled every quarter, the put pays its premium forty times over ten years; the collar pays
for its put by giving up the rises above its call, struck near 108 % at the start. On these assumptions the collar narrows
the falls and the put does not, and both lower the chance of the goal. Whether protection
was worth its cost on real data is Study 5's question, pre-registered in its own note.

**Monthly marks.** The labs see month ends only: a fall inside a month is not seen, with or
without protection.

**In a Lab project** (17.7d), `[protection]` holds the sleeves once, and the history and the
future runs carry them; the experiments guide, *Portfolio Lab projects*, has the rules.

## Positions

A strategy of several options is one **position**: `[parameters.position]` names the run's
contracts with a quantity each (above 0 bought, below 0 sold) and the units of the underlying
held. The legs are European calls and puts on one expiry, valued by the Black-Scholes or
Black-76 closed forms (with Black-76 the position holds options only: a futures price is not
something a position holds). The run writes two more tables:

- `position`: across the spot (the profiles' spots and every strike, so the payoff's kinks are
  drawn where they are), the value today, the payoff and the profit at expiry, and delta,
  gamma, vega and theta;
- `position_summary`: at the run's spot, the cost and the Greeks; at expiry, the largest gain
  and loss and every break-even, each with a note.

**The bounds and the break-evens are exact.** The payoff at expiry is linear between strikes,
so its extremes are among its values at 0 and at the strikes, and the slope beyond the last
strike (the underlying's units plus the calls') says whether the gain or the loss is
unbounded: the value is then empty and the note says so.

**The profit is at face value:** the payoff at expiry less the cost today, as textbook
diagrams draw it. The cost is not carried at the rate and the underlying's dividends are not
counted, so a synthetic forward (a call bought and a put sold at 100, with S = 100, r = 2 %,
T = 1) breaks even at 101.98, not at the forward 102.02.

**Two checks join the run's:** the position against its legs' profiles at every spot, and,
for a call bought and a put sold in equal number at one strike, the synthetic forward: worth
the forward gap, with gamma and vega zero.

**`example_option_pricing_position.toml`:** one unit of a synthetic index at 4,200, a put
bought at 3,800 and a call sold at 4,600, a year less two weeks, at 18 % volatility. The
collar costs 4,188 today; at expiry it can gain 412 and lose 388, and it breaks even at
4,188. Its delta is 0.43: it holds less than half the index's moves today. Below the put the
value today sits under the floor, because the floor is paid at expiry.

![A collar as one position across the spot](../_static/options/position-collar.png)

## The options lab

The kind `options_lab` (step 22.10c) is about a whole strategy, where `option_pricing` is about
separate contracts. Use it when the options end on different dates, have their own volatility, can
be exercised early, or are easier to say as "5 % above today's price".

**An option of the strategy** is bought or sold, a call or a put, with:

- a **strike** as a price, a percentage of today's price, or a delta typed without its sign;
- an **expiry** as a date or as days from the valuation date;
- the model's **volatility**, or its own: typed, or found from what the option costs;
- European or American **exercise** (American needs a tree or the grid).

`contract_size` is the units of the underlying behind one option, `units_held` the underlying itself,
and `fee` an amount per option paid once, at the opening.

**The day the profit is read is the first expiry.** Options that end later are valued on that day by
the model, with the time they have left and the same volatility and rates. The profit is at face
value, as above. With one expiry the bounds and the break-evens are exact; with several the profit
is a curve, so they are searched, and the result says so.

**What the run writes:** `legs` (cost and Greeks of each option, and the total), `summary` (cost,
best and worst result, before and after fees), `break_evens`, `profile` (across the price),
`what_if_volatility`, `what_if_time`, `checks` and, if asked for, `simulation`. Vega and rho are per
point and theta per day.

**`example_options_lab.toml`:** 100 units of a made-up share at 100, a 25-delta put bought, a call
sold 8 % above, and a later call bought. It costs 10,315 today. On 16 April 2027, the first expiry,
it can lose 1,080 at most, has no limit above and breaks even at 101.41. After 7.50 of fees these are
10,322, 1,087 and 101.47.

**In the app,** the *Options* page starts from thirteen ready strategies or from your own options. The
result at every price, the figures and the *what if* tables follow what you type. A tree, a grid or
Heston's model takes seconds, so it waits for *Work it out*. Changing how a strike or an expiry is
given rewrites its value and keeps the option. Nothing is recorded until you run it, and the panel
uses the run's own functions.

## The checks

**Every run checks its own values** in the `checks` table. With the closed forms:

- **put-call parity:** c − p = S e^(−qT) − K e^(−rT) for every call and put with the same
  strike and expiry (e^(−rT)(F − K) under Black-76);
- **each Greek** against a central finite difference of the model's own values;
- **theta** against the valuation date moved one day either side (on a flat rate; on a curve
  the zero rate moves with the time to expiry, so the row says it is not checked);
- **the implied volatility's round trip:** the volatility recovered from the model's own
  price.

With a numerical method:

- **European:** the value against the closed form (Black-Scholes, or the barrier formula);
- **American:** the value against the other method (a tree against the grid, the grid against
  a binomial tree), and against its European value, which it must not be below.

By Monte Carlo:

- **the price and every Greek, by both estimators,** against the closed form;
- **the band:** a check passes when the closed form lies in the estimate's 99.99 % interval.
  The band is fixed before the run, never tuned to it.

With exotic payoffs:

- **in closed form,** each payoff's identities:
  - in + out = vanilla for a barrier pair without a rebate;
  - the digital parities, and asset − K × cash = the vanilla call;
  - a geometric Asian pair's call − put = D(T)(E[G] − K), with E[G] exact;
  - a lookback at least the vanilla option;
  - a compound pair's call − put = X − K e^(−rT₁), and each compound within its bound;
- **by Monte Carlo:**
  - each estimate against the exact closed form, in the same 99.99 % band;
  - watched on dates, a knock-out at least the continuous one, a knock-in and a lookback at
    most; BGK beside, shown but not passed or failed;
  - an arithmetic Asian's simulated control and average against their exact means, and its
    call at least the geometric call.

Under Heston:

- **by COS:** each value against Lewis's integral, put-call parity, and delta and gamma
  against differences of Lewis's value;
- **on paths:** each vanilla against COS in the same 99.99 % band; a barrier watched
  continuously, under a flat rate, against a grid of 200 × 100 × 100 steps, within that band, the
  paths' bias and the grid's measured error; other barriers are marked not checked;
- **on a grid:** each vanilla against COS within the grid's measured error; a barrier has no closed
  form under Heston, and is marked not checked.

By chance alone, one check in 10,000 fails. Over the examples' 36 checks that is 0.4 %, and
the notice says it.

A check that cannot run says why: an American barrier option has no second method. A failed
check is said in the notice.

**The library is also checked against published values and against QuantLib:** see
[Derivatives: validation](derivatives-validation.md).

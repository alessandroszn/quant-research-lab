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

By chance alone, one check in 10,000 fails. Over the examples' 36 checks that is 0.4 %, and
the notice says it.

A check that cannot run says why: an American barrier option has no second method. A failed
check is said in the notice.

**The library is also checked against published values and against QuantLib:** see
[Derivatives: validation](derivatives-validation.md).

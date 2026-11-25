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

A check that cannot run says why: an American barrier option has no second method. A failed
check is said in the notice.

**The library is also checked against published values and against QuantLib:** see
[Derivatives: validation](derivatives-validation.md).

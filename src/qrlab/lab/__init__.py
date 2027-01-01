"""The Portfolio Lab's analyses of building-block portfolios (design notes 14.2 onward).

- :mod:`qrlab.lab.episodes`: the library of named historical episodes, fixed before any
  result was seen.
- :mod:`qrlab.lab.history`: an allocation held through history with the backtest engine, its
  real values, rolling windows, episodes and drawdowns.
- :mod:`qrlab.lab.check`: the future lab's methods checked against the history they could
  not see: PIT, band coverage, CRPS and tests on non-overlapping origins (14.4).
- :mod:`qrlab.lab.future`: candidates projected on the same simulated paths, under assumptions
  estimated from a window, bootstrapped from it or typed (14.3a).
- :mod:`qrlab.lab.shocks`: what-if shocks on building blocks, block by block (14.5a).
- :mod:`qrlab.lab.construction`: risk contributions, constrained construction, the frontier
  and the stability of the weights over resamples of the window (14.5b).
- :mod:`qrlab.lab.plans`: contributions and withdrawals, the money-weighted return and cohorts
  at every start date (14.2b).
- :mod:`qrlab.lab.explain`: what a mix depends on, why it did better than another and whether
  that may be luck (22.19); import it by its own name.
- :mod:`qrlab.lab.economy`: indicators of the economy from a common 100, their changes, and where
  they stood when a portfolio's worst falls began; :mod:`qrlab.lab.premia`: average factor
  returns, tested together, before and after a date (22.22); import these two by their own name.
- :mod:`qrlab.lab.strategies` and :mod:`qrlab.lab.strategy_runs`: what a strategy decides each
  month, and several strategies side by side with their checks (22.10b); import these two by
  their own name.

Pure functions over the returns of :func:`qrlab.blocks.block_returns`; no files, no network.
"""

from qrlab.lab.check import (
    Origin,
    band_hits,
    coverage_test,
    crps,
    independent,
    interval_score,
    origins,
    pit,
    pit_test,
    portfolio_log_outcome,
    separate_dates,
    sign_change_test,
)
from qrlab.lab.construction import (
    CONSTRAINED,
    CONSTRUCTION_METHODS,
    ESTIMATORS,
    TURNOVER_BOUND,
    BlackLittermanReturns,
    View,
    black_litterman_returns,
    black_litterman_table,
    constraint_binding,
    constraint_breaks,
    construct,
    estimate_covariance,
    excess_returns,
    frontier_table,
    risk_table,
    stability_table,
    turnover,
    window_moments,
)
from qrlab.lab.episodes import EPISODES, Episode, episode
from qrlab.lab.future import (
    INFLATION,
    METHODS,
    SENSITIVITY,
    Scenario,
    candidate_table,
    empirical_quantiles,
    fan_table,
    paired_table,
    project_candidates,
    sensitivity_table,
    shifted_scenario,
    simulate_bootstrap,
    simulate_copula,
    simulate_estimated,
    simulate_regimes,
    simulate_typed,
    summaries,
    typed_moments,
)
from qrlab.lab.history import (
    PERIODS_PER_YEAR,
    check_weights,
    deep_drawdowns,
    episode_block_returns,
    episode_table,
    hold,
    label,
    price_index,
    rolling_table,
)
from qrlab.lab.plans import (
    Plan,
    cohort_summary,
    cohorts,
    money_weighted,
    period_starts,
    plan_flows,
    plan_records,
)
from qrlab.lab.shocks import (
    BlockFacts,
    FundFacts,
    Shock,
    block_facts,
    shock_candidate,
    shocked_returns,
)
from qrlab.lab.stress import (
    MIN_PERIODS,
    PROBABILITY_FLOOR,
    ReverseStress,
    propagate,
    reverse_stress,
)

__all__ = [
    "CONSTRAINED",
    "CONSTRUCTION_METHODS",
    "EPISODES",
    "ESTIMATORS",
    "INFLATION",
    "METHODS",
    "MIN_PERIODS",
    "PERIODS_PER_YEAR",
    "PROBABILITY_FLOOR",
    "SENSITIVITY",
    "TURNOVER_BOUND",
    "BlackLittermanReturns",
    "BlockFacts",
    "Episode",
    "FundFacts",
    "Origin",
    "Plan",
    "ReverseStress",
    "Scenario",
    "Shock",
    "View",
    "band_hits",
    "black_litterman_returns",
    "black_litterman_table",
    "block_facts",
    "candidate_table",
    "check_weights",
    "cohort_summary",
    "cohorts",
    "constraint_binding",
    "constraint_breaks",
    "construct",
    "coverage_test",
    "crps",
    "deep_drawdowns",
    "empirical_quantiles",
    "episode",
    "episode_block_returns",
    "episode_table",
    "estimate_covariance",
    "excess_returns",
    "fan_table",
    "frontier_table",
    "hold",
    "independent",
    "interval_score",
    "label",
    "money_weighted",
    "origins",
    "paired_table",
    "period_starts",
    "pit",
    "pit_test",
    "plan_flows",
    "plan_records",
    "portfolio_log_outcome",
    "price_index",
    "project_candidates",
    "propagate",
    "reverse_stress",
    "risk_table",
    "rolling_table",
    "sensitivity_table",
    "separate_dates",
    "shifted_scenario",
    "shock_candidate",
    "shocked_returns",
    "sign_change_test",
    "simulate_bootstrap",
    "simulate_copula",
    "simulate_estimated",
    "simulate_regimes",
    "simulate_typed",
    "stability_table",
    "summaries",
    "turnover",
    "typed_moments",
    "window_moments",
]

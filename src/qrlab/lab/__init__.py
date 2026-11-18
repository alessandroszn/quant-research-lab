"""The Portfolio Lab's analyses of building-block portfolios (design notes 14.2 onward).

- :mod:`qrlab.lab.episodes`: the library of named historical episodes, fixed before any
  result was seen.
- :mod:`qrlab.lab.history`: an allocation held through history with the backtest engine, its
  real values, rolling windows, episodes and drawdowns.

Pure functions over the returns of :func:`qrlab.blocks.block_returns`; no files, no network.
"""

from qrlab.lab.episodes import EPISODES, Episode, episode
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

__all__ = [
    "EPISODES",
    "PERIODS_PER_YEAR",
    "Episode",
    "check_weights",
    "deep_drawdowns",
    "episode",
    "episode_block_returns",
    "episode_table",
    "hold",
    "label",
    "price_index",
    "rolling_table",
]

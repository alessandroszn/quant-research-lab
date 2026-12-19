"""Write the synthetic daily price files of the risk report on price files (design note 22.5).

Usage, from the repository root: ``uv run python scripts/make_example_own_prices.py``

Every number is made up: seeded draws, no real fund. Two files with the features the step is
about: a world fund's NAV in US dollars, on a calendar that skips 25 and 26 December and
1 January and repeats its last NAV on a few closed days; and a European fund's price in euros,
on a calendar that skips Good Friday, Easter Monday and 1 May. A test checks that the committed
files equal this script's output.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["EUROPE", "OUTPUT", "WORLD", "main", "prices"]

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples" / "data" / "own_prices"
WORLD = "world_fund_nav_usd.csv"
EUROPE = "europe_fund_price_eur.csv"
SEED = 20261219
FIRST, LAST = "2015-01-02", "2021-12-30"  # inside the example's ECB rates
REPEATED = 6  # days on which the world fund's file repeats the previous NAV
EASTERS = ("2015-04-05", "2016-03-27", "2017-04-16", "2018-04-01", "2019-04-21", "2020-04-12",
           "2021-04-04")  # fmt: skip


def _closed(days: pd.DatetimeIndex, dates: set[tuple[int, int]]) -> np.ndarray:
    return np.array([(d.month, d.day) in dates for d in days])


def prices() -> dict[str, pd.Series]:
    """Return the two files' prices by date: the world fund's NAV and the European price."""
    rng = np.random.default_rng(SEED)
    days = pd.bdate_range(FIRST, LAST)
    market = 0.0003 + 0.010 * rng.standard_normal(len(days))
    world = market + 0.003 * rng.standard_normal(len(days))
    europe = 0.0001 + 0.9 * market + 0.006 * rng.standard_normal(len(days))
    levels = pd.DataFrame(
        {"world": 100.0 * np.cumprod(1.0 + world), "europe": 50.0 * np.cumprod(1.0 + europe)},
        index=days,
    )
    world_days = days[~_closed(days, {(12, 25), (12, 26), (1, 1)})]
    world_nav = levels.loc[world_days, "world"].copy()
    repeat = np.sort(rng.choice(np.arange(1, len(world_nav)), size=REPEATED, replace=False))
    world_nav.iloc[repeat] = world_nav.iloc[repeat - 1].to_numpy()
    easters = [pd.Timestamp(e) for e in EASTERS]
    holidays = {e - pd.Timedelta(days=2) for e in easters} | {
        e + pd.Timedelta(days=1) for e in easters
    }
    europe_days = days[~(days.isin(sorted(holidays)) | _closed(days, {(5, 1)}))]
    return {
        WORLD: world_nav.round(4).rename("NAV"),
        EUROPE: levels.loc[europe_days, "europe"].round(4).rename("Close"),
    }


def main() -> int:
    """Write the files and say where."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, series in prices().items():
        path = OUTPUT / name
        series.to_csv(path, index_label="Date", date_format="%Y-%m-%d", lineterminator="\n")
        sys.stdout.write(f"wrote {path.relative_to(ROOT)}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Write the synthetic source files of the regime examples (design note 16.4, step 16.4b).

Usage, from the repository root: ``uv run python scripts/make_example_regime_blocks.py``

The files have the exact formats of the real sources (Ken French's developed factors, the ECB's
reference-rate zip, the euro-area HICP from the Data Portal, the Bundesbank's Bund curve), so
the examples run the real parsers, but every number is made up. They cover 1999 to 2021: the
ECB's euro rates begin in January 1999, and the files do not pretend otherwise.

Unlike the other synthetic files, these are drawn from a **known two-regime model**, so the
examples can be checked against the truth:

- a Markov chain of months, calm or turbulent, with ``p(calm -> calm) = 0.97`` (calm spells
  last about 33 months) and ``p(turbulent -> turbulent) = 0.90`` (about 10 months);
- in each month, the developed market's excess return, the change of the 10-year Bund yield
  and the euro-area inflation are drawn jointly from that month's regime:

  ======================  ============================  ============================
  per month               calm                          turbulent
  ======================  ============================  ============================
  market excess return    mean 0.8 %, sd 3.5 %          mean -2.0 %, sd 7.5 %
  10-year yield change    mean -0.01 pp, sd 0.15 pp     mean -0.10 pp, sd 0.30 pp
  inflation               mean 0.15 %, sd 0.15 %        mean 0.05 %, sd 0.30 %
  ======================  ============================  ============================

  with a correlation of 0.2 (calm) or 0.5 (turbulent) between the market's return and the
  yield change: in turbulent months yields fall as equities fall, as in a flight to quality;
- the dollar's daily exchange rate moves with a constant volatility, whatever the regime.

:func:`states` returns the true regime of every month. A test checks that the committed files
equal this script's output.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from make_example_blocks import _bundesbank, _sdmx, _zip

from qrlab.core.calendar import target2_calendar

__all__ = ["FILES", "OUTPUT", "TRANSITION", "files", "main", "states"]

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples" / "data" / "blocks_regimes"
FILES = (
    "Developed_3_Factors_CSV.zip",
    "eurofxref-hist.zip",
    "hicp_euro_area.csv",
    "bund_spot_9y.csv",
    "bund_spot_10y.csv",
)
_SEED = 20261121
_FIRST, _LAST = "1998-12-01", "2021-12-31"  # December 1998: the level before January's change
TRANSITION = np.array([[0.97, 0.03], [0.10, 0.90]])
"""The true transition matrix: rows "from", calm first."""
_MEANS = np.array([[0.8, -0.01, 0.15], [-2.0, -0.10, 0.05]])  # market %, yield pp, inflation %
_SDS = np.array([[3.5, 0.15, 0.15], [7.5, 0.30, 0.30]])
_CORRELATION = (0.2, 0.5)  # market against yield change, per regime


def _months() -> pd.DatetimeIndex:
    return pd.date_range(_FIRST, _LAST, freq="MS")


def _chain(rng: np.random.Generator, n: int) -> np.ndarray:
    path = np.empty(n, dtype=np.int64)
    path[0] = 0
    for t in range(1, n):
        path[t] = (
            path[t - 1] if rng.random() < TRANSITION[path[t - 1], path[t - 1]] else 1 - path[t - 1]
        )
    return path


def _draws() -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    """Return the regime path, the monthly draws (market, yield change, inflation), the rng."""
    rng = np.random.default_rng(_SEED)
    months = _months()
    path = _chain(rng, len(months))
    draws = np.empty((len(months), 3))
    for t, state in enumerate(path):
        rho = _CORRELATION[state]
        cov = np.diag(_SDS[state] ** 2)
        cov[0, 1] = cov[1, 0] = rho * _SDS[state, 0] * _SDS[state, 1]
        draws[t] = rng.multivariate_normal(_MEANS[state], cov)
    return path, draws, rng


def states() -> pd.Series:
    """Return the true regime of every month (0 calm, 1 turbulent), by month end."""
    path, _, _ = _draws()
    index = _months() + pd.offsets.MonthEnd(0)
    return pd.Series(path, index=pd.DatetimeIndex(index, name="date"), name="regime")


def _fx_days() -> pd.DatetimeIndex:
    """Return the ECB's fixing days.

    TARGET2 from 2002; before, weekdays less 1 January and 25 and 26 December (the full
    closing-day set of 1999-2001 is not in the library).
    """
    early = pd.bdate_range("1999-01-04", "2001-12-31")
    early = early[~((early.month == 1) & (early.day == 1))]
    early = early[~((early.month == 12) & early.day.isin([25, 26]))]
    calendar = target2_calendar(range(2002, 2023))
    late = calendar.business_days(pd.Timestamp("2002-01-02").date(), pd.Timestamp(_LAST).date())
    return pd.DatetimeIndex(early.append(pd.DatetimeIndex(late)))


def _ken_french(months: pd.DatetimeIndex, market: np.ndarray, rng: np.random.Generator) -> str:
    lines = ["Synthetic developed factors with regimes (qrlab example).", "", ",Mkt-RF,SMB,HML,RF"]
    for month, value in zip(months, market, strict=True):
        smb, hml = rng.normal(0.0, 1.5, 2)
        lines.append(f"{month:%Y%m},{value:8.2f},{smb:8.2f},{hml:8.2f},{0.15:8.2f}")
    return "\r\n".join([*lines, "", "Synthetic data for the qrlab example; not real.", ""])


def files() -> dict[str, bytes]:
    """Return every file's name and bytes."""
    path, draws, rng = _draws()
    months = _months()
    returns = months[1:]  # January 1999 on: the factors' months
    level = np.empty(len(months))
    level[0] = 4.0
    for t in range(1, len(months)):  # mean-reverting around 2.5 %, in percent
        level[t] = level[t - 1] + 0.02 * (2.5 - level[t - 1]) + draws[t, 1]
    hicp = 100.0 * np.cumprod(1.0 + draws[:, 2] / 100.0)
    days = _fx_days()
    usd = 1.18 * np.exp(np.cumsum(rng.normal(0.0, 0.006, len(days))))
    fx_lines = ["Date,USD,JPY,"] + [
        f"{d:%Y-%m-%d},{v:.4f},130.00," for d, v in zip(days[::-1], usd[::-1], strict=True)
    ]
    del path
    return {
        "Developed_3_Factors_CSV.zip": _zip(
            "Developed_3_Factors.csv", _ken_french(returns, draws[1:, 0], rng)
        ),
        "eurofxref-hist.zip": _zip("eurofxref-hist.csv", "\n".join(fx_lines) + "\n"),
        "hicp_euro_area.csv": _sdmx(
            "HICP.M.U2.N.000000.4D0.INX",
            ("", "IX"),
            [(f"{m:%Y-%m}", v) for m, v in zip(months, hicp, strict=True)],
            base="2025 = 100",
        ).encode(),
        "bund_spot_9y.csv": _bundesbank(9, months, level - 0.05).encode(),
        "bund_spot_10y.csv": _bundesbank(10, months, level).encode(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Write the files; return 0, or 2 when called with arguments."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        print(__doc__)
        return 2
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, content in files().items():
        (OUTPUT / name).write_bytes(content)
    print(f"wrote {len(FILES)} files to {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - the command line
    raise SystemExit(main())

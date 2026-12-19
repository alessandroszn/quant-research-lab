"""Measure the error of the two yield methods of design note 22.4 on the Bundesbank's curve.

German bonds have a zero curve and, from it, exact par yields, so each method can be compared
with the exact answer, month by month:

- **Method B** (a single yield, Spain and Italy): the par bond held a month, priced at the next
  month's par yield of the same maturity (:func:`qrlab.blocks.par_yields.par_bond_returns`),
  against the same bond priced exactly on the next zero curve
  (:func:`~qrlab.blocks.par_yields.exact_par_bond_returns`).
- **Method A** (a whole par curve, Belgium and Japan): par yields computed from the zero curve,
  rounded as the source publishes them and, for Japan, only on its grid of maturities,
  bootstrapped back (:func:`~qrlab.blocks.par_yields.par_to_zero`), and the zero rolled, against
  the zero rolled on the original curve.

Usage::

    python scripts/bond_error_germany.py --data-dir DIR

``DIR`` holds the raw store (``DIR/raw/bundesbank/bund_spot_<n>y``), as ``qrlab fetch`` fills it.
The table is printed in Markdown; nothing is written.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from qrlab.blocks.par_yields import (
    exact_par_bond_returns,
    par_bond_returns,
    par_to_zero,
    zero_to_par,
)
from qrlab.blocks.series import zero_coupon_returns
from qrlab.data.bundesbank import SOURCE, parse_bundesbank_curve
from qrlab.data.store import RawStore

B_MATURITIES = (3, 5, 10, 15, 20, 30)
A_MATURITIES = (2, 5, 10, 20)
JAPAN_GRID = (*range(1, 11), 15, 20, 25, 30)
PASS_MEAN = 0.10  # % a year, absolute
PASS_CORRELATION = 0.99


def _curve(root: Path) -> pd.DataFrame:
    store = RawStore(root)
    columns = {}
    for years in range(1, 31):
        stored = store.latest(SOURCE, f"bund_spot_{years}y")
        parsed = parse_bundesbank_curve(store.read(stored), stored.provenance)
        columns[years] = parsed.data[f"R{years:02d}"]
    return pd.DataFrame(columns)


def _row(label: str, model: pd.Series, exact: pd.Series) -> tuple[str, ...]:
    both = pd.concat({"m": model, "e": exact}, axis=1, join="inner").dropna()
    diff = both["m"] - both["e"]
    mean = 1200.0 * diff.mean()
    te = 100.0 * diff.std(ddof=1) * math.sqrt(12.0)
    worst = 100.0 * diff.abs().max()
    corr = float(np.corrcoef(both["m"], both["e"])[0, 1])
    span = f"{both.index[0]:%Y-%m} to {both.index[-1]:%Y-%m}"
    return (label, span, str(len(both)), f"{mean:+.3f}", f"{te:.3f}", f"{worst:.3f}", f"{corr:.5f}")


def _table(rows: list[tuple[str, ...]]) -> str:
    head = ("Case", "Months", "N", "Mean diff, % a year", "Tracking error, % a year",
            "Worst month, %", "Correlation")  # fmt: skip
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _method_b(zeros: pd.DataFrame) -> list[tuple[str, ...]]:
    rows = []
    for years in B_MATURITIES:
        frame = zeros[list(range(1, years + 1))].dropna()
        observed = pd.DatetimeIndex(frame.index)
        exact = exact_par_bond_returns(frame, observed, maturity=years)
        par = zero_to_par(frame, coupons_per_year=1)[years]
        month_ends = pd.DataFrame({"yield": par, "observed": observed}, index=frame.index)
        model = par_bond_returns(month_ends, column="yield", maturity=years, coupons_per_year=1)
        rows.append(_row(f"B, {years} years", model, exact))
    return rows


def _method_a(zeros: pd.DataFrame) -> list[tuple[str, ...]]:
    rows = []
    for years in A_MATURITIES:
        frame = zeros[list(range(1, years + 1))].dropna()
        par = zero_to_par(frame, coupons_per_year=1)
        truth = pd.DataFrame(
            {"short": frame[years - 1], "long": frame[years], "observed": frame.index},
            index=frame.index,
        )
        exact = zero_coupon_returns(truth, short="short", long="long", maturity=float(years))
        reach = min(m for m in JAPAN_GRID if m >= years)
        cases = {
            "rounded to 0.01 % (Belgium)": (par.round(4), tuple(range(1, years + 1))),
            "rounded to 0.001 %, Japan's grid": (
                par.round(5),
                tuple(m for m in JAPAN_GRID if m <= reach),
            ),
        }
        for label, (curve, grid) in cases.items():
            zero = par_to_zero(curve[list(grid)], coupons_per_year=1, maturities=(years - 1, years))
            model_frame = pd.DataFrame(
                {"short": zero[years - 1], "long": zero[years], "observed": frame.index},
                index=frame.index,
            )
            model = zero_coupon_returns(
                model_frame, short="short", long="long", maturity=float(years)
            )
            rows.append(_row(f"A, {years} years, {label}", model, exact))
    return rows


def main() -> None:
    """Print the two tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    zeros = _curve(args.data_dir)
    print("Method B: a par bond priced at the next yield of the same maturity, against exact\n")
    print(_table(_method_b(zeros)))
    print("\nMethod A: par yields bootstrapped back to zeros, against the zero model\n")
    print(_table(_method_a(zeros)))
    print(
        f"\nPass rule for method B (design note 22.4): |mean| < {PASS_MEAN} % a year and "
        f"correlation > {PASS_CORRELATION}."
    )


if __name__ == "__main__":
    main()

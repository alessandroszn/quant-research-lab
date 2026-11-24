"""Write the derivatives validation page from the published cases (design note 17.1).

Usage, from the repository root: ``uv run python scripts/derivatives_validation.py``

Each case is a worked example from a textbook with its printed value. The page shows, side by
side, the printed value, ours (:mod:`qrlab.derivatives`) and QuantLib's (a test-only
dependency, its Black formula and Black calculator), with the two differences. QuantLib is
imported here, in a script, never in the library. A test checks that the committed page is
the generated one and that every case agrees.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qrlab.derivatives import (
    OptionType,
    OptionValue,
    black76_value,
    bsm_implied_volatility,
    bsm_value,
)

__all__ = ["CASES", "OUTPUT", "Case", "page", "rows"]

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/guides/derivatives-validation.md"
CALL, PUT = OptionType.CALL, OptionType.PUT


@dataclass(frozen=True)
class Case:
    """One printed value and how to compute it, ours and QuantLib's."""

    name: str
    quantity: str
    source: str
    printed: float
    decimals: int  # the printed value's decimals: ours must round to it
    ours: Callable[[], float]
    quantlib: Callable[[Any], float]


def _bsm(kind: OptionType, s: float, k: float, t: float, r: float, sigma: float,
         q: float = 0.0) -> OptionValue:  # fmt: skip
    return bsm_value(kind, spot=s, strike=k, time=t, rate=r, dividend_yield=q, volatility=sigma)


def _calculator(ql: Any, kind: OptionType, s: float, k: float, t: float, r: float,
                sigma: float, q: float = 0.0) -> Any:  # fmt: skip
    option = ql.Option.Call if kind is CALL else ql.Option.Put
    forward = s * math.exp((r - q) * t)
    return ql.BlackCalculator(ql.PlainVanillaPayoff(option, k), forward, sigma * math.sqrt(t),
                              math.exp(-r * t))  # fmt: skip


_ESCROWED = 40 - 0.5 * math.exp(-0.09 * 2 / 12) - 0.5 * math.exp(-0.09 * 5 / 12)
_GREEKS = (49.0, 50.0, 20 / 52, 0.05, 0.20)

CASES: tuple[Case, ...] = (
    Case("A European call", "price", "Hull, Example 15.6", 4.76, 2,
         lambda: _bsm(CALL, 42, 40, 0.5, 0.10, 0.20).price,
         lambda ql: _calculator(ql, CALL, 42, 40, 0.5, 0.10, 0.20).value()),
    Case("A European put", "price", "Hull, Example 15.6", 0.81, 2,
         lambda: _bsm(PUT, 42, 40, 0.5, 0.10, 0.20).price,
         lambda ql: _calculator(ql, PUT, 42, 40, 0.5, 0.10, 0.20).value()),
    Case("The Greeks of a call", "delta", "Hull, chapter 19", 0.522, 3,
         lambda: _bsm(CALL, *_GREEKS).delta,
         lambda ql: _calculator(ql, CALL, *_GREEKS).delta(49.0)),
    Case("The Greeks of a call", "gamma", "Hull, chapter 19", 0.066, 3,
         lambda: _bsm(CALL, *_GREEKS).gamma,
         lambda ql: _calculator(ql, CALL, *_GREEKS).gamma(49.0)),
    Case("The Greeks of a call", "vega (per 1.00)", "Hull, chapter 19", 12.1, 1,
         lambda: _bsm(CALL, *_GREEKS).vega,
         lambda ql: _calculator(ql, CALL, *_GREEKS).vega(20 / 52)),
    Case("The Greeks of a call", "theta (a year)", "Hull, chapter 19", -4.31, 2,
         lambda: _bsm(CALL, *_GREEKS).theta,
         lambda ql: _calculator(ql, CALL, *_GREEKS).theta(49.0, 20 / 52)),
    Case("The Greeks of a call", "rho (per 1.00)", "Hull, chapter 19", 8.91, 2,
         lambda: _bsm(CALL, *_GREEKS).rho,
         lambda ql: _calculator(ql, CALL, *_GREEKS).rho(20 / 52)),
    Case("A put on oil futures (Black-76)", "price", "Hull, chapter 18", 1.12, 2,
         lambda: black76_value(PUT, forward=20, strike=20, time=4 / 12, rate=0.09,
                               volatility=0.25).price,
         lambda ql: ql.blackFormula(ql.Option.Put, 20.0, 20.0, 0.25 * math.sqrt(4 / 12),
                                    math.exp(-0.09 * 4 / 12))),
    Case("An implied volatility", "volatility", "Hull, chapter 15", 0.235, 3,
         lambda: bsm_implied_volatility(1.875, CALL, spot=21, strike=20, time=0.25, rate=0.10,
                                        dividend_yield=0.0),
         lambda ql: ql.blackFormulaImpliedStdDev(ql.Option.Call, 20.0, 21 * math.exp(0.025),
                                                 1.875, math.exp(-0.025), 0.0, 0.2, 1e-14,
                                                 200) / math.sqrt(0.25)),
    Case("An index option with a dividend yield", "price", "Hull, chapter 17", 51.83, 2,
         lambda: _bsm(CALL, 930, 900, 2 / 12, 0.08, 0.20, 0.03).price,
         lambda ql: _calculator(ql, CALL, 930, 900, 2 / 12, 0.08, 0.20, 0.03).value()),
    Case("A call with two cash dividends (escrowed)", "price", "Hull, chapter 15", 3.67, 2,
         lambda: _bsm(CALL, _ESCROWED, 40, 0.5, 0.09, 0.30).price,
         lambda ql: _calculator(ql, CALL, _ESCROWED, 40, 0.5, 0.09, 0.30).value()),
)  # fmt: skip
"""The published cases; ``decimals`` is how many the book prints."""


def rows(ql: Any) -> list[dict[str, object]]:
    """Return one row per case: printed, ours, QuantLib's and the agreements."""
    out = []
    for case in CASES:
        ours, theirs = case.ours(), float(case.quantlib(ql))
        out.append({
            "case": case.name, "quantity": case.quantity, "source": case.source,
            "printed": case.printed, "decimals": case.decimals, "ours": ours,
            "quantlib": theirs,
            "rounds_to_printed": round(ours, case.decimals) == round(case.printed, case.decimals),
            "relative_to_quantlib": abs(ours - theirs) / abs(theirs),
        })  # fmt: skip
    return out


def page(ql: Any) -> str:
    """Return the validation page as Markdown."""
    lines = [
        "# Derivatives: validation",
        "",
        "<!-- Generated by scripts/derivatives_validation.py: do not edit by hand. -->",
        "",
        "Every price and Greek of `qrlab.derivatives` is checked three ways (design note 17.1):",
        "",
        "- against a **published value**: the worked examples of Hull's *Options, Futures, and",
        "  Other Derivatives*, which prints them to two or three decimals;",
        "- against an **independent implementation**: QuantLib "
        f"{ql.__version__}, a test-only dependency that the library never imports;",
        "- against the **model's identities**: put-call parity and finite-difference Greeks, in",
        "  the tests and in the `checks` table of every `option_pricing` run.",
        "",
        "The table below is the first two. *Rounds to printed* is whether our value, rounded to",
        "the book's decimals, is the book's value; the last column is our difference from",
        "QuantLib, relative to its value.",
        "",
        "| Case | Quantity | Source | Printed | Ours | QuantLib | Rounds to printed |"
        " Relative to QuantLib |",
        "|---|---|---|---:|---:|---:|:---:|---:|",
    ]
    for row in rows(ql):
        decimals = int(row["decimals"])  # type: ignore[call-overload]
        lines.append(
            f"| {row['case']} | {row['quantity']} | {row['source']} | "
            f"{float(row['printed']):.{decimals}f} | {float(row['ours']):.6f} | "  # type: ignore[arg-type]
            f"{float(row['quantlib']):.6f} | "  # type: ignore[arg-type]
            f"{'yes' if row['rounds_to_printed'] else 'no'} | "
            f"{float(row['relative_to_quantlib']):.1e} |"  # type: ignore[arg-type]
        )
    lines += [
        "",
        "Every value on this page comes from plain numbers (time in years, continuously",
        "compounded rates), so the book's cases are reproduced exactly; dated contracts, day",
        "counts, rate curves and cash dividends are checked against QuantLib's dated engines in",
        "`tests/unit/derivatives/test_against_quantlib.py`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the page (no arguments)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        print("usage: derivatives_validation.py", file=sys.stderr)
        return 2
    import QuantLib as ql  # type: ignore[import-untyped]  # noqa: N813 - test-only dependency

    OUTPUT.write_bytes(page(ql).encode("utf-8"))
    print(f"wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":  # pragma: no cover - run by hand
    raise SystemExit(main())

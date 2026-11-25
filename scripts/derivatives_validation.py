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
    BarrierKind,
    ExerciseStyle,
    OptionType,
    OptionValue,
    barrier_value,
    binomial_lattice,
    black76_value,
    bsm_implied_volatility,
    bsm_value,
    crr_value,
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
    decimals: int  # the printed value's decimals
    ours: Callable[[], float]
    quantlib: Callable[[Any], float] | None  # None: QuantLib has no such method
    compare: int | None = None  # decimals ours must round to, when not the printed ones
    tolerance: float = 1e-12  # our difference from QuantLib, relative, at most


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
_HULL_PUT = {"spot": 50.0, "strike": 50.0, "time": 5 / 12, "rate": 0.10, "dividend_yield": 0.0,
             "volatility": 0.40}  # fmt: skip


def _two_step(exercise: ExerciseStyle) -> float:
    return binomial_lattice(PUT, exercise, spot=50, strike=52, time=2.0, rate=0.05,
                            dividend_yield=0.0, up=1.2, down=0.8, steps=2).price  # fmt: skip


def _crr(steps: int, **changes: float) -> float:
    args = {**_HULL_PUT, **changes}
    cash = ((3.5 / 12, 2.06),) if "spot" in changes else ()
    return crr_value(PUT, ExerciseStyle.AMERICAN, steps=steps, cash=cash,
                     **args).price  # fmt: skip


def _ql_crr(ql: Any, steps: int) -> float:
    """QuantLib's CRR tree (its additive probability) on Hull's American put, 150/360 years."""
    today = ql.Date(1, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual360()
    option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, 50.0),
                              ql.AmericanExercise(today, today + 150))  # fmt: skip
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(50.0)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.10, counter)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.TARGET(), 0.40, counter)),
    )
    option.setPricingEngine(ql.BinomialVanillaEngine(process, "crr", steps))
    return float(option.NPV())


_HAUG = {"spot": 100.0, "strike": 100.0, "time": 0.5, "rate": 0.08, "dividend_yield": 0.04,
         "volatility": 0.25, "rebate": 3.0}  # fmt: skip


def _haug(kind: BarrierKind, option: OptionType) -> float:
    level = 95.0 if kind.down else 105.0
    return barrier_value(option, kind, barrier=level, **_HAUG)


def _ql_haug(ql: Any, kind: BarrierKind, option: OptionType) -> float:
    """QuantLib's analytic barrier engine on Haug's table, 180/360 years."""
    today = ql.Date(2, 1, 2026)
    ql.Settings.instance().evaluationDate = today
    counter = ql.Actual360()
    names = {BarrierKind.DOWN_AND_OUT: "DownOut", BarrierKind.UP_AND_OUT: "UpOut",
             BarrierKind.DOWN_AND_IN: "DownIn", BarrierKind.UP_AND_IN: "UpIn"}  # fmt: skip
    ql_kind = ql.Option.Call if option is CALL else ql.Option.Put
    level = 95.0 if kind.down else 105.0
    deal = ql.BarrierOption(getattr(ql.Barrier, names[kind]), level, 3.0,
                            ql.PlainVanillaPayoff(ql_kind, 100.0),
                            ql.EuropeanExercise(today + 180))  # fmt: skip
    process = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(100.0)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.04, counter)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, 0.08, counter)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.TARGET(), 0.25, counter)),
    )
    deal.setPricingEngine(ql.AnalyticBarrierEngine(process))
    return float(deal.NPV())


def _haug_case(kind: BarrierKind, option: OptionType, printed: float) -> Case:
    words = kind.value.replace("_", "-")
    article = "An" if words.startswith("up") else "A"
    name = f"{article} {words} {'call' if option is CALL else 'put'}, barrier "
    name += "95" if kind.down else "105"
    return Case(name, "price", "Haug, standard barrier options (rebate 3)", printed, 4,
                lambda: _haug(kind, option), lambda ql: _ql_haug(ql, kind, option),
                tolerance=1e-10)  # fmt: skip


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
    Case("A two-step tree, European put", "price", "Hull, chapter 13 (p rounded to 0.6282)",
         4.1923, 4, lambda: _two_step(ExerciseStyle.EUROPEAN), None, compare=2),
    Case("A two-step tree, American put", "price", "Hull, chapter 13 (p rounded to 0.6282)",
         5.0894, 4, lambda: _two_step(ExerciseStyle.AMERICAN), None, compare=2),
    Case("An American put, CRR, 5 steps", "price", "Hull, Example 21.1", 4.49, 2,
         lambda: _crr(5), lambda ql: _ql_crr(ql, 5), tolerance=1e-3),
    Case("An American put, CRR, 30 steps", "price", "Hull, chapter 21", 4.263, 3,
         lambda: _crr(30), lambda ql: _ql_crr(ql, 30), tolerance=1e-3),
    Case("An American put, CRR, 50 steps", "price", "Hull, chapter 21", 4.272, 3,
         lambda: _crr(50), lambda ql: _ql_crr(ql, 50), tolerance=1e-3),
    Case("An American put, CRR, 100 steps", "price", "Hull, chapter 21", 4.278, 3,
         lambda: _crr(100), lambda ql: _ql_crr(ql, 100), tolerance=1e-3),
    Case("An American put with a known dividend, 5 steps", "price", "Hull, chapter 21", 4.44,
         2, lambda: _crr(5, spot=52.0), None),
    _haug_case(BarrierKind.DOWN_AND_OUT, CALL, 6.7924),
    _haug_case(BarrierKind.UP_AND_OUT, CALL, 2.3580),
    _haug_case(BarrierKind.DOWN_AND_IN, CALL, 4.0109),
    _haug_case(BarrierKind.UP_AND_IN, CALL, 8.4482),
    _haug_case(BarrierKind.DOWN_AND_OUT, PUT, 2.2947),
    _haug_case(BarrierKind.UP_AND_OUT, PUT, 5.4932),
    _haug_case(BarrierKind.DOWN_AND_IN, PUT, 6.5677),
    _haug_case(BarrierKind.UP_AND_IN, PUT, 3.3721),
)  # fmt: skip
"""The published cases; ``decimals`` is how many the book prints."""


def rows(ql: Any) -> list[dict[str, object]]:
    """Return one row per case: printed, ours, QuantLib's and the agreements."""
    out = []
    for case in CASES:
        ours = case.ours()
        theirs = None if case.quantlib is None else float(case.quantlib(ql))
        digits = case.decimals if case.compare is None else case.compare
        out.append({
            "case": case.name, "quantity": case.quantity, "source": case.source,
            "printed": case.printed, "decimals": case.decimals, "ours": ours,
            "quantlib": theirs, "tolerance": case.tolerance,
            "rounds_to_printed": round(ours, digits) == round(case.printed, digits),
            "relative_to_quantlib": None if theirs is None else abs(ours - theirs) / abs(theirs),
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
            f"{_cell(row['quantlib'], '.6f')} | "
            f"{'yes' if row['rounds_to_printed'] else 'no'} | "
            f"{_cell(row['relative_to_quantlib'], '.1e')} |"
        )
    lines += [
        "",
        "**The barriers.** Haug's table: spot and strike 100, rebate 3, half a year, rate 8 %,",
        "cost of carry 4 % (a dividend yield of 4 %), volatility 25 %; the formula is Reiner and",
        "Rubinstein's, as Haug writes it, and QuantLib's is its analytic barrier engine. The",
        "finite-difference grid is checked against both in the tests.",
        "",
        "**The trees.** Hull rounds the two-step tree's probability to 0.6282 before",
        "multiplying, so his fourth decimal differs from ours, which uses it unrounded; those two",
        "rows are compared to two decimals. QuantLib's CRR tree uses an additive probability,",
        "(1 + drift Δt / Δx) / 2, where Hull and we use (e^((r-q)Δt) - d)/(u - d): the two trees",
        "differ by a term of order Δt, so its column agrees to about 1e-3 at 5 steps and closer",
        "with more. QuantLib has no tree with given u and d, nor Hull's known-dividend method:",
        "\u2014 marks it. The American trees also converge to QuantLib's finite differences on a",
        "fine grid in `tests/unit/derivatives/test_against_quantlib.py`.",
        "",
        "Every value on this page comes from plain numbers (time in years, continuously",
        "compounded rates), so the book's cases are reproduced exactly; dated contracts, day",
        "counts, rate curves and cash dividends are checked against QuantLib's dated engines in",
        "`tests/unit/derivatives/test_against_quantlib.py`.",
        "",
    ]
    return "\n".join(lines)


def _cell(value: object, spec: str) -> str:
    """Return a number in ``spec``, or a dash where QuantLib has no such method."""
    return "\u2014" if value is None else format(float(value), spec)  # type: ignore[arg-type]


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

"""The portfolio against a benchmark (design note 11.2), with hand values.

Three monthly periods: portfolio r = (2, -1, 3) %, benchmark b = (1, 0, 2) %, active
a = (1, -1, 1) %:

- mean a = 1/3 %, s_a = sqrt(4/3) % = 1.154701 %;
- tracking error = sqrt(4/3) x sqrt(12) % = 4.00 %;
- information ratio = (12 x 1/3 %) / 4 % = 1.00;
- cumulative: 1.02 x 0.99 x 1.03 - 1 = 4.0094 % against 1.01 x 1.00 x 1.02 - 1 = 3.02 %;
- beta on plain returns: S_xy / S_xx = 4 / 2 = 2.0, alpha = 4/3 - 2 x 1 = -2/3 % a month,
  -8 % a year;
- with a constant risk-free rate rf, beta is unchanged and alpha becomes alpha + rf (beta - 1):
  rf = 0.1 % a month gives -2/3 % + 0.1 % a month, -6.8 % a year.

Currency: a USD benchmark at 100 -> 110 while EUR/USD goes 1.25 -> 1.10 is 80 -> 100 in EUR,
a +25 % return.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest

from qrlab.core.errors import ValidationError
from qrlab.core.money import Currency
from qrlab.data import parse_ecb_fx
from qrlab.data.provenance import Dataset, Provenance
from qrlab.experiments.kinds._portfolio_benchmark import (
    MONTH_END_DAYS,
    BenchmarkOutputs,
    BenchmarkSpec,
    Composite,
    compare,
    compare_blocks,
    compare_files,
    parse_benchmark,
)
from qrlab.portfolio import Rebalancing, WeightChange

EUR, USD = Currency("EUR"), Currency("USD")
D0, D1, D2, D3 = date(2026, 1, 30), date(2026, 2, 27), date(2026, 3, 31), date(2026, 4, 30)
DATES = [D0, D1, D2, D3]
SPEC = BenchmarkSpec("Example index, net total return")


def _series(values: list[float], days: list[date], name: str = "x") -> pd.Series:
    return pd.Series(values, index=pd.DatetimeIndex([pd.Timestamp(d) for d in days]), name=name)


def _twr(first: float | None = 0.001) -> pd.Series:
    """TWR with a start-of-day return on the first date (left out of the comparison)."""
    values = [0.02, -0.01, 0.03]
    days = [D1, D2, D3]
    if first is not None:
        values, days = [first, *values], [D0, *days]
    return _series(values, days, "TWR")


LEVELS = _series([100.0, 101.0, 101.0, 103.02], DATES)


def _compare(**changes: object) -> object:
    arguments: dict[str, object] = {
        "level": LEVELS,
        "currency": EUR,
        "base": EUR,
        "fx": None,
        "fx_max_age_days": None,
        "max_price_age_days": 0,
        "dates": DATES,
        "twr_returns": _twr(),
        "risk_free": None,
        "monthly": True,
    }
    return compare(SPEC, **(arguments | changes))  # type: ignore[arg-type]


def _fx(lines: str) -> Dataset:
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w") as archive:
        archive.writestr("eurofxref-hist.csv", lines)
    data = content.getvalue()
    provenance = Provenance(
        source="ecb", dataset="eurofxref-hist", url="file:fx.zip",
        retrieved_at=datetime(2026, 5, 1, tzinfo=UTC), sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data), terms="synthetic",
    )  # fmt: skip
    return parse_ecb_fx(data, provenance)


def test_three_months_by_hand() -> None:
    out = _compare()
    s = out.summary  # type: ignore[attr-defined]
    assert (s.window_start, s.window_end, s.n_periods) == (D1, D3, 3)  # the first date is out
    assert s.portfolio_total == pytest.approx(1.02 * 0.99 * 1.03 - 1.0, abs=1e-12)
    assert s.benchmark_total == pytest.approx(0.0302, abs=1e-12)
    assert s.tracking_error == pytest.approx(0.04, abs=1e-12)
    assert s.information_ratio == pytest.approx(1.0, abs=1e-12)
    assert s.capm.beta == pytest.approx(2.0, abs=1e-12)
    assert s.capm.alpha_annualised == pytest.approx(-0.08, abs=1e-12)
    assert s.capm.n == 3
    assert not s.on_excess
    assert s.reasons == {"down_capture": "down_capture: the benchmark has no down periods"}
    # Up in two months: (1.02 x 1.03)^6 - 1 over (1.01 x 1.02)^6 - 1 (20.3).
    assert s.up_capture == pytest.approx((1.0506**6 - 1) / (1.0302**6 - 1), abs=1e-12)
    assert (s.up_periods, s.down_periods, s.down_capture) == (2, 0, None)
    assert s.carried == ()
    table = out.table  # type: ignore[attr-defined]
    assert table["active"].tolist() == pytest.approx([0.01, -0.01, 0.01], abs=1e-12)
    scalars = out.scalars  # type: ignore[attr-defined]
    assert scalars["active_total"] == pytest.approx(1.02 * 0.99 * 1.03 - 1.0302, abs=1e-12)
    assert set(scalars) == {
        "compared_total", "benchmark_total", "active_total", "tracking_error",
        "information_ratio", "beta", "beta_se", "alpha_annual", "alpha_annual_se", "r_squared",
        "up_capture", "up_months", "down_months",
    }  # fmt: skip
    assert out.portfolio_returns.index.equals(out.benchmark_returns.index)  # type: ignore[attr-defined]


def test_end_of_day_timing_has_no_first_return() -> None:
    out = _compare(twr_returns=_twr(first=None))
    assert out.summary.n_periods == 3  # type: ignore[attr-defined]
    assert out.summary.tracking_error == pytest.approx(0.04, abs=1e-12)  # type: ignore[attr-defined]


def test_a_constant_risk_free_rate_moves_alpha_only() -> None:
    rf = _series([0.001, 0.001, 0.001], [D1, D2, D3])
    out = _compare(risk_free=rf)
    s = out.summary  # type: ignore[attr-defined]
    assert s.on_excess
    assert s.capm.beta == pytest.approx(2.0, abs=1e-12)
    assert s.capm.alpha_annualised == pytest.approx(12 * (-0.02 / 3 + 0.001), abs=1e-12)
    table = out.table  # type: ignore[attr-defined]
    assert table["excess_portfolio"].tolist() == pytest.approx([0.019, -0.011, 0.029])
    assert s.tracking_error == pytest.approx(0.04, abs=1e-12)  # unchanged by the risk-free
    with pytest.raises(ValidationError, match="does not cover"):
        _compare(risk_free=rf.iloc[:2])


def test_a_foreign_benchmark_is_valued_in_the_base_currency() -> None:
    fx = _fx("Date,USD,\n2026-02-27,1.10,\n2026-01-30,1.25,\n")
    out = _compare(
        level=_series([100.0, 110.0], [D0, D1]), currency=USD, fx=fx, fx_max_age_days=0,
        dates=[D0, D1], twr_returns=_series([0.02], [D1]), monthly=False,
    )  # fmt: skip
    assert out.benchmark_returns.tolist() == pytest.approx([0.25], abs=1e-12)  # type: ignore[attr-defined]
    with pytest.raises(ValidationError, match="needs an fx input"):
        _compare(currency=USD)


def test_carried_values_are_listed_and_old_ones_refused() -> None:
    gap = _series([100.0, 101.0, 103.02], [D0, D1, D3])  # no level on D2 (31 March)
    out = _compare(level=gap, max_price_age_days=40)
    assert out.summary.carried == (("level", D2, D1),)  # type: ignore[attr-defined]
    assert out.benchmark_returns.tolist() == pytest.approx([0.01, 0.0, 0.02])  # type: ignore[attr-defined]
    with pytest.raises(ValidationError, match="older than 0 days"):
        _compare(level=gap)
    with pytest.raises(ValidationError, match="no benchmark level on or before"):
        _compare(level=LEVELS.iloc[1:])
    fx = _fx("Date,USD,\n2026-04-30,1.0,\n2026-02-27,1.0,\n2026-01-30,1.0,\n")
    out = _compare(currency=USD, fx=fx, fx_max_age_days=40)
    assert ("USD rate", D2, D1) in out.summary.carried  # type: ignore[attr-defined]


def test_measures_that_do_not_exist_say_why() -> None:
    daily = _compare(monthly=False).summary  # type: ignore[attr-defined]
    assert daily.tracking_error is None
    assert daily.capm is None
    assert "monthly" in daily.reasons["capm"]
    assert daily.portfolio_total is not None  # the cumulative returns need no frequency
    two = _compare(dates=DATES[:3], twr_returns=_twr().iloc[:3]).summary  # type: ignore[attr-defined]
    assert two.tracking_error is not None
    assert "at least 3" in two.reasons["capm"]
    none = _compare(dates=[D0], twr_returns=_twr().iloc[:1]).summary  # type: ignore[attr-defined]
    assert none.n_periods == 0
    assert none.window_start is None
    assert none.portfolio_total is None


def test_cross_check_against_numpy(rng: np.random.Generator) -> None:
    days = [d.date() for d in pd.date_range("2020-01-31", periods=37, freq="ME")]
    levels = _series(list(100.0 * np.cumprod(1.0 + rng.normal(0.005, 0.03, 37))), days)
    r = rng.normal(0.006, 0.035, 36)
    out = _compare(level=levels, dates=days, twr_returns=_series(list(r), days[1:])).summary  # type: ignore[attr-defined]
    b = levels.to_numpy()[1:] / levels.to_numpy()[:-1] - 1.0
    assert out.tracking_error == pytest.approx(np.std(r - b, ddof=1) * np.sqrt(12), rel=1e-12)
    slope, intercept = np.polyfit(b, r, 1)
    assert out.capm.beta == pytest.approx(slope, rel=1e-10)
    assert out.capm.alpha_annualised == pytest.approx(12 * intercept, rel=1e-9)


def test_captures_by_hand() -> None:
    """The note's example (20.3): (2, -1, 3, -1) % against (1, -1, 2, -2) %, monthly."""
    days = [d.date() for d in pd.date_range("2026-01-31", periods=5, freq="ME")]
    growth = np.cumprod([1.0, 1.01, 0.99, 1.02, 0.98])
    out = _compare(
        level=_series(list(100.0 * growth), days),
        dates=days,
        twr_returns=_series([0.02, -0.01, 0.03, -0.01], days[1:]),
    ).summary  # type: ignore[attr-defined]
    assert out.up_capture == pytest.approx(1.763659, abs=1e-6)
    assert out.down_capture == pytest.approx(0.684440, abs=1e-6)


def test_parse_benchmark() -> None:
    assert parse_benchmark({}) is None
    assert parse_benchmark({"benchmark": {"name": "Index"}}) == BenchmarkSpec("Index")
    with pytest.raises(ValidationError, match="must be a table"):
        parse_benchmark({"benchmark": "Index"})
    with pytest.raises(ValidationError, match="name"):
        parse_benchmark({"benchmark": {}})


# ------------------------------------------------------------------ composites (design note 20.3)
# The hand case of tests/unit/portfolio/test_composite.py: 60 % of A, +10 % then -10 %, and 40 % of
# B, +5 % then +4.761905 %; monthly 8 % and -4.095238 %, never 8 % and -4.259259 %.
MONTHLY_MIX = Composite("files", {"A": 0.6, "B": 0.4}, Rebalancing.MONTHLY)
MIX = BenchmarkSpec("60/40", MONTHLY_MIX)
THREE = DATES[:3]


def _files(**changes: object) -> BenchmarkOutputs:
    fx = _fx("Date,USD\n2026-03-31,1.25\n2026-02-27,1.1904761904761905\n2026-01-30,1.25\n")
    arguments: dict[str, object] = {
        "spec": MIX,
        "levels": {
            "A": (_series([100.0, 110.0, 99.0], THREE), EUR),
            "B": (_series([200.0, 200.0, 220.0], THREE), USD),
        },
        "base": EUR, "fx": fx, "fx_max_age_days": 0, "max_price_age_days": 0, "dates": THREE,
        "twr_returns": _twr().iloc[:3], "risk_free": None, "monthly": True,
    }  # fmt: skip
    return compare_files(**(arguments | changes))  # type: ignore[arg-type]


def test_a_composite_of_files_by_hand() -> None:
    out = _files()
    assert out.benchmark_returns.tolist() == pytest.approx([0.08, -0.04095238095238095], abs=1e-12)
    assert out.portfolio_returns.tolist() == [0.02, -0.01]
    assert out.rebalancings is not None
    assert len(out.rebalancings) == 4  # the start and the end of February, two components each
    composite = out.summary.composite
    assert composite is not None
    assert composite.weights == ((D0, {"A": 0.6, "B": 0.4}),)
    assert out.summary.currency == EUR
    kept = BenchmarkSpec("60/40", Composite("files", MONTHLY_MIX.weights, Rebalancing.NEVER))
    assert _files(spec=kept).benchmark_returns.iloc[1] == pytest.approx(-0.0425925925925926)


def test_one_component_equals_the_single_series() -> None:
    alone = Composite("files", {"X": 1.0}, Rebalancing.YEARLY)
    out = compare_files(
        BenchmarkSpec("X", alone), levels={"X": (LEVELS, EUR)}, base=EUR, fx=None,
        fx_max_age_days=None, max_price_age_days=0, dates=DATES, twr_returns=_twr(),
        risk_free=None, monthly=True,
    )  # fmt: skip
    single = _compare()
    assert out.scalars == pytest.approx(single.scalars, abs=1e-12)  # type: ignore[attr-defined]


def test_components_and_files_must_match() -> None:
    a = (_series([100.0, 110.0, 99.0], THREE), EUR)
    with pytest.raises(ValidationError, match=r"weights name \['B'\]"):
        _files(levels={"A": a})
    with pytest.raises(ValidationError, match=r"hold \['C'\], which have no weight"):
        _files(levels={"A": a, "B": a, "C": a})
    with pytest.raises(ValidationError, match="the benchmark B is in USD"):
        _files(fx=None)


def test_a_file_component_is_read_only_while_it_is_held() -> None:
    later = Composite(
        "files", {"A": 1.0}, Rebalancing.NEVER, (WeightChange(date(2026, 2, 15), {"B": 1.0}),)
    )
    levels = {
        "A": (_series([100.0, 110.0], THREE[:2]), EUR),  # closed in February
        "B": (_series([50.0, 55.0], THREE[1:]), EUR),  # opened in February
    }
    out = _files(spec=BenchmarkSpec("then", later), levels=levels)
    assert out.benchmark_returns.tolist() == pytest.approx([0.1, 0.1], abs=1e-12)
    stale = {**levels, "B": (_series([50.0], [D1]), EUR)}
    with pytest.raises(ValidationError, match="benchmark B level on 2026-03-31 would come from"):
        _files(spec=BenchmarkSpec("then", later), levels=stale)


BLOCK_MIX = BenchmarkSpec("mix", Composite("blocks", {"a": 0.6, "b": 0.4}, Rebalancing.MONTHLY))
ENDS = pd.date_range("2026-01-31", periods=4, freq="ME")
BLOCK_RETURNS = pd.DataFrame(
    {"a": [0.07, 0.10, -0.10, np.nan], "b": [0.07, 0.05, 1.0 / 21.0, 0.01]}, index=ENDS
)
DAILY = [D0, date(2026, 2, 10), date(2026, 2, 20), D1, date(2026, 3, 16), D2]
DAILY_TWR = [0.01, -0.02, 0.015, 0.03, -0.01]


def _blocks(**changes: object) -> BenchmarkOutputs:
    arguments: dict[str, object] = {
        "spec": BLOCK_MIX, "returns": BLOCK_RETURNS, "names": {"a": "World", "b": "Bonds"},
        "base": EUR, "dates": DAILY, "twr_returns": _series(DAILY_TWR, DAILY[1:]),
        "risk_free": None,
    }  # fmt: skip
    return compare_blocks(**(arguments | changes))  # type: ignore[arg-type]


def test_blocks_are_compared_month_by_month() -> None:
    out = _blocks()
    # February: 1.01 x 0.98 x 1.015 - 1 = 0.4647 %; March: 1.03 x 0.99 - 1 = 1.97 %.
    assert out.portfolio_returns.tolist() == pytest.approx([0.004647, 0.0197], abs=1e-12)
    assert out.benchmark_returns.tolist() == pytest.approx([0.08, -0.04095238095238095], abs=1e-12)
    assert [d.date() for d in pd.DatetimeIndex(out.table.index)] == [D1, D2]
    composite = out.summary.composite
    assert composite is not None
    assert composite.weights == ((D0, {"World": 0.6, "Bonds": 0.4}),)
    assert composite.left_out == ()
    assert out.summary.up_periods == out.summary.down_periods == 1


def test_months_the_blocks_or_the_portfolio_do_not_cover_are_left_out() -> None:
    first = date(2026, 1, 12)
    days = [first, *DAILY, D3, date(2026, 5, 11)]
    twr = _series([0.5, *DAILY_TWR, 0.02, 0.9], days[1:])
    out = _blocks(dates=days, twr_returns=twr)
    assert out.portfolio_returns.tolist() == pytest.approx([0.004647, 0.0197], abs=1e-12)
    composite = out.summary.composite
    assert composite is not None
    # January and May are not whole; block a has no return in April yet.
    assert composite.left_out == (("2026-01", "part"), ("2026-04", "block"), ("2026-05", "part"))


def test_a_month_without_a_portfolio_return_is_left_out() -> None:
    out = _blocks(twr_returns=_series(DAILY_TWR[1:], DAILY[2:]))  # nothing held on 10 February
    assert out.portfolio_returns.tolist() == pytest.approx([0.0197], abs=1e-12)
    assert out.benchmark_returns.tolist() == pytest.approx([-0.04095238095238095], abs=1e-12)
    assert out.summary.composite is not None
    assert out.summary.composite.left_out == (("2026-02", "portfolio"),)


def test_blocks_that_start_later_and_a_change_before_them() -> None:
    late = BLOCK_RETURNS.assign(a=[np.nan, np.nan, -0.10, 0.02])
    spec = BenchmarkSpec(
        "mix",
        Composite("blocks", {"a": 1.0}, Rebalancing.NEVER,
                  (WeightChange(date(2026, 2, 3), {"a": 0.5, "b": 0.5}),)),
    )  # fmt: skip
    out = _blocks(spec=spec, returns=late)
    # February needs a, which has no return: the comparison opens at its end, on the new weights.
    assert out.benchmark_returns.tolist() == pytest.approx([(-0.10 + 1 / 21) / 2], abs=1e-12)
    assert out.summary.composite is not None
    assert out.summary.composite.left_out == (("2026-02", "block"),)


def test_blocks_with_nothing_to_compare() -> None:
    out = _blocks(returns=BLOCK_RETURNS.iloc[:1])
    assert out.summary.n_periods == 0
    assert out.rebalancings is None
    assert out.summary.composite is not None
    assert out.summary.composite.left_out == (("2026-02", "block"), ("2026-03", "block"))
    one = _blocks(dates=[D0], twr_returns=_series([], []), risk_free=_series([], []))
    assert one.summary.n_periods == 0
    assert one.summary.composite is not None
    assert one.summary.composite.left_out == ()


def test_the_risk_free_rate_is_compounded_over_the_same_months() -> None:
    out = _blocks(risk_free=_series([0.001] * 5, DAILY[1:]))
    assert out.table["risk_free"].tolist() == pytest.approx([1.001**3 - 1, 1.001**2 - 1])
    assert out.summary.on_excess


def test_a_hole_in_the_blocks_or_in_the_dates_stops_the_run() -> None:
    days = [D0, D1, D2, D3]
    twr = _series([0.01, 0.01, 0.01], days[1:])
    holed = BLOCK_RETURNS.assign(a=[0.0, 0.1, np.nan, 0.1])
    with pytest.raises(ValidationError, match="blocks have no return in 2026-03"):
        _blocks(dates=days, twr_returns=twr, returns=holed)
    with pytest.raises(ValidationError, match="no valuation date in 2026-03"):
        _blocks(dates=[D0, D1, D3], twr_returns=twr)
    early = [D0, D1, date(2026, 3, 20), D3]
    with pytest.raises(ValidationError, match="last valuation date of 2026-03 is 2026-03-20"):
        _blocks(dates=early, twr_returns=twr)


@pytest.mark.parametrize("close", [date(2024, 12, 30), date(2024, 3, 28), date(2018, 12, 28)])
def test_the_last_trading_day_of_a_month_is_near_enough(close: date) -> None:
    before = (pd.Timestamp(close) - pd.offsets.MonthEnd(1)).date()
    ends = pd.date_range(before, periods=2, freq="ME")
    returns = pd.DataFrame({"a": [0.0, 0.10], "b": [0.0, 0.05]}, index=ends)
    out = _blocks(dates=[before, close], twr_returns=_series([0.02], [close]), returns=returns)
    assert (ends[1].date() - close).days <= MONTH_END_DAYS
    assert out.benchmark_returns.tolist() == pytest.approx([0.08], abs=1e-12)


def _spec(**changes: object) -> dict[str, object]:
    table: dict[str, object] = {
        "name": "60/40", "source": "blocks", "rebalancing": "yearly",
        "weights": {"developed_equity": 0.6, "euro_gov_10y": 0.4},
    }  # fmt: skip
    return {"benchmark": {k: v for k, v in (table | changes).items() if v is not None}}


def test_parse_a_composite() -> None:
    change = {"from": date(2025, 1, 1), "weights": {"euro_cash": 1}}
    spec = parse_benchmark(_spec(changes=[change]))
    assert spec is not None
    assert spec.composite == Composite(
        "blocks", {"developed_equity": 0.6, "euro_gov_10y": 0.4}, Rebalancing.YEARLY,
        (WeightChange(date(2025, 1, 1), {"euro_cash": 1.0}),),
    )  # fmt: skip
    assert spec.composite.components == ("developed_equity", "euro_gov_10y", "euro_cash")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"rebalancing": None}, "rebalancing"),
        ({"source": None}, "source"),
        ({"rebalancing": "weekly"}, "rebalancing"),
        ({"weights": {"developed_equity": 0.6}}, "add up to 0.6"),
        ({"weights": 1}, "must be a table of numbers"),
        ({"weights": {"nothing": 1.0}}, "nothing"),
        ({"weights": {"jst_equity_ita": 1.0}}, "jst_equity_ita is annual"),
        ({"changes": 1}, "must be a list of tables"),
        ({"changes": [1]}, "must be a list of tables"),
        ({"changes": [{"from": "2025", "weights": {}}]}, "from must be a date"),
        (
            {
                "changes": [
                    {"from": date(2025, m, 1), "weights": {"us_equity": 1.0}} for m in (2, 1)
                ]
            },
            "in date order",
        ),
    ],
)
def test_bad_composites_are_refused(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        parse_benchmark(_spec(**changes))

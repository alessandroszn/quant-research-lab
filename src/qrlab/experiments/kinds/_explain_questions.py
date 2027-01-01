"""The three questions on a portfolio's results, shared by the kinds that ask them (22.19, 22.19b).

``explain_lab`` asks them of portfolios of fixed weights, ``explain_portfolio`` of a real one.
Their settings, the factors' returns, the regressions with what makes them weak, and the test on
the two Sharpe ratios are the same.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from qrlab.blocks import CATALOGUE, block
from qrlab.core.calendar import Frequency
from qrlab.core.errors import ValidationError
from qrlab.experiments.kinds import _factor_files as ff
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.kinds._params import choice, number, table, text, whole
from qrlab.lab.explain import (
    BLOCK_LENGTHS,
    MIN_MONTHS,
    POWER,
    close_factors,
    exposures,
    rolling_exposures,
    sharpe_differences,
)
from qrlab.stats import factors_in_currency

__all__ = [
    "CONFIDENCE_FIELD",
    "DIFFERENCE_FIELD",
    "FACTORS_FIELD",
    "QUESTIONS",
    "RISK_FREE_FIELD",
    "Difference",
    "Factors",
    "asked",
    "explain",
    "factor_returns",
    "factors_notice",
    "missing_factors",
    "parse_classes",
    "parse_confidence",
    "parse_difference",
    "parse_factors",
    "parse_names",
    "parse_risk_free",
    "sharpe_test",
]

_MAX_FACTORS = 12
_PER_COEFFICIENT = 10  # months wanted for each coefficient
_TOGETHER = 0.9  # correlation beyond which two factors are hard to tell apart
_THE_SAME = 1.0 - 1e-9  # one factor twice: the regression has no answer
MIN_RESAMPLES = 199
QUESTIONS = ("factors", "attribution", "difference")
_FACTORS = (
    "The share factors are {whose}, published in dollars and before costs, turned into "
    "the run's currency: the market as an investment above the run's cash, the others as the "
    "profit of a position that invests nothing. A factor built from a block is the block's "
    "return minus cash. Errors are robust to autocorrelation (Newey-West, {lags} lags)."
)
_WHOSE = {
    False: "Kenneth French's",
    True: "Global Factor Data's (Jensen, Kelly and Pedersen, 2023, CC BY-NC 4.0: not for "
    "commercial use)",
}
_DIFFERENCE = (
    "The test is Ledoit and Wolf's (2008), with {resamples} bootstrap samples of blocks of "
    "{length} months. A high p-value does not say that the two are equal: it says that these data "
    "cannot tell them apart. The smallest visible difference is the one this many months would "
    "find {power:.0%} of the time. The years needed assume that the years to come look like these."
)


@dataclass(frozen=True)
class Factors:
    """The settings of the question on factors."""

    region: str | None
    shares: tuple[str, ...]
    blocks: tuple[str, ...] | None  # None: worked out from what is held
    hac_lags: int
    window: int | None


@dataclass(frozen=True)
class Difference:
    """The settings of the question on luck."""

    block_length: int
    hac_lags: int
    resamples: int


# ------------------------------------------------------------------------------- parsing
def asked(parameters: Mapping[str, object]) -> list[str]:
    """Return the questions a config asks; one is needed."""
    found = [name for name in QUESTIONS if name in parameters]
    if not found:
        raise ValidationError(f"ask at least one question: a table among {list(QUESTIONS)}")
    return found


def parse_confidence(parameters: Mapping[str, object]) -> float:
    """Read ``confidence``, between 0 and 1."""
    confidence = number(parameters, "confidence")
    if not 0.0 < confidence < 1.0:
        raise ValidationError("confidence must be between 0 and 1")
    return confidence


def parse_difference(parameters: Mapping[str, object], confidence: float) -> Difference | None:
    """Read ``[parameters.difference]``, ``None`` when it is absent."""
    if "difference" not in parameters:
        return None
    spec = table(
        parameters, "difference", required={"block_length", "hac_lags", "resamples"},
        optional=set(),
    )  # fmt: skip
    found = Difference(
        block_length=whole(spec, "block_length", minimum=1),
        hac_lags=whole(spec, "hac_lags", minimum=0),
        resamples=whole(spec, "resamples", minimum=MIN_RESAMPLES),
    )
    if (found.resamples + 1) * (1.0 - confidence) < 1.0 - 1e-9:
        raise ValidationError(f"{found.resamples} resamples are too few for {confidence:.4g}")
    return found


def parse_risk_free(parameters: Mapping[str, object], currency: str) -> str | None:
    """Read ``risk_free``, a monthly cash block of the run's currency; ``None`` when absent."""
    if "risk_free" not in parameters:
        return None
    item = block(text(parameters, "risk_free"))
    wanted = ("cash", currency, Frequency.MONTHLY)
    if (item.asset_class, item.currency, item.frequency) != wanted:
        cash = [
            k for k, c in CATALOGUE.items() if (c.asset_class, c.currency, c.frequency) == wanted
        ]
        raise ValidationError(
            f"risk_free must be cash in {currency}, not {item.id}; choose from {cash}"
        )
    return item.id


def parse_factors(
    parameters: Mapping[str, object], blocks: tuple[str, ...] | None
) -> Factors | None:
    """Read ``[parameters.factors]``, ``None`` when it is absent.

    ``blocks`` are the factors built from blocks, the typed ones or those worked out from the
    portfolios; ``None`` when the run will work them out.
    """
    if "factors" not in parameters:
        return None
    spec = table(
        parameters, "factors", required={"shares", "hac_lags"},
        optional={"region", "blocks", "window"},
    )  # fmt: skip
    shares = parse_names(spec["shares"], "factors.shares", list(ff.SHARES))
    regions = [*ff.REGIONS, *ff.SINGLE]
    region = choice(spec, "region", set(regions)) if "region" in spec else None
    if shares and region is None:
        raise ValidationError(f"factors.region is needed: one of {sorted(regions)}")
    if region is not None and not shares:
        raise ValidationError("factors.region goes with share factors: choose some in shares")
    if "blocks" in spec:
        parse_names(spec["blocks"], "factors.blocks", list(CATALOGUE))
    for name in blocks or ():
        if block(name).asset_class in ("cash", "inflation"):
            raise ValidationError(f"factors.blocks: {name} is not a risk to be explained by")
        if block(name).frequency is Frequency.ANNUAL:
            raise ValidationError(f"factors.blocks: {name} is annual, the factors are monthly")
    if not shares and blocks == ():
        raise ValidationError("factors: choose at least one share factor or one block")
    if len(shares) + len(blocks or ()) > _MAX_FACTORS:
        raise ValidationError(f"factors: at most {_MAX_FACTORS} together")
    return Factors(
        region=region,
        shares=tuple(k for k in ff.SHARES if k in shares),
        blocks=blocks,
        hac_lags=whole(spec, "hac_lags", minimum=0),
        window=whole(spec, "window", minimum=MIN_MONTHS) if "window" in spec else None,
    )


def parse_classes(parameters: Mapping[str, object], names: list[str]) -> dict[str, str] | None:
    """Read the owner's groups in ``[parameters.attribution]``, ``None`` when it is absent."""
    if "attribution" not in parameters:
        return None
    spec = table(parameters, "attribution", required=set(), optional={"classes"})
    value = spec.get("classes", {})
    if not isinstance(value, dict):
        raise ValidationError("attribution.classes must be a table: block = group")
    if unknown := sorted(set(value) - set(names)):
        raise ValidationError(f"attribution.classes: {unknown} are not chosen blocks")
    return {str(k): text(value, k).strip() for k in value}


def parse_names(value: object, where: str, known: list[str]) -> list[str]:
    """Read a list of names, each known and given once."""
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValidationError(f"{where} must be a list of names")
    if unknown := sorted(set(value) - set(known)):
        raise ValidationError(f"{where}: unknown {unknown}")
    if len(set(value)) != len(value):
        raise ValidationError(f"{where}: a name is listed twice")
    return value


# ------------------------------------------------------------------------------- answers
def factors_notice(spec: Factors) -> str:
    """Say whose the share factors are, and how the regression is made."""
    return _FACTORS.format(whose=_WHOSE[spec.region in ff.SINGLE], lags=spec.hac_lags)


def factor_returns(
    spec: Factors,
    returns: pd.DataFrame,
    published: pd.DataFrame | None,
    *,
    exchange: pd.Series | None,
    cash: pd.Series,
) -> pd.DataFrame:
    """Return every factor by month, in the run's currency, named as in the config.

    ``returns`` holds the blocks' returns, ``published`` the share factors in dollars and
    ``exchange`` the return of a dollar held still (:func:`~._factor_files.dollars`).
    """
    columns: dict[str, pd.Series] = {}
    if published is not None:
        assert exchange is not None  # the dollar comes with the share factors
        converted = factors_in_currency(published.loc[returns.index], exchange=exchange, cash=cash)
        columns |= {name: converted[ff.SHARES[name]] for name in spec.shares}
    columns |= {name: returns[name] - cash for name in spec.blocks or ()}
    return pd.DataFrame(columns)


def explain(
    excess: pd.DataFrame, factors: pd.DataFrame, spec: Factors, *, confidence: float
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """Return the tables ``exposures``, ``unexplained`` and ``rolling``, and what weakens them."""
    for one, other, _ in close_factors(factors, above=_THE_SAME):
        raise ValidationError(f"{one} and {other} are the same factor here: leave one out")
    found, rest = exposures(excess, factors, hac_lags=spec.hac_lags, confidence=confidence)
    tables = {"exposures": found, "unexplained": rest}
    n, k = len(factors), factors.shape[1] + 1
    warnings = []
    if n < _PER_COEFFICIENT * k:
        warnings.append(f"{n} months for {k} coefficients: fewer than ten for each")
    warnings += [
        f"{one} and {other} move almost together (correlation {value:.2f}): "
        "their two sensitivities are hard to tell apart"
        for one, other, value in close_factors(factors, above=_TOGETHER)
    ]
    if spec.window is None:
        return tables, warnings
    if spec.window >= n:
        warnings.append(
            f"no moving windows: they need more than {spec.window} months, there are {n}"
        )
        return tables, warnings
    tables["rolling"] = rolling_exposures(
        excess, factors, window=spec.window, hac_lags=spec.hac_lags, confidence=confidence
    )
    if spec.window < _PER_COEFFICIENT * k:
        warnings.append(
            f"the moving windows have {spec.window} months for {k} coefficients: "
            "fewer than ten for each"
        )
    return tables, warnings


def missing_factors(held: set[str], blocks: tuple[str, ...] | None) -> list[str]:
    """Say which asset classes are held with no factor that stands for them."""
    covered = {block(name).asset_class for name in blocks or ()}
    return [
        f"it holds {what} return ends up in the unexplained part"
        for what, kinds in (
            ("bonds and no factor stands for them: their", ff.BONDS),
            ("gold and no factor stands for it: its", frozenset({ff.GOLD})),
        )
        if held & kinds and not covered & kinds
    ]


def sharpe_test(
    excess: pd.DataFrame, reference: pd.Series, spec: Difference, *, confidence: float, seed: int
) -> tuple[dict[str, pd.DataFrame], str]:
    """Return the tables ``difference`` and ``other_block_lengths`` and what the test means."""
    result = sharpe_differences(
        excess, reference, block_length=spec.block_length, hac_lags=spec.hac_lags,
        resamples=spec.resamples, confidence=confidence, seed=seed,
    )  # fmt: skip
    said = _DIFFERENCE.format(resamples=spec.resamples, length=spec.block_length, power=POWER)
    return {"difference": result.table, "other_block_lengths": result.by_length}, said


# -------------------------------------------------------------------------------- schema
CONFIDENCE_FIELD = s.number(
    "confidence",
    "Confidence of every interval; a test says luck when its p-value is above 1 minus it.",
    "Confidenza di ogni intervallo; un test dice fortuna se il p-value supera 1 meno essa.",
    minimum=0.0, maximum=1.0, open_minimum=True, open_maximum=True, unit="fraction",
)  # fmt: skip

RISK_FREE_FIELD = s.text(
    "risk_free",
    "The cash block of the run's currency; the questions on factors and on luck need it.",
    "La liquidità nella valuta dell'analisi; serve alle domande su fattori e fortuna.",
    required=False,
)  # fmt: skip

FACTORS_FIELD = s.table(
    "factors",
    "What do they depend on? The return above cash explained by factors.",
    "Da cosa dipendono? Il rendimento oltre la liquidità spiegato dai fattori.",
    (
        s.listing(
            "shares",
            "Share factors, by Fama and French; may be empty.",
            "Fattori azionari, di Fama e French; può essere vuoto.",
            s.choice("share", "A factor.", "Un fattore.", tuple(ff.SHARES)),
            allow_empty=True,
        ),
        s.choice(
            "region",
            "The markets the share factors are built on; needed with share factors.",
            "I mercati su cui sono costruiti i fattori azionari; serve se ce ne sono.",
            (*ff.REGIONS, *ff.SINGLE),
            required=False,
        ),
        s.listing(
            "blocks",
            "Factors built from blocks, as the block minus cash; absent, ten-year bonds "
            "and gold are added when a portfolio holds bonds or gold.",
            "Fattori costruiti dai blocchi, come blocco meno liquidità; se assente, titoli "
            "di Stato a dieci anni e oro si aggiungono se un portafoglio ha obbligazioni o "
            "oro.",
            s.choice("block", "A building block.", "Un blocco.", tuple(sorted(CATALOGUE))),
            allow_empty=True,
            required=False,
        ),
        s.integer(
            "hac_lags",
            "Months of autocorrelation the errors allow for (Newey-West).",
            "Mesi di autocorrelazione di cui tengono conto gli errori (Newey-West).",
            minimum=0,
            unit="months",
        ),
        s.integer(
            "window",
            "Optional: repeat over moving windows this long, usually 36 or 60 months.",
            "Facoltativo: ripeti su finestre mobili così lunghe, di solito 36 o 60 mesi.",
            minimum=MIN_MONTHS,
            unit="months",
            required=False,
        ),
    ),
    required=False,
)  # fmt: skip

DIFFERENCE_FIELD = s.table(
    "difference",
    "Is the difference real, or luck? A test on the two Sharpe ratios.",
    "La differenza è vera o è fortuna? Un test sui due indici di Sharpe.",
    (
        s.integer(
            "block_length",
            f"Months drawn together; the test is repeated with "
            f"{', '.join(map(str, BLOCK_LENGTHS))}.",
            f"Mesi estratti insieme; il test è ripetuto con "
            f"{', '.join(map(str, BLOCK_LENGTHS))}.",
            minimum=1,
            unit="months",
        ),
        s.integer(
            "hac_lags",
            "Months of autocorrelation the error allows for (Newey-West).",
            "Mesi di autocorrelazione di cui tiene conto l'errore (Newey-West).",
            minimum=0,
            unit="months",
        ),
        s.integer(
            "resamples",
            f"Bootstrap samples (at least {MIN_RESAMPLES}).",
            f"Campioni bootstrap (almeno {MIN_RESAMPLES}).",
            minimum=MIN_RESAMPLES,
        ),
    ),
    required=False,
)  # fmt: skip

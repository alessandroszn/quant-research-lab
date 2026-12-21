"""What a plan's settings mean, said before the run: the unit of a period and the flows' sums.

A projection counts its flows in *periods*, and a period is the blocks' frequency: a month for
monthly blocks, a year for annual ones (the Jordà-Schularick-Taylor blocks). The forms write
that unit next to every period setting and the sums under the flows, so that 3,000 "a year"
is not typed as 3,000 a month (design note 22.12, B10).

Both functions only read settings; neither simulates anything. The sums are the amounts as
typed times their number of periods: in today's money for an indexed flow, nominal for another.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from qrlab.blocks.catalogue import CATALOGUE
from qrlab.core.calendar import Frequency

__all__ = ["flow_totals", "period_unit"]

_UNITS = {Frequency.MONTHLY: "months", Frequency.ANNUAL: "years"}
_KINDS = ("contribution", "withdrawal")


def period_unit(blocks: object) -> str | None:
    """Return what one period of a plan on ``blocks`` is: ``"months"`` or ``"years"``.

    Parameters
    ----------
    blocks
        The ``blocks`` setting: a list of block identifiers.

    Returns
    -------
    str or None
        ``None`` when it cannot be said: not a list, empty, an unknown block, or blocks of
        different frequencies (which a run refuses anyway).
    """
    if not isinstance(blocks, Sequence) or isinstance(blocks, str) or not blocks:
        return None
    found = {CATALOGUE[b].frequency if b in CATALOGUE else None for b in blocks}
    if len(found) != 1:
        return None
    frequency = found.pop()
    return None if frequency is None else _UNITS.get(frequency)


def flow_totals(flows: object) -> tuple[float, float, int, int] | None:
    """Return the sums of a plan's flows: paid in, taken out, and their numbers of payments.

    Each flow pays ``amount`` in every period from ``first`` to ``last``, both included.

    Parameters
    ----------
    flows
        The ``flows`` setting: a list of ``{kind, amount, first, last, indexed}`` tables.

    Returns
    -------
    tuple of (float, float, int, int) or None
        ``(paid_in, taken_out, payments_in, payments_out)``; ``None`` when a flow is not
        complete or not valid yet (the form is being typed in).
    """
    if not isinstance(flows, list):
        return None
    sums = dict.fromkeys(_KINDS, 0.0)
    counts = dict.fromkeys(_KINDS, 0)
    for flow in flows:
        if not isinstance(flow, dict) or flow.get("kind") not in _KINDS:
            return None
        amount, first, last = flow.get("amount"), flow.get("first"), flow.get("last")
        if isinstance(amount, bool) or not isinstance(amount, int | float):
            return None
        if not math.isfinite(amount) or amount <= 0:
            return None
        if type(first) is not int or type(last) is not int or not 0 <= first <= last:
            return None
        payments = last - first + 1
        sums[flow["kind"]] += float(amount) * payments
        counts[flow["kind"]] += payments
    return sums["contribution"], sums["withdrawal"], counts["contribution"], counts["withdrawal"]

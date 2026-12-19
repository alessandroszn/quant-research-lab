"""Limits on weights as a config states them: per block, per asset class and per named group.

Shared by ``construction_lab`` (design note 14.5b) and ``backtest_lab`` (22.10b).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from qrlab.core.errors import ValidationError
from qrlab.experiments.config import require_keys
from qrlab.experiments.kinds import _fields as s
from qrlab.experiments.schema import Field, FieldKind

__all__ = ["LIMIT_FIELDS", "StatedLimits", "parse_limits"]


@dataclass(frozen=True)
class StatedLimits:
    """``bounds`` are ``block -> (min, max)``, ``groups`` ``name -> (blocks, min, max)``."""

    bounds: Mapping[str, tuple[float, float]]
    groups: Mapping[str, tuple[tuple[str, ...], float, float]]


def _pair(value: object, where: str) -> tuple[float, float]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(type(v) in (int, float) for v in value)
        or not 0.0 <= value[0] <= value[1] <= 1.0
    ):
        raise ValidationError(f"{where} must be [min, max] with 0 <= min <= max <= 1")
    return float(value[0]), float(value[1])


def parse_limits(
    value: object, classes: Mapping[str, str], *, name: str, also: frozenset[str] = frozenset()
) -> StatedLimits:
    """Read the table ``name``; ``classes`` maps each chosen block to its asset class.

    ``also`` names other keys the table may hold, which the caller reads.
    """
    if not isinstance(value, dict):
        raise ValidationError(f"{name} must be a table")
    tables = {"bounds", "classes", "groups"}
    require_keys(value, required=set(), optional=tables | also, where=name)
    bounds: dict[str, tuple[float, float]] = {}
    groups: dict[str, tuple[tuple[str, ...], float, float]] = {}
    for key in value:
        if key in tables and not isinstance(value[key], dict):
            raise ValidationError(f"{name}.{key} must be a table")
    for block, pair in value.get("bounds", {}).items():
        if block not in classes:
            raise ValidationError(f"{name}.bounds: {block} is not a chosen block")
        bounds[block] = _pair(pair, f"{name}.bounds.{block}")
    for asset_class, pair in value.get("classes", {}).items():
        members = tuple(n for n, c in classes.items() if c == asset_class)
        if not members:
            raise ValidationError(f"{name}.classes: no chosen block is {asset_class}")
        groups[f"{asset_class} (class)"] = (
            members,
            *_pair(pair, f"{name}.classes.{asset_class}"),
        )
    for group, spec in value.get("groups", {}).items():
        where = f"{name}.groups.{group}"
        if not isinstance(spec, dict):
            raise ValidationError(f"{where} must be a table")
        require_keys(spec, required={"blocks", "range"}, optional=set(), where=where)
        listed = spec["blocks"]
        if not isinstance(listed, list) or not listed or not set(listed) <= set(classes):
            raise ValidationError(f"{where}.blocks must be a non-empty list of chosen blocks")
        groups[str(group)] = (tuple(listed), *_pair(spec["range"], f"{where}.range"))
    return StatedLimits(bounds, groups)


_RANGE = s.listing(
    "range", "[min, max], fractions between 0 and 1.", "[min, max], frazioni tra 0 e 1.",
    s.number("bound", "A bound.", "Un limite.", unit="fraction"),
)  # fmt: skip
LIMIT_FIELDS: tuple[Field, ...] = (
    s.mapping(
        "bounds",
        "Per block, [min, max].",
        "Per blocco, [min, max].",
        FieldKind.TEXT,
        _RANGE,
        required=False,
    ),
    s.mapping(
        "classes",
        "Per asset class, [min, max] of its blocks together.",
        "Per classe di attivo, [min, max] dei suoi blocchi insieme.",
        FieldKind.TEXT,
        _RANGE,
        required=False,
    ),
    s.mapping(
        "groups",
        "Named groups of blocks with a [min, max] together.",
        "Gruppi di blocchi con nome e un [min, max] insieme.",
        FieldKind.TEXT,
        s.table(
            "group",
            "One group.",
            "Un gruppo.",
            (
                s.listing(
                    "blocks",
                    "The group's blocks.",
                    "I blocchi del gruppo.",
                    s.text("block", "A block.", "Un blocco."),
                ),
                _RANGE,
            ),
        ),
        required=False,
    ),
)

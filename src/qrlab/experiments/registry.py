"""Experiment kinds: a name, what they need, how to parse parameters and how to run.

A kind is a thin adapter over tested library functions. ``parse`` validates the kind's
``[parameters]`` and returns a typed object; ``run`` receives a :class:`RunContext` and returns an
:class:`ExperimentOutput` whose every table and scalar is tagged ``in_sample``, ``out_of_sample``
or ``descriptive``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from qrlab.core.errors import ValidationError
from qrlab.experiments.config import ExperimentConfig
from qrlab.experiments.schema import KindSchema

__all__ = ["TAGS", "ExperimentKind", "ExperimentOutput", "RunContext", "Tagged"]

TAGS = frozenset({"in_sample", "out_of_sample", "descriptive"})


@dataclass(frozen=True)
class Tagged:
    """A table or a scalar with its sample tag."""

    value: pd.DataFrame | float | str
    tag: str

    def __post_init__(self) -> None:
        """Check the tag."""
        if self.tag not in TAGS:
            raise ValidationError(f"tag must be one of {sorted(TAGS)}, got {self.tag!r}")


@dataclass(frozen=True)
class ExperimentOutput:
    """Everything a run produces (written by the runner, never by the kind)."""

    tables: Mapping[str, Tagged] = field(default_factory=dict)
    scalars: Mapping[str, Tagged] = field(default_factory=dict)
    figures: Mapping[str, bytes] = field(default_factory=dict)
    report_html: str | None = None
    notice: str | None = None
    """Short plain text that travels with the outputs (``NOTICE.txt``, the record, the CLI)."""


@dataclass(frozen=True)
class RunContext:
    """What a kind's ``run`` receives."""

    config: ExperimentConfig
    parameters: object
    inputs: Mapping[str, Path]
    seed: int | None

    def group(self, name: str) -> dict[str, Path]:
        """Return the files of the input group ``name`` by key (empty if the group is absent)."""
        prefix = f"{name}."
        return {k[len(prefix) :]: v for k, v in self.inputs.items() if k.startswith(prefix)}


@dataclass(frozen=True)
class ExperimentKind:
    """A registered experiment kind."""

    name: str
    description: str
    inputs: tuple[str, ...]
    needs_seed: bool
    parameters: tuple[str, ...]
    parse: Callable[[Mapping[str, object]], object]
    run: Callable[[RunContext], ExperimentOutput]
    optional_inputs: tuple[str, ...] = ()  # files a config may give; absent ones are not in inputs
    input_groups: tuple[str, ...] = ()  # optional tables of files, one per free key
    optional_parameters: tuple[str, ...] = ()  # keys a config may give in [parameters]
    check_inputs: Callable[[object, frozenset[str]], None] | None = None
    """Called at validation with the parsed parameters and the names of the given inputs, for
    rules that tie the two together (e.g. a parameter required only with an optional input)."""
    schema: KindSchema | None = None
    """What the kind accepts, as data (design note 12.1): checked at validation after
    ``parse``, and the source of the guide and the app's form."""
    seed_needed: Callable[[object], bool] | None = None
    """For a kind that draws random numbers with some parameters only (design note 17.3):
    called at validation with the parsed parameters, it says whether ``[experiment] seed`` is
    required (true) or refused (false). ``needs_seed`` is then false."""
    seed_when: str = ""
    """With ``seed_needed``: when the seed is needed, in words (``with method = ...``)."""

    def __post_init__(self) -> None:
        """Check that a conditional seed is not also an unconditional one."""
        if self.seed_needed is not None and (self.needs_seed or not self.seed_when):
            raise ValidationError(
                f"kind {self.name}: seed_needed goes with needs_seed = False and a seed_when"
            )

    @property
    def seed_words(self) -> str:
        """Return whether the kind uses a seed, in words for the guide and the CLI."""
        if self.seed_needed is not None:
            return f"required {self.seed_when}, refused otherwise"
        return "required" if self.needs_seed else "not used"

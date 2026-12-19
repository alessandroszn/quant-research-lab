"""Settings saved under a name, to use again in another analysis of the same kind (22.10a).

A preset is a small TOML file in the workspace, ``presets/<kind>/<name>.toml``: the kind's
``[parameters]`` as they were on the page, and nothing else. The data files, the analysis's name
and its results folder stay those of the analysis the preset is applied to. Being in the
workspace, a preset never leaves the user's own data folder.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path

import tomli_w

from qrlab.experiments.simple import safe_name
from qrlab_app.form import FormModel
from qrlab_app.viewmodels import AppError

__all__ = ["apply_preset", "list_presets", "preset_path", "save_preset"]

_FOLDER = "presets"


def preset_path(workspace: Path, kind: str, name: str) -> Path:
    """Return where a preset is kept.

    Raises
    ------
    AppError
        When ``name`` has no letter and no digit.
    """
    try:
        return workspace / _FOLDER / kind / f"{safe_name(name)}.toml"
    except ValueError as exc:  # ValidationError
        raise AppError("error.bad_name", name=repr(name)) from exc


def list_presets(workspace: Path, kind: str) -> list[str]:
    """Return the names of a kind's presets, in alphabetical order."""
    return sorted(path.stem for path in (workspace / _FOLDER / kind).glob("*.toml"))


def save_preset(path: Path, model: FormModel) -> None:
    """Write a page's parameters as a preset; the caller asks before replacing one."""
    parameters = model.value(("parameters",))
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"kind": model.kind.name, "parameters": parameters or {}}
    path.write_bytes(tomli_w.dumps(content).encode("utf-8"))


def apply_preset(path: Path, model: FormModel) -> None:
    """Replace the page's parameters with a preset's.

    Raises
    ------
    AppError
        When the file cannot be read, is of another kind, or the page cannot show it; the page
        keeps its parameters.
    """
    try:
        content: Mapping[str, object] = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise AppError("preset.unreadable", name=path.stem, problem=str(exc)) from exc
    if content.get("kind") != model.kind.name or not isinstance(content.get("parameters"), dict):
        problem = f"kind = {content.get('kind')!r}"
        raise AppError("preset.unreadable", name=path.stem, problem=problem)
    candidate = {**model.to_config(), "parameters": content["parameters"]}
    checked = FormModel.from_text(tomli_w.dumps(candidate), {model.kind.name: model.kind})
    model.put(("parameters",), checked.value(("parameters",)))

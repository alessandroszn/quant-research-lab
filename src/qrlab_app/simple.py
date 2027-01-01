"""Qt-free state of the quick pages *Try a portfolio* and *Compare* (design note 22.9).

The quick pages have no project format and no runner of its own. Its portfolios are the
candidates of a lab project, edited through :class:`qrlab_app.lab.LabViewModel`, and its
answers come from :mod:`qrlab.experiments.simple` and :mod:`qrlab.experiments.simple_answers`.
This view-model says which project and which portfolio are shown, saves every change at once,
and turns *Calculate* into the configs that are not up to date. Nothing here computes a number.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from qrlab.experiments.downloads import downloadable
from qrlab.experiments.guided import block_facts
from qrlab.experiments.lab_projects import LabProject, read_project, write_project_configs
from qrlab.experiments.ledger import LedgerError
from qrlab.experiments.simple import (
    DEFAULT_GOAL,
    MAX_SIDE_BY_SIDE,
    STARTING_MIXES,
    Goal,
    assumptions,
    limiting_blocks,
    missing_data,
    portfolios_tried,
    prepare_project,
    project_goal,
    runs_to_do,
    safe_name,
    set_goal,
    starting_project,
)
from qrlab.experiments.simple_answers import (
    SimpleAnswer,
    SimpleComparison,
    side_by_side,
    simple_answers,
)
from qrlab_app.lab import MAX_CANDIDATES, LabViewModel
from qrlab_app.strings import tr
from qrlab_app.viewmodels import AppError, has_comments, leading_comments

__all__ = ["SimpleViewModel"]


class SimpleViewModel:
    """One portfolio of one project at a time, and its answers."""

    def __init__(self, lab: LabViewModel) -> None:
        """Share the Lab screen's project: every page edits the same text."""
        self.lab = lab
        self.portfolio: str | None = None
        self.ticked: list[str] = []  # the portfolios the Compare page shows
        self.goal = DEFAULT_GOAL  # typed before the project has a future analysis
        self._ticked_in: str | None = None  # the project they were ticked in

    # ------------------------------------------------------------------------ the project
    def open(self) -> bool:
        """Show a project: the selected one, else the last one saved; ``False`` without any."""
        names = self.lab.refresh()
        if self.lab.selected not in names:
            latest = self.lab.latest()
            if latest is None:
                self.lab.clear()
                self.portfolio = None
                return False
            self.lab.select(latest)
        portfolios = self.portfolios()
        if self.portfolio not in portfolios:
            self.portfolio = portfolios[0] if portfolios else None
        return True

    def open_project(self, name: str) -> None:
        """Show another project of the workspace."""
        if name != self.lab.selected:
            self.lab.select(name)
            self.portfolio = None
            self.ticked = []
        self.open()

    def reset(self) -> None:
        """Forget what was shown (another workspace was opened)."""
        self.portfolio = None
        self.ticked = []
        self.goal = DEFAULT_GOAL

    @property
    def editable(self) -> bool:
        """Whether the project's text can be edited here."""
        return self.lab.selected is not None and self.lab.content() is not None

    @property
    def loses_notes(self) -> bool:
        """Whether an edit drops comments of the file, besides those at its top (kept)."""
        text = self.lab.text
        return has_comments(text[len(leading_comments(text)) :])

    def _project(self) -> LabProject | None:
        """Return the project as saved; ``None`` without one, or when a run would refuse it."""
        if self.lab.selected is None:
            return None
        try:
            return read_project(self.lab.path())
        except Exception:  # QrlabError
            return None

    def _save(self, content: Mapping[str, Any]) -> None:
        """Write the project at once, keeping the comments at the top of the file."""
        notes = leading_comments(self.lab.text)
        self.lab.write_content(content)
        self.lab.set_text(notes + self.lab.text)
        self.lab.save()

    def _content(self) -> dict[str, Any]:
        content = self.lab.content()
        if content is None:
            raise AppError("simple.bad_project", name=self.lab.selected)
        return content

    # ------------------------------------------------------------------------ portfolios
    def portfolios(self) -> list[str]:
        """Return the project's portfolios, in its order."""
        content = self.lab.content()
        return [] if content is None else list(content["candidates"])

    def colour(self, name: str) -> int:
        """Return a portfolio's colour: its place in the project, the same on every page."""
        return self.portfolios().index(name)

    @property
    def has_room(self) -> bool:
        """Whether the project takes one more portfolio."""
        return len(self.portfolios()) < MAX_CANDIDATES

    def free_name(self, wanted: str) -> str:
        """Return ``wanted`` as a portfolio's name, with a number when it is taken."""
        base = name = self._clean(wanted)
        number = 2
        while name in self.portfolios():
            name, number = f"{base}-{number}", number + 1
        return name

    def start(self, mix: int, language: str) -> str:
        """Add one of the starting portfolios and show it; without a project, make one."""
        chosen = STARTING_MIXES[mix]
        if self.lab.selected is None:
            name = safe_name(chosen.name(language))
            title = tr("simple.project_name", language)
            self.lab.write_new(title, starting_project(title, name, chosen.weights))
            self.portfolio = name
            return name
        return self._add(self.free_name(chosen.name(language)), chosen.weights)

    def copy(self) -> str:
        """Add a copy of the portfolio shown, and show it."""
        name = self._shown()
        return self._add(self.free_name(name), self._content()["candidates"][name])

    def _add(self, name: str, weights: Mapping[str, float]) -> str:
        content = self._content()
        if not self.has_room:
            raise AppError("lab.too_many", count=MAX_CANDIDATES)
        known = {*content["portfolio"]["blocks"], *self.lab.sleeves()}
        content["portfolio"]["blocks"] += [x for x in weights if x not in known]
        content["candidates"][name] = dict(weights)
        self._save(content)
        self.portfolio = name
        return name

    def rename(self, name: str) -> str:
        """Rename the portfolio shown; its results are calculated again under the new name."""
        old, new = self._shown(), self._clean(name)
        content = self._content()
        if new == old:
            return old
        if new in content["candidates"]:
            raise AppError("error.exists", name=new)
        content["candidates"] = {
            new if k == old else k: v for k, v in content["candidates"].items()
        }
        sources = content.get("sources", {})
        if old in sources:
            content["sources"] = {new if k == old else k: v for k, v in sources.items()}
        self._save(content)
        self.ticked = [new if t == old else t for t in self.ticked]
        self.portfolio = new
        return new

    def delete(self) -> None:
        """Take the portfolio shown out of the project (its finished runs stay on disk)."""
        gone = self._shown()
        names = self.portfolios()
        if len(names) == 1:
            raise AppError("simple.last_one")
        self.lab.remove_candidate(gone)
        content = self._content()
        self._save(content)
        left = self.portfolios()
        self.ticked = [t for t in self.ticked if t in left]
        self.portfolio = left[min(names.index(gone), len(left) - 1)]

    def _shown(self) -> str:
        if self.portfolio is None:
            raise AppError("lab.no_selection")
        return self.portfolio

    @staticmethod
    def _clean(name: str) -> str:
        try:
            return safe_name(name)
        except Exception as exc:  # QrlabError
            raise AppError("error.bad_name", name=repr(name)) from exc

    # ------------------------------------------------------------------------ weights
    @property
    def read_only(self) -> bool:
        """Whether the portfolio shown comes from *My funds*: its weights are the report's."""
        return self.portfolio in self.lab.sources()

    def weights(self) -> dict[str, float]:
        """Return the weights of the portfolio shown, by block (0.6 for 60 %)."""
        content = self.lab.content()
        if content is None or self.portfolio is None:
            return {}
        held = content["candidates"][self.portfolio]
        return {str(k): float(v) for k, v in held.items() if isinstance(v, int | float)}

    def row_name(self, row: str, language: str) -> str:
        """Return the name of a block, or of a protected sleeve, in words."""
        names = {f.id: f.name(language) for f in block_facts()}
        sleeve = self.lab.sleeves().get(row)
        if sleeve is None:
            return names.get(row, row)
        block = str(sleeve.get("block", ""))
        return tr("lab.sleeve_row", language, name=row, block=names.get(block, block))

    def set_weight(self, row: str, percent: float) -> None:
        """Set a weight from its percentage and save."""
        content = self._content()
        content["candidates"][self._shown()][row] = round(percent / 100.0, 6)
        self._save(content)

    def add_blocks(self, blocks: Sequence[str]) -> None:
        """Add blocks to the portfolio shown, at 0 %."""
        content = self._content()
        held = content["candidates"][self._shown()]
        for name in blocks:
            held.setdefault(name, 0.0)
            if name not in content["portfolio"]["blocks"]:
                content["portfolio"]["blocks"].append(name)
        self._save(content)

    def remove_row(self, row: str) -> None:
        """Take a block out of the portfolio shown."""
        content = self._content()
        content["candidates"][self._shown()].pop(row, None)
        self._save(content)

    def total(self) -> tuple[float | None, bool]:
        """Return the sum of the weights shown and whether a run accepts it."""
        if self.portfolio is None or self.lab.content() is None:
            return None, False
        total, problem = self.lab.totals()[self.portfolio]
        return total, not problem

    # ------------------------------------------------------------------------ the goal
    def read_goal(self) -> Goal | None:
        """Return the goal shown; ``None`` when the project has a plan of another shape."""
        content = self.lab.content()
        if content is None or "future" not in content["analyses"]:
            return self.goal
        return project_goal(content)

    def change_goal(self, goal: Goal) -> None:
        """Keep a goal; saved in the project when it has its future analysis."""
        self.goal = goal
        content = self._content()
        if "future" in content["analyses"]:
            self._save(set_goal(content, goal))

    # ------------------------------------------------------------------------ running
    def missing(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Return the missing datasets: those qrlab downloads, and those it does not."""
        return downloadable(missing_data(self._content(), self.lab.workspace.require()))

    def prepare(self) -> list[Path]:
        """Complete and save the project; return the configs to run, only those out of date.

        Raises
        ------
        AppError
            When a portfolio does not add up to 100 %, or the library refuses the project.
        """
        content = self._content()
        for name, (_, problem) in self.lab.totals().items():
            if problem:
                raise AppError("simple.other_not_full", name=name)
        root = self.lab.workspace.require()
        try:
            ready, _ = prepare_project(content, self.read_goal(), root)
            if ready != content:
                self._save(ready)
            project = read_project(self.lab.path())
            configs = write_project_configs(project, root)
            todo = set(runs_to_do(project, root))
        except Exception as exc:  # QrlabError
            raise AppError("lab.problem", message=str(exc)) from exc
        return [path for path in configs if path.stem in todo]

    # ------------------------------------------------------------------------ answers
    def answers(self) -> dict[str, SimpleAnswer] | None:
        """Return the answers for the portfolio shown, by question.

        ``None`` while the project cannot be read (weights that do not add up yet), or while
        its configs cannot be written (a data file is missing: *Calculate* says which and offers
        the download): the screen keeps what it shows and marks it as old (22.12, B11).
        """
        project = self._project()
        if project is None or self.portfolio is None:
            return None
        root = self.lab.workspace.require()
        try:
            found = simple_answers(project, root, self.portfolio)
        except Exception:  # QrlabError
            return None
        return {a.question: a for a in found}

    def result_folder(self, answer: SimpleAnswer) -> Path:
        """Return the folder of the run behind an answer."""
        root = self.lab.workspace.require()
        return root / "results" / "lab" / str(self.lab.selected) / answer.run

    def period(self) -> tuple[str, str, str] | None:
        """Return the first and last month calculated (ISO) and the years between, as text."""
        content = self.lab.content()
        history = {} if content is None else content["analyses"].get("history", {})
        if "start" not in history or "end" not in history:
            return None
        start, end = history["start"], history["end"]
        months = (end.year - start.year) * 12 + end.month - start.month + 1
        return str(start), str(end), str(math.floor(months / 12))

    def limiting(self, language: str) -> list[str]:
        """Return the names of the blocks that make the history as short as it is."""
        content = self.lab.content()
        history = {} if content is None else content["analyses"].get("history", {})
        if content is None or "start" not in history:
            return []
        found = limiting_blocks(content["portfolio"]["blocks"], history["start"])
        return [self.row_name(x, language) for x in found]

    def tried(self) -> int | None:
        """Return how many different portfolios were calculated in this project.

        ``None`` when the ledger that counts them has a line that cannot be read: a number short
        of some tries would make the past look better than it is.
        """
        project = self._project()
        try:
            return 0 if project is None else portfolios_tried(project, self.lab.workspace.require())
        except LedgerError:
            return None

    def assumptions(self, language: str) -> tuple[str, ...]:
        """Return what the analyses assume, in sentences with the project's own values."""
        content = self.lab.content()
        return () if content is None else assumptions(content, language)

    # ------------------------------------------------------------------------ comparing
    def compared(self) -> list[str]:
        """Return the portfolios to compare: those ticked, or the first ones."""
        names = self.portfolios()
        if self._ticked_in != self.lab.selected:  # another project: its own portfolios
            self._ticked_in, self.ticked = self.lab.selected, []
        self.ticked = [t for t in self.ticked if t in names]
        # Nothing ticked by the user: the first ones as the project is now, so that a portfolio
        # added after Home was drawn is compared too (design note 22.15).
        chosen = self.ticked or names[:MAX_SIDE_BY_SIDE]
        return [n for n in names if n in chosen]

    def tick(self, name: str, on: bool) -> bool:
        """Compare a portfolio or stop comparing it; ``False`` when four are ticked already."""
        ticked = self.compared()
        if on and name not in ticked:
            if len(ticked) >= MAX_SIDE_BY_SIDE:
                return False
            self.ticked = [*ticked, name]
        elif not on and len(ticked) > 1:
            self.ticked = [t for t in ticked if t != name]
        return True

    def comparison(self) -> SimpleComparison | None:
        """Return the ticked portfolios side by side; ``None`` while the project is not valid."""
        project = self._project()
        names = self.compared()
        if project is None or not names:
            return None
        try:
            return side_by_side(project, self.lab.workspace.require(), names)
        except Exception:  # QrlabError: a data file is missing; *Calculate* offers to download it
            return None

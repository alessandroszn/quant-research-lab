# Design note — a table redrawn inside its own cell's signal (app fix, 2026-12)

Status: **approved 2026-12-13.**

## What happened

- **Where:** on 2026-12-12 the full suite on Linux (WSL Ubuntu 24.04, Python 3.11, before the
  v1.3.0 push) died with a segmentation fault. The trace ends in `QTableWidget.clear()` in
  `src/qrlab_app/lab_screen.py`, `_render_weights`, inside
  `tests/unit/app/test_lab_protection_app.py::test_the_protection_box_and_the_weights`. That
  test reached `clear()` from `_add_sleeve`.
- **It is intermittent:**
  - the same file passed 5 times out of 5 on 3.11 and on 3.13;
  - the whole app folder passed 3 times out of 3 on 3.11 (721 tests);
  - a second full 3.11 run passed.

  So it appeared in 1 of 2 full runs.

## The cause

The lab's weights table and the portfolio screen's blocks table redraw themselves *inside the
signal of the cell being edited*:

- **The lab:**
  - `weights.itemChanged` → `_weight_changed(item)` → `_edit` → `_render` → `_draw` →
    `_render_weights` → `self.weights.clear()`.
  - `clear()` deletes every item, including the one whose `setData` is still emitting
    `itemChanged`.
- **The portfolio screen:**
  - `blocks.itemChanged` → `_block_changed(item)` → `_render` → `_render_blocks` →
    `self.blocks.clear()`;
  - the same thing happens there.

When the signal returns, Qt is still inside the deleted item's `setData`, on freed memory. That
is undefined behaviour:

- **Usually** nothing visible happens.
- **Sometimes** the heap is corrupted and a *later* call crashes. Here that was the next
  `clear()`, reached from `_add_sleeve` after the test had typed into a weight cell at line 264.
  This explains why the crash depends on what ran before.

**Checked, deterministically:** a probe script kept outside the repository opens each screen
as the tests do. For each one it checks `shiboken6.isValid(cell)` before and after
`cell.setText(...)`.

| Screen | Before `setText` | After `setText` |
|---|---|---|
| Lab, weights table | valid | **destroyed** |
| Portfolio, blocks table | valid | **destroyed** |

**The same path runs in the real app** whenever someone types a weight or a block, on Windows
too. It is not a test artefact.

**The other item signals of the app were checked:**

| Signal | Handler | Verdict |
|---|---|---|
| `lab.blocks.itemChanged` | Only sets check states, deletes nothing | Safe |
| `chart_widgets.choices.itemChanged` | Draws lines once | Safe |
| `form_widgets` grid | Updates the text only (`on_change`) | Safe |
| `guided_widgets._weights` | Updates the text only (`on_change`) | Safe |
| `guided_widgets._candidates` | Replaces only the total cell, which is not editable | Safe |
| `guided_widgets._tick` | Already defers its rebuild with `QTimer.singleShot(0, …)` | Safe |

`_tick` carries the comment *after the list's own signal*: the problem was met there and solved
there, but not in the two places above.

## The fix

Defer the redraw until after the cell's own signal, as `_tick` does:

- **The edit itself stays immediate.**
  - The lab: `model.set_weight(...)`, with its error message.
  - The portfolio screen: `model.set_block(...)`.
  - Row, column and text are read from the item before anything else.
- **The redraw moves to the next turn of the event loop:**
  - `QTimer.singleShot(0, self, self._render)`, with the context-object form, so a screen
    deleted before the timer fires is not redrawn;
  - a flag `_redraw_pending` makes a burst of edits redraw once.
- **Nothing else changes:**
  - every other edit (buttons, lists, the text editor) still redraws at once;
  - the `_loading` and `_drawing` guards stay as they are.

**What the user sees:** for one turn of the event loop, a few milliseconds, the edited cell
shows the text as typed. Then the table is redrawn with the normalised value and the new
totals.

**Alternatives considered:**

- **Update the table in place** (only the totals row or the suggestion cell, no `clear()`).
  This avoids the delay, but gives each screen a second drawing path that can drift from the
  first. Rejected.
- **`blockSignals` around the redraw.** It does not help: the problem is deletion, not
  re-entry. Rejected.

## Tests (first, then the code)

**Regression test, one per screen.**

1. Type into a cell with `setText`.
2. Assert at once that `shiboken6.isValid(cell)` is true, and that the table has not been
   redrawn yet (the total, or the suggestion, still shows the old value).
3. Call `qapp.processEvents()`.
4. Assert that the table is redrawn: the new total `90 %`, or the suggestion.

Both tests fail today, at the first assertion.

- `shiboken6` ships with PySide6, is typed (`py.typed`) and is not a new dependency.

**Existing tests that read the redrawn table right after `setText`** get a
`qapp.processEvents()` in between, and nothing else changes in them:

- `test_lab_protection_app.py` (lines 264–268);
- `test_lab_screen.py` (128–133);
- `test_portfolio_dialogs.py` (129–135).

**Evidence that the crash is gone:**

- the full gate on Windows, 3.13 and 3.11;
- in WSL, the full 3.11 suite **three times** in a row.

  Three clean runs do not prove the absence of undefined behaviour. The proof is the
  deterministic regression test above. The repeated runs only show that nothing else
  crashes.

## Risks

- **Code that expects the table redrawn at once after an edit.** The only callers are the two
  handlers and the tests listed above, all found by searching for `setText` on these tables.
- **A redraw pending when the project changes.** `_render` always draws from the current
  model, so a late redraw shows the current state, never an old one.

## Scope

- **Files:**
  - `src/qrlab_app/lab_screen.py`;
  - `src/qrlab_app/portfolio_screen.py`;
  - the three test files;
  - two regression tests;
  - `CHANGELOG.md` (*Fixed*).
- **Branch:** `fix/redraw-in-signal`.
- **No new dependency.**
- **No change** to the library, the configs or any result.
- **After 1 January 2027:** v1.3.0 is not yet tagged. Whether this fix goes into 1.3.0 or 1.4.0
  is decided then, with the release.

## Results (built 2026-12-13)

**Built as designed:**

- `lab_screen._weight_changed` and `portfolio_screen._block_changed` apply the edit at once.
- Both then call a new `_render_later`, which schedules `_redraw` with
  `QTimer.singleShot(0, self, ...)`.
- A `_redraw_pending` flag makes a burst of edits redraw once.

**Tests:**

- **Regression tests:**
  - `test_lab_screen.py::test_a_typed_weight_redraws_after_its_own_signal`;
  - `test_portfolio_dialogs.py::test_a_typed_block_redraws_after_its_own_signal`.
- **Before the fix both failed, as predicted:**
  - the lab test at the second `setText`, with *Internal C++ object already deleted*;
  - the portfolio test at `shiboken6.isValid`.
- **The three existing tests:** they failed, and no others. Each now has one
  `qapp.processEvents()`.

**Deviation from the note:**

- **The cause:** the lab's handler used to forward its edit through `_edit`, which also catches
  `AppError`. The handler now catches it itself, to show the message, and that branch was
  uncovered (`lab_screen.py` 445-446).
- **The extra case:** `test_adding_your_portfolio_on_the_screen` now also sets a weight by code
  in a portfolio candidate's column. The model refuses it, the message says why, and after the
  redraw the report's weight is back.

**Gate (2026-12-13):**

- ruff format and check clean; mypy clean on 3.13 and 3.11.
- pytest: **5971 passed** on 3.13 and **5971 passed** on 3.11; coverage 36097 statements, 0
  missed, 100 %.
- Sphinx html and doctest exit 0.

**Linux (WSL Ubuntu 24.04):** the suite ran four times in full, on a copy taken before the last
test-only changes (RUF015, the refusal case).

| Run | Passed | Failed |
|---|---:|---:|
| 3.13 | 5970 | 1 |
| 3.11, run 1 | 5970 | 1 |
| 3.11, run 2 | 5970 | 1 |
| 3.11, run 3 | 5970 | 1 |

- **No segmentation fault** in any of the four runs.
- **The one failure** is the same each time: `test_git_helper_reads_this_repository`, expected
  there because the copy is not a git checkout.
- **ruff check** reported the RUF015 since fixed.

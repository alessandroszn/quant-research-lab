# Design note — The CI failures of 2026-12-02

Status: **approved 2026-12-02 with its three proposals.**

On 2026-12-02 main was pushed after 120 local commits, from 862daf4 (the last green CI,
2026-11-17) to fe29bd7. CI run 46895886551 failed on all four jobs, while the local gate (Windows,
3.13 and 3.11) had passed on every step. The `docs` job passed.

No failure touches a study's result or a formula. They fall into six groups. In five, a test or
a check assumed the author's machine. In one, a numerical routine is fragile.

## What failed, and why

| Job | Failures | Cause |
|---|---|---|
| Linux and Windows, 3.11 | mypy, 5 errors in 4 files | On Python 3.11 the lock resolves numpy **2.4.6**, on 3.13 **2.5.4**. Their type stubs differ, and the local gate ran mypy on 3.13 only. |
| Linux 3.13 | 2 tests: the example data files are not the generated ones | `zipfile` writes the creating system into each zip entry: 0 (MS-DOS) on Windows, 3 (Unix) elsewhere. The contents are identical, and one header byte differs. |
| Linux 3.13 | 1 test: the derivatives validation page | The page prints our error against QuantLib with 2 digits, down to 1e-16. At that size the last bits differ between platforms (1.4e-14 against 1.3e-14). |
| Linux 3.13 | 3 tests: the option figures' PNG bytes | The figures are drawn in Arial (the app's typeface). Linux has no Arial, so matplotlib falls back to another font and the pixels differ. |
| Windows 3.13 | 17 tests: the SVI fit, `LinAlgError: Singular matrix` | The SVI fit enumerates the active sets of its inner problem and solves all their KKT systems in one batched `np.linalg.solve`. When the fit's outer search tries a large σ, the design's third column √(y²+1) is almost the constant column, and on the CI's processor one of the systems is exactly singular. A batched solve then fails for all of them. On this PC the same system is merely ill-conditioned. |
| Windows 3.13 | 1 test: the construction lab, `optimisation failed: Positive directional derivative for linesearch; no violations` | SciPy's SLSQP stopped with exit mode 8 at a point that meets every constraint. The library refuses any non-success status. |

## Proposed fixes

1. **mypy on both numpy versions.** Fix the five errors so that both stubs accept them. The
   behaviour is unchanged; the fixes are explicit `float` and `np.asarray` conversions and one
   annotation. The local gate script gains `mypy` on 3.11, so this cannot recur unseen.
2. **Example zips the same on every system.** The two example generators set
   `ZipInfo.create_system = 0` explicitly. The committed files were made on Windows and do not
   change.
3. **The validation page without the last bits.** An error below 1e-12 is printed as
   `< 1e-12`; above it, as now. Every check keeps its own tolerance; only the printing changes.
   The page is regenerated.
4. **The figures' bytes are compared on Windows only.** On other systems the test checks that
   each figure is regenerated as a valid PNG with the same pixel size, and says why it skips the
   bytes (no Arial). Adding a font to the repository was considered and rejected: it is a
   licence question, and the figures are made on Windows.
5. **A singular KKT system is skipped, not fatal.** Each system is solved on its own and a
   singular one is left out of the candidates.
   - With a positive-definite Gram matrix and independent constraints a KKT system is never
     singular. A singular one therefore belongs to a degenerate σ, where that active set gives
     no unique point.
   - The fit still takes the best feasible candidate among the rest.
   - The unconstrained solve gets the same guard.
   - **Regression test:** quotes at two distinct log-moneyness values make the Gram matrix
     exactly singular. The fit must not raise, and must return a feasible slice.
6. **SLSQP's exit mode 8 with no violation gets one restart** from the point it returned.
   - If the restart succeeds, its result is used. If it fails again, the run is refused as
     today.
   - The restart is recorded in the optimiser's result, not silently absorbed.
   - **Regression test:** a stubbed `scipy.optimize.minimize` returns mode 8, then success.

## How the fixes are checked

- The local gate on 3.13 and 3.11, now with mypy on both.
- **Linux, before main is pushed again.** CI can be started by hand on a branch
  (`workflow_dispatch`), without a pull request. I propose to push `fix/ci-portability` to
  GitHub and dispatch CI on it. Main is pushed only when that run is green.
- 13.1a, merged locally after the push, rides along: its new tests run on Linux in the same
  dispatched run.

## Risks

- **The SVI change can change a fit** where the old code took a candidate from an
  ill-conditioned but solvable system.
  - The fitted slices of the shipped examples and of every test are compared before and after,
    and must stay identical.
  - If one differs, I stop and report it.
- **The SLSQP restart can turn a refused run into a result.** It does so only when the
  returned point already met every constraint and a second run converges from it. The
  optimum's checks (weights, bounds, the frontier's order) still apply.
- **Other platform-specific bytes may exist** that this run did not reach, because a job stopped
  early: Linux 3.11 and Windows 3.11 never got past mypy. The dispatched run is the check.

## Effort and steps

3–5 h, one branch `fix/ci-portability`, one commit, then the dispatched CI run and, when it
is green and with your OK, the merge and the push of main.

## Proposals to approve

1. The six fixes above.
2. mypy on 3.11 in the local gate from now on.
3. Push `fix/ci-portability` and dispatch CI on it before main is pushed again.

## Results (2026-12-02)

The six fixes are in, with these corrections to the note:

- **The figures' cause was not the font.** The figures use matplotlib's own DejaVu Sans, not
  Arial. On Linux (WSL Ubuntu 24.04, the locked environment) the decoded pixels of every
  byte-compared figure are identical, except `cos-range.png`: 25 of 532,400 pixels differ by
  one level of 255. The bytes differ from byte 55, the length of the PNG's image chunk: zlib
  compresses the same pixels differently in the two platforms' builds.
- **The figures' check off Windows is stricter than proposed.** Not only the same pixel size:
  the decoded images must differ by at most 0.1 of 255 levels in RMS. A regression test
  re-encodes a committed figure at another compression level (accepted) and inverts a
  40-pixel square or drops a column (both refused).
- **The SVI regression test is on the inner problem.** `fit_svi` needs five distinct
  log-moneyness values, so two cannot reach it. At sigma = 1e12 every y is below 1e-12, the
  design's third column equals the constant one to the last bit, and the old `_inner` raised
  `LinAlgError` on this PC too. Now it returns the best constant, the quotes' mean, as
  computed by hand. The fallback runs only when the batched solve raises, and every
  non-singular system is solved by the same LAPACK call, so no fit that ran before changes.
- **The SLSQP restart is recorded** as `restarted` on the solver's outcome and on
  `OptimizationResult` (default `False`; the API snapshot gains one line). Four tests stub
  `scipy.optimize.minimize`: a restart from the returned point with the iterations of both
  runs, the ratio optimiser likewise, a second mode 8 refused after exactly one restart, and
  a mode 8 at a point with a violation refused without one.

**Linux, before any push.** The CI's checks job was run on WSL Ubuntu 24.04 from the lock:

- Python 3.13.16 (numpy 2.5.4) and Python 3.11.17 (numpy 2.4.6): mypy clean, and 5,748 of
  5,749 tests passed on each. The one failure, `test_git_helper_reads_this_repository`,
  reads git history, and the copy in WSL is not a git checkout; CI checks out the repository.
- ruff found one docstring (D401) in the zip fix, now corrected.
- A first "3.11" run in WSL was in fact on 3.13: `.python-version` pins 3.13, and `uv run`
  without `--python` rebuilt the environment. The Windows gate's mypy on 3.11 caught what it
  missed (one return type in the SVI fix, against numpy 2.4.6's stubs), now corrected. The
  run above is on a verified 3.11.

**Windows.** The full gate: ruff and format clean, mypy clean on 3.13 and 3.11, 5,749 tests
passed on each version, coverage 100 %, Sphinx and doctest clean.

The dispatched CI run remains the check of record.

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

## Addendum — the restart is not enough (run 46940016794, proposal to approve)

**What failed.** The dispatched run on `fix/ci-portability` (f6b7b63) passed four of five jobs:
Windows 3.13 and 3.11, Ubuntu 3.13, docs. Ubuntu 3.11 failed one test of 5,749,
`test_typed_expected_returns_are_descriptive`: maximum Sharpe stopped in SLSQP mode 8 again
after the one restart, and the run was refused. The same test had failed on Windows in run
46895886551; it passed on every local run.

**Measurements** (Windows, Python 3.13, the failing test's config; scratch probes, not in the
repository). One run of this config makes about 210 calls of the ratio optimiser (maximum Sharpe
and the stability resamples). Other platforms round differently; to see that spread, the start
of every SLSQP run was perturbed by a relative 1e-13 in 60 runs:

- 6 % of the first runs stop in mode 8. A restart ends in mode 0 in two cases of three, in mode
  8 or 9 (iteration limit) in the others. Maximum Sharpe itself failed in 5 of the 60 runs:
  the CI failure, reproduced.
- Even without perturbation, 10 of the ~210 solves of one run fail after the restart. They are
  stability resamples, which are counted in the stability table's `failed` column, so the
  column has been reporting solver stops as failures.
- The stops are at the optimum. Against the best mode-0 point of the same problem, mode-8 stops
  differ by at most 2.6e-9 in any weight (mode-0 stops by up to 7.9e-9) and by at most 8e-16 in
  relative objective. The first-order (KKT) residual defined below is at most 2.1e-10 at mode-8
  stops and 1.1e-10 at mode-9 stops. At mode-0 stops it is at most 8.1e-9 for the ratio
  optimiser and 1.0e-6 on the frontier (whose weights sit within the active tolerance of a
  bound). At the starts and at the midpoints between start and stop it is 0.21 or more, except
  where the start is already the optimum (residual 2e-16).
- Scaling the objective to 1 at the start does not help (58 of 60 runs pass instead of 55).

**Cause.** `ftol = 1e-15` sits at the rounding level of the objective. Near the optimum no step
lowers it by more than rounding, so SLSQP ends with "positive directional derivative" (mode 8) or
runs to `maxiter` (mode 9). The exit code says the solver could not certify the point, not that
the point is wrong. A restart retries the same test, so it only sometimes passes.

**Proposal.** Replace the restart with an independent first-order check:

- When SLSQP stops in mode 8 or 9 at a point that meets every constraint (as checked now), compute
  the KKT residual: the gradient minus the best combination of the equality-constraint gradients
  (free multipliers) and of the active inequality and bound gradients (multipliers >= 0; active
  means within 1e-7, the tolerance already used for `active`), found by bounded least squares
  (`scipy.optimize.lsq_linear`, already a dependency through SciPy). Divide by the largest
  absolute gradient, so the check does not depend on the objective's units (a zero gradient is
  stationary).
- Accept the point if that residual is at most 1e-5; otherwise refuse it as today. 1e-5 leaves a
  margin of 10 over the largest residual of any mode-0 stop measured, and lies four orders of
  magnitude below the smallest residual of a point that could still be improved.
- For the convex problems (minimum variance, the frontier, the ratio optimisers' quadratic
  programme), a point meeting the constraints with zero KKT residual is the global optimum. For
  any other objective it is a stationary point, which is all SLSQP's own success promises.
- The field `restarted` (not yet released) becomes `verified_stop`: `True` when SLSQP stopped in
  mode 8 or 9 and the point was accepted by the check. Same default `False`, same one line in
  the API snapshot.
- Mode-0 results do not change. What changes: runs refused today for a mode 8 or 9 at the
  optimum now pass, and the stability `failed` counts drop to the real failures. The committed
  example outputs and report pages that include a stability table are regenerated, and every
  difference is listed in the results.

**Tests, written first, with hand-worked values.**

1. Two assets, minimum variance with sum 1: at the hand-solved optimum the residual is 0; at a
   feasible non-optimal point it equals the hand-computed value and is refused.
2. A corner solution on a bound, where a non-negative bound multiplier balances the gradient:
   accepted. The same point when the needed multiplier is negative (moving inward lowers the
   objective): refused.
3. A stubbed `minimize` returning mode 8, and separately mode 9, at the optimum: accepted, with
   `verified_stop`. At a feasible non-optimal point: refused. With a violation: refused without
   the check.
4. The four restart tests are replaced by these.

**Checks.** The full gate on Windows (3.13 and 3.11), the Linux checks in WSL, the perturbed
probe again (target: 60 of 60, and no stability failures from mode 8 or 9), then a new
dispatched run on the branch as the check of record.

### Results of the addendum (2026-12-03)

- **Implemented as proposed.** `_kkt_residual` in `qrlab.optimization.constraints` uses
  `lsq_linear(method="bvls")`; `ACTIVE = 1e-7` and `FIRST_ORDER = 1e-5` are module constants,
  and the two `1e-7` literals for `active` now use `ACTIVE`. The restart is gone, so
  `iterations` is again one run's. A refused mode 8 or 9 stop says why, for example
  "first-order residual 3.8e-01 above 1e-05".
- **Tests** (in `test_solver_restart.py`, rewritten; the file name is kept): the residual by
  hand at the optimum, at an interior point (0.375), held by a floor and by a cap (0), on the
  wrong side of a floor and of a cap (0.375), an inequality active and slack (0.02 / 0.048), no
  constraints (1) and a zero gradient (0); stops in mode 8 and 9 at the optimum accepted with
  `verified_stop` and no second run; the ratio optimiser likewise; stops short of the optimum
  refused; a violation refused without the check, for both optimisers; mode 4 refused.
- **The perturbed probe again**: 60 of 60 runs pass. Of about 12,500 solves, 521 stopped in
  mode 8 and 9 in mode 9; all were accepted by the check, none refused.
- **Committed outputs**: no committed file holds a stability table, and the committed study
  reports were made with every solve in mode 0, which is unchanged. Nothing to regenerate.
- **Windows**: ruff and format clean; mypy clean on 3.13 and on 3.11 (the gate's first 3.11
  environment broke, with mypy unable to find its own typeshed, and a fresh one is clean);
  5,762 tests passed on 3.11 with the final tests; on 3.13 the full run (5,758 passed, coverage
  100 %) preceded the last four test cases, which pass with the solver module at 100 %
  coverage; Sphinx and doctest clean.
- **Linux (WSL)**: Python 3.13.16 (numpy 2.5.4) and 3.11.17 (numpy 2.4.6): ruff, format and
  mypy clean, 5,757 of 5,758 passed on each, the git test failing as before. This copy also
  preceded the last four test cases.

A new dispatched CI run on the branch remains the check of record.

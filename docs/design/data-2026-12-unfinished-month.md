# Design note — Two defects found with real data (2026-12)

Status: **approved 2026-12-16 and built.**

On 2026-12-16 the owner downloaded 23 public datasets and ran `asset_history` on all of them for
the first time. The synthetic files of the tests had hidden two defects.

## 1. The Bundesbank's one-year curve was refused (fixed)

- **What happened:** the title of `bund_spot_1y` says *1.0 year*; the parser wanted *1.0 years*.
  The block `german_gov_2y`, which needs the one-year rate, could not be built.
- **The fix:** `parse_bundesbank_curve` expects *year* for one year and *years* otherwise. It
  stays strict: *1.0 years* is now refused.
- **Checked:** a regression test with the real title, failing before the fix. All eight
  Bundesbank files downloaded that day parse.

## 2. A month still running counts as a whole month

**What happens.** A bond block's monthly return goes from one month's last observation to the
next month's. With a file downloaded on 16 December, the last observation of December is the
14th or the 15th, and the return since 30 November is labelled December 2026.

| Block | November 2026 | "December 2026", unfinished |
|---|---:|---:|
| `euro_gov_2y` | 0.23 % | 0.33 % |
| `euro_gov_5y` | 0.53 % | 0.84 % |
| `euro_gov_10y` | 0.89 % | 1.68 % |
| `euro_gov_20y` | 0.72 % | 2.63 % |

**Where it enters:**

- `bond_returns`, for the ECB curve;
- `convert_returns`, for the ECB exchange rates.

**Where it does not:**

- Cash keeps whole months only. Own price files already drop a running month. Ken French, the
  HICP and the Bundesbank publish whole months.
- A run uses the months all its blocks have, so any run with equities, cash or real returns
  stops earlier. A run on euro government bonds alone is affected.
- The studies state their last month, which was complete in their files.

### Proposal

**The last month counts only if at most one TARGET2 business day is missing at its end.**
Otherwise it is left out. Earlier months do not change.

Why one day and not none: the ECB did not publish the curve on the last TARGET2 day of December
in 2015, 2018, 2019, 2020 and 2024. A rule asking for the last day would drop a finished month in
those years. Measured on the real files:

| File | Finished months | Most days missing in one | The running month |
|---|---:|---:|---:|
| AAA curve, 10 years, from 2004 | 267 | 1 | 11 missing |
| Reference rates, from 2002 | 299 | 0 | 10 missing |

**Alternatives considered:**

- **The seven-calendar-day rule of own prices.** A file downloaded on 28 December would count
  December as finished. It stays for own files, whose calendar is not known.
- **The download date.** Exact, but the functions would need each file's provenance, and an
  ECB file downloaded on the 1st can still lack the last day.

**In the code:**

- `qrlab.blocks.unfinished_month` in `blocks/series.py`, used by `bond_returns` and
  `convert_returns`. It is public because the notice uses it too.
- `month_end_observations` is public and used by study 4: it does not change.
- Before 2002 the library has no TARGET2 calendar; a file ending there is read as today.

**What you would see:** the last month in the `coverage` table, and one sentence in the notice
when a month is left out. The sentence appears in `asset_history`, `history_lab` and
`construction_lab`, and only when the window stops right before that month; the other kinds show
their window as before.

### Tests

- A curve ending on 15 December: the last return is November's.
- A curve ending on 30 December 2024: December stays.
- A curve ending two business days early: December goes.
- The same for exchange rates.
- A file with one finished month and a running one: the error says that a finished month is
  missing.
- The examples end on 31 December 2021, so their tables must be byte-identical.

### Risks

- A run repeated on a file downloaded mid-month can end one month earlier than before. That is
  the point of the fix, and the CHANGELOG will say so.
- A file downloaded on the last business day itself, without that day's rate, still counts the
  month. The return is then one day short.

## Results (2026-12-16)

- **On the real files:** the four euro government bonds now end in November 2026, with
  November's return unchanged. The notice says *2026-12 is not finished in the ECB files and is
  left out.*
- **With US equities in the run,** the window ends in October, as before, and the sentence does not
  appear.
- **On the examples:** the 16 example runs that read ECB curves or rates give 102 byte-identical
  tables, and the same notices and headline numbers as before.

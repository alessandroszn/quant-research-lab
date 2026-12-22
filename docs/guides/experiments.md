# Experiments, configs and records

Every analysis is an **experiment**: a config file run by
{py:func}`qrlab.experiments.run_experiment`. The command line, the desktop app and scripts all
call this same runner. An analysis is therefore reproducible from its config alone, and none of
them can compute anything the others cannot.

## The config

A config is a TOML file with four tables:

```toml
[experiment]
name = "example-risk-report"   # identifies the experiment in the trial ledger
kind = "risk_report"           # one of `qrlab kinds`
hypothesis = "descriptive"     # what the run is meant to show, in words
# seed = 20261113              # required by kinds that draw random numbers, refused otherwise

[inputs]                        # local files, relative to the config file
returns = "../../examples/data/asset_returns.csv"

[parameters]                    # kind-specific; see the experiment kinds guide
confidence = 0.95
periods_per_year = 12

[output]
directory = "../../results/example-risk-report"
```

- **Unknown keys raise.** A typo is never silently ignored, and the same holds for unknown
  inputs.
- **Groups of files.** A kind may accept a table of files with free keys instead of a single
  file. For example, the `portfolio_report` kind takes one extra price file per currency:
  ```toml
  [inputs.extra_prices]
  usd = "../../examples/data/prices_usd.csv"

  [inputs.extra_prices_mapping]
  usd = "../../examples/data/prices_usd_mapping.toml"
  ```
  Each file is recorded as `<group>.<key>` (here `extra_prices.usd`), with its SHA-256, like
  any other input. Keys must be non-empty and contain no dot; `qrlab kinds` lists the groups
  each kind accepts.
- **A composite benchmark** (step 20.3). `portfolio_report` compares the portfolio with one series
  from a file (`benchmark = { name = "..." }`), or with several components:
  ```toml
  [parameters.benchmark]
  name = "60 % world shares, 40 % euro government bonds"
  source = "blocks"                     # or "files": the columns of your benchmark files
  weights = { developed_equity = 0.6, euro_gov_10y = 0.4 }
  rebalancing = "yearly"                # never, monthly, quarterly or yearly: there is no default
  changes = [ { from = 2025-01-01, weights = { developed_equity = 0.5, euro_gov_10y = 0.5 } } ]
  ```
  With blocks, their source files go in `[inputs.benchmark_data]` (for example `kf_developed`,
  `yc_9y`, `yc_10y`, `ecb_fx`; validation names a missing one). With files, `benchmark` holds the
  first one and `[inputs.extra_benchmark]` those in other currencies.
- **Conventions are explicit.** Periods per year, the date format and decimal separator of
  input files, execution lags and cost models are parameters. Nothing is guessed.
- **Templates.** `qrlab.experiments.workspace.config_template` writes a commented template for
  any kind; the desktop app's *New from template* uses it.

## Running

| Command | What it does |
|---|---|
| `qrlab kinds` | Lists every kind with its inputs and parameters. |
| `qrlab validate CONFIG` | Checks the config, the kind, the input files and the parameters, without running. |
| `qrlab run CONFIG` | Runs, writes the outputs and the record. |
| `qrlab run CONFIG --overwrite` | Replaces an existing output folder. |
| `qrlab fetch DATASET ... --data-dir DIR` | Downloads source files of the Ken French library and of the central banks (`--list` names them) into the raw store under `DIR`, with provenance (phases 14.1 and 14.1b, step 22.2). Nothing else is downloaded. |
| `qrlab fetch --list` | Lists the datasets `qrlab fetch` can download. |
| `qrlab lab PROJECT.qrlab` | Writes the configs a Portfolio Lab project stands for, runs them and writes the comparison (phase 14.6a; see below). |
| `qrlab lab PROJECT.qrlab --write-only` | Writes the configs without running them. |
| `qrlab lab PROJECT.qrlab --summary` | Rewrites the comparison from the results already there. |
| `qrlab lab PROJECT.qrlab --add-portfolio RUN --name NAME` | Adds the portfolio of a finished portfolio report run (with a `blocks` input) as candidate `NAME`, then stops (phase 15.2b; see below). |

Exit codes:

- 0: the run succeeded;
- 1: the run failed, and the failure is recorded (for `qrlab fetch`: a download failed;
  the files downloaded before it are kept);
- 2: the config or its inputs were refused before running;
- 130: the run was cancelled with Ctrl+C; the earlier outputs are unchanged.

## Portfolio Lab projects

A project is one file, `<name>.qrlab`, in a workspace's `lab/` folder (design note 14.6). It
holds what the lab's analyses share and, for each analysis chosen, the rest of that kind's
parameters, unchanged:

- **`[project]`:** `format` (1; 2 with `[sources]`; 3 with `[protection]`; 4 with `euro_before_1999`), a `name` and the
  `seed` of every seeded analysis.
- **`[portfolio]`:** `blocks`, `currency` and `real`, written once; optionally `euro_before_1999`
  (`"ecu"`, `"mark"` or `"lira"`), to look back before the euro: see "A euro before 1999" in
  [Data sources and their terms](data-sources.md).
- **`[protection]`:** up to three protected sleeves (see below).
- **`[candidates]`:** up to six, each `name = { block = weight }`, adding up to 1; a candidate
  may hold a sleeve by its name, like a block.
- **`[analyses.history]`, `[analyses.future]`, `[analyses.check]`, `[analyses.shocks]`,
  `[analyses.construction]`:** the parameters of `history_lab`, `future_lab`,
  `model_check`, `shock_lab` and `construction_lab`, without the shared keys.
  - `history` and `check` take one portfolio, so they run once per candidate, on that
    candidate's blocks.
  - Own series are not available in a project.

A project holds **no paths**:

- every input is the newest file of the dataset in the workspace's raw store (`qrlab fetch`,
  or the Data screen for the JST workbook);
- every output goes to `results/lab/<name>/<analysis>[-<candidate>]/`.

`qrlab lab` validates every config before writing any of them to `lab/<name>/configs/`; they
are ordinary configs, and `qrlab run` reproduces any result from them alone.

`results/lab/<name>/comparison.csv` copies the analyses' key numbers, one row per candidate,
analysis and measure:

- each row carries its table's tag and the run, file, row and column it came from;
- its status is `current`, `stale` (the project changed since that run), `not run`,
  `failed`, or `not applicable` (a candidate the analysis leaves out, with the reason in
  `row`);
- nothing in it is computed.

`history_paths.csv` puts each candidate's history value index in one dated table, and
`periods.csv` gives each history run's first and last date and its number of periods, copied
from its path. Each candidate's history runs over the months its own blocks (and sleeves)
share, so two candidates can cover different periods; the Lab screen then says so, and
`start` in `[analyses.history]` puts them on the same months. The library never chooses a
common start itself. Example projects are in `examples/lab/`.

**Protection in a project** (design note 17.7c, step 17.7d). `[protection]` holds up to three
protected sleeves, each the table of the kinds' `[parameters.protection]` (the options guide,
*Protection on a building block*), with one difference: a project's volatility rule is
`constant` (`value`) or `scaled` (`ratio` and `window`), the block's own volatility times the
ratio. Each config carries the rule its kind accepts: `realised` over `window` months in the
history, `assumed` in the future.

```toml
[protection.equity_put90]
block = "developed_equity"
strategy = "put"
put_strike = 0.9
roll_every = 3
volatility = { rule = "scaled", ratio = 1.2, window = 36 }
skew = 0.15
spread_points = 1.0
rate = { source = "euro_cash" }

[candidates]
balanced = { developed_equity = 0.6, euro_gov_10y = 0.4 }
balanced_protected = { equity_put90 = 0.6, euro_gov_10y = 0.4 }
```

- **The history** runs each candidate with the sleeves it holds only, on its blocks and the
  blocks under its sleeves; the comparison adds, for a protected candidate, the annualised
  return and the deepest fall without the protection and the difference, from
  `protection.csv`.
- **The future** runs every candidate with every sleeve some candidate holds; every project's
  comparison now copies `drawdowns.csv`'s median deepest fall and chance of a fall beyond
  30 %.
- **The model check, the shock lab and the construction lab** model no sleeves: a candidate
  holding one is left out of their configs and has a `not applicable` row. Replacing the
  sleeve by its block would compare another candidate without saying so.
- **The checks:** a sleeve's name is not a block's or a candidate's; its block is among the
  project's; a euro cash rate needs `currency = "EUR"` and, with the future analysis,
  `euro_cash` among the blocks; `[analyses.*]` may not set `protection`. The kinds' own checks
  run on the configs.
- **The euro cash data:** a history sleeve priced at the euro cash rate reads EONIA and €STR,
  which the project (and the guided form) find in the workspace's store.

`examples/lab/example-protection.qrlab` holds the two candidates above through the history and
the future.

**Your portfolio as a candidate** (design note 15.2). A portfolio report with a `blocks` input
writes the portfolio's block weights on its last valuation date.
`qrlab lab PROJECT.qrlab --add-portfolio results/<report> --name my_portfolio` then copies them
into the project:

- **the weights,** exactly as the report wrote them;
- **the blocks** the project lacks, added to `[portfolio] blocks`;
- **`[sources.my_portfolio]`,** with the report's run name, its date and its config hash. The
  format becomes 2.

The rules:
- **What is refused:** a report with anything unmapped (the funds are named) or a negative
  weight.
- **A dated snapshot:** the candidate does not follow the portfolio, so a new date is a new
  candidate.
- **Rewritten in qrlab's layout:** the project file loses its comments.
- **Where it came from:** `results/lab/<name>/sources.csv` lists each portfolio candidate and
  its source.

## What a run writes

The output folder holds:

- one CSV file per table;
- one PNG file per figure;
- `report.html`, if the kind writes a report;
- `record.json`, written **last**.

**An interrupted run never touches the earlier outputs.** The run writes into a hidden staging
folder next to the output folder, `.<name>.partial`, and replaces the output folder with it
only once `record.json` is written. A run stopped before that (Ctrl+C, its process ended, a
power cut) leaves the earlier outputs as they were, is not recorded, and is not counted in
the trial ledger. The next run deletes a staging folder left behind. A run that *fails* is
recorded, and its record replaces the earlier outputs. Folders whose name starts with a dot
are never listed as runs.

The record contains:

| Field | Content |
|---|---|
| `format` | Version of the record layout ({py:data}`qrlab.experiments.RECORD_FORMAT`, now 1). |
| `experiment`, `config` | Name, kind, hypothesis; the config's path, SHA-256 and full content. |
| `inputs` | Each input as given and as resolved, with its SHA-256 and size. |
| `seed` | The seed, or `null`. |
| `outputs`, `scalars` | Every output file and scalar with its sample tag. |
| `configurations_tried` | How many distinct configs of this experiment have been run so far. |
| `code` | The qrlab version, the git commit and whether the tree was dirty, the Python version and the versions of NumPy, pandas, SciPy, statsmodels and Matplotlib. In the Windows program, the commit comes from the program's build information (`frozen: true`). |
| `started`, `finished`, `status`, `error` | Times in UTC, `success` or `failure`, and the error of a failed run. |

The runner hashes the inputs again after the run. If a file changed during the run, the run
fails.

## The trial ledger

Each run appends a line to `trials.jsonl` in the parent of the output folder.
`configurations_tried` counts the distinct config hashes recorded under the experiment's name.
The config hash covers every table except `[output]`: moving the results is not a new
configuration.

This is the number to report when judging a result. A Sharpe ratio found after trying 40
configurations means less than one found at the first attempt. The deflated Sharpe ratio
({py:func}`qrlab.metrics.deflated_sharpe_ratio`) takes the number of trials as an input.

## Sample tags

Every table and scalar is tagged `in_sample`, `out_of_sample` or `descriptive`. A kind that
fits on the whole history labels its results `in_sample` and says so. Kinds that evaluate
forecasts only on data the forecast never saw, such as the walk-forward backtest and the VaR
backtest, label those results `out_of_sample`. In `backtest_lab` a strategy whose weights are
estimated each month from the past alone is `out_of_sample`; one with numbers you typed is
`in_sample`, because you may have chosen them after seeing the same history.

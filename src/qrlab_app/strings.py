"""Every user-visible string of the app, in English and Italian.

Identifiers that must match files on disk and the command line (kind names, file names, table,
column and scalar names) and the runner's own messages are never translated.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from qrlab_app.strings_simple import SIMPLE_EN, SIMPLE_IT

__all__ = ["LANGUAGES", "STRINGS", "tr", "tr_value"]

LANGUAGES = ("en", "it")

_EN = {
    "app.title": "Quant Research Lab",
    "app.title_workspace": "Quant Research Lab — {name}",
    "app.disclaimer": (
        "Research analytics, not investment advice. Every number comes from the qrlab library "
        "with the same calculations as the command line."
    ),
    "language.en": "English",
    "language.it": "Italiano",
    "nav.home": "Home",
    "nav.portfolios": "My funds",
    "nav.portfolio": "Report",
    "nav.risk": "Risk and scenarios",
    "nav.projections": "Projections",
    "nav.optimiser": "Optimiser",
    "nav.options": "Options",
    "nav.premia": "Factor premia",
    "nav.assets": "Asset classes",
    "nav.economy": "Economy",
    "nav.lab": "The past",
    "nav.future": "The future",
    "nav.check": "Trust in the models",
    "nav.shocks": "What if",
    "nav.construction": "Construction",
    "nav.explain": "Explain the results",
    "nav.backtests": "Backtests and studies",
    "nav.data": "Data",
    "nav.activity": "Activity",
    "nav.settings": "Settings",
    "nav.section.mine": "My funds",
    "nav.section.try": "Try and compare",
    "nav.section.time": "Past, future, crises",
    "nav.section.build": "Build and research",
    "nav.home.question": "Your portfolios at a glance, and what to do next.",
    "nav.portfolios.question": "Describe what you hold: your funds and your transactions.",
    "nav.portfolio.question": "How is my portfolio doing? Returns, costs, composition.",
    "nav.risk.question": "How much could I lose, and what would a crisis do to it?",
    "nav.projections.question": "Where could a savings plan take me, under stated assumptions?",
    "nav.assets.question": "How did each asset class behave through history?",
    "nav.lab.question": "How would an allocation have done in the past, crises included?",
    "nav.future.question": "Will I reach my goal? Candidates on the same simulated futures.",
    "nav.check.question": "Did the simulations' ranges hold in the past?",
    "nav.shocks.question": "What if equities fall 30 % or rates rise 2 points?",
    "nav.construction.question": "Where does the risk come from, and how could it be built?",
    "nav.optimiser.question": "Portfolio weights by a construction method, in sample.",
    "nav.options.question": "What is an option worth, and how does its value move?",
    "nav.premia.question": "What did value, size or momentum pay, and where?",
    "nav.economy.question": "Houses, debts, commodities, stress: how did they stand in a crisis?",
    "nav.explain.question": "What does a portfolio depend on, why did it do better, is it luck?",
    "nav.backtests.question": "Strategies tested on history, and the reproduced studies.",
    "nav.data.question": "The data files of this working folder: source, date and terms.",
    "nav.activity.question": "The analyses running now, and every analysis run so far.",
    "nav.settings.question": "How the app looks, and what new analyses start from.",
    "status.idle": "No analysis running.",
    "status.waiting": "{count} analyses waiting.",
    "status.running": "Running {name} ({seconds} s); {count} waiting.",
    "home.examples": "See the examples (invented numbers)",
    "home.examples_where": "Where should the examples folder be made?",
    "home.examples_folder": "Quant Research Lab - examples",
    "home.examples_made": "The examples are in {path}. Every number in them is synthetic.",
    "home.examples_missing": "This installation has no examples.",
    "error.examples": "The examples could not be made in {folder}: {message}",
    "home.run_examples": "Run the examples",
    "home.queued": "{count} examples in line: their results will appear in Activity.",
    "home.data_none": "No data for the building blocks here yet: import it on the Data page.",
    "home.data_state": "{count} data series for the blocks, updated {newest} to {oldest} days ago.",
    "home.data_broken": (
        "The link to the data is broken: it points to {target}, which no longer exists. The "
        "files are not lost; link the folder again, or open the right working folder."
    ),
    "home.open": "Open a folder I already have…",
    "screen.empty": "No configs for this analysis yet: make the first with New analysis…",
    "history.empty": "No analysis has been run yet: run one from its screen, or the examples "
    "from Home.",
    "data.empty": "No data files yet: import one you downloaded, or open the examples from Home.",
    "home.create": "Make my folder…",
    "home.none": "No working folder open.",
    "home.missing": "{path} (not found)",
    "screen.of_project": "Part of the project «{name}»: its settings are changed there.",
    "screen.open_project": "Open the project",
    "screen.own": "My analyses",
    "history.show": "Show its page",
    "screen.groups": "Project",
    "screen.configs": "Choose an analysis",
    "screen.results_tab": "Results",
    "screen.settings_tab": "Settings",
    "screen.explore_tab": "Explore",
    "explore.intro": (
        "Pick a strategy and move its inputs: the charts follow. Nothing is saved until you "
        "keep it as an analysis."
    ),
    "explore.strategy": "Strategy",
    "explore.sell": "Sell it",
    "explore.strike": "Strike {number}",
    "explore.spot": "Spot",
    "explore.volatility": "Volatility a year (%)",
    "explore.rate": "Rate a year (%)",
    "explore.dividend": "Dividend yield a year (%)",
    "explore.days": "Days to expiry",
    "explore.greek": "Greek drawn",
    "explore.measure": "Measure",
    "explore.value": "Value",
    "explore.drawing": "Drawing…",
    "explore.keep": "Keep as an analysis",
    "explore.keep_name": "Name of the analysis",
    "explore.problem": "{message}",
    "explore.kept": "Kept as {name}: run it here to record it.",
    "explore.face_value": (
        "Black-Scholes values on the inputs you set, not quotes. The profit at expiry is at "
        "face value: the payoff less the cost today, not carried at the rate, without the "
        "underlying's dividends. Analytics, not investment advice."
    ),
    "screen.new": "New analysis…",
    "screen.duplicate": "Duplicate",
    "screen.refresh": "Refresh",
    "screen.save": "Save",
    "screen.validate": "Validate",
    "screen.run": "Run",
    "screen.open_report": "Open report",
    "screen.open_folder": "Open folder",
    "screen.no_workspace": "Open a working folder first (Home).",
    "screen.new_name": "File name for the new config (without .toml):",
    "screen.kind": "Kind of the new config:",
    "screen.overwrite": "{name} already has outputs from an earlier run. Replace them?",
    "screen.unsaved": "{name} has unsaved changes. Save them?",
    "screen.running": "Running… {seconds} s",
    "screen.done": "Finished: {status}.",
    "screen.failed": "Failed: {error}",
    "screen.valid": "Valid: {name} ({kind}).",
    "screen.invalid": "Not valid: {error}",
    "screen.cancel": "Cancel",
    "screen.waiting": "Waiting: number {position} in line.",
    "results.scalars": "Scalars",
    "results.figures": "Figures",
    "results.table": "Table",
    "results.full_notice": "Full text of the notice (as recorded)",
    "results.details": "Details: every table, the full notice and the files",
    "results.answer": "The result in a sentence",
    "data.download_section": "Download from the official sites",
    "data.download_hint": "These sources let qrlab download their data for personal research; "
    "each file is kept with where and when it came from.",
    "data.download_missing": "Download what the analyses miss ({count})",
    "data.download_refresh": "Update the downloaded data ({count})",
    "data.no_source": "The Economy page shows the prices of houses and commodities. For what a "
    "fund of them would have paid, and for high-yield and emerging-market bonds, no free source "
    "may be downloaded. The price file of a fund that holds them fills the gap: save it "
    "from the fund's own site, then add it in The past, under My own series.",
    "data.by_hand": "Downloaded by hand and imported on the Data screen: {datasets}.",
    "download.started": "Downloading {count} datasets\N{HORIZONTAL ELLIPSIS}",
    "download.one_ok": "{name}: downloaded.",
    "download.one_failed": "{name}: not downloaded: {error}",
    "download.done": "Downloaded {ok} of {count} datasets.",
    "lab.download_missing": "Download the missing data ({count})",
    "lab.new": "New project…",
    "lab.example": "Open the example",
    "lab.empty": "No projects yet: make one with New project, or open the example.",
    "lab.projects": "Projects",
    "lab.real": "Real terms (after inflation)",
    "lab.blocks": "Building blocks",
    "lab.currency": "Currency:",
    "lab.add_candidate": "Add candidate…",
    "lab.add_portfolio": "Add my portfolio…",
    "lab.portfolio_runs": "Which portfolio report (with building blocks)?",
    "lab.no_portfolio_runs": (
        "No portfolio report with building blocks yet: map the funds on the My funds screen "
        "(Building blocks tab), create the report and run it."
    ),
    "lab.portfolio_on": "your portfolio on {date}",
    "lab.from_portfolio": (
        "The weights of {name} come from a portfolio report and cannot be edited here: add the "
        "portfolio again for a new date."
    ),
    "lab.portfolio_blocks": (
        "{name} holds {block}: a portfolio from a report keeps its blocks; remove it first."
    ),
    "lab.remove_candidate": "Remove candidate…",
    "lab.weights_hint": "Each candidate's weights in %, one column per candidate; each column adds "
    "up to 100 %.",
    "lab.analysis.history": "The past: how each candidate would have done, after costs and taxes",
    "lab.analysis.future": "The future: whether each reaches the goal, on the same simulated "
    "futures",
    "lab.analysis.check": "Trust in the models: their bands checked out of sample",
    "lab.analysis.shocks": "What if: stated shocks applied to each candidate",
    "lab.analysis.construction": "Construction: how each candidate spreads its risk",
    "lab.portfolio": "Portfolio",
    "lab.candidates": "Candidates",
    "lab.analyses": "Analyses",
    "lab.check": "Check",
    "lab.run_all": "Run all",
    "lab.brief_tab": "In brief",
    "lab.compare_tab": "Every analysis",
    "lab.project_tab": "The project",
    "lab.new_name": "Name of the project (letters, digits, - and _):",
    "lab.candidate_name": "Name of the new candidate (letters, digits, - and _):",
    "lab.remove_which": "Remove which candidate?",
    "lab.total": "Total",
    "lab.checked": "The project is valid: {count} analyses to run.",
    "lab.queued": "{count} analyses in line: the comparison appears when they end.",
    "lab.unreadable": "Cannot read {name}: {message}.",
    "lab.import_failed": "Cannot copy {path}: {message}.",
    "lab.name_taken": "lab/ already holds a different {name}.qrlab.",
    "lab.import_rename": "lab/ already holds a different {name}.qrlab. Name of the copy:",
    "lab.imported": "Copied {source} into lab/ as {name}.qrlab.",
    "start.opening": "Opening…",
    "start.no_answer": (
        "Quant Research Lab is already open but does not answer. Wait a moment and try again, "
        "or close it from the Task Manager."
    ),
    "start.cannot_open": "Cannot open {path}: {message}",
    "start.outside": (
        "{name} is not in a working folder's lab folder. It opens once copied into a working "
        "folder; the file itself stays where it is."
    ),
    "start.copy_here": "Copy it into {folder}",
    "start.choose": "Choose a working folder…",
    "start.choose_title": "Working folder to copy the project into",
    "lab.compare_none": "No comparison yet: check the project and run it.",
    "lab.compare_note": "Each number is copied from the analysis that wrote it, with its tag; the "
    "full table is under Details.",
    "lab.columns": "Candidate|Analysis|Measure|Row|Value|Tag|Status|Run|File",
    "lab.status.stale": "The project changed after this run: run it again.",
    "lab.status.newer_data": (
        "Newer data has been downloaded since this run: run it again to include it."
    ),
    "lab.status.not_run": "Not run yet.",
    "lab.status.failed": "This run did not succeed.",
    "lab.too_many": "At most {count} candidates.",
    "lab.not_chosen": "The analysis {analysis} is not chosen.",
    "lab.problem": "{message}",
    "lab.no_selection": "No project is selected.",
    "lab.bad_text": "The project is not TOML the screen can edit: correct it in the TOML tab.",
    "lab.protection": "Protection",
    "lab.protection_hint": "Protected sleeves: a block held with puts or a collar rolled on it, "
    "priced by a stated rule, not by quotes. A candidate holds a sleeve like a block.",
    "lab.sleeve_columns": "Sleeve|Block|Strategy|Strikes|Roll|Volatility",
    "lab.add_sleeve": "Add sleeve…",
    "lab.edit_sleeve": "Edit sleeve…",
    "lab.remove_sleeve": "Remove sleeve…",
    "lab.edit_which": "Edit which sleeve?",
    "lab.remove_sleeve_which": "Remove which sleeve?",
    "lab.too_many_sleeves": "At most {count} protected sleeves.",
    "lab.sleeve_row": "{name} (protected {block})",
    "lab.sleeve_strikes": "put {put} %",
    "lab.sleeve_strikes_call": "put {put} %, call {call} %",
    "lab.sleeve_roll": "every {months} months",
    "lab.sleeve_scaled": "{ratio} times the block's, {window} months",
    "lab.sleeve_constant": "{value} %",
    "lab.status.not_applicable": "Not applicable: {reason}.",
    "sleeve.title": "Protected sleeve",
    "sleeve.name": "Name (letters, digits, - and _):",
    "sleeve.block": "Block:",
    "sleeve.strategy": "Strategy:",
    "sleeve.strategy.put": "Put",
    "sleeve.strategy.collar": "Collar",
    "sleeve.strategy.zero_cost_collar": "Zero-cost collar",
    "sleeve.put_strike": "Put strike, % of the value at the roll:",
    "sleeve.call_strike": "Call strike, % of the value at the roll:",
    "sleeve.roll_every": "Roll every (months, also the options' term):",
    "sleeve.rule": "Volatility:",
    "sleeve.rule.scaled": "Scaled: the block's own volatility times a ratio",
    "sleeve.rule.constant": "Constant",
    "sleeve.ratio": "Ratio:",
    "sleeve.window": "Window of the past volatility (months, history):",
    "sleeve.value": "Constant volatility, % a year:",
    "sleeve.skew": "Skew:",
    "sleeve.spread_points": "Bid-ask spread, volatility points:",
    "sleeve.rate": "Rate:",
    "sleeve.rate.euro_cash": "Euro cash (the month just ended)",
    "sleeve.rate.fixed": "Fixed",
    "sleeve.rate_value": "Fixed rate, % a year (continuous):",
    "help.button": "Help (F1)",
    "help.title": "Help: {screen}",
    "help.limits": "What to keep in mind",
    "help.more": "Read more (in English)",
    "help.no_pages": "The method pages are not in this installation.",
    "help.back": "Back",
    "help.nav.home": "Start here: open a working folder or the examples, see your portfolios side "
    "by side and choose what to do next.",
    "help.nav.portfolios": "Your portfolios: positions and transactions imported from your "
    "broker's files, kept only in this working folder's data folder.",
    "help.nav.portfolio": "A report on one portfolio: time-weighted and money-weighted returns, "
    "kept apart, its value, the funds' look-through and the health checks.",
    "help.nav.risk": "How much a portfolio could lose: volatility, value at risk and expected "
    "shortfall with their backtest, and stated scenarios.",
    "help.nav.projections": "Where savings could go: simulated futures from stated assumptions, "
    "as a range of outcomes, never a single number.",
    "help.nav.assets": "How asset classes did in the past, built from public data: growth, "
    "returns and falls.",
    "help.nav.lab": "How an allocation would have done in the past, after costs and taxes, "
    "crises included.",
    "help.nav.future": "Whether candidate allocations reach a goal, on the same simulated futures.",
    "help.nav.check": "How far to trust the models: their bands checked, out of sample, against "
    "what happened next.",
    "help.nav.shocks": "What a stated shock would do to each candidate: what-ifs, not "
    "probabilities.",
    "help.nav.construction": "How candidates spread their risk, and portfolios built under "
    "constraints.",
    "help.nav.economy": "House prices, debts, currencies, commodities and financial stress, "
    "country by country, and how they stood when a portfolio of yours began its worst falls. It "
    "describes the past: nothing is tested, and none of these is something you can hold.",
    "help.nav.premia": "What the market and 13 families of shares paid in 14 countries and "
    "regions, with tests corrected for how many are tried; Fama-MacBeth "
    "regressions on Ken French portfolios: the premium each "
    "factor earns, with Fama-MacBeth and Shanken errors side by side, and what the factors "
    "leave unexplained; and the premium of a lagged characteristic, such as size, across "
    "portfolios that enter and leave.",
    "help.nav.options": "Model values of options and their Greeks, each checked a "
    "second way in the run, volatility surfaces with their arbitrage checks and local "
    "volatility, delta hedging, and an explorer of strategies across the spot: model values, "
    "not quotes.",
    "help.nav.optimiser": "Portfolio optimisation on your returns: its figures are in sample, "
    "so they flatter what comes next.",
    "help.nav.explain": "Portfolios against a reference: the factors they depend on, where the "
    "difference in return comes from, and whether it may be luck.",
    "help.nav.backtests": "Backtests and studies: rules tested on the past, gross and net, with "
    "their timing and costs stated.",
    "help.nav.data": "The data in this working folder, where it came from and its terms; what "
    "your analyses still need.",
    "help.nav.activity": "The runs of this session, and every recorded run of the working folder.",
    "help.nav.settings": "Language, recent working folders and information about the program.",
    "data.age_today": "today",
    "data.age_yesterday": "yesterday",
    "data.age_days": "{days} days ago",
    "data.needs": "What your analyses need",
    "data.needs_line": "{name}: not in this working folder yet: {datasets}.",
    "data.needs_none": "Every analysis here has the data it needs.",
    "data.details": "Technical details: every file, its size and SHA-256",
    "source.bundesbank": "Deutsche Bundesbank",
    "source.federal_reserve": "Federal Reserve Board",
    "source.bank_of_england": "Bank of England",
    "source.snb": "Swiss National Bank",
    "source.ecb": "ECB",
    "source.jst": "Jord\N{LATIN SMALL LETTER A WITH GRAVE}-Schularick-Taylor",
    "source.ken_french": "Kenneth R. French",
    "source.osap": "Open Source Asset Pricing",
    "source.bank_of_canada": "Bank of Canada",
    "source.boj": "Bank of Japan",
    "source.us_treasury": "US Treasury",
    "source.bde": "Bank of Spain",
    "source.bis": "Bank for International Settlements",
    "source.bls": "US Bureau of Labor Statistics",
    "source.cftc": "CFTC, positions in US futures",
    "source.eiopa": "EIOPA, insurers' risk-free rates",
    "source.eurostat": "Eurostat",
    "source.mof_japan": "Ministry of Finance, Japan",
    "source.jkp": "Global Factor Data (Jensen, Kelly and Pedersen)",
    "source.nbb": "National Bank of Belgium",
    "source.new_york_fed": "Federal Reserve Bank of New York",
    "source.ons": "UK Office for National Statistics",
    "source.user": "imported by hand",
    "source.world_bank": "World Bank",
    "chart.accessible": "Chart: {lines}",
    "screen.run_tip": "Run the selected analysis (Ctrl+R)",
    "nav.shortcut": "Ctrl+{number}",
    "notify.done": "{name} has finished.",
    "notify.failed": "{name} did not succeed: open it to see why.",
    "screen.never_run": "never run",
    "runs.label": "Run:",
    "runs.latest": "Latest · {time} · {status}",
    "runs.earlier": "{time} · {status}",
    "runs.viewing_earlier": "This is an earlier run, from {time}. The first in the list is the "
    "latest.",
    "runs.compare": "Compare…",
    "runs.need_two": "There is only one successful run of this analysis so far: run it again "
    "to compare.",
    "compare.title": "Compare two runs",
    "compare.a": "A:",
    "compare.b": "B:",
    "compare.columns": "Number|A|B|B \N{MINUS SIGN} A",
    "compare.note": "The differences B \N{MINUS SIGN} A are computed here; every other number "
    "is copied from the two runs.",
    "compare.changed": "What changed between them",
    "compare.parameter_columns": "Parameter|A|B",
    "compare.inputs": "Data changed: {names}.",
    "compare.seed": "Seed: {a} → {b}.",
    "compare.code": "Code changed: {names}.",
    "compare.same": "Nothing changed between them: same parameters, data, seed and code.",
    "compare.seed_only": "Only the seed changed: the differences are simulation noise.",
    "error.compare": "These runs cannot be compared: {message}",
    "results.export_pdf": "Export PDF…",
    "pdf.header": "Print of the report of {folder}, exported on {day}.",
    "pdf.saved": "PDF saved: {path}",
    "pdf.failed": "The PDF could not be written: {error}",
    "pdf.missing": "The report file is no longer there: {path}",
    "results.chart": "Chart",
    "results.lines": "Lines shown:",
    "results.scalar_columns": "Name|Value|Sample",
    "data.columns": "Source|Dataset|Retrieved|Age (days)|Latest|Bytes|SHA-256|Terms",
    "data.latest": "yes",
    "settings.language": "Language",
    "settings.recent": "Recent folders",
    "settings.remove": "Remove",
    "settings.clear": "Clear",
    "settings.about": "About",
    "settings.version": "Quant Research Lab {version} — Python {python}, Qt {qt}",
    "settings.file": "Settings are saved in {path}.",
    "settings.look_note": "The window is drawn again to show a change here.",
    "settings.theme": "Theme",
    "settings.theme.system": "As the system",
    "settings.theme.light": "Light",
    "settings.theme.dark": "Dark",
    "settings.text_points": "Text size",
    "settings.points": "{points} points",
    "settings.density": "Room around buttons and boxes",
    "settings.density.compact": "Compact",
    "settings.density.normal": "Normal",
    "settings.density.roomy": "Roomy",
    "settings.digits": "Significant digits in tables",
    "settings.chart_colours": "Colours of the lines",
    "settings.chart_colours.safe": "Safe with colour blindness",
    "settings.chart_colours.bright": "Bright",
    "settings.chart_colours.soft": "Soft, also safe with colour blindness",
    "settings.chart_height": "Height",
    "settings.chart_height.small": "Low",
    "settings.chart_height.normal": "Normal",
    "settings.chart_height.tall": "Tall",
    "settings.parallel_runs": "Runs at the same time",
    "settings.report_folder": "Folder of the reports",
    "settings.report_none": "The folder you last chose",
    "settings.choose": "Choose…",
    "settings.forget": "Forget",
    "settings.starting": "Starting values of new analyses",
    "settings.starting_note": (
        "A new analysis copied from an example takes these values where the example has the "
        "same setting, and says which it took. A value left unticked keeps the example's."
    ),
    "settings.busy_look": (
        "The window cannot be drawn again while runs are waiting or running. The change is "
        "kept and shown the next time the app starts."
    ),
    "start.line": "From Settings: {items}. “Back to the example's value” undoes each.",
    "start.refused": (
        "The starting values do not suit this analysis: {error}. Nothing was written: change "
        "them in Settings, or untick them."
    ),
    "start.wrong": "This starting value is refused: {error}.",
    "error.preference": "Unknown setting or value: {name} = {value}.",
    "settings.busy": (
        "The language cannot change while runs are waiting or running. Cancel them on the "
        "Activity screen first."
    ),
    "queue.leave": "Runs waiting or running: {count}. Cancel them and go on?",
    "queue.unreadable": "The config cannot be queued: {error}",
    "queue.same_output": (
        "{other} is already in line and writes the same output folder. Wait for it or cancel it."
    ),
    "queue.cancelled_waiting": "Cancelled before it started.",
    "queue.too_late": "It finished before it could be cancelled.",
    "queue.cancelled_kept": "Cancelled; the earlier results are unchanged.",
    "queue.cancelled_none": "Cancelled; there were no earlier results.",
    "queue.changed": "Not run: the config changed after it was queued.",
    "queue.not_started": "Not run: its process could not start ({error}).",
    "queue.run_failed": "The run failed: {error}",
    "queue.died": "The run's process ended unexpectedly (exit code {code}).",
    "queue.refused": "Refused before running: {error}",
    "state.waiting": "waiting",
    "state.running": "running",
    "state.done": "done",
    "state.failed": "failed",
    "state.cancelled": "cancelled",
    "tag.in_sample": "in-sample",
    "tag.out_of_sample": "out-of-sample",
    "tag.descriptive": "descriptive",
    "status.success": "success",
    "status.failure": "failure",
    "error.no_record": "No record.json in {folder}: the run did not finish.",
    "error.not_folder": "{folder} is not a folder.",
    "error.workspace": "Cannot use {folder} as a working folder: {message}",
    "error.unknown_kinds": "Unknown kinds: {kinds}.",
    "error.not_on_screen": "{kind} is not shown on this screen.",
    "error.no_selection": "No config is selected.",
    "error.bad_name": "{name} is not a valid file name.",
    "error.exists": "{name} already exists.",
    "error.language": "Unsupported language: {code}.",
    "error.import": "Cannot import {name}: {message}",
    "portfolio.list": "Portfolios",
    "portfolio.new": "New portfolio",
    "portfolio.new_name": "Name of the new portfolio (a folder under portfolios/):",
    "portfolio.transactions": "Transactions",
    "portfolio.instruments": "Instruments",
    "portfolio.blocks": "Building blocks",
    "portfolio.add_block": "Add block row",
    "portfolio.blocks_hint": (
        "Each fund (its ISIN) and the cash in each currency (EUR) said in building blocks of the "
        "Lab: one row per block, and a holding's shares add up to 1. Type in the cells. The "
        "suggestion comes from the fund's asset class and benchmark and is never applied; the "
        "report says what each block leaves out."
    ),
    "portfolio.benchmark": "Benchmark",
    "benchmark.hint": (
        "What to compare this portfolio with: building blocks and their weights. Choose it before "
        "looking at the results. The blocks are indices or models, not funds, and pay no costs. "
        "A new report takes it over."
    ),
    "benchmark.name": "Name",
    "benchmark.default_name": "My benchmark",
    "benchmark.rebalancing": "Back to its weights",
    "benchmark.yearly": "Every year",
    "benchmark.quarterly": "Every quarter",
    "benchmark.monthly": "Every month",
    "benchmark.never": "Never",
    "benchmark.block": "Building block",
    "benchmark.weight": "Weight (%)",
    "benchmark.choose": "Choose blocks…",
    "benchmark.empty": "No benchmark: the report will not compare the portfolio with anything.",
    "portfolio.benchmark_missing": (
        "The benchmark needs data this working folder does not have: {datasets}. Get them on the "
        "Data page, then create the report."
    ),
    "portfolio.prices": "Prices",
    "prices.hint": (
        "For each fund, the file with its prices, downloaded by you: every analysis of this "
        "portfolio then finds them. Files recognised: {sources}. Before you download, choose the "
        "first date on the page. A newer file is added to the older ones, which are kept."
    ),
    "prices.fund": "Fund",
    "prices.source": "Source",
    "prices.currency": "Currency",
    "prices.first": "From",
    "prices.last": "To",
    "prices.days": "Days",
    "prices.paid": "Against your trades",
    "prices.choose": "Choose or add a file…",
    "prices.pick": "Price file of {fund}",
    "prices.chosen": "File recognised. Look at the dates, then save.",
    "prices.added": "File added to the older ones: they agree on the days they share. Now save.",
    "prices.kept": "New analyses will not use these prices any more. The files stay in the folder.",
    "prices.named": "In the file: {name}.",
    "prices.named_files": "In the newest of its {files} files: {name}.",
    "prices.none": (
        "You held this fund from {day}, and it has no prices: without a file the portfolio "
        "cannot be valued."
    ),
    "prices.late": (
        "These prices start after {day}, when you already held the fund. Download the file "
        "again and choose an earlier first date."
    ),
    "prices.old": (
        "On {day} you hold this fund and its last price is more than {days} days old. Download "
        "a newer file and add it."
    ),
    "prices.gap": (
        "There is a hole of more than {gap} days: on {day} you held this fund and its latest price "
        "is more than {days} days old. Look at the file, or add another one."
    ),
    "prices.flow": (
        "On {day} you paid money in or took it out, and this fund's latest price is more than "
        "{days} days old: the value of that day is needed and is not known."
    ),
    "prices.left_out": (
        "Days without a price from the last {days} days: {count}. The portfolio is not valued "
        "then: its total return does not change."
    ),
    "prices.ended": (
        "Every price file ends before your first transaction, {day}: add a newer one, with that "
        "day or a later one."
    ),
    "prices.far": (
        "On {day} the price of your trade is {gap} away from the file's. It may be another "
        "fund's file, or a price adjusted for a split or for dividends."
    ),
    "prices.months": (
        "Whole months of returns in a row: {months}. The question on what today's funds "
        "depend on needs {needed}: choose an earlier first date on the page, or add an older file."
    ),
    "prices.enough": "Whole months of returns in a row: {months}. Enough for every question.",
    "prices.short": "The prices do not cover the days you held: {funds}. Look at the Prices tab.",
    "prices.error_unknown": (
        "This is not a price file I can read (I know: {sources}). Nothing was changed. "
        "Details: {error}"
    ),
    "prices.error_isin": ("This is another fund's file: {name}, {stated}. Nothing was changed."),
    "prices.error_currency": (
        "This file is in {has}, and you bought the fund in {need}. Use a file in {need}: for a "
        "fund bought in Milan, Euronext's."
    ),
    "prices.error_source": (
        "This fund has files from {old}, and this one is from {new}: two sources are never "
        "joined. To change source, remove the fund's prices first (Remove selected row)."
    ),
    "prices.error_known": "This file is already there.",
    "prices.error_apart": (
        "This file goes from {new_first} to {new_last}, the ones you have from {old_first} to "
        "{old_last}: they share no day. Download one that overlaps them."
    ),
    "prices.error_differs": (
        "On {day} the files you have say {old} and this one says {new}: they cannot be joined. "
        "After a split, or with adjusted prices, remove the fund's prices and start from the "
        "new file."
    ),
    "prices.problem_missing": (
        "a price file of {isin} is no longer in the folder: remove its prices and choose it again."
    ),
    "prices.problem_changed": (
        "a price file of {isin} in the folder has changed since you chose it: remove its prices "
        "and choose it again."
    ),
    "prices.problem_layout": "this version does not read the price file of {isin}: choose another.",
    "prices.problem_no_fund": "{isin} has prices but is not among the instruments.",
    "portfolio.holdings": "What the funds hold",
    "holdings.hint": (
        "For each fund, the file with its holdings, downloaded by you from the issuer's website. "
        "Files recognised: {issuers}. A new report then shows countries, sectors, currencies and "
        "largest companies. The file is copied, unchanged, when you save."
    ),
    "holdings.fund": "Fund",
    "holdings.issuer": "File from",
    "holdings.date": "Holdings as of",
    "holdings.count": "Holdings",
    "holdings.total": "Total weight",
    "holdings.none": "no file",
    "holdings.choose": "Choose file…",
    "holdings.pick": "Holdings file of {fund}",
    "holdings.pick_index": "Holdings of the index of {fund} (a physical fund's file)",
    "holdings.pick_fund": "Choose a fund in the list first.",
    "holdings.empty": "Add a fund first, in the Instruments tab.",
    "holdings.chosen": (
        "File recognised. Look at the largest holdings: the file may not name its fund, so only "
        "you can tell whether it is the right one. Then save."
    ),
    "holdings.largest": "Largest: {holdings}.",
    "holdings.swap": (
        "This fund follows its index with swaps: its own file lists collateral, not what you are "
        "exposed to. Choose the file of a physical fund on the same index."
    ),
    "holdings.swap_index": (
        "This fund follows its index with swaps: the report uses the index's holdings, from this "
        "file."
    ),
    "holdings.unlisted": "{isin} is not among the instruments. Remove this row or add the fund.",
    "holdings.kept": "The report will not use this file any more. It stays in {path}",
    "holdings.not_recognised": (
        "This is not a holdings file I can read (I know: {issuers}). Nothing was changed. "
        "Details: {error}"
    ),
    "holdings.problem_missing": "The file of {isin} is no longer in the folder: choose it again.",
    "holdings.problem_changed": (
        "The file of {isin} in the folder has changed since you chose it: choose it again."
    ),
    "holdings.problem_layout": "This version does not read the file of {isin}: choose another.",
    "holdings.problem_swap": (
        "{isin} follows its index with swaps: choose the file of a physical fund on the same index."
    ),
    "holdings.problem_no_fund": "{isin} has a file but is not among the instruments.",
    "portfolio.add_row": "Add transaction…",
    "portfolio.edit_hint": "Double-click a row to change it.",
    "portfolio.new_fund": "New fund",
    "portfolio.kind": "Kind of the new transaction:",
    "portfolio.add_instrument": "Add fund…",
    "portfolio.remove": "Remove selected row",
    "portfolio.start": "Starting position…",
    "portfolio.start_date": "Start date (YYYY-MM-DD):",
    "portfolio.start_added": (
        "Added a transfer in per instrument and a deposit on {day}. Fill in the units, the "
        "market price on that day, your original cost per unit and the cash."
    ),
    "portfolio.save": "Validate and save",
    "portfolio.saved": "Valid and saved: {transactions} transactions, {instruments} instruments.",
    "portfolio.problem": "{table}, row {row}: {error}",
    "portfolio.problem_no_row": "{table}: {error}",
    "portfolio.create_report": "Create report config",
    "portfolio.report_name": "File name for the report config (without .toml):",
    "portfolio.report_created": (
        "{name} created with this portfolio's files. Fill in the price file, its mapping, the "
        "checks and the parameters, then Validate and Run."
    ),
    "portfolio.report_ready": (
        "{name} created with this portfolio's files and prices. The thresholds of the checks are "
        "the example's, not advice: look at them. Fill in the other settings, then Validate and "
        "Run."
    ),
    "portfolio.explain": "Explain the results",
    "portfolio.explain.tip": "What this portfolio depends on, why it did better or worse than its "
    "benchmark, and whether that may be luck.",
    "portfolio.explain_name": "File name for the new analysis (without .toml):",
    "portfolio.explain_created": "{name} created with this portfolio's files and the stored data. "
    "Add the price file and its mapping, then Validate and Run.",
    "portfolio.explain_ready": "{name} created with this portfolio's files, its prices and the "
    "stored data. Press Run.",
    "portfolio.explain_no_benchmark": "It asks only what the portfolio depends on: the other "
    "questions need a benchmark (Benchmark tab).",
    "portfolio.explain_no_blocks": "It does not ask why it did better or worse: that needs the "
    "funds said in blocks (Building blocks tab).",
    "portfolio.explain_missing": "This analysis needs data this working folder does not have: "
    "{datasets}. Get them on the Data page, then try again.",
    "portfolio.unsaved": "Portfolio {name} has unsaved changes. Validate and save them?",
    "portfolio.no_selection": "No portfolio is selected.",
    "portfolio.bad_file": "Cannot read {name}: {error}",
    "portfolio.no_transactions": "there are no transactions",
    "portfolio.no_instruments": "Add the instruments first.",
    "portfolio.unknown_isin": "ISIN {isin} is not in the instruments table",
    "portfolio.duplicate_isin": "ISIN {isin} is listed twice",
    "portfolio.bad_date": "{text} is not a date such as 2026-01-02.",
    "portfolio.save_first": "Validate and save the portfolio first.",
    "portfolio.library": "{error}",
    "data.import": "Import a downloaded file…",
    "data.dataset": "Dataset name for this file (for example prices-world):",
    "data.imported": "{name} imported as {dataset}, unchanged, with its provenance.",
    "screen.form": "Form",
    "screen.toml": "TOML",
    "chart.zoom": "Zoom",
    "chart.pan": "Pan",
    "chart.home": "Whole chart",
    "chart.save": "Save image…",
    "chart.copy": "Copy data",
    "chart.page": "Shown:",
    "screen.start_from": "Start from:",
    "screen.empty_template": "an empty template (every value to fill in)",
    "guided.none": "This analysis is set in the Advanced tab.",
    "guided.examples": "Values marked {mark} are the example's: check them before you run.",
    "guided.example_mark": "example",
    "guided.weight": "Weight (%)",
    "guided.cell_off": "{total} (not 100 %)",
    "guided.new_candidate": "Name of a new portfolio",
    "guided.add_candidate": "Add portfolio",
    "guided.remove_candidate": "Remove portfolio",
    "guided.total": "Total",
    "guided.sum": "Total: {total}",
    "guided.sum_off": "Total: {total}, not 100 %",
    "guided.chosen": "Chosen ({count}): {names}",
    "guided.data_found": "Data: {count} files from this working folder, the newest of each.",
    "guided.data_none": "This analysis reads no data files.",
    "guided.data_missing": (
        "Missing in this working folder: {datasets}. Import them on the Data screen, or download "
        "them with qrlab fetch."
    ),
    "guided.data_problem": "The data cannot be told yet: {problem}",
    "guided.use_data": "Use this working folder's data",
    "screen.comments": ("Saving from the form writes {name} without its comments. Save anyway?"),
    "form.kind": "Kind: {kind}",
    "form.add": "Add",
    "form.flows_in": "Paid in: {total} in {count} {unit}",
    "form.flows_out": "taken out: {total} in {count} {unit}",
    "form.flows_as_typed": "(the amounts as typed: in today's money when indexed).",
    "form.flow_unit.months": "months",
    "form.flow_unit.years": "years",
    "form.flow_unit.periods": "periods",
    "form.add_option": "Add an option (a copy of the last one)",
    "form.blank_model": "The model's",
    "form.blank_expiry": "Only at expiry",
    "options.shape": "Start from a ready strategy…",
    "options.width": "Distance",
    "options.width_tip": "How far each strike is from today's price.",
    "options.days": "Days",
    "options.days_tip": "Days to the expiry.",
    "options.far": "Later days",
    "options.far_tip": "Days to the expiry of the later option.",
    "options.many": "How many",
    "options.many_tip": "How many of the strategy.",
    "options.apply": "Put it in",
    "options.reverse": "Swap bought and sold",
    "options.reverse_tip": "Buy what you sold and sell what you bought.",
    "options.bad_shape": (
        "Check the numbers: the distance must be above 0 % and not bring a strike to zero, and "
        "the later days must be more than the days."
    ),
    "options.view.profit": "Result",
    "options.view.delta": "Delta",
    "options.view.gamma": "Gamma",
    "options.view.vega_per_point": "Vega",
    "options.view.theta_per_day": "Theta",
    "options.view.volatility": "What if: volatility",
    "options.view.time": "What if: days",
    "options.compute": "Work it out",
    "options.press": "This method takes a few seconds: press the button to draw it.",
    "options.working": "Working it out…",
    "options.incomplete": "The chart follows you as soon as the settings are complete.",
    "options.price_today": "price {price}",
    "options.at_price": "At {price}",
    "options.no_limit": "no limit",
    "options.none": "none",
    "options.after_fees": "after fees: {value}",
    "options.strategy": "The strategy",
    "options.line.profit_at_horizon": "At the first expiry",
    "options.line.net_profit_at_horizon": "After fees",
    "options.line.profit_today": "Today",
    "options.pay": "You pay today",
    "options.receive": "You receive today",
    "options.best": "Best result",
    "options.worst": "Worst result",
    "options.break_even": "Break-even",
    "form.remove": "Remove",
    "form.choose": "Choose…",
    "form.new_key": "New key",
    "form.size": "Size",
    "form.required": "Required.",
    "form.optional": "Optional: leave it blank (or unticked) to switch it off.",
    "form.range": "Range: {range}.",
    "form.also": "Also accepted: {texts}.",
    "form.no_schema": "The kind {kind} has no schema: edit it in the TOML tab.",
    "form.bad_toml": "The form needs valid TOML: {error}",
    "form.unknown_kind": "The form needs a known [experiment] kind, not {kind!r}.",
    "form.unreadable": "The form cannot show this config, so it stays in the TOML tab: {problem}",
    "form.empty_key": "Type the new key first.",
    "form.duplicate_key": "The key {name} is already there.",
    "form.help.experiment": "What the analysis is and why it is run.",
    "form.help.name": "The analysis's name, also in its record.",
    "form.help.hypothesis": "The question, stated before running.",
    "form.help.seed": "The random seed (an integer >= 0): the same seed gives the same results.",
    "form.help.inputs": "The input files, relative to this config's folder.",
    "form.help.parameters": "The analysis's parameters.",
    "form.help.output": "Where the outputs are written.",
    "form.help.directory": "The output folder, relative to this config's folder.",
    "form.help.cell": "One cell of the matrix.",
    "form.yes": "Yes",
    "form.no": "No",
    "form.less": "One less",
    "form.more": "One more",
    "form.calendar": "Open the calendar",
    "form.date_hint": "yyyy-mm-dd",
    "form.not_set": "(not set)",
    "form.search": "Search a setting…",
    "form.changed_only": "Changed only",
    "form.undo": "Undo the last change (Ctrl+Z)",
    "form.open_all": "Open all",
    "form.close_all": "Close all",
    "form.found": "{count} found",
    "form.go": "Show me where",
    "form.will_run": "What will be computed",
    "form.check": "Check",
    "form.about": "This setting",
    "form.about_empty": "Click a setting to read what it does.",
    "form.key": "In the file: {path}",
    "form.reset": "Back to the example's value",
    "form.changed": "{count} changed",
    "form.ready": "The settings are complete.",
    "form.not_ready": "Something is missing or wrong:",
    "form.example_left": (
        "{count} settings still have the example's value: check them before you run."
    ),
    "form.fit_matrix": "Make it {count} by {count}",
    "form.no_files": (
        "The files are chosen from this working folder's data when you pick the building blocks."
    ),
    "form.more_files": "Show the {count} other files it can read",
    "form.fewer_files": "Hide the files not used",
    "form.path": "Path",
    "form.file_none": "No file chosen",
    "form.file_missing": "{name}: not found",
    "form.file_stored": "Downloaded on {day}",
    "form.file_returns": "{name}: {count} assets, from {first} to {last}",
    "form.pick_block": "Choose a building block…",
    "form.pick_class": "Choose an asset class…",
    "form.new_name": "New name",
    "form.new_isin": "ISIN",
    "form.new_currency": "Currency (EUR, USD…)",
    "form.new_year": "Year or number",
    "form.problem.missing": "still to fill in: {names}",
    "form.problem.integer": "write a whole number",
    "form.problem.number": "write a number",
    "form.problem.choose": "choose one of the options",
    "form.problem.date": "write a date, as 2026-12-31",
    "form.problem.text": "write something here",
    "form.problem.empty": "add at least one",
    "form.problem.range": "it must be {range}",
    "form.problem.matrix": "every cell needs a number",
    "preset.tip": "Presets: settings saved under a name",
    "preset.save": "Save these settings as a preset…",
    "preset.use": "Use: {name}",
    "preset.none": "No preset saved yet",
    "preset.ask": "Name of the preset",
    "preset.replace": "There is already a preset called {name}. Replace it?",
    "preset.saved": "Saved as the preset {name}.",
    "preset.unreadable": "The preset {name} cannot be used: {problem}",
    "unit.basis points": "basis points",
    "unit.currency units": "currency units",
    "unit.days": "days",
    "unit.fraction": "fraction",
    "unit.months": "months",
    "unit.periods": "periods",
    "unit.volatility points": "volatility points",
    "unit.years": "years",
}

_IT = {
    "app.title": "Quant Research Lab",
    "app.title_workspace": "Quant Research Lab — {name}",
    "app.disclaimer": (
        "Analisi a scopo di ricerca, non consulenza finanziaria. Ogni numero viene dalla "
        "libreria qrlab, con gli stessi calcoli della riga di comando."
    ),
    "language.en": "English",
    "language.it": "Italiano",
    "nav.home": "Home",
    "nav.portfolios": "I miei fondi",
    "nav.portfolio": "Report",
    "nav.risk": "Rischio e scenari",
    "nav.projections": "Proiezioni",
    "nav.optimiser": "Ottimizzatore",
    "nav.options": "Opzioni",
    "nav.premia": "Premi dei fattori",
    "nav.assets": "Classi di attivo",
    "nav.economy": "Economia",
    "nav.lab": "Il passato",
    "nav.future": "Il futuro",
    "nav.check": "Affidabilità dei modelli",
    "nav.shocks": "E se…",
    "nav.construction": "Costruzione",
    "nav.explain": "Spiega i risultati",
    "nav.backtests": "Backtest e studi",
    "nav.data": "Dati",
    "nav.activity": "Attività",
    "nav.settings": "Impostazioni",
    "nav.section.mine": "I miei fondi",
    "nav.section.try": "Prova e confronta",
    "nav.section.time": "Passato, futuro, crisi",
    "nav.section.build": "Costruisci e ricerca",
    "nav.home.question": "I tuoi portafogli a colpo d'occhio, e cosa fare adesso.",
    "nav.portfolios.question": "Descrivi cosa possiedi: i tuoi fondi e i tuoi movimenti.",
    "nav.portfolio.question": "Come va il mio portafoglio? Rendimenti, costi, composizione.",
    "nav.risk.question": "Quanto potrei perdere, e cosa gli farebbe una crisi?",
    "nav.projections.question": "Dove può portarmi un piano di risparmio, con ipotesi dichiarate?",
    "nav.assets.question": "Come si è comportata ogni classe di attivo nella storia?",
    "nav.lab.question": "Come sarebbe andata un'allocazione in passato, crisi comprese?",
    "nav.future.question": "Arrivo al mio obiettivo? I candidati sugli stessi futuri simulati.",
    "nav.check.question": "Le bande delle simulazioni hanno retto, in passato?",
    "nav.shocks.question": "E se le azioni cadono del 30 % o i tassi salgono di 2 punti?",
    "nav.construction.question": "Da dove viene il rischio, e come si potrebbe costruire?",
    "nav.optimiser.question": "Pesi di portafoglio da un metodo di costruzione, in campione.",
    "nav.options.question": "Quanto vale un'opzione, e come si muove il suo valore?",
    "nav.premia.question": "Quanto hanno pagato valore, dimensione o momentum, e dove?",
    "nav.economy.question": "Case, debiti, materie prime, tensione: com'erano nelle crisi?",
    "nav.explain.question": "Da cosa dipende un portafoglio, perché è andato meglio, è fortuna?",
    "nav.backtests.question": "Strategie provate sulla storia, e gli studi riprodotti.",
    "nav.data.question": "I file di dati di questa cartella: fonte, data e condizioni d'uso.",
    "nav.activity.question": "Le analisi in corso ora, e tutte quelle eseguite finora.",
    "nav.settings.question": "Come si presenta il programma e da dove partono le nuove analisi.",
    "status.idle": "Nessuna analisi in corso.",
    "status.waiting": "{count} analisi in attesa.",
    "status.running": "In corso: {name} ({seconds} s); {count} in attesa.",
    "home.examples": "Guarda gli esempi (numeri inventati)",
    "home.examples_where": "Dove creare la cartella degli esempi?",
    "home.examples_folder": "Quant Research Lab - esempi",
    "home.examples_made": "Gli esempi sono in {path}. Ogni numero al loro interno è sintetico.",
    "home.examples_missing": "Questa installazione non contiene gli esempi.",
    "error.examples": "Non è stato possibile creare gli esempi in {folder}: {message}",
    "home.run_examples": "Esegui gli esempi",
    "home.queued": "{count} esempi in coda: i risultati compariranno in Attività.",
    "home.data_none": (
        "Ancora nessun dato per i mattoni in questa cartella: importalo nella pagina Dati."
    ),
    "home.data_state": (
        "{count} serie di dati per i mattoni, aggiornate da {newest} a {oldest} giorni fa."
    ),
    "home.data_broken": (
        "Il collegamento ai dati è rotto: punta a {target}, che non esiste più. I file non "
        "sono persi; ricollega la cartella dei dati, o apri la cartella di lavoro giusta."
    ),
    "home.open": "Apri una cartella che ho già…",
    "screen.empty": "Ancora nessuna configurazione per questa analisi: crea la prima con "
    "Nuova analisi…",
    "history.empty": "Ancora nessuna analisi eseguita: eseguine una dalla sua schermata, o gli "
    "esempi dalla Home.",
    "data.empty": "Ancora nessun file di dati: importane uno scaricato, o apri gli esempi dalla "
    "Home.",
    "home.create": "Crea la mia cartella…",
    "home.none": "Nessuna cartella di lavoro aperta.",
    "home.missing": "{path} (non trovato)",
    "screen.of_project": "Fa parte del progetto «{name}»: le impostazioni si cambiano lì.",
    "screen.open_project": "Apri il progetto",
    "screen.own": "Le mie analisi",
    "history.show": "Vai alla sua pagina",
    "screen.groups": "Progetto",
    "screen.configs": "Scegli un'analisi",
    "screen.results_tab": "Risultati",
    "screen.settings_tab": "Impostazioni",
    "screen.explore_tab": "Esplora",
    "explore.intro": (
        "Scegli una strategia e muovi i suoi dati: i grafici seguono. Nulla viene salvato "
        "finché non la tieni come analisi."
    ),
    "explore.strategy": "Strategia",
    "explore.sell": "Vendila",
    "explore.strike": "Strike {number}",
    "explore.spot": "Spot",
    "explore.volatility": "Volatilità annua (%)",
    "explore.rate": "Tasso annuo (%)",
    "explore.dividend": "Rendimento da dividendi annuo (%)",
    "explore.days": "Giorni alla scadenza",
    "explore.greek": "Greca disegnata",
    "explore.measure": "Misura",
    "explore.value": "Valore",
    "explore.drawing": "Disegno in corso…",
    "explore.keep": "Tieni come analisi",
    "explore.keep_name": "Nome dell'analisi",
    "explore.problem": "{message}",
    "explore.kept": "Tenuta come {name}: avviala qui per registrarla.",
    "explore.face_value": (
        "Valori di Black-Scholes sui dati che hai scelto, non quotazioni. Il profitto a "
        "scadenza è a valore facciale: il valore a scadenza meno il costo di oggi, non "
        "capitalizzato al tasso, senza i dividendi del sottostante. Analisi, non consulenza "
        "sugli investimenti."
    ),
    "screen.new": "Nuova analisi…",
    "screen.duplicate": "Duplica",
    "screen.refresh": "Aggiorna",
    "screen.save": "Salva",
    "screen.validate": "Valida",
    "screen.run": "Esegui",
    "screen.open_report": "Apri report",
    "screen.open_folder": "Apri cartella",
    "screen.no_workspace": "Apri prima una cartella di lavoro (Home).",
    "screen.new_name": "Nome del file della nuova configurazione (senza .toml):",
    "screen.kind": "Tipo della nuova configurazione:",
    "screen.overwrite": (
        "{name} ha già i risultati di un'esecuzione precedente. Vuoi sostituirli?"
    ),
    "screen.unsaved": "{name} ha modifiche non salvate. Vuoi salvarle?",
    "screen.running": "In esecuzione… {seconds} s",
    "screen.done": "Esecuzione terminata: {status}.",
    "screen.failed": "Non riuscita: {error}",
    "screen.valid": "Valida: {name} ({kind}).",
    "screen.invalid": "Non valida: {error}",
    "screen.cancel": "Annulla",
    "screen.waiting": "In attesa: numero {position} in coda.",
    "results.scalars": "Valori",
    "results.figures": "Grafici",
    "results.table": "Tabella",
    "results.full_notice": "Testo completo dell'avviso (in inglese, come registrato)",
    "results.details": "Dettagli: tutte le tabelle, l'avviso completo e i file",
    "results.answer": "Il risultato in una frase",
    "data.download_section": "Scarica dai siti ufficiali",
    "data.download_hint": "Queste fonti permettono a qrlab di scaricare i loro dati per la ricerca "
    "personale; ogni file è conservato con la sua provenienza e la data.",
    "data.download_missing": "Scarica ciò che manca alle analisi ({count})",
    "data.download_refresh": "Aggiorna i dati scaricati ({count})",
    "data.no_source": "La pagina Economia mostra i prezzi di case e materie prime. Per quanto "
    "avrebbe reso un fondo che li contiene, e per le obbligazioni ad alto rendimento e dei Paesi "
    "emergenti, non c'è una fonte gratuita da scaricare. Il file dei prezzi di un fondo che li "
    "contiene colma il vuoto: salvalo dal sito del fondo e aggiungilo in Il passato, sotto Le "
    "mie serie.",
    "data.by_hand": "Da scaricare a mano e importare sulla schermata Dati: {datasets}.",
    "download.started": "Scarico {count} dataset\N{HORIZONTAL ELLIPSIS}",
    "download.one_ok": "{name}: scaricato.",
    "download.one_failed": "{name}: non scaricato: {error}",
    "download.done": "Scaricati {ok} dataset su {count}.",
    "lab.download_missing": "Scarica i dati mancanti ({count})",
    "lab.new": "Nuovo progetto…",
    "lab.example": "Apri l'esempio",
    "lab.empty": "Ancora nessun progetto: creane uno con Nuovo progetto, o apri l'esempio.",
    "lab.projects": "Progetti",
    "lab.real": "In termini reali (al netto dell'inflazione)",
    "lab.blocks": "Mattoni",
    "lab.currency": "Valuta:",
    "lab.add_candidate": "Aggiungi candidato…",
    "lab.add_portfolio": "Aggiungi il mio portafoglio…",
    "lab.portfolio_runs": "Quale report di portafoglio (con i mattoni)?",
    "lab.no_portfolio_runs": (
        "Ancora nessun report di portafoglio con i mattoni: mappa i fondi nella schermata "
        "I miei fondi (scheda Mattoni), crea il report ed eseguilo."
    ),
    "lab.portfolio_on": "il tuo portafoglio al {date}",
    "lab.from_portfolio": (
        "I pesi di {name} vengono da un report di portafoglio e qui non si modificano: aggiungi "
        "di nuovo il portafoglio per una data nuova."
    ),
    "lab.portfolio_blocks": (
        "{name} contiene {block}: un portafoglio da un report tiene i suoi mattoni; rimuovilo "
        "prima."
    ),
    "lab.remove_candidate": "Rimuovi candidato…",
    "lab.weights_hint": "I pesi di ogni candidato in %, una colonna per candidato; ogni colonna "
    "somma a 100 %.",
    "lab.analysis.history": "Il passato: come sarebbe andato ogni candidato, dopo costi e tasse",
    "lab.analysis.future": "Il futuro: se ognuno raggiunge l'obiettivo, sugli stessi futuri "
    "simulati",
    "lab.analysis.check": "Affidabilità dei modelli: le loro bande verificate fuori campione",
    "lab.analysis.shocks": "E se…: shock dichiarati applicati a ogni candidato",
    "lab.analysis.construction": "Costruzione: come ogni candidato distribuisce il rischio",
    "lab.portfolio": "Portafoglio",
    "lab.candidates": "Candidati",
    "lab.analyses": "Analisi",
    "lab.check": "Controlla",
    "lab.run_all": "Esegui tutto",
    "lab.brief_tab": "In breve",
    "lab.compare_tab": "Tutte le analisi",
    "lab.project_tab": "Il progetto",
    "lab.new_name": "Nome del progetto (lettere, cifre, - e _):",
    "lab.candidate_name": "Nome del nuovo candidato (lettere, cifre, - e _):",
    "lab.remove_which": "Quale candidato rimuovere?",
    "lab.total": "Totale",
    "lab.checked": "Il progetto è valido: {count} analisi da eseguire.",
    "lab.queued": "{count} analisi in coda: il confronto appare quando finiscono.",
    "lab.unreadable": "Impossibile leggere {name}: {message}.",
    "lab.import_failed": "Impossibile copiare {path}: {message}.",
    "lab.name_taken": "lab/ contiene già un {name}.qrlab diverso.",
    "lab.import_rename": "lab/ contiene già un {name}.qrlab diverso. Nome della copia:",
    "lab.imported": "{source} copiato in lab/ come {name}.qrlab.",
    "start.opening": "Apertura in corso…",
    "start.no_answer": (
        "Quant Research Lab è già aperto ma non risponde. Aspetta un momento e riprova, "
        "oppure chiudilo da Gestione attività."
    ),
    "start.cannot_open": "Impossibile aprire {path}: {message}",
    "start.outside": (
        "{name} non è nella cartella lab di una cartella di lavoro. Si apre dopo averlo copiato "
        "in una di queste; il file resta dov'è."
    ),
    "start.copy_here": "Copialo in {folder}",
    "start.choose": "Scegli una cartella di lavoro…",
    "start.choose_title": "Cartella di lavoro in cui copiare il progetto",
    "lab.compare_none": "Nessun confronto ancora: controlla il progetto ed eseguilo.",
    "lab.compare_note": "Ogni numero è copiato dall'analisi che lo ha scritto, con la sua "
    "etichetta; la tabella completa è in Dettagli.",
    "lab.columns": "Candidato|Analisi|Misura|Riga|Valore|Etichetta|Stato|Esecuzione|File",
    "lab.status.stale": "Il progetto è cambiato dopo questa esecuzione: eseguilo di nuovo.",
    "lab.status.newer_data": (
        "Dopo questa esecuzione sono arrivati dati più recenti: eseguila di nuovo per usarli."
    ),
    "lab.status.not_run": "Non ancora eseguita.",
    "lab.status.failed": "Questa esecuzione non è riuscita.",
    "lab.too_many": "Al massimo {count} candidati.",
    "lab.not_chosen": "L'analisi {analysis} non è scelta.",
    "lab.problem": "{message}",
    "lab.no_selection": "Nessun progetto selezionato.",
    "lab.bad_text": "Il progetto non è un TOML che la schermata sa modificare: correggilo nella "
    "scheda TOML.",
    "lab.protection": "Protezione",
    "lab.protection_hint": "Sleeve protette: un mattone detenuto con put o un collar rinnovati, "
    "prezzati con una regola dichiarata, non con quotazioni. Un candidato detiene una sleeve come "
    "un mattone.",
    "lab.sleeve_columns": "Sleeve|Mattone|Strategia|Strike|Rinnovo|Volatilità",
    "lab.add_sleeve": "Aggiungi sleeve…",
    "lab.edit_sleeve": "Modifica sleeve…",
    "lab.remove_sleeve": "Rimuovi sleeve…",
    "lab.edit_which": "Quale sleeve modificare?",
    "lab.remove_sleeve_which": "Quale sleeve rimuovere?",
    "lab.too_many_sleeves": "Al massimo {count} sleeve protette.",
    "lab.sleeve_row": "{name} ({block} protetto)",
    "lab.sleeve_strikes": "put {put} %",
    "lab.sleeve_strikes_call": "put {put} %, call {call} %",
    "lab.sleeve_roll": "ogni {months} mesi",
    "lab.sleeve_scaled": "{ratio} volte quella del mattone, {window} mesi",
    "lab.sleeve_constant": "{value} %",
    "lab.status.not_applicable": "Non applicabile: {reason}.",
    "sleeve.title": "Sleeve protetta",
    "sleeve.name": "Nome (lettere, cifre, - e _):",
    "sleeve.block": "Mattone:",
    "sleeve.strategy": "Strategia:",
    "sleeve.strategy.put": "Put",
    "sleeve.strategy.collar": "Collar",
    "sleeve.strategy.zero_cost_collar": "Collar a costo zero",
    "sleeve.put_strike": "Strike della put, % del valore al rinnovo:",
    "sleeve.call_strike": "Strike della call, % del valore al rinnovo:",
    "sleeve.roll_every": "Rinnovo ogni (mesi, anche la scadenza delle opzioni):",
    "sleeve.rule": "Volatilità:",
    "sleeve.rule.scaled": "In scala: la volatilità del mattone per un rapporto",
    "sleeve.rule.constant": "Costante",
    "sleeve.ratio": "Rapporto:",
    "sleeve.window": "Finestra della volatilità passata (mesi, storia):",
    "sleeve.value": "Volatilità costante, % annua:",
    "sleeve.skew": "Skew:",
    "sleeve.spread_points": "Spread denaro-lettera, punti di volatilità:",
    "sleeve.rate": "Tasso:",
    "sleeve.rate.euro_cash": "Liquidità in euro (il mese appena chiuso)",
    "sleeve.rate.fixed": "Fisso",
    "sleeve.rate_value": "Tasso fisso, % annuo (continuo):",
    "help.button": "Aiuto (F1)",
    "help.title": "Aiuto: {screen}",
    "help.limits": "Cosa tenere a mente",
    "help.more": "Per approfondire (in inglese)",
    "help.no_pages": "Le pagine sui metodi non sono in questa installazione.",
    "help.back": "Indietro",
    "help.nav.home": "Si parte da qui: apri una cartella di lavoro o gli esempi, vedi i tuoi "
    "portafogli fianco a fianco e scegli cosa fare.",
    "help.nav.portfolios": "I tuoi portafogli: posizioni e movimenti importati dai file del tuo "
    "intermediario, conservati solo nella cartella dei dati di questa cartella di lavoro.",
    "help.nav.portfolio": "Il report di un portafoglio: rendimento ponderato per il tempo e per "
    "il denaro, tenuti separati, il valore, la scomposizione dei fondi e i controlli di salute.",
    "help.nav.risk": "Quanto potrebbe perdere un portafoglio: volatilità, value at risk ed "
    "expected shortfall con il loro backtest, e scenari dichiarati.",
    "help.nav.projections": "Dove potrebbero arrivare i risparmi: futuri simulati da ipotesi "
    "dichiarate, come un ventaglio di esiti, mai un numero solo.",
    "help.nav.assets": "Come sono andate le classi di attivo nel passato, costruite da dati "
    "pubblici: crescita, rendimenti e cadute.",
    "help.nav.lab": "Come sarebbe andata un'allocazione nel passato, dopo costi e tasse, crisi "
    "comprese.",
    "help.nav.future": "Se le allocazioni candidate raggiungono un obiettivo, sugli stessi futuri "
    "simulati.",
    "help.nav.check": "Quanto fidarsi dei modelli: le loro bande confrontate, fuori campione, con "
    "quello che è successo dopo.",
    "help.nav.shocks": "Cosa farebbe uno shock dichiarato a ogni candidato: ipotesi, non "
    "probabilità.",
    "help.nav.construction": "Come i candidati distribuiscono il rischio, e portafogli costruiti "
    "con vincoli.",
    "help.nav.economy": "Prezzi delle case, debiti, valute, materie prime e tensione finanziaria, "
    "Paese per Paese, e com'erano quando un tuo portafoglio ha iniziato le sue cadute peggiori. "
    "Descrive il passato: non prova nulla, e nessuna di queste è una cosa che si può comprare.",
    "help.nav.premia": "Quanto hanno pagato il mercato e 13 famiglie di azioni in 14 Paesi e "
    "regioni, con test corretti per quanti se ne provano; regressioni di "
    "Fama-MacBeth sui portafogli Ken French: il premio che "
    "ogni fattore rende, con gli errori di Fama-MacBeth e di Shanken affiancati, e quello che "
    "i fattori lasciano inspiegato; e il premio di una caratteristica ritardata, come la "
    "dimensione, tra portafogli che entrano ed escono.",
    "help.nav.options": "Valori di modello di opzioni e delle loro greche, ognuno "
    "controllato in un secondo modo nel run, superfici di volatilità con i controlli "
    "dell'arbitraggio e la volatilità locale, la copertura delta e un esploratore di "
    "strategie al variare dello spot: valori di modello, non quotazioni.",
    "help.nav.optimiser": "Ottimizzazione di portafoglio sui tuoi rendimenti: le cifre sono nel "
    "campione, quindi abbelliscono quello che verrà.",
    "help.nav.explain": "Portafogli a confronto con un riferimento: i fattori da cui dipendono, da "
    "dove viene la differenza di rendimento e se può essere fortuna.",
    "help.nav.backtests": "Backtest e studi: regole provate sul passato, al lordo e al netto, con "
    "tempi e costi dichiarati.",
    "help.nav.data": "I dati di questa cartella, da dove vengono e i loro termini d'uso; cosa "
    "serve ancora alle tue analisi.",
    "help.nav.activity": "Le esecuzioni di questa sessione e ogni esecuzione registrata del "
    "cartella di lavoro.",
    "help.nav.settings": "Lingua, cartelle recenti e informazioni sul programma.",
    "data.age_today": "oggi",
    "data.age_yesterday": "ieri",
    "data.age_days": "{days} giorni fa",
    "data.needs": "Cosa serve alle tue analisi",
    "data.needs_line": "{name}: non ancora in questa cartella: {datasets}.",
    "data.needs_none": "Ogni analisi qui ha i dati che le servono.",
    "data.details": "Dettagli tecnici: ogni file, la sua dimensione e lo SHA-256",
    "source.bundesbank": "Deutsche Bundesbank",
    "source.federal_reserve": "Federal Reserve Board",
    "source.bank_of_england": "Bank of England",
    "source.snb": "Banca nazionale svizzera",
    "source.ecb": "BCE",
    "source.jst": "Jord\N{LATIN SMALL LETTER A WITH GRAVE}-Schularick-Taylor",
    "source.ken_french": "Kenneth R. French",
    "source.osap": "Open Source Asset Pricing",
    "source.bank_of_canada": "Banca del Canada",
    "source.boj": "Banca del Giappone",
    "source.us_treasury": "Tesoro degli Stati Uniti",
    "source.bde": "Banca di Spagna",
    "source.bis": "Banca dei regolamenti internazionali",
    "source.bls": "Ufficio di statistica del lavoro USA",
    "source.cftc": "CFTC, posizioni sui future USA",
    "source.eiopa": "EIOPA, tassi privi di rischio degli assicuratori",
    "source.eurostat": "Eurostat",
    "source.mof_japan": "Ministero delle finanze del Giappone",
    "source.jkp": "Global Factor Data (Jensen, Kelly e Pedersen)",
    "source.nbb": "Banca nazionale del Belgio",
    "source.new_york_fed": "Federal Reserve di New York",
    "source.ons": "Ufficio nazionale di statistica britannico",
    "source.user": "importato a mano",
    "source.world_bank": "Banca Mondiale",
    "chart.accessible": "Grafico: {lines}",
    "screen.run_tip": "Esegui l'analisi selezionata (Ctrl+R)",
    "nav.shortcut": "Ctrl+{number}",
    "notify.done": "{name} è terminata.",
    "notify.failed": "{name} non è riuscita: aprila per vedere perché.",
    "screen.never_run": "mai eseguita",
    "runs.label": "Esecuzione:",
    "runs.latest": "Ultima · {time} · {status}",
    "runs.earlier": "{time} · {status}",
    "runs.viewing_earlier": "Questa è un'esecuzione precedente, del {time}. La prima "
    "dell'elenco è l'ultima.",
    "runs.compare": "Confronta…",
    "runs.need_two": "Finora c'è una sola esecuzione riuscita di questa analisi: eseguila di "
    "nuovo per confrontare.",
    "compare.title": "Confronta due esecuzioni",
    "compare.a": "A:",
    "compare.b": "B:",
    "compare.columns": "Numero|A|B|B \N{MINUS SIGN} A",
    "compare.note": "Le differenze B \N{MINUS SIGN} A sono calcolate qui; ogni altro numero è "
    "copiato dalle due esecuzioni.",
    "compare.changed": "Cosa è cambiato tra le due",
    "compare.parameter_columns": "Parametro|A|B",
    "compare.inputs": "Dati cambiati: {names}.",
    "compare.seed": "Seme: {a} → {b}.",
    "compare.code": "Codice cambiato: {names}.",
    "compare.same": "Tra le due non è cambiato nulla: stessi parametri, dati, seme e codice.",
    "compare.seed_only": "È cambiato solo il seme: le differenze sono rumore di simulazione.",
    "error.compare": "Queste esecuzioni non si possono confrontare: {message}",
    "results.export_pdf": "Esporta PDF…",
    "pdf.header": "Stampa del report di {folder}, esportata il {day}.",
    "pdf.saved": "PDF salvato: {path}",
    "pdf.failed": "Non è stato possibile scrivere il PDF: {error}",
    "pdf.missing": "Il file del report non c'è più: {path}",
    "results.chart": "Grafico",
    "results.lines": "Linee mostrate:",
    "results.scalar_columns": "Nome|Valore|Campione",
    "data.columns": (
        "Fonte|Dataset|Scaricato il|Età (giorni)|Più recente|Byte|SHA-256|Condizioni d'uso"
    ),
    "data.latest": "sì",
    "settings.language": "Lingua",
    "settings.recent": "Cartelle recenti",
    "settings.remove": "Rimuovi",
    "settings.clear": "Svuota",
    "settings.about": "Informazioni",
    "settings.version": "Quant Research Lab {version} — Python {python}, Qt {qt}",
    "settings.file": "Le impostazioni sono salvate in {path}.",
    "settings.look_note": "Per mostrare una modifica qui la finestra viene ridisegnata.",
    "settings.theme": "Tema",
    "settings.theme.system": "Come il sistema",
    "settings.theme.light": "Chiaro",
    "settings.theme.dark": "Scuro",
    "settings.text_points": "Dimensione del testo",
    "settings.points": "{points} punti",
    "settings.density": "Spazio attorno a pulsanti e caselle",
    "settings.density.compact": "Compatto",
    "settings.density.normal": "Normale",
    "settings.density.roomy": "Arioso",
    "settings.digits": "Cifre significative nelle tabelle",
    "settings.chart_colours": "Colori delle linee",
    "settings.chart_colours.safe": "Adatti al daltonismo",
    "settings.chart_colours.bright": "Vivaci",
    "settings.chart_colours.soft": "Tenui, anch'essi adatti al daltonismo",
    "settings.chart_height": "Altezza",
    "settings.chart_height.small": "Bassa",
    "settings.chart_height.normal": "Normale",
    "settings.chart_height.tall": "Alta",
    "settings.parallel_runs": "Esecuzioni contemporanee",
    "settings.report_folder": "Cartella dei report",
    "settings.report_none": "L'ultima cartella scelta",
    "settings.choose": "Scegli…",
    "settings.forget": "Dimentica",
    "settings.starting": "Valori di partenza delle nuove analisi",
    "settings.starting_note": (
        "Una nuova analisi copiata da un esempio prende questi valori dove l'esempio ha la "
        "stessa impostazione, e dice quali ha preso. Un valore non spuntato lascia quello "
        "dell'esempio."
    ),
    "settings.busy_look": (
        "La finestra non si può ridisegnare mentre ci sono esecuzioni in attesa o in corso. La "
        "modifica resta e si vedrà al prossimo avvio."
    ),
    "start.line": "Dalle impostazioni: {items}. «Torna al valore dell'esempio» li annulla.",
    "start.refused": (
        "I valori di partenza non vanno bene per questa analisi: {error}. Non è stato scritto "
        "nulla: cambiali nelle impostazioni, o togli la spunta."
    ),
    "start.wrong": "Questo valore di partenza è rifiutato: {error}.",
    "error.preference": "Impostazione o valore sconosciuto: {name} = {value}.",
    "settings.busy": (
        "Non si può cambiare lingua mentre ci sono esecuzioni in attesa o in corso. Annullale "
        "prima nella schermata Attività."
    ),
    "queue.leave": "Esecuzioni in attesa o in corso: {count}. Annullarle e continuare?",
    "queue.unreadable": "La configurazione non può entrare in coda: {error}",
    "queue.same_output": (
        "{other} è già in coda e scrive nella stessa cartella dei risultati. Attendi che finisca "
        "o annullala."
    ),
    "queue.cancelled_waiting": "Annullata prima di partire.",
    "queue.too_late": "È terminata prima che si potesse annullarla.",
    "queue.cancelled_kept": "Annullata; i risultati precedenti sono invariati.",
    "queue.cancelled_none": "Annullata; non c'erano risultati precedenti.",
    "queue.changed": "Non eseguita: la configurazione è cambiata dopo l'ingresso in coda.",
    "queue.not_started": "Non eseguita: il suo processo non è partito ({error}).",
    "queue.run_failed": "L'esecuzione non è riuscita: {error}",
    "queue.died": "Il processo dell'esecuzione si è chiuso inaspettatamente (codice {code}).",
    "queue.refused": "Rifiutata prima dell'esecuzione: {error}",
    "state.waiting": "in attesa",
    "state.running": "in corso",
    "state.done": "terminata",
    "state.failed": "non riuscita",
    "state.cancelled": "annullata",
    "tag.in_sample": "in campione",
    "tag.out_of_sample": "fuori campione",
    "tag.descriptive": "descrittivo",
    "status.success": "riuscita",
    "status.failure": "non riuscita",
    "error.no_record": "Nessun record.json in {folder}: l'esecuzione non è terminata.",
    "error.not_folder": "{folder} non è una cartella.",
    "error.workspace": "Impossibile usare {folder} come cartella di lavoro: {message}",
    "error.unknown_kinds": "Tipi sconosciuti: {kinds}.",
    "error.not_on_screen": "{kind} non è mostrato in questa schermata.",
    "error.no_selection": "Nessuna configurazione selezionata.",
    "error.bad_name": "{name} non è un nome di file valido.",
    "error.exists": "{name} esiste già.",
    "error.language": "Lingua non supportata: {code}.",
    "error.import": "Impossibile importare {name}: {message}",
    "portfolio.list": "Portafogli",
    "portfolio.new": "Nuovo portafoglio",
    "portfolio.new_name": "Nome del nuovo portafoglio (una cartella in portfolios/):",
    "portfolio.transactions": "Movimenti",
    "portfolio.instruments": "Fondi e titoli",
    "portfolio.blocks": "Mattoni",
    "portfolio.add_block": "Aggiungi riga di mattone",
    "portfolio.blocks_hint": (
        "Ogni fondo (il suo ISIN) e la liquidità di ogni valuta (EUR) detti in mattoni del Lab: "
        "una riga per mattone, e le quote di una posizione sommano a 1. Scrivi nelle celle. Il "
        "suggerimento viene dalla classe di attivo e dal benchmark del fondo e non è mai "
        "applicato; il report dice cosa ogni mattone non vede."
    ),
    "portfolio.benchmark": "Benchmark",
    "benchmark.hint": (
        "Con che cosa confrontare questo portafoglio: mattoni e i loro pesi. Sceglilo prima di "
        "guardare i risultati. I mattoni sono indici o modelli, non fondi, e non pagano costi. Un "
        "nuovo report lo riprende."
    ),
    "benchmark.name": "Nome",
    "benchmark.default_name": "Il mio benchmark",
    "benchmark.rebalancing": "Torna ai suoi pesi",
    "benchmark.yearly": "Ogni anno",
    "benchmark.quarterly": "Ogni trimestre",
    "benchmark.monthly": "Ogni mese",
    "benchmark.never": "Mai",
    "benchmark.block": "Mattone",
    "benchmark.weight": "Peso (%)",
    "benchmark.choose": "Scegli i mattoni…",
    "benchmark.empty": "Nessun benchmark: il report non confronterà il portafoglio con niente.",
    "portfolio.benchmark_missing": (
        "Al benchmark servono dati che questa cartella non ha: {datasets}. Scaricali nella pagina "
        "Dati, poi crea il report."
    ),
    "portfolio.prices": "Prezzi",
    "prices.hint": (
        "Per ogni fondo, il file con i suoi prezzi, scaricato da te: ogni analisi di questo "
        "portafoglio li trova da sola. File riconosciuti: {sources}. Prima di scaricare, scegli "
        "la prima data nella pagina. Un file più nuovo si aggiunge ai vecchi, che restano."
    ),
    "prices.fund": "Fondo",
    "prices.source": "Fonte",
    "prices.currency": "Valuta",
    "prices.first": "Dal",
    "prices.last": "Al",
    "prices.days": "Giorni",
    "prices.paid": "Rispetto ai tuoi scambi",
    "prices.choose": "Scegli o aggiungi un file…",
    "prices.pick": "File dei prezzi di {fund}",
    "prices.chosen": "File riconosciuto. Guarda le date, poi salva.",
    "prices.added": "File aggiunto ai vecchi: nei giorni in comune sono uguali. Ora salva.",
    "prices.kept": (
        "Le nuove analisi non useranno più questi prezzi. I file restano nella cartella."
    ),
    "prices.named": "Nel file: {name}.",
    "prices.named_files": "Nel più nuovo dei suoi {files} file: {name}.",
    "prices.none": (
        "Hai questo fondo dal {day} e non ha prezzi: senza un file il portafoglio non si può "
        "valutare."
    ),
    "prices.late": (
        "Questi prezzi iniziano dopo il {day}, quando avevi già il fondo. Scarica di nuovo il "
        "file scegliendo una prima data più lontana."
    ),
    "prices.old": (
        "Il {day} hai questo fondo e il suo ultimo prezzo è vecchio di più di {days} giorni. "
        "Scarica un file più nuovo e aggiungilo."
    ),
    "prices.gap": (
        "C'è un buco di più di {gap} giorni: il {day} avevi questo fondo e il suo ultimo prezzo "
        "era vecchio di più di {days} giorni. Controlla il file, o aggiungine un altro."
    ),
    "prices.flow": (
        "Il {day} hai versato o prelevato denaro, e l'ultimo prezzo di questo fondo era vecchio di "
        "più di {days} giorni: il valore di quel giorno serve e non si conosce."
    ),
    "prices.left_out": (
        "Giorni senza un prezzo degli ultimi {days} giorni: {count}. In quei giorni il portafoglio "
        "non è valutato: il rendimento totale non cambia."
    ),
    "prices.ended": (
        "Tutti i file dei prezzi finiscono prima del tuo primo movimento, il {day}: aggiungine "
        "uno più nuovo, con quel giorno o uno dopo."
    ),
    "prices.far": (
        "Il {day} il prezzo del tuo scambio è lontano {gap} da quello del file. Può essere il "
        "file di un altro fondo, o un prezzo corretto per un frazionamento o per i dividendi."
    ),
    "prices.months": (
        "Mesi interi di rendimenti di fila: {months}. «Da cosa dipendono i fondi di oggi» ne "
        "chiede {needed}: scegli una prima data più lontana nella pagina, o aggiungi un file più "
        "vecchio."
    ),
    "prices.enough": "Mesi interi di rendimenti di fila: {months}. Bastano per ogni domanda.",
    "prices.short": (
        "I prezzi non coprono i giorni in cui avevi: {funds}. Guarda la scheda Prezzi."
    ),
    "prices.error_unknown": (
        "Questo non è un file di prezzi che so leggere (conosco: {sources}). Non è cambiato "
        "niente. Dettagli: {error}"
    ),
    "prices.error_isin": (
        "Questo è il file di un altro fondo: {name}, {stated}. Non è cambiato niente."
    ),
    "prices.error_currency": (
        "Questo file è in {has} e tu hai comprato il fondo in {need}. Usa un file in {need}: per "
        "un fondo comprato a Milano, quello di Euronext."
    ),
    "prices.error_source": (
        "Questo fondo ha file di {old} e questo è di {new}: due fonti non si uniscono mai. Per "
        "cambiare fonte togli prima i prezzi del fondo (Rimuovi la riga selezionata)."
    ),
    "prices.error_known": "Questo file c'è già.",
    "prices.error_apart": (
        "Questo file va dal {new_first} al {new_last}, quelli che hai dal {old_first} al "
        "{old_last}: non hanno giorni in comune. Scaricane uno che si sovrapponga."
    ),
    "prices.error_differs": (
        "Il {day} i file che hai dicono {old} e questo dice {new}: non si possono unire. Dopo un "
        "frazionamento, o con prezzi corretti, togli i prezzi del fondo e riparti dal file nuovo."
    ),
    "prices.problem_missing": (
        "un file dei prezzi di {isin} non è più nella cartella: togli i suoi prezzi e sceglilo "
        "di nuovo."
    ),
    "prices.problem_changed": (
        "un file dei prezzi di {isin} nella cartella è cambiato da quando l'hai scelto: togli i "
        "suoi prezzi e sceglilo di nuovo."
    ),
    "prices.problem_layout": (
        "questa versione non legge il file dei prezzi di {isin}: scegline un altro."
    ),
    "prices.problem_no_fund": "{isin} ha dei prezzi ma non è tra i fondi.",
    "portfolio.holdings": "Cosa contengono i fondi",
    "holdings.hint": (
        "Per ogni fondo, il file con i titoli che contiene, scaricato da te dal sito "
        "dell'emittente. File riconosciuti: {issuers}. Un nuovo report mostra così paesi, "
        "settori, valute e società più grandi. Il file è copiato, senza modifiche, quando salvi."
    ),
    "holdings.fund": "Fondo",
    "holdings.issuer": "File di",
    "holdings.date": "Titoli al",
    "holdings.count": "Titoli",
    "holdings.total": "Peso totale",
    "holdings.none": "nessun file",
    "holdings.choose": "Scegli il file…",
    "holdings.pick": "File dei titoli di {fund}",
    "holdings.pick_index": "Titoli dell'indice di {fund} (il file di un fondo fisico)",
    "holdings.pick_fund": "Scegli prima un fondo nell'elenco.",
    "holdings.empty": "Aggiungi prima un fondo, nella scheda Fondi e titoli.",
    "holdings.chosen": (
        "File riconosciuto. Guarda i titoli più grandi: il file può non dire di quale fondo è, "
        "quindi solo tu puoi capire se è quello giusto. Poi salva."
    ),
    "holdings.largest": "I più grandi: {holdings}.",
    "holdings.swap": (
        "Questo fondo segue l'indice con gli swap: il suo file elenca le garanzie, non ciò a cui "
        "sei esposto. Scegli il file di un fondo fisico sullo stesso indice."
    ),
    "holdings.swap_index": (
        "Questo fondo segue l'indice con gli swap: il report usa i titoli dell'indice, da questo "
        "file."
    ),
    "holdings.unlisted": "{isin} non è tra i fondi. Rimuovi questa riga o aggiungi il fondo.",
    "holdings.kept": "Il report non userà più questo file. Resta in {path}",
    "holdings.not_recognised": (
        "Questo non è un file di titoli che so leggere (conosco: {issuers}). Non è cambiato "
        "niente. Dettagli: {error}"
    ),
    "holdings.problem_missing": "Il file di {isin} non è più nella cartella: sceglilo di nuovo.",
    "holdings.problem_changed": (
        "Il file di {isin} nella cartella è cambiato da quando l'hai scelto: sceglilo di nuovo."
    ),
    "holdings.problem_layout": "Questa versione non legge il file di {isin}: scegline un altro.",
    "holdings.problem_swap": (
        "{isin} segue l'indice con gli swap: scegli il file di un fondo fisico sullo stesso indice."
    ),
    "holdings.problem_no_fund": "{isin} ha un file ma non è tra i fondi.",
    "portfolio.add_row": "Aggiungi movimento…",
    "portfolio.edit_hint": "Fai doppio clic su una riga per modificarla.",
    "portfolio.new_fund": "Nuovo fondo",
    "portfolio.kind": "Tipo del nuovo movimento:",
    "portfolio.add_instrument": "Aggiungi fondo…",
    "portfolio.remove": "Rimuovi la riga selezionata",
    "portfolio.start": "Posizione di partenza…",
    "portfolio.start_date": "Data di partenza (AAAA-MM-GG):",
    "portfolio.start_added": (
        "Aggiunti un trasferimento in entrata per strumento e un versamento il {day}. Inserisci "
        "le quote, il prezzo di mercato di quel giorno, il tuo costo medio per quota e la "
        "liquidità."
    ),
    "portfolio.save": "Valida e salva",
    "portfolio.saved": "Valido e salvato: {transactions} transazioni, {instruments} strumenti.",
    "portfolio.problem": "{table}, riga {row}: {error}",
    "portfolio.problem_no_row": "{table}: {error}",
    "portfolio.create_report": "Crea la config del report",
    "portfolio.report_name": "Nome del file della config del report (senza .toml):",
    "portfolio.report_created": (
        "{name} creata con i file di questo portafoglio. Inserisci il file dei prezzi, il suo "
        "mapping, i controlli e i parametri, poi Valida ed Esegui."
    ),
    "portfolio.report_ready": (
        "{name} creata con i file e i prezzi di questo portafoglio. Le soglie dei controlli sono "
        "quelle dell'esempio, non un consiglio: guardale. Completa le altre impostazioni, poi "
        "Valida ed Esegui."
    ),
    "portfolio.explain": "Spiega i risultati",
    "portfolio.explain.tip": "Da cosa dipende questo portafoglio, perché è andato meglio o peggio "
    "del benchmark, e se può essere fortuna.",
    "portfolio.explain_name": "Nome del file della nuova analisi (senza .toml):",
    "portfolio.explain_created": "{name} creata con i file di questo portafoglio e i dati "
    "salvati. Aggiungi il file dei prezzi e il suo mapping, poi Valida ed Esegui.",
    "portfolio.explain_ready": "{name} creata con i file di questo portafoglio, i suoi prezzi e "
    "i dati salvati. Premi Esegui.",
    "portfolio.explain_no_benchmark": "Chiede solo da cosa dipende il portafoglio: le altre "
    "domande hanno bisogno di un benchmark (scheda Benchmark).",
    "portfolio.explain_no_blocks": "Non chiede perché è andato meglio o peggio: servono i fondi "
    "detti in mattoni (scheda Mattoni).",
    "portfolio.explain_missing": "A questa analisi servono dati che questa cartella non ha: "
    "{datasets}. Scaricali nella pagina Dati, poi riprova.",
    "portfolio.unsaved": "Il portafoglio {name} ha modifiche non salvate. Validarle e salvarle?",
    "portfolio.no_selection": "Nessun portafoglio selezionato.",
    "portfolio.bad_file": "Impossibile leggere {name}: {error}",
    "portfolio.no_transactions": "non ci sono transazioni",
    "portfolio.no_instruments": "Aggiungi prima gli strumenti.",
    "portfolio.unknown_isin": "l'ISIN {isin} non è nella tabella degli strumenti",
    "portfolio.duplicate_isin": "l'ISIN {isin} compare due volte",
    "portfolio.bad_date": "{text} non è una data come 2026-01-02.",
    "portfolio.save_first": "Prima valida e salva il portafoglio.",
    "portfolio.library": "{error}",
    "data.import": "Importa un file scaricato…",
    "data.dataset": "Nome del dataset per questo file (per esempio prezzi-world):",
    "data.imported": "{name} importato come {dataset}, senza modifiche, con la sua provenienza.",
    "screen.form": "Modulo",
    "screen.toml": "TOML",
    "chart.zoom": "Ingrandisci",
    "chart.pan": "Sposta",
    "chart.home": "Grafico intero",
    "chart.save": "Salva immagine…",
    "chart.copy": "Copia dati",
    "chart.page": "Mostra:",
    "screen.start_from": "Partire da:",
    "screen.empty_template": "un modello vuoto (ogni valore da scrivere)",
    "guided.none": "Questa analisi si imposta nella scheda Avanzate.",
    "guided.examples": (
        "I valori segnati {mark} sono quelli dell'esempio: controllali prima di eseguire."
    ),
    "guided.example_mark": "esempio",
    "guided.weight": "Peso (%)",
    "guided.cell_off": "{total} (non 100 %)",
    "guided.new_candidate": "Nome di un nuovo portafoglio",
    "guided.add_candidate": "Aggiungi portafoglio",
    "guided.remove_candidate": "Rimuovi portafoglio",
    "guided.total": "Totale",
    "guided.sum": "Totale: {total}",
    "guided.sum_off": "Totale: {total}, non 100 %",
    "guided.chosen": "Scelti ({count}): {names}",
    "guided.data_found": "Dati: {count} file di questa cartella, i più recenti di ognuno.",
    "guided.data_none": "Questa analisi non legge file di dati.",
    "guided.data_missing": (
        "Mancano in questa cartella: {datasets}. Importali nella schermata Dati, o scaricali "
        "con qrlab fetch."
    ),
    "guided.data_problem": "I dati non si possono ancora stabilire: {problem}",
    "guided.use_data": "Usa i dati di questa cartella",
    "screen.comments": (
        "Salvando dal modulo, {name} viene scritto senza i suoi commenti. Salvare comunque?"
    ),
    "form.kind": "Tipo: {kind}",
    "form.add": "Aggiungi",
    "form.flows_in": "Versati: {total} in {count} {unit}",
    "form.flows_out": "prelevati: {total} in {count} {unit}",
    "form.flows_as_typed": "(gli importi come scritti: in moneta di oggi se indicizzati).",
    "form.flow_unit.months": "mesi",
    "form.flow_unit.years": "anni",
    "form.flow_unit.periods": "periodi",
    "form.add_option": "Aggiungi un'opzione (copia dell'ultima)",
    "form.blank_model": "Del modello",
    "form.blank_expiry": "Solo a scadenza",
    "options.shape": "Parti da una strategia pronta…",
    "options.width": "Distanza",
    "options.width_tip": "Quanto ogni strike è lontano dal prezzo di oggi.",
    "options.days": "Giorni",
    "options.days_tip": "Giorni alla scadenza.",
    "options.far": "Giorni lontani",
    "options.far_tip": "Giorni alla scadenza dell'opzione più lontana.",
    "options.many": "Quante",
    "options.many_tip": "Quante volte la strategia.",
    "options.apply": "Usa questa",
    "options.reverse": "Scambia comprate e vendute",
    "options.reverse_tip": "Compra quello che vendevi e vendi quello che compravi.",
    "options.bad_shape": (
        "Controlla i numeri: la distanza deve essere sopra 0 % e non portare uno strike a zero, "
        "e i giorni lontani devono essere più dei giorni."
    ),
    "options.view.profit": "Risultato",
    "options.view.delta": "Delta",
    "options.view.gamma": "Gamma",
    "options.view.vega_per_point": "Vega",
    "options.view.theta_per_day": "Theta",
    "options.view.volatility": "E se: volatilità",
    "options.view.time": "E se: giorni",
    "options.compute": "Calcola",
    "options.press": "Questo metodo richiede qualche secondo: premi il pulsante per disegnarlo.",
    "options.working": "Sto calcolando…",
    "options.incomplete": "Il grafico ti segue appena le impostazioni sono complete.",
    "options.price_today": "prezzo {price}",
    "options.at_price": "A {price}",
    "options.no_limit": "senza limite",
    "options.none": "nessuno",
    "options.after_fees": "dopo le commissioni: {value}",
    "options.strategy": "La strategia",
    "options.line.profit_at_horizon": "Alla prima scadenza",
    "options.line.net_profit_at_horizon": "Dopo le commissioni",
    "options.line.profit_today": "Oggi",
    "options.pay": "Oggi paghi",
    "options.receive": "Oggi ricevi",
    "options.best": "Risultato migliore",
    "options.worst": "Risultato peggiore",
    "options.break_even": "Pareggio",
    "form.remove": "Rimuovi",
    "form.choose": "Scegli…",
    "form.new_key": "Nuova chiave",
    "form.size": "Dimensione",
    "form.required": "Obbligatorio.",
    "form.optional": "Facoltativo: lascialo vuoto (o non spuntato) per non usarlo.",
    "form.range": "Intervallo: {range}.",
    "form.also": "Accettato anche: {texts}.",
    "form.no_schema": "Il tipo {kind} non ha uno schema: modificalo nella scheda TOML.",
    "form.bad_toml": "Il modulo richiede un TOML valido: {error}",
    "form.unknown_kind": "Il modulo richiede un [experiment] kind noto, non {kind!r}.",
    "form.unreadable": (
        "Il modulo non può mostrare questa configurazione, che resta nella scheda TOML: {problem}"
    ),
    "form.empty_key": "Scrivi prima la nuova chiave.",
    "form.duplicate_key": "La chiave {name} c'è già.",
    "form.help.experiment": "Che cos'è l'analisi e perché la esegui.",
    "form.help.name": "Il nome dell'analisi, anche nella sua registrazione.",
    "form.help.hypothesis": "La domanda, posta prima dell'esecuzione.",
    "form.help.seed": "Il seme casuale (un intero >= 0): lo stesso seme dà gli stessi risultati.",
    "form.help.inputs": "I file di input, relativi alla cartella di questa configurazione.",
    "form.help.parameters": "I parametri dell'analisi.",
    "form.help.output": "Dove vengono scritti i risultati.",
    "form.help.directory": "La cartella dei risultati, relativa a quella di questa configurazione.",
    "form.help.cell": "Una cella della matrice.",
    "form.yes": "Sì",
    "form.no": "No",
    "form.less": "Uno in meno",
    "form.more": "Uno in più",
    "form.calendar": "Apri il calendario",
    "form.date_hint": "gg/mm/aaaa",
    "form.not_set": "(non impostato)",
    "form.search": "Cerca un'impostazione…",
    "form.changed_only": "Solo modificate",
    "form.undo": "Annulla l'ultima modifica (Ctrl+Z)",
    "form.open_all": "Apri tutto",
    "form.close_all": "Chiudi tutto",
    "form.found": "{count} trovate",
    "form.go": "Mostrami dove",
    "form.will_run": "Cosa verrà calcolato",
    "form.check": "Controllo",
    "form.about": "Questa impostazione",
    "form.about_empty": "Clicca un'impostazione per leggere a cosa serve.",
    "form.key": "Nel file: {path}",
    "form.reset": "Torna al valore dell'esempio",
    "form.changed": "{count} modificate",
    "form.ready": "Le impostazioni sono complete.",
    "form.not_ready": "Manca qualcosa o c'è un errore:",
    "form.example_left": (
        "{count} impostazioni hanno ancora il valore dell'esempio: controllale prima di avviare."
    ),
    "form.fit_matrix": "Portala a {count} per {count}",
    "form.no_files": "I file si scelgono dai dati di questa cartella quando scegli i mattoni.",
    "form.more_files": "Mostra gli altri {count} file che può leggere",
    "form.fewer_files": "Nascondi i file non usati",
    "form.path": "Percorso",
    "form.file_none": "Nessun file scelto",
    "form.file_missing": "{name}: non trovato",
    "form.file_stored": "Scaricato il {day}",
    "form.file_returns": "{name}: {count} attivi, dal {first} al {last}",
    "form.pick_block": "Scegli un mattone…",
    "form.pick_class": "Scegli una classe…",
    "form.new_name": "Nuovo nome",
    "form.new_isin": "ISIN",
    "form.new_currency": "Valuta (EUR, USD…)",
    "form.new_year": "Anno o numero",
    "form.problem.missing": "da compilare: {names}",
    "form.problem.integer": "scrivi un numero intero",
    "form.problem.number": "scrivi un numero",
    "form.problem.choose": "scegli una delle opzioni",
    "form.problem.date": "scrivi una data, come 31/12/2026",
    "form.problem.text": "scrivi qualcosa qui",
    "form.problem.empty": "aggiungine almeno uno",
    "form.problem.range": "deve essere {range}",
    "form.problem.matrix": "ogni casella ha bisogno di un numero",
    "preset.tip": "Preset: impostazioni salvate con un nome",
    "preset.save": "Salva queste impostazioni come preset…",
    "preset.use": "Usa: {name}",
    "preset.none": "Nessun preset salvato",
    "preset.ask": "Nome del preset",
    "preset.replace": "C'è già un preset chiamato {name}. Lo sostituisco?",
    "preset.saved": "Salvato come preset {name}.",
    "preset.unreadable": "Il preset {name} non si può usare: {problem}",
    "unit.basis points": "punti base",
    "unit.currency units": "unità di valuta",
    "unit.days": "giorni",
    "unit.fraction": "frazione",
    "unit.months": "mesi",
    "unit.periods": "periodi",
    "unit.volatility points": "punti di volatilità",
    "unit.years": "anni",
}

STRINGS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {"en": MappingProxyType(_EN | SIMPLE_EN), "it": MappingProxyType(_IT | SIMPLE_IT)}
)


def tr(key: str, language: str, **values: object) -> str:
    """Return the string ``key`` in ``language`` with ``{placeholders}`` filled in."""
    if language not in STRINGS:
        raise KeyError(f"unsupported language {language!r}; supported: {list(STRINGS)}")
    return STRINGS[language][key].format(**values)


def tr_value(prefix: str, value: str, language: str) -> str:
    """Translate a recorded value such as a tag or a status; unknown values are shown as is."""
    key = f"{prefix}.{value}"
    return tr(key, language) if key in STRINGS["en"] else value

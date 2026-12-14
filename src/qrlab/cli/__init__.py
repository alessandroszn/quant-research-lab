"""Command line: ``qrlab run``, ``validate``, ``kinds``, ``fetch`` and ``lab``.

Exit codes: 0 success; 2 config or input error (nothing run); 1 run failure (the record is
still written) or a failed download; 130 cancelled with Ctrl+C (the earlier outputs are
unchanged). The CLI only parses arguments and calls :mod:`qrlab.experiments` (for ``lab``,
:mod:`qrlab.experiments.lab_projects`) and, for ``fetch``, :mod:`qrlab.data.automated`.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from qrlab.core.errors import QrlabError
from qrlab.data.automated import AUTOMATED, fetch_dataset
from qrlab.data.errors import FetchError
from qrlab.data.fetch import (
    DOWNLOAD_ATTEMPTS,
    FIRST_RETRY_DELAY_SECONDS,
    MAX_RETRY_DELAY_SECONDS,
    Fetcher,
    RetryingFetcher,
    UrlFetcher,
)
from qrlab.data.store import RawStore
from qrlab.experiments import ExperimentKind, run_experiment, validate_experiment
from qrlab.experiments.answers import answer
from qrlab.experiments.kinds import KINDS
from qrlab.experiments.lab_projects import (
    add_portfolio_candidate,
    project_workspace,
    read_project,
    write_comparison,
    write_project_configs,
)

__all__ = ["main", "main_entry"]

OK, RUN_FAILED, CONFIG_ERROR, CANCELLED = 0, 1, 2, 130
_TIMEOUT_SECONDS = 60.0


def main(
    argv: Sequence[str] | None = None,
    *,
    kinds: Mapping[str, ExperimentKind] | None = None,
    fetcher: Fetcher | None = None,
    now: Callable[[], datetime] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> int:
    """Run the command line; return the exit code.

    ``fetcher``, ``now`` and ``sleep`` replace the HTTPS downloader, the clock and the wait
    between attempts of ``qrlab fetch`` (fakes in tests, which never use the network).
    """
    registry = KINDS if kinds is None else kinds
    parser = argparse.ArgumentParser(prog="qrlab", description="Quant Research Lab experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an experiment config")
    run.add_argument("config", type=Path)
    run.add_argument("--overwrite", action="store_true", help="replace an existing output folder")
    check = commands.add_parser("validate", help="check a config and its inputs without running")
    check.add_argument("config", type=Path)
    commands.add_parser("kinds", help="list the experiment kinds")
    fetch = commands.add_parser(
        "fetch", help="download Ken French, ECB and Bundesbank files into the raw store"
    )
    fetch.add_argument("datasets", nargs="*", help="dataset names; --list shows them")
    fetch.add_argument("--data-dir", type=Path, help="folder of the raw store, e.g. data")
    fetch.add_argument("--list", action="store_true", help="list the downloadable datasets")
    lab = commands.add_parser(
        "lab", help="write and run the configs of a Portfolio Lab project (.qrlab)"
    )
    lab.add_argument("project", type=Path)
    mode = lab.add_mutually_exclusive_group()
    mode.add_argument("--write-only", action="store_true", help="write the configs, run nothing")
    mode.add_argument(
        "--summary", action="store_true", help="only rewrite the comparison from existing results"
    )
    mode.add_argument(
        "--add-portfolio",
        type=Path,
        metavar="RUN",
        help="add the portfolio of a finished portfolio report run (with a blocks input) as a "
        "candidate, then stop; needs --name",
    )
    lab.add_argument("--name", help="the new candidate's name, with --add-portfolio")
    args = parser.parse_args(argv)

    if args.command == "fetch":
        return _fetch(args, fetcher=fetcher, now=now, sleep=sleep)

    if args.command == "lab":
        return _lab(args)

    if args.command == "kinds":
        for kind in sorted(registry.values(), key=lambda k: k.name):
            print(f"{kind.name}: {kind.description}")
            print(f"  inputs: {', '.join(kind.inputs) or 'none'}")
            if kind.optional_inputs:
                print(f"  optional inputs: {', '.join(kind.optional_inputs)}")
            if kind.input_groups:
                print(f"  optional input groups: {', '.join(kind.input_groups)}")
            print(f"  parameters: {', '.join(kind.parameters)}")
            if kind.optional_parameters:
                print(f"  optional parameters: {', '.join(kind.optional_parameters)}")
            print(f"  seed: {kind.seed_words}")
        return OK
    try:
        if args.command == "validate":
            config, kind, _ = validate_experiment(args.config, kinds=registry)
            print(f"valid: {config.name} ({kind.name}), config sha256 {config.hash}")
            return OK
        result = run_experiment(args.config, kinds=registry, overwrite=args.overwrite)
    except QrlabError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return CONFIG_ERROR
    except KeyboardInterrupt:
        print("cancelled: the earlier outputs are unchanged", file=sys.stderr)
        return CANCELLED
    record = result.record
    print(f"output: {result.output_dir}")
    print(f"status: {record['status']}; configurations tried: {record['configurations_tried']}")
    if record.get("notice"):
        print(f"notice: {record['notice']}")
    if not result.succeeded:
        print(f"error: {record['error']}", file=sys.stderr)
        return RUN_FAILED
    said = answer(result.output_dir)  # the result in a sentence (design note 14.6b, R9)
    if said is not None:
        print(f"answer: {said.en}")
    return OK


def _lab(args: argparse.Namespace) -> int:
    if (args.add_portfolio is None) != (args.name is None):
        print("error: --add-portfolio and --name go together", file=sys.stderr)
        return CONFIG_ERROR
    try:
        project = read_project(args.project)
        if args.add_portfolio is not None:
            text = add_portfolio_candidate(
                args.project.read_text(encoding="utf-8"), args.add_portfolio, args.name
            )
            args.project.write_text(text, encoding="utf-8", newline="\n")
            source = read_project(args.project).sources[args.name]
            print(
                f"added candidate {args.name}: {source.label()} "
                f"(report run {source.report_run}, config {source.config_hash[:12]})"
            )
            return OK
        workspace = project_workspace(project)
        if not args.summary:
            configs = write_project_configs(project, workspace)
            for path in configs:
                print(f"config: {path}")
            if args.write_only:
                return OK
            failed = 0
            for path in configs:
                result = run_experiment(path, kinds=KINDS, overwrite=True)
                status = result.record["status"]
                print(f"{path.stem}: {status}")
                if not result.succeeded:
                    failed += 1
                    print(f"error: {path.stem}: {result.record['error']}", file=sys.stderr)
        for path in write_comparison(project, workspace):
            print(f"comparison: {path}")
    except QrlabError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return CONFIG_ERROR
    except KeyboardInterrupt:
        print("cancelled: the earlier outputs are unchanged", file=sys.stderr)
        return CANCELLED
    return RUN_FAILED if not args.summary and failed else OK


def _fetch(
    args: argparse.Namespace,
    *,
    fetcher: Fetcher | None,
    now: Callable[[], datetime] | None,
    sleep: Callable[[float], None] | None,
) -> int:
    if args.list:
        for dataset, source in AUTOMATED.items():
            print(f"{dataset}  ({source})")
        return OK
    if not args.datasets or args.data_dir is None:
        print("error: name the datasets and the --data-dir (or pass --list)", file=sys.stderr)
        return CONFIG_ERROR
    if unknown := [d for d in args.datasets if d not in AUTOMATED]:
        print(
            f"error: qrlab does not download {unknown}: only Ken French, ECB and Bundesbank "
            "datasets (see qrlab fetch --list); download other files by hand and import them",
            file=sys.stderr,
        )
        return CONFIG_ERROR
    store = RawStore(args.data_dir)
    inner = UrlFetcher(timeout_seconds=_TIMEOUT_SECONDS) if fetcher is None else fetcher
    downloader = RetryingFetcher(  # transient errors only, each one said (design note 18.3)
        inner,
        attempts=DOWNLOAD_ATTEMPTS,
        first_delay_seconds=FIRST_RETRY_DELAY_SECONDS,
        max_delay_seconds=MAX_RETRY_DELAY_SECONDS,
        sleep=time.sleep if sleep is None else sleep,
        on_retry=_say_retry,
    )
    clock = (lambda: datetime.now(UTC)) if now is None else now
    for dataset in dict.fromkeys(args.datasets):
        try:
            stored = fetch_dataset(downloader, store, dataset, now=clock)
        except QrlabError as exc:  # a failed download, a corrupt store, a clock behind it
            print(f"error: {dataset}: {exc}", file=sys.stderr)
            return RUN_FAILED
        provenance = stored.provenance
        print(f"{dataset}: {stored.path} (sha256 {provenance.sha256[:12]}, "
              f"{provenance.size_bytes} bytes)")  # fmt: skip
    return OK


def _say_retry(url: str, attempt: int, error: FetchError, delay: float) -> None:
    print(
        f"{url}: attempt {attempt} of {DOWNLOAD_ATTEMPTS} failed ({error}); "
        f"retrying in {delay:g} s",
        file=sys.stderr,
    )


def main_entry() -> None:  # pragma: no cover - exercised by the installed-script test
    """Console-script entry point: exit with :func:`main`'s code."""
    raise SystemExit(main())

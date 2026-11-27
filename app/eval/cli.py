"""CLI for the frozen evaluation: retrieval, qa, smoke.

Usage:
    python -m app.eval.cli retrieval --dataset eval/dataset.jsonl
    python -m app.eval.cli qa --dataset eval/dataset.jsonl
    python -m app.eval.cli smoke --dataset eval/dataset.jsonl

Each command writes one compact JSON report (default
<eval_output_dir>/report-<command>.json) and exits 1 unless every case
passed. Live wiring (real API/Qdrant/Redis/models) lives in app.eval.live;
the runners it calls are unit-tested with fakes.
"""

import argparse
import json
from pathlib import Path


def exit_code_for(report: dict) -> int:
    """Run status drives the process exit code; errors and failures are nonzero."""
    return 0 if report["status"] == "passed" else 1


def _write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="app.eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("retrieval", "qa", "smoke"):
        command = sub.add_parser(name, help=f"run the {name} evaluation")
        command.add_argument("--dataset", default="eval/dataset.jsonl")
        command.add_argument("--report", default=None)
        command.add_argument("--api-url", default=None)
    args = parser.parse_args(argv)

    from app.eval import live  # real-stack wiring; imported only when running

    report = live.run_command(args.command, dataset=args.dataset, api_url=args.api_url)

    from app.eval.config import settings

    report_path = (
        Path(args.report)
        if args.report
        else Path(settings.eval_output_dir) / f"report-{args.command}.json"
    )
    _write_report(report, report_path)

    summary = report["summary"]
    print(
        f"{args.command}: {report['status']} — {summary['passed']}/{summary['total']} "
        f"passed, {summary['failed']} failed, {summary['errors']} errors; "
        f"report -> {report_path}"
    )
    return exit_code_for(report)


if __name__ == "__main__":
    raise SystemExit(main())

"""Parse commands and present results."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import card, pipeline, workdir
from .errors import EXIT_OK, InputError, MusicFlowError

logger = logging.getLogger("musicflow")

EXIT_BATCH_FAILURE = 1


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def _print_report(report: dict) -> None:
    """The human summary of one run, from the merged report."""
    score, route = report["score"], report["route"]
    layout, alignment, flow = report["layout"], report["alignment"], report["flow"]
    print(f"score            {score['parts']} parts, {score['measures']} measures")
    print(f"route            {route['notes']} notes ({route['source']})")
    print(f"audio            {alignment['audio_duration']:.2f} s, {alignment['anchors']} anchors")
    if layout:
        print(f"systems          {layout['systems']}")
    for name in ("score", "route", "layout", "alignment"):
        for line in (report[name] or {}).get("unconfirmed", []):
            print(f"unconfirmed      {name}: {line}")
    for check in report["checks"]:
        status = "ok  " if check["ok"] else "FAIL"
        print(f"check            {status} {check['name']}: {check['detail']}")
    if flow:
        print(f"flow             strip {flow['strip_width']:.0f} pixels, {flow['tiles']} tiles")
    timings = ", ".join(f"{name} {seconds:.1f} s" for name, seconds in report["timings"].items())
    print(f"timings          {timings}")


def _cmd_analyze(args: argparse.Namespace) -> int:
    work = card.read_card(Path(args.card))
    workspace = workdir.Workspace(work.workdir)
    pipeline.analyze(
        work.inputs,
        workspace,
        spec=work.spec,
        with_pdf="switch" in work.modes,
        with_flow="flow" in work.modes,
        debug_images=work.debug_images,
    )
    report_path = workspace.root / pipeline.REPORT_NAME
    _print_report(workdir.read_json(report_path))
    print(f"report           {report_path}")
    return EXIT_OK


def _cmd_render(args: argparse.Namespace) -> int:
    work = card.read_card(Path(args.card))
    analysis = pipeline.analyze(
        work.inputs,
        workdir.Workspace(work.workdir),
        spec=work.spec,
        with_pdf="switch" in work.modes,
        with_flow="flow" in work.modes,
    )
    for mode in work.modes:
        out = work.out_dir / f"{work.inputs.pdf.stem}.{mode}.mp4"
        produced = pipeline.render(
            work.inputs,
            mode=mode,
            out=out,
            spec=work.spec,
            analysis=analysis,
            preview=work.preview,
        )
        print(f"video            {produced}")
    return EXIT_OK


def _cmd_batch(args: argparse.Namespace) -> int:
    failed: list[dict] = []
    tasks: list[pipeline.BatchTask] = []
    for path in card.find_cards(Path(args.corpus)):
        try:
            work = card.read_card(path)
        except InputError as error:
            failed.append({"case": path.parent.name, "mode": "-", "ok": False, "error": str(error)})
            continue
        tasks.append(
            pipeline.BatchTask(
                case=work.name,
                inputs=work.inputs,
                out_dir=work.out_dir,
                workdir=work.workdir,
                spec=work.spec,
                preview=work.preview,
                modes=work.modes,
            )
        )
    records = failed + pipeline.batch(tasks)
    failures = 0
    for record in records:
        status = "ok  " if record["ok"] else "FAIL"
        detail = record.get("out", "") if record["ok"] else record.get("error", "")
        print(
            f"{status} {record['case']:>8} {record['mode']:<7} {record.get('seconds', 0):7.1f}s "
            f"{detail}"
        )
        failures += 0 if record["ok"] else 1
    return EXIT_BATCH_FAILURE if failures else EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="musicflow",
        description="Turn a PDF score, a recording and a symbolic score into a score-sync video.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser(
        "analyze", help="run the analysis stages and write diagnostics without rendering"
    )
    analyze.add_argument("card", help="YAML input card")
    analyze.set_defaults(handler=_cmd_analyze)

    render = subparsers.add_parser("render", help="render the modes listed in the input card")
    render.add_argument("card", help="YAML input card")
    render.set_defaults(handler=_cmd_render)

    batch = subparsers.add_parser("batch", help="render every case directory of a corpus")
    batch.add_argument("corpus", help="directory holding one card.yaml per case subdirectory")
    batch.set_defaults(handler=_cmd_batch)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging()
    try:
        return int(args.handler(args))
    except MusicFlowError as error:
        print(f"musicflow: {error}", file=sys.stderr)
        return error.exit_code
    except KeyboardInterrupt:
        print("musicflow: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

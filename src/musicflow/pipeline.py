"""Analyze a work once, then render the requested views."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

import msgspec

from . import align, flow, pdf, scorexml, symbolic, workdir
from . import render as renderer
from .errors import InputError, UnsupportedInputError
from .model import (
    Alignment,
    AlignmentEvidence,
    AnchorOverride,
    FlowLayout,
    Route,
    RouteOverride,
    Score,
    StaffLayout,
    StaffOverride,
    VideoSpec,
)
from .pdf.detect import MIN_MATCHING_SHARE

logger = logging.getLogger(__name__)

Mode = Literal["switch", "flow"]
# Bump when a stage's behaviour changes: every cache key includes it, so stale artifacts from an
# older algorithm can never be mistaken for current output.
PIPELINE_VERSION = 17
REPORT_NAME = "report.json"
AUDIO_SUFFIXES = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma")


@dataclass(frozen=True, slots=True)
class Inputs:
    """The three material inputs of one work, plus optional manual corrections."""

    pdf: Path
    audio: Path
    symbolic: Path
    route: RouteOverride | None = None
    anchors: AnchorOverride | None = None
    staffs: StaffOverride | None = None

    def validate(self) -> None:
        for label, path in (("PDF score", self.pdf), ("recording", self.audio)):
            if not path.is_file():
                raise InputError(f"{label} not found: {path}")
        if self.pdf.suffix.lower() != ".pdf":
            raise InputError(f"not a PDF file: {self.pdf}")
        if self.audio.suffix.lower() not in AUDIO_SUFFIXES:
            raise InputError(f"unsupported audio format: {self.audio.suffix}")
        if not self.symbolic.is_file():
            raise InputError(f"symbolic score not found: {self.symbolic}")
        if self.symbolic.suffix.lower() not in scorexml.MUSICXML_SUFFIXES:
            raise UnsupportedInputError(
                f"symbolic score must be MusicXML or MXL, got {self.symbolic.suffix}"
            )


@dataclass(frozen=True, slots=True)
class Analysis:
    """Everything a renderer displays, loaded from one workspace analysis."""

    score: Score
    route: Route
    alignment: Alignment
    layout: StaffLayout | None
    flow: FlowLayout | None
    evidence: AlignmentEvidence
    tiles_dir: Path | None = None


def _tool_versions(*names: str) -> dict[str, str]:
    versions: dict[str, str] = {"pipeline": str(PIPELINE_VERSION)}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:  # pragma: no cover - only in a broken environment
            versions[name] = "unknown"
    return versions


def _input_records(inputs: Inputs) -> dict[str, dict[str, Any]]:
    """Path, size and content hash of every input a run reads, by report name."""
    files = {"pdf": inputs.pdf, "audio": inputs.audio, "symbolic": inputs.symbolic}
    records = {
        name: {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": workdir.digest_file(path),
        }
        for name, path in files.items()
    }
    for name, value in (
        ("route", inputs.route),
        ("anchors", inputs.anchors),
        ("staffs", inputs.staffs),
    ):
        if value is not None:
            records[name] = {"sha256": workdir.key(value)}
    return records


def analyze(
    inputs: Inputs,
    workspace: workdir.Workspace,
    *,
    spec: VideoSpec,
    with_pdf: bool = True,
    with_flow: bool = False,
    debug_images: bool = False,
) -> Analysis:
    """Prepare shared timing and the layouts requested by the caller."""
    inputs.validate()
    started = time.monotonic()
    timings: dict[str, float] = {}
    records = _input_records(inputs)
    digests = {name: record["sha256"] for name, record in records.items()}

    stage = time.monotonic()
    symbolic_key = workdir.key(digests["symbolic"], _tool_versions("partitura", "lxml"))
    symbolic_step = workspace.step("symbolic", symbolic_key)
    written = symbolic_step.path / "written.musicxml"
    score = symbolic_step.run(
        Score,
        lambda path: symbolic.load_score(inputs.symbolic, written_path=path / written.name),
        present=lambda _: written.is_file(),
    )
    timings["symbolic"] = round(time.monotonic() - stage, 3)
    route = symbolic.build_route(score, override=inputs.route)

    layout = None
    debug_dir = None
    if with_pdf:
        stage = time.monotonic()
        pdf_key = workdir.key(
            digests["pdf"],
            score.staff_count,
            debug_images,
            _tool_versions("pymupdf", "opencv-python-headless"),
        )
        pdf_step = workspace.step("pdf", pdf_key)
        detected = pdf_step.run(
            StaffLayout,
            lambda path: pdf.detect_layout(
                inputs.pdf,
                expected_staves=score.staff_count,
                debug_dir=path / "debug" if debug_images else None,
            ),
            present=lambda _: not debug_images or (pdf_step.path / "debug").is_dir(),
        )
        layout = pdf.bind_measures(detected, score, override=inputs.staffs)
        debug_dir = pdf_step.path / "debug" if debug_images else None
        timings["pdf"] = round(time.monotonic() - stage, 3)

    stage = time.monotonic()
    align_key = workdir.key(
        digests["audio"],
        digests.get("anchors"),
        digests.get("route"),
        symbolic_key,
        _tool_versions("librosa", "numpy"),
    )
    align_step = workspace.step("align", align_key)
    alignment, evidence = align_step.run(
        tuple[Alignment, AlignmentEvidence],
        lambda _: align.align(score, route, inputs.audio, constraints=inputs.anchors),
    )
    timings["align"] = round(time.monotonic() - stage, 3)

    flow_layout = tiles_dir = None
    if with_flow:
        stage = time.monotonic()
        height = round(spec.height * spec.content_height_ratio)
        flow_key = workdir.key(
            symbolic_key, height, spec.background, _tool_versions("verovio", "resvg-py")
        )
        flow_step = workspace.step("flow", flow_key)
        flow_layout = flow_step.run(
            FlowLayout,
            lambda path: flow.build_layout(
                score, written, work_dir=path, target_content_height=height, paper=spec.background
            ),
            present=lambda layout: all(
                (flow_step.path / tile.path).is_file() for tile in layout.tiles
            ),
        )
        tiles_dir = flow_step.path
        timings["flow"] = round(time.monotonic() - stage, 3)

    timings["total"] = round(time.monotonic() - started, 3)
    analysis = Analysis(
        score=score,
        route=route,
        alignment=alignment,
        layout=layout,
        flow=flow_layout,
        evidence=evidence,
        tiles_dir=tiles_dir,
    )
    _write_report(workspace, records, spec, analysis, timings, debug_dir)
    logger.info("analysis finished in %.1f s", timings["total"])
    return analysis


def _write_report(
    workspace: workdir.Workspace,
    records: dict[str, dict[str, Any]],
    spec: VideoSpec,
    analysis: Analysis,
    timings: dict[str, float],
    debug_dir: Path | None,
) -> None:
    score = analysis.score
    route = analysis.route
    alignment = analysis.alignment
    layout = analysis.layout
    flow = analysis.flow
    payload = {
        "inputs": records,
        "spec": msgspec.to_builtins(spec),
        "score": {
            "title": score.title,
            "staves": score.staff_count,
            "parts": len(score.parts),
            "measures": len(score.measures),
            "written_notes": len(score.notes),
            "unconfirmed": list(score.unconfirmed),
        },
        "route": {
            "source": route.source,
            "passes": len(route.passes),
            "notes": len(route.notes),
            "total_q": round(route.total_q, 3),
            "unconfirmed": list(route.unconfirmed),
        },
        "layout": None
        if layout is None
        else {
            "pages": len(layout.pages),
            "systems": len(layout.systems),
            "unconfirmed": list(layout.unconfirmed),
        },
        "alignment": {
            **msgspec.to_builtins(analysis.evidence),
            "audio_duration": alignment.audio_duration,
            "method": alignment.method,
            "anchors": len(alignment.anchors),
            "unconfirmed": list(alignment.unconfirmed),
        },
        "flow": None
        if flow is None
        else {
            "strip_width": round(flow.strip_width, 1),
            "strip_height": round(flow.strip_height, 1),
            "tiles": len(flow.tiles),
            "scale": flow.scale,
        },
        "checks": checks(analysis),
        "debug_images": str(debug_dir.resolve()) if debug_dir else None,
        "timings": timings,
    }
    path = workspace.root / REPORT_NAME
    workdir.write_json(path, payload)
    logger.info("wrote report %s", path)


def render(
    inputs: Inputs,
    *,
    mode: Mode,
    out: Path,
    spec: VideoSpec,
    preview: float | None = None,
    analysis: Analysis,
) -> Path:
    """Render one video from completed analysis."""
    if mode == "switch":
        assert analysis.layout is not None, "switch rendering needs the PDF staff layout"
    else:
        assert analysis.flow is not None and analysis.tiles_dir is not None
    target = out if out.is_absolute() else Path.cwd() / out
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if mode == "switch":
        produced = renderer.render_switch(
            score=analysis.score,
            route=analysis.route,
            layout=analysis.layout,
            alignment=analysis.alignment,
            spec=spec,
            out=target,
            preview=preview,
            audio=inputs.audio,
            pdf=inputs.pdf,
        )
    else:
        produced = renderer.render_flow(
            route=analysis.route,
            alignment=analysis.alignment,
            flow=analysis.flow,
            spec=spec,
            out=target,
            tiles_dir=analysis.tiles_dir,
            preview=preview,
            audio=inputs.audio,
        )
    logger.info("rendered %s in %.1f s", produced, time.monotonic() - started)
    return produced


@dataclass(frozen=True, slots=True)
class BatchTask:
    """One case of a batch."""

    case: str
    inputs: Inputs
    out_dir: Path
    workdir: Path
    spec: VideoSpec
    preview: float | None
    modes: tuple[Mode, ...]


def run_case_task(task: BatchTask) -> list[dict[str, Any]]:
    started = time.monotonic()

    try:
        analysis = analyze(
            task.inputs,
            workdir.Workspace(task.workdir),
            spec=task.spec,
            with_pdf="switch" in task.modes,
            with_flow="flow" in task.modes,
        )
    except Exception as error:
        return [
            {
                "case": task.case,
                "mode": mode,
                "ok": False,
                "error": str(error),
                "seconds": round(time.monotonic() - started, 1),
            }
            for mode in task.modes
        ]

    records = []
    for mode in task.modes:
        stage = time.monotonic()
        try:
            produced = render(
                task.inputs,
                mode=mode,
                out=task.out_dir / f"{task.case}.{mode}.mp4",
                spec=task.spec,
                preview=task.preview,
                analysis=analysis,
            )
        except Exception as error:
            outcome = {"ok": False, "error": str(error)}
        else:
            outcome = {"ok": True, "out": str(produced)}
        records.append(
            dict(case=task.case, mode=mode, seconds=round(time.monotonic() - stage, 1), **outcome)
        )
    return records


def batch(tasks: Iterable[BatchTask]) -> list[dict[str, Any]]:
    """Run every prepared case, returning one record per requested mode."""
    return [record for task in tasks for record in run_case_task(task)]


def checks(analysis: Analysis) -> list[dict[str, Any]]:
    found: list[tuple[str, bool, str]] = []
    if analysis.layout is not None:
        systems = analysis.layout.systems
        expected_staves = analysis.score.staff_count
        # A system may omit staves that stay silent.
        floor = min(2, expected_staves)
        plausible = sum(1 for system in systems if floor <= len(system.staves) <= expected_staves)
        overfull = [system.index for system in systems if len(system.staves) > expected_staves]
        partial = sum(1 for system in systems if len(system.staves) < expected_staves)
        staff_ratio = plausible / len(systems) if systems else 0.0
        detected_measures = sum(system.measure_count for system in systems)
        score_measures = len(analysis.score.measures)
        measure_ok = score_measures > 0 and abs(detected_measures - score_measures) <= max(
            2, round(0.02 * score_measures)
        )
        found.append(
            (
                "staffs_per_system",
                staff_ratio >= MIN_MATCHING_SHARE and not overfull,
                f"{plausible}/{len(systems)} printed systems carry {floor}..{expected_staves} "
                f"staves ({partial} have fewer, which is normal when a staff stays empty); "
                f"overfull systems: {overfull or 'none'}",
            )
        )
        found.append(
            (
                "measure_count",
                measure_ok,
                f"barlines give {detected_measures} measures, the symbolic score has "
                f"{score_measures}",
            )
        )

    implied_bpm = analysis.evidence.implied_bpm
    tempo = f"the route implies {implied_bpm:.1f} quarter notes per minute"
    found.append(("tempo", 20.0 <= implied_bpm <= 300.0, tempo))
    unconfirmed = analysis.alignment.unconfirmed
    found.append(
        (
            "alignment_confidence",
            not unconfirmed,
            "; ".join(unconfirmed) or "the aligner reported no unconfirmed item",
        )
    )
    if analysis.flow is not None:
        resolved = len(analysis.flow.note_x)
        total = len(analysis.score.notes)
        found.append(
            (
                "flow_note_coverage",
                total > 0 and resolved / total >= 0.99,
                f"{resolved}/{total} written notes have an engraved position",
            )
        )
    return [{"name": name, "ok": ok, "detail": detail} for name, ok, detail in found]

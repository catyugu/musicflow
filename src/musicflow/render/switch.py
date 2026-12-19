"""Show the current system cropped from the original PDF."""

from __future__ import annotations

import bisect
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

from ..errors import AnalysisError, InputError, RenderError
from ..model import Alignment, Rect, Route, Score, StaffLayout, System, VideoSpec
from .canvas import FrameCache, blank, paste
from .encoder import encode, plan_timeline

logger = logging.getLogger(__name__)

# The score keeps one scale for every system, so a short final system is not enlarged relative
# to the pages before it.
MAX_DPI = 300
MIN_DPI = 72
MARGIN_RATIO = 0.03


@dataclass(frozen=True, slots=True)
class SwitchPlan:
    """Which system is on screen at a given frame.

    ``times[i]`` is when ``systems[i]`` comes on screen and ``first_frame[i]`` is the first frame at
    the plan's ``fps`` whose time reaches it. The entries follow the *performance* order, so a
    repeated section appears again when the route returns to it: with a written repeat the same
    system index can occur several times. ``system_at_frame`` takes the last entry whose first frame
    is not after the query, and the first entry covers everything before it.
    """

    systems: tuple[System, ...]
    times: tuple[float, ...]
    fps: int
    first_frame: tuple[int, ...]

    def system_at_frame(self, frame: int) -> System:
        index = bisect.bisect_right(self.first_frame, frame) - 1
        return self.systems[max(0, min(index, len(self.systems) - 1))]


def plan_switch(
    *, score: Score, route: Route, layout: StaffLayout, alignment: Alignment, fps: int
) -> SwitchPlan:
    """Follow the performance and switch systems whenever the measure's system changes.

    The route is the authority: a written repeat that sends the performance back to measure 1 must
    put the first system back on screen, which a document-ordered list of systems cannot express.
    Every system must carry its measure range; without it the route cannot drive the switch, and
    ``pdf.bind_measures`` guarantees that it does.
    """
    by_measure: dict[int, System] = {}
    unbound: list[int] = []
    for system in layout.systems:
        if system.first_measure is None or system.last_measure is None:
            unbound.append(system.index)
            continue
        for measure in range(system.first_measure, system.last_measure + 1):
            by_measure.setdefault(measure, system)
    if unbound:
        raise AnalysisError(
            f"switch: systems {unbound} have no bound measure range to follow the performance"
        )

    known = {measure.index for measure in score.measures}
    stray = sorted(measure for measure in by_measure if measure not in known)
    if stray:
        logger.warning(
            "switch: system binding mentions %d measures the written score does not have: %s",
            len(stray),
            stray[:8],
        )

    first_onset: dict[tuple[int, int], float] = {}
    for note in route.notes:
        key = (note.measure, note.pass_index)
        first_onset[key] = min(first_onset.get(key, note.onset_q), note.onset_q)

    visits: list[System] = []
    quarters: list[float] = []
    for measure_pass in route.passes:
        system = by_measure.get(measure_pass.measure)
        if system is None:
            continue
        if visits and visits[-1].index == system.index:
            continue
        onset = first_onset.get((measure_pass.measure, measure_pass.pass_index))
        quarters.append(measure_pass.start_q if onset is None else onset)
        visits.append(system)

    visited = {system.index for system in visits}
    missing = [system.index for system in layout.systems if system.index not in visited]
    if missing:
        logger.warning(
            "switch: %d printed systems never sound in this performance and stay off screen: %s",
            len(missing),
            missing[:8],
        )
    if not visits:
        raise AnalysisError("switch: no printed system covers a measure of the performance")
    times = tuple(map(float, np.maximum.accumulate(alignment.times_at(quarters))))
    return SwitchPlan(
        systems=tuple(visits),
        times=times,
        fps=fps,
        first_frame=tuple(math.ceil(seconds * fps) for seconds in times),
    )


def _crop_box(system: System) -> Rect:
    margin = max(2.0, system.bbox.height * MARGIN_RATIO)
    return system.bbox.inflate(margin, margin)


def _content_scale(layout: StaffLayout, spec: VideoSpec) -> float:
    boxes = [_crop_box(system) for system in layout.systems]
    widest = max(box.width for box in boxes)
    tallest = max(box.height for box in boxes)
    assert widest > 0 and tallest > 0, "switch layout has an empty system"
    return min(spec.width / widest, spec.height * spec.content_height_ratio / tallest)


def _content_dpi(scale: float) -> int:
    return max(MIN_DPI, min(MAX_DPI, round(scale * 72.0)))


def _page_raster(pdf: Path, page: int, dpi: int) -> np.ndarray:
    """Rasterise one page in memory at the requested DPI."""
    try:
        with pymupdf.open(pdf) as document:
            if not 1 <= page <= document.page_count:
                raise InputError(f"{pdf} has no page {page} (it has {document.page_count})")
            pixmap = document.load_page(page - 1).get_pixmap(
                dpi=dpi, colorspace=pymupdf.csRGB, alpha=False
            )
    except (pymupdf.FileDataError, FileNotFoundError) as error:
        raise InputError(f"cannot open the score PDF {pdf}: {error}") from error
    except (RuntimeError, ValueError) as error:
        raise RenderError(f"cannot rasterise page {page} of {pdf}: {error}") from error
    image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    return np.array(image, dtype=np.uint8)


def _system_frame(
    image: np.ndarray, dpi: int, system: System, spec: VideoSpec, scale: float
) -> np.ndarray:
    box = _crop_box(system)
    raster_scale = dpi / 72.0
    height, width = image.shape[:2]
    x0 = max(0, math.floor(box.x0 * raster_scale))
    y0 = max(0, math.floor(box.y0 * raster_scale))
    x1 = min(width, math.ceil(box.x1 * raster_scale))
    y1 = min(height, math.ceil(box.y1 * raster_scale))
    if x1 <= x0 or y1 <= y0:
        raise RenderError(f"system {system.index} lies outside page {system.page}")
    crop = np.ascontiguousarray(image[y0:y1, x0:x1])

    size = (
        max(1, min(spec.width, round(box.width * scale))),
        max(1, min(spec.height, round(box.height * scale))),
    )
    scaled = Image.fromarray(crop).resize(size, Image.Resampling.LANCZOS)
    frame = blank(spec)
    paste(frame, np.asarray(scaled), (spec.width - size[0]) // 2, (spec.height - size[1]) // 2)
    return frame


def render_switch(
    *,
    score: Score,
    route: Route,
    layout: StaffLayout,
    alignment: Alignment,
    spec: VideoSpec,
    out: Path,
    preview: float | None,
    audio: Path,
    pdf: Path,
) -> Path:
    """Render the switching view of the original PDF score and return the MP4 path."""
    if not pdf.is_file():
        raise InputError(f"score PDF not found: {pdf}")
    plan = plan_switch(score=score, route=route, layout=layout, alignment=alignment, fps=spec.fps)
    scale = _content_scale(layout, spec)
    dpi = _content_dpi(scale)
    rasters = FrameCache(capacity=4)
    frames = FrameCache(capacity=4)

    def frame_at(index: int) -> np.ndarray:
        system = plan.system_at_frame(index)

        def build() -> np.ndarray:
            image = rasters.get(system.page, lambda: _page_raster(pdf, system.page, dpi))
            # Consecutive frames reuse both the crop and its encoder pixel format.
            return cv2.cvtColor(
                _system_frame(image, dpi, system, spec, scale), cv2.COLOR_RGB2YUV_I420
            )

        return frames.get(system.index, build)

    return encode(
        frame_at,
        spec=spec,
        audio=audio,
        out=out,
        timeline=plan_timeline(alignment.audio_duration, spec, preview),
        preview=preview,
        pixel_format="yuv420p",
    )

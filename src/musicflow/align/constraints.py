"""Reviewed manual anchors: validate and merge them with the automated ones.

The input card is the documented escape hatch for a pass the aligner cannot decide by itself.
Reviewed anchors are honoured exactly; an automated anchor that contradicts one is dropped rather
than bent, because a silently moved reviewed anchor is worse than a missing automatic one.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence

from musicflow.errors import AnalysisError, InputError
from musicflow.model import Anchor, AnchorOverride

logger = logging.getLogger(__name__)

MIN_GAP_Q = 1e-6


def validate_constraints(override: AnchorOverride) -> tuple[tuple[float, float], ...]:
    """The reviewed anchors of a card, checked as a strictly increasing sequence."""
    rows = override.anchors
    if not rows:
        raise InputError("anchor override needs a non-empty 'anchors' list")
    if any(not math.isfinite(value) for row in rows for value in row):
        raise InputError("anchor override contains a non-finite number")
    qs = [q for q, _ in rows]
    if qs != sorted(set(qs)):
        raise InputError("anchor override is not strictly increasing in q")
    times = [seconds for _, seconds in rows]
    if times != sorted(set(times)):
        raise InputError("anchor override is not strictly increasing in seconds")
    return rows


def validate_bounds(
    constraints: Sequence[tuple[float, float]], *, total_q: float, audio_duration: float
) -> None:
    """Reject a reviewed anchor that cannot belong to this score or this recording."""
    for q, seconds in constraints:
        if not 0.0 <= q <= total_q:
            raise InputError(f"alignment constraint at q={q:.3f} is outside the performance route")
        if not 0.0 <= seconds <= audio_duration:
            raise InputError(
                f"alignment constraint at q={q:.3f} maps to {seconds:.3f} s, outside the recording"
            )


def merge_anchors(
    automated: list[Anchor],
    manual: Sequence[tuple[float, float]],
    *,
    total_q: float,
    audio_duration: float,
) -> tuple[tuple[Anchor, ...], dict[str, int]]:
    """Merge reviewed and automated anchors into one strictly increasing sequence."""
    validate_bounds(manual, total_q=total_q, audio_duration=audio_duration)
    fixed = sorted(
        (Anchor(q, seconds, "manual", 1.0) for q, seconds in manual),
        key=lambda anchor: anchor.q,
    )
    kept: list[Anchor] = []
    dropped_manual_conflict = 0
    fixed_index = 0
    for anchor in sorted(automated, key=lambda item: item.q):
        while fixed_index < len(fixed) and fixed[fixed_index].q < anchor.q:
            fixed_index += 1
        previous = fixed[fixed_index - 1] if fixed_index else None
        following = fixed[fixed_index] if fixed_index < len(fixed) else None
        if (previous is not None and anchor.q - previous.q < MIN_GAP_Q) or (
            following is not None and following.q - anchor.q < MIN_GAP_Q
        ):
            dropped_manual_conflict += 1
            continue
        if (previous is not None and anchor.seconds <= previous.seconds) or (
            following is not None and anchor.seconds >= following.seconds
        ):
            dropped_manual_conflict += 1
            continue
        kept.append(anchor)

    merged: list[Anchor] = []
    sources = sorted([*fixed, *kept], key=lambda item: item.q)
    for anchor in sources:
        if merged:
            last = merged[-1]
            if anchor.q - last.q < MIN_GAP_Q or anchor.seconds <= last.seconds:
                if anchor.kind == "manual":
                    raise InputError(
                        f"alignment constraint at q={anchor.q:.3f} cannot be reconciled with the "
                        "reviewed anchors around it"
                    )
                dropped_manual_conflict += 1
                continue
        merged.append(anchor)

    dropped_boundary = _add_boundaries(merged, total_q=total_q, audio_duration=audio_duration)
    if len(merged) < 2:
        raise AnalysisError("the alignment produced fewer than two usable anchors")
    stats = {
        "dropped_against_manual": dropped_manual_conflict,
        "dropped_at_boundary": dropped_boundary,
    }
    logger.info(
        "anchors: %d kept, %d dropped against reviewed anchors, %d replaced by the boundaries",
        len(merged),
        dropped_manual_conflict,
        dropped_boundary,
    )
    return tuple(merged), stats


def _add_boundaries(anchors: list[Anchor], *, total_q: float, audio_duration: float) -> int:
    """Place the recording boundaries, replacing an automated anchor that sits on them."""
    dropped = 0
    first = Anchor(q=0.0, seconds=0.0, kind="start", confidence=1.0)
    while anchors and anchors[0].q - first.q < MIN_GAP_Q:
        if anchors[0].kind == "manual":
            break
        anchors.pop(0)
        dropped += 1
    if not anchors or anchors[0].q > MIN_GAP_Q:
        anchors.insert(0, first)
    last = Anchor(q=total_q, seconds=audio_duration, kind="end", confidence=1.0)
    while anchors and last.q - anchors[-1].q < MIN_GAP_Q:
        if anchors[-1].kind == "manual":
            break
        anchors.pop()
        dropped += 1
    if not anchors or total_q - anchors[-1].q > MIN_GAP_Q:
        anchors.append(last)
    return dropped

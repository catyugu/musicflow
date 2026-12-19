"""YAML input cards: one work, its input files and its video appearance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import msgspec
import yaml

from . import pipeline
from .errors import InputError
from .model import AnchorOverride, RouteOverride, StaffOverride, VideoSpec

CARD_NAME = "card.yaml"
Mode = Literal["switch", "flow"]


class _VideoConfig(msgspec.Struct, forbid_unknown_fields=True):
    width: int = 1920
    height: int = 1080
    fps: int = 30
    background: str = "#FAF8F1"
    line_color: str = "#287D9F"
    line_x_ratio: float = 0.35
    line_width: int = 3
    content_height_ratio: float = 0.75


class _CardConfig(msgspec.Struct, forbid_unknown_fields=True):
    pdf: str
    audio: str
    symbolic: str
    route: RouteOverride | None = None
    anchors: AnchorOverride | None = None
    staffs: StaffOverride | None = None
    modes: tuple[Mode, ...] = ("switch", "flow")
    preview: float | None = None
    debug_images: bool = False
    workdir: str | None = None
    out_dir: str = "build"
    video: _VideoConfig | None = None


@dataclass(frozen=True, slots=True)
class Card:
    """One parsed input card, with paths resolved against the card's directory."""

    name: str
    inputs: pipeline.Inputs
    spec: VideoSpec
    modes: tuple[Mode, ...]
    preview: float | None
    debug_images: bool
    workdir: Path
    out_dir: Path


def _card_name(path: Path) -> str:
    return path.parent.name if path.name == CARD_NAME else path.stem


def _video_spec(path: Path, config: _VideoConfig | None) -> VideoSpec:
    config = config or _VideoConfig()
    if config.width <= 0 or config.height <= 0:
        raise InputError(f"{path}: video width and height must be positive")
    if config.width % 2 or config.height % 2:
        raise InputError(f"{path}: video width and height must be even")
    if config.fps <= 0:
        raise InputError(f"{path}: video fps must be positive")
    if config.line_width <= 0:
        raise InputError(f"{path}: video line_width must be positive")
    if not 0.0 < config.line_x_ratio < 1.0:
        raise InputError(f"{path}: line_x_ratio must be between 0 and 1")
    if not 0.0 < config.content_height_ratio <= 1.0:
        raise InputError(f"{path}: content_height_ratio must be between 0 and 1")
    return VideoSpec(
        width=config.width,
        height=config.height,
        fps=config.fps,
        background=config.background,
        line_color=config.line_color,
        line_x_ratio=config.line_x_ratio,
        line_width=config.line_width,
        content_height_ratio=config.content_height_ratio,
    )


def read_card(path: Path) -> Card:
    """Read one YAML input card and resolve its relative paths."""
    path = Path(path).resolve()
    if not path.is_file():
        raise InputError(f"input card not found: {path}")
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        config = msgspec.convert(payload, type=_CardConfig)
    except OSError as error:
        raise InputError(f"cannot read input card {path}: {error}") from error
    except yaml.YAMLError as error:
        raise InputError(f"input card {path} is not valid YAML: {error}") from error
    except msgspec.ValidationError as error:
        raise InputError(f"input card {path} is invalid: {error}") from error

    base = path.parent

    def resolve(value: str) -> Path:
        target = Path(value)
        return target if target.is_absolute() else (base / target).resolve()

    inputs = pipeline.Inputs(
        pdf=resolve(config.pdf),
        audio=resolve(config.audio),
        symbolic=resolve(config.symbolic),
        route=config.route,
        anchors=config.anchors,
        staffs=config.staffs,
    )
    inputs.validate()
    modes = tuple(dict.fromkeys(config.modes))
    if not modes:
        raise InputError(f"{path}: modes must name at least one of switch and flow")

    def output_path(value: str) -> Path:
        target = Path(value)
        return target if target.is_absolute() else Path.cwd() / target

    return Card(
        name=_card_name(path),
        inputs=inputs,
        spec=_video_spec(path, config.video),
        modes=modes,
        preview=config.preview,
        debug_images=config.debug_images,
        workdir=(
            output_path(config.workdir)
            if config.workdir is not None
            else Path.cwd() / "build" / inputs.pdf.stem
        ),
        out_dir=output_path(config.out_dir),
    )


def find_cards(directory: Path) -> list[Path]:
    """The input cards of a corpus: one ``card.yaml`` in every case directory."""
    directory = Path(directory)
    if not directory.is_dir():
        raise InputError(f"corpus directory not found: {directory}")
    cards = sorted(
        case / CARD_NAME
        for case in directory.iterdir()
        if case.is_dir() and (case / CARD_NAME).is_file()
    )
    if not cards:
        raise InputError(f"no {CARD_NAME} found in case directories of {directory}")
    return cards

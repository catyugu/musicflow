"""YAML input cards: path resolution, video settings and corpus discovery."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from support import card_file, measure, musicxml, note

from musicflow import card, model, pipeline
from musicflow.errors import InputError


def case_inputs(directory: Path) -> pipeline.Inputs:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "score.pdf").write_bytes(b"%PDF-1.4 synthetic")
    (directory / "take.mp3").write_bytes(b"synthetic recording")
    symbolic = musicxml(
        directory / "score.musicxml",
        [measure(1, note("C", 4), attributes=True)],
    )
    return pipeline.Inputs(directory / "score.pdf", directory / "take.mp3", symbolic)


def test_card_resolves_relative_paths_and_video_settings(tmp_path: Path) -> None:
    directory = tmp_path / "piece"
    case_inputs(directory)
    path = directory / "card.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "pdf": "score.pdf",
                "audio": "take.mp3",
                "symbolic": "score.musicxml",
                "modes": ["flow"],
                "preview": 2.5,
                "debug_images": True,
                "workdir": "work",
                "out_dir": "out",
                "video": {
                    "width": 640,
                    "height": 360,
                    "fps": 24,
                    "content_height_ratio": 0.7,
                },
            }
        ),
        encoding="utf-8",
    )
    work = card.read_card(path)
    assert work.name == "piece"
    assert work.inputs == pipeline.Inputs(
        directory / "score.pdf", directory / "take.mp3", directory / "score.musicxml"
    )
    assert (work.spec.width, work.spec.height, work.spec.fps) == (640, 360, 24)
    assert work.spec.content_height_ratio == 0.7
    assert work.modes == ("flow",)
    assert (work.preview, work.debug_images) == (2.5, True)
    assert (work.workdir, work.out_dir) == (Path.cwd() / "work", Path.cwd() / "out")

    named = directory / "alternative.yaml"
    named.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    assert card.read_card(named).name == "alternative"


def test_card_rejects_unknown_fields_and_invalid_video_settings(tmp_path: Path) -> None:
    directory = tmp_path / "piece"
    inputs = case_inputs(directory)
    path = card_file(directory, inputs)

    for fields in (
        {"unknown": 1},
        {"modes": []},
        {"video": {"width": 1000, "height": 1001}},
        {"video": {"content_height_ratio": 0}},
        {"video": {"content_height_ratio": 1.5}},
        {"video": {"line_x_ratio": -0.1}},
        {"route": {"spans": [[1, "2"]]}},
        {"anchors": {"anchors": [["a", 1.0]]}},
        {"staffs": {"systems": [[1, 1.5, 3]]}},
    ):
        payload = {
            "pdf": str(inputs.pdf),
            "audio": str(inputs.audio),
            "symbolic": str(inputs.symbolic),
            **fields,
        }
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        with pytest.raises(InputError):
            card.read_card(path)
    with pytest.raises(InputError, match="not found"):
        card.read_card(tmp_path / "absent.yaml")


def test_card_embeds_manual_corrections(tmp_path: Path) -> None:
    directory = tmp_path / "piece"
    inputs = case_inputs(directory)
    path = card_file(
        directory,
        inputs,
        route={"spans": [[1, 2]]},
        anchors={"anchors": [[0.0, 0.0], [4.0, 2.0]]},
        staffs={"systems": [[1, 1, 1]]},
    )
    work = card.read_card(path)
    assert work.inputs.route == model.RouteOverride(spans=((1, 2),))
    assert work.inputs.anchors == model.AnchorOverride(anchors=((0.0, 0.0), (4.0, 2.0)))
    assert work.inputs.staffs == model.StaffOverride(systems=((1, 1, 1),))


def test_find_cards_reads_one_card_per_case_directory(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    for name in ("beta", "alpha"):
        inputs = case_inputs(corpus / name)
        card_file(corpus / name, inputs)
    (corpus / "notes").mkdir()
    assert [path.parent.name for path in card.find_cards(corpus)] == ["alpha", "beta"]
    with pytest.raises(InputError, match="corpus directory not found"):
        card.find_cards(tmp_path / "absent")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InputError, match=r"card\.yaml"):
        card.find_cards(empty)

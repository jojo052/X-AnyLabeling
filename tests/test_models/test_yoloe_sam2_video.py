from pathlib import Path

import pytest
from PIL import Image

pytest.importorskip("lap")

from anylabeling.services.auto_labeling.video_annotation_scheduler import (
    VideoFrameAnnotation,
)
from anylabeling.services.auto_labeling.yoloe_sam2_video import (
    YOLOESAM2Video,
)


class FakeScheduler:
    """Record sequence restarts without loading YOLOE or SAM 2."""

    def __init__(self) -> None:
        self.sequence_id = None
        self.text_prompt = ""
        self.frame_index = -1
        self.starts: list[tuple[str, str]] = []
        self.processed: list[int] = []

    def start_sequence(self, sequence_id: str, text_prompt: str) -> None:
        """Reset the fake temporal state."""
        self.sequence_id = sequence_id
        self.text_prompt = text_prompt
        self.frame_index = -1
        self.starts.append((sequence_id, text_prompt))

    def process_frame(
        self,
        frame: object,
        frame_index: int,
        supplemental_detections: object = None,
    ) -> VideoFrameAnnotation:
        """Accept one strictly sequential frame."""
        del frame, supplemental_detections
        if frame_index != self.frame_index + 1:
            raise ValueError("non-sequential frame")
        self.frame_index = frame_index
        self.processed.append(frame_index)
        return VideoFrameAnnotation(
            frame_index=frame_index,
            observations={},
            sources={},
            keyframe=frame_index == 0,
        )

    def review_queue(self) -> list[dict[str, object]]:
        """Return an empty review queue for metadata conversion."""
        return []


def _model() -> YOLOESAM2Video:
    """Construct the composite wrapper without loading inference backends."""
    model = YOLOESAM2Video.__new__(YOLOESAM2Video)
    model.scheduler = FakeScheduler()
    model._sequence_directory = None
    model._last_filename = None
    model.temporal_ball = None
    model.replace = True
    return model


def _frame(path: Path) -> str:
    """Create a small RGB frame and return its path."""
    Image.new("RGB", (8, 6), "white").save(path)
    return str(path)


def test_prompt_change_restarts_sequence_and_drops_old_temporal_state(
    tmp_path: Path,
) -> None:
    """Changing the vocabulary should begin a clean sequence at frame zero."""
    model = _model()
    first = _frame(tmp_path / "frame_0001.jpg")
    second = _frame(tmp_path / "frame_0002.jpg")

    model.predict_shapes(object(), first, "player.ball", True, 0)
    model.predict_shapes(object(), second, "player.ball", True, 1)
    result = model.predict_shapes(object(), second, "ball", True, 1)

    assert model.scheduler.processed == [0, 1, 0]
    assert [prompt for _, prompt in model.scheduler.starts] == [
        "player.ball",
        "ball",
    ]
    assert result.metadata["frame_index"] == 0


def test_repeating_or_reversing_interactive_frame_restarts_sequence(
    tmp_path: Path,
) -> None:
    """Interactive navigation should not corrupt camera memory ordering."""
    model = _model()
    first = _frame(tmp_path / "frame_0001.jpg")
    second = _frame(tmp_path / "frame_0002.jpg")

    model.predict_shapes(object(), first, "player", True)
    model.predict_shapes(object(), second, "player", True)
    model.predict_shapes(object(), second, "player", True)
    model.predict_shapes(object(), first, "player", True)

    assert model.scheduler.processed == [0, 1, 0, 0]
    assert len(model.scheduler.starts) == 3

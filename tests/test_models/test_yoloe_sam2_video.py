from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

pytest.importorskip("lap")

from anylabeling.services.auto_labeling.video_annotation_scheduler import (
    VideoFrameAnnotation,
)
from anylabeling.services.auto_labeling.yoloe_sam2_video import (
    YOLOESAM2Video,
)
from anylabeling.services.auto_labeling.video_tracking import (
    QUALITY_MODEL_DISAGREEMENT,
    QualityEvent,
    VideoDetection,
)


class FakeScheduler:
    """Record sequence restarts without loading YOLOE or SAM 2."""

    def __init__(self) -> None:
        self.sequence_id = None
        self.text_prompt = ""
        self.frame_index = -1
        self.starts: list[tuple[str, str]] = []
        self.processed: list[int] = []
        self.supplemental: list[object] = []
        self.reset_count = 0

    def reset(self) -> None:
        """Record a complete sequence reset."""
        self.reset_count += 1
        self.sequence_id = None
        self.text_prompt = ""
        self.frame_index = -1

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
        del frame
        if frame_index != self.frame_index + 1:
            raise ValueError("non-sequential frame")
        self.frame_index = frame_index
        self.processed.append(frame_index)
        self.supplemental.append(supplemental_detections)
        return VideoFrameAnnotation(
            frame_index=frame_index,
            observations={},
            sources={},
            keyframe=frame_index == 0,
        )

    def review_queue(self) -> list[dict[str, object]]:
        """Return an empty review queue for metadata conversion."""
        return []


class FakeDetector:
    """Record detector tracker resets."""

    def __init__(self) -> None:
        self.reset_count = 0
        self.unload_count = 0

    def set_auto_labeling_reset_tracker(self) -> None:
        """Record one detector tracker reset."""
        self.reset_count += 1

    def unload(self) -> None:
        """Record one detector unload."""
        self.unload_count += 1


class FakeTemporalBall:
    """Return a configured temporal candidate and record lifecycle calls."""

    def __init__(self, detection: VideoDetection | None = None) -> None:
        self.detection = detection
        self.update_count = 0
        self.reset_count = 0

    def update(self, frame: np.ndarray) -> VideoDetection | None:
        """Return the configured candidate for one frame."""
        del frame
        self.update_count += 1
        return self.detection

    def reset(self) -> None:
        """Record a temporal-buffer reset."""
        self.reset_count += 1


def _model() -> YOLOESAM2Video:
    """Construct the composite wrapper without loading inference backends."""
    model = YOLOESAM2Video.__new__(YOLOESAM2Video)
    model.scheduler = FakeScheduler()
    model.detector = FakeDetector()
    model._sequence_directory = None
    model._last_filename = None
    model._autocast_context = None
    model.temporal_ball = None
    model.replace = True
    model.output_mode = "polygon"
    model.epsilon = 0.001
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


@pytest.mark.parametrize(
    ("relative_paths", "artificial_indices", "expected_indices"),
    [
        (
            ["frame_0001.jpg", "frame_0003.jpg"],
            [0, 1],
            [0, 0],
        ),
        (
            ["frame_0002.jpg", "frame_0001.jpg"],
            [0, 1],
            [0, 0],
        ),
        (
            [
                "clip_a/frame_0001.jpg",
                "clip_a/frame_0002.jpg",
                "clip_b/frame_0001.jpg",
            ],
            [0, 1, 2],
            [0, 1, 0],
        ),
        (
            [
                "clip/practice_a_0001.jpg",
                "clip/practice_b_0002.jpg",
            ],
            [0, 1],
            [0, 0],
        ),
        (
            ["clip/alpha.jpg", "clip/beta.jpg", "clip/gamma.jpg"],
            [0, 1, 2],
            [0, 1, 2],
        ),
    ],
    ids=[
        "numeric-gap",
        "reverse-order",
        "directory-change",
        "filename-prefix-change",
        "unparseable-fallback",
    ],
)
def test_explicit_frame_index_does_not_bypass_filename_sequence_boundaries(
    tmp_path: Path,
    relative_paths: list[str],
    artificial_indices: list[int],
    expected_indices: list[int],
) -> None:
    """Resolve sequence frames from filenames before artificial indices."""
    model = _model()
    frames = []
    for relative_path in relative_paths:
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        frames.append(_frame(path))

    for artificial_index, frame in zip(artificial_indices, frames):
        model.predict_shapes(object(), frame, "player", True, artificial_index)

    assert model.scheduler.processed == expected_indices
    assert len(model.scheduler.starts) == expected_indices.count(0)


def test_annotation_conversion_preserves_identity_and_review_metadata() -> (
    None
):
    """Convert a scheduler observation without losing identity metadata."""
    model = _model()
    model.scheduler.sequence_id = "clip-a"
    mask = np.zeros((20, 20), dtype=bool)
    mask[4:12, 5:14] = True
    observation = VideoDetection(
        bbox=np.asarray([5, 4, 14, 12], dtype=np.float64),
        label="vehicle",
        score=0.87,
        class_id=3,
        mask=mask,
    )
    event = QualityEvent(
        event_type=QUALITY_MODEL_DISAGREEMENT,
        start_frame=4,
        end_frame=4,
        track_id=9,
        severity=0.8,
    )
    annotation = VideoFrameAnnotation(
        frame_index=4,
        observations={9: observation},
        sources={9: "sam2_propagation"},
        keyframe=False,
        events=[event],
    )

    polygon = model._annotation_to_shapes(annotation)[0]
    assert polygon.shape_type == "polygon"
    assert polygon.group_id == 9
    assert polygon.label == "vehicle"
    assert polygon.score == pytest.approx(0.87)
    assert polygon.other_data == {
        "track_source": "sam2_propagation",
        "sequence_id": "clip-a",
        "frame_index": 4,
        "keyframe": False,
        "needs_review": True,
        "review_reasons": [QUALITY_MODEL_DISAGREEMENT],
        "review_status": "pending",
    }

    model.output_mode = "rectangle"
    rectangle = model._annotation_to_shapes(annotation)[0]
    assert rectangle.shape_type == "rectangle"
    assert rectangle.group_id == 9
    assert len(rectangle.points) == 4

    metadata = model._annotation_metadata(annotation)
    assert metadata["frame_index"] == 4
    assert metadata["sources"] == {9: "sam2_propagation"}
    assert metadata["events"] == [
        {
            "type": QUALITY_MODEL_DISAGREEMENT,
            "start_frame": 4,
            "end_frame": 4,
            "track_id": 9,
            "severity": 0.8,
            "metrics": {},
        }
    ]
    assert metadata["review_required"] is True
    assert metadata["review_reasons"] == [QUALITY_MODEL_DISAGREEMENT]


def test_reset_tracker_clears_both_backends_and_sequence_paths() -> None:
    """Reset the scheduler, detector tracker, and wrapper path state."""
    model = _model()
    temporal = FakeTemporalBall()
    model.temporal_ball = temporal
    model._sequence_directory = "/frames/clip-a"
    model._last_filename = "/frames/clip-a/frame_001.jpg"

    model.set_auto_labeling_reset_tracker()

    assert model.scheduler.reset_count == 1
    assert model.detector.reset_count == 1
    assert temporal.reset_count == 1
    assert model._sequence_directory is None
    assert model._last_filename is None


def test_temporal_candidate_is_forwarded_and_reset_with_sequence(
    tmp_path: Path,
) -> None:
    """The wrapper should reset the causal buffer and pass its candidate."""
    model = _model()
    candidate = VideoDetection(
        bbox=np.asarray((1, 1, 4, 4), dtype=np.float64),
        label="basketball",
        score=0.8,
        class_id=1,
        source="temporal_ball",
    )
    temporal = FakeTemporalBall(candidate)
    model.temporal_ball = temporal
    frame = _frame(tmp_path / "frame_0001.jpg")

    model.predict_shapes(object(), frame, "person.basketball", True, 0)

    assert temporal.reset_count == 1
    assert temporal.update_count == 1
    forwarded = model.scheduler.supplemental[-1]
    assert isinstance(forwarded, list)
    assert forwarded == [candidate]


def test_unload_releases_temporal_detector_and_existing_backends() -> None:
    """Unload should clear all three stateful inference components."""
    model = _model()
    temporal = FakeTemporalBall()
    model.temporal_ball = temporal

    model.unload()

    assert model.scheduler.reset_count == 1
    assert temporal.reset_count == 1
    assert model.temporal_ball is None
    assert model.detector.unload_count == 1


def test_bc_config_keeps_generic_detector_defaults() -> None:
    """Expose B/C recovery controls without basketball experiment settings."""
    config_path = (
        Path(__file__).parents[2]
        / "anylabeling/configs/auto_labeling"
        / "yoloe_11s_sam2_tiny_video.yaml"
    )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["input_height"] == 640
    assert config["input_width"] == 640
    assert config["conf_threshold"] == pytest.approx(0.25)
    assert config["class_conf_thresholds"] == {}
    assert config["propagation_guard_labels"] == [
        "ball",
        "basketball",
        "sports ball",
    ]
    assert config["propagation_occluder_labels"] == ["person", "player"]
    assert config["propagation_max_occluder_overlap"] == pytest.approx(1.0)
    assert config["retired_track_ttl"] == 150
    assert config["supplemental_nms_iou_threshold"] == pytest.approx(0.50)
    assert config["temporal_ball_enabled"] is False
    assert config["temporal_ball_model_path"] == ""

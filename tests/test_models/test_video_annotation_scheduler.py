"""Tests for the YOLOE and SAM 2 video scheduler."""

from collections import deque

import numpy as np
import pytest

from anylabeling.services.auto_labeling.sam2_video_adapter import (
    SAM2VideoAdapter,
)
from anylabeling.services.auto_labeling.video_annotation_scheduler import (
    VideoSchedulerConfig,
    YOLOESAM2Scheduler,
)
from anylabeling.services.auto_labeling.video_tracking import (
    QUALITY_CLASS_JITTER,
    QUALITY_DUPLICATE_TRACK,
    QUALITY_MODEL_DISAGREEMENT,
    QUALITY_TRACK_BREAK,
    VideoDetection,
)
from examples.grounding.yoloe.run_yoloe_sam2_video import (
    build_config as build_cli_config,
    parse_args as parse_cli_args,
)


def _mask(x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Create a small rectangular binary mask.

    Args:
        x1 (int): Left coordinate.
        y1 (int): Top coordinate.
        x2 (int): Right coordinate, exclusive.
        y2 (int): Bottom coordinate, exclusive.

    Returns:
        np.ndarray: A ``32 x 32`` mask.
    """
    result = np.zeros((32, 32), dtype=np.float32)
    result[y1:y2, x1:x2] = 1.0
    return result


def _detection(
    label: str,
    bbox: tuple[int, int, int, int],
    class_id: int,
    source: str = "yoloe",
) -> VideoDetection:
    """Create a detector observation with a matching mask.

    Args:
        label (str): Class label.
        bbox (tuple[int, int, int, int]): ``xyxy`` box.
        class_id (int): Numeric class ID.
        source (str): Detector family name.

    Returns:
        VideoDetection: Test observation.
    """
    return VideoDetection(
        bbox=np.asarray(bbox, dtype=np.float64),
        label=label,
        score=0.9,
        class_id=class_id,
        mask=_mask(*bbox).astype(bool),
        source=source,
    )


class FakeDetector:
    """Return one preconfigured detection list per scheduler keyframe."""

    def __init__(self, outputs: list[list[VideoDetection]]) -> None:
        """Initialize queued outputs.

        Args:
            outputs (list[list[VideoDetection]]): Keyframe observations.
        """
        self.outputs = deque(outputs)
        self.calls: list[str] = []

    def __call__(
        self, frame: np.ndarray, text_prompt: str
    ) -> list[VideoDetection]:
        """Return the next keyframe output.

        Args:
            frame (np.ndarray): Current frame.
            text_prompt (str): Active vocabulary.

        Returns:
            list[VideoDetection]: Next configured result.
        """
        del frame
        self.calls.append(text_prompt)
        return self.outputs.popleft() if self.outputs else []


class FakeCameraPredictor:
    """Minimal SAM 2 camera predictor with explicit object masks."""

    def __init__(self, track_outputs: list[dict[int, np.ndarray]]) -> None:
        """Initialize propagation outputs.

        Args:
            track_outputs (list[dict[int, np.ndarray]]): Masks per frame.
        """
        self.track_outputs = deque(track_outputs)
        self.object_masks: dict[int, np.ndarray] = {}
        self.frame_idx = 0
        self.add_calls: list[tuple[int, int]] = []
        self.reinitialize_calls: list[tuple[int, int]] = []
        self.reset_count = 0
        self.preflight_count = 0
        self.condition_state = {"tracking_has_started": False}

    def load_first_frame(self, frame: np.ndarray) -> None:
        """Start the fake sequence.

        Args:
            frame (np.ndarray): First frame.
        """
        del frame
        self.frame_idx = 0

    def add_new_prompt(
        self,
        frame_idx: int,
        obj_id: int,
        bbox: np.ndarray,
    ) -> tuple[int, list[int], list[np.ndarray]]:
        """Register or refresh one object.

        Args:
            frame_idx (int): Current adapter frame.
            obj_id (int): Explicit object ID.
            bbox (np.ndarray): Prompt box.

        Returns:
            tuple: SAM-compatible prompt output.
        """
        flat = np.asarray(bbox).reshape(-1).astype(int)
        if (
            obj_id not in self.object_masks
            and self.condition_state["tracking_has_started"]
        ):
            raise RuntimeError("Cannot add new object after tracking starts")
        self.object_masks[obj_id] = _mask(*flat.tolist())
        call = (frame_idx, obj_id)
        if any(existing_id == obj_id for _, existing_id in self.add_calls):
            self.reinitialize_calls.append(call)
        self.add_calls.append(call)
        object_ids = sorted(self.object_masks, reverse=True)
        return (
            frame_idx,
            object_ids,
            [self.object_masks[item] for item in object_ids],
        )

    def track(self, frame: np.ndarray) -> tuple[list[int], list[np.ndarray]]:
        """Return the next configured propagation output.

        Args:
            frame (np.ndarray): Next frame.

        Returns:
            tuple: Object IDs and aligned masks.
        """
        del frame
        self.frame_idx += 1
        self.condition_state["tracking_has_started"] = True
        if self.track_outputs:
            self.object_masks = self.track_outputs.popleft()
        object_ids = sorted(self.object_masks, reverse=True)
        return object_ids, [self.object_masks[item] for item in object_ids]

    def propagate_in_video_preflight(self) -> None:
        """Commit corrections added after tracking has started."""
        self.preflight_count += 1
        self.condition_state["tracking_has_started"] = True

    def reset_state(self) -> None:
        """Clear fake predictor state."""
        self.reset_count += 1
        self.object_masks = {}
        self.frame_idx = 0
        self.condition_state["tracking_has_started"] = False


def _scheduler(
    detector_outputs: list[list[VideoDetection]],
    track_outputs: list[dict[int, np.ndarray]],
    **config_values: object,
) -> tuple[YOLOESAM2Scheduler, FakeDetector, FakeCameraPredictor]:
    """Build a scheduler with fake detector and SAM 2 backends.

    Args:
        detector_outputs (list[list[VideoDetection]]): Keyframe detections.
        track_outputs (list[dict[int, np.ndarray]]): Propagated masks.
        **config_values (object): Scheduler configuration overrides.

    Returns:
        tuple: Scheduler and both fake backends.
    """
    detector = FakeDetector(detector_outputs)
    predictor = FakeCameraPredictor(track_outputs)
    adapter = SAM2VideoAdapter(predictor)
    config = VideoSchedulerConfig(**config_values)
    scheduler = YOLOESAM2Scheduler(detector, adapter, config=config)
    scheduler.start_sequence("video", "player.ball")
    return scheduler, detector, predictor


def test_cli_keeps_baseline_defaults_and_accepts_experimental_thresholds() -> (
    None
):
    """The explicit 1280 run should match its class-threshold YAML values."""
    required_args = [
        "--video",
        "video.mp4",
        "--output",
        "output",
        "--yoloe-model",
        "yoloe.pt",
        "--yoloe-pf-model",
        "yoloe-pf.pt",
        "--embedding-model",
        "embedding.pt",
        "--sam2-model",
        "sam2.pt",
    ]

    baseline = build_cli_config(parse_cli_args(required_args))
    experimental = build_cli_config(
        parse_cli_args(
            [
                *required_args,
                "--input-size",
                "1280",
                "--conf",
                "0.10",
                "--class-conf-threshold",
                "person=0.25",
                "--class-conf-threshold",
                "basketball=0.10",
                "--class-conf-threshold",
                "basketball hoop=0.20",
            ]
        )
    )

    assert baseline["input_height"] == 640
    assert baseline["input_width"] == 640
    assert baseline["conf_threshold"] == 0.25
    assert baseline["class_conf_thresholds"] == {}
    assert experimental["input_height"] == 1280
    assert experimental["input_width"] == 1280
    assert experimental["conf_threshold"] == 0.10
    assert experimental["class_conf_thresholds"] == {
        "person": 0.25,
        "basketball": 0.10,
        "basketball hoop": 0.20,
    }


@pytest.mark.parametrize(
    ("prompt", "label", "class_id"),
    [
        ("person,basketball,basketball hoop", "basketball", 1),
        ("basketball.person.basketball hoop", "basketball", 0),
        ("sports ball.person.basketball hoop", "sports ball", 0),
    ],
)
def test_cli_validates_enabled_temporal_label_against_prompt_index(
    prompt: str,
    label: str,
    class_id: int,
) -> None:
    """An enabled temporal checkpoint should share YOLOE class semantics."""
    required_args = [
        "--video",
        "video.mp4",
        "--output",
        "output",
        "--yoloe-model",
        "yoloe.pt",
        "--yoloe-pf-model",
        "yoloe-pf.pt",
        "--embedding-model",
        "embedding.pt",
        "--sam2-model",
        "sam2.pt",
        "--temporal-ball-model",
        "temporal.pt",
    ]

    config = build_cli_config(
        parse_cli_args(
            [
                *required_args,
                "--prompt",
                prompt,
                "--temporal-ball-label",
                label,
                "--temporal-ball-class-id",
                str(class_id),
            ]
        )
    )

    assert config["temporal_ball_enabled"] is True
    assert config["temporal_ball_label"] == label
    assert config["temporal_ball_class_id"] == class_id


@pytest.mark.parametrize(
    ("prompt", "label", "class_id", "message"),
    [
        (
            "person.basketball.basketball hoop",
            "basketball",
            0,
            "must match the --prompt label",
        ),
        (
            "basketball.person.basketball hoop",
            "basketball",
            3,
            "must be a zero-based index",
        ),
        (
            "basketball.person",
            "basketball",
            -1,
            "must be a zero-based index",
        ),
    ],
)
def test_cli_rejects_invalid_enabled_temporal_prompt_mapping(
    prompt: str,
    label: str,
    class_id: int,
    message: str,
) -> None:
    """Invalid temporal prompt mappings should fail before model loading."""
    args = parse_cli_args(
        [
            "--video",
            "video.mp4",
            "--output",
            "output",
            "--yoloe-model",
            "yoloe.pt",
            "--yoloe-pf-model",
            "yoloe-pf.pt",
            "--embedding-model",
            "embedding.pt",
            "--sam2-model",
            "sam2.pt",
            "--prompt",
            prompt,
            "--temporal-ball-model",
            "temporal.pt",
            "--temporal-ball-label",
            label,
            "--temporal-ball-class-id",
            str(class_id),
        ]
    )

    with pytest.raises(ValueError, match=message):
        build_cli_config(args)


def test_cli_skips_temporal_prompt_validation_for_baseline() -> None:
    """Disabled temporal inference should preserve prior baseline behavior."""
    args = parse_cli_args(
        [
            "--video",
            "video.mp4",
            "--output",
            "output",
            "--yoloe-model",
            "yoloe.pt",
            "--yoloe-pf-model",
            "yoloe-pf.pt",
            "--embedding-model",
            "embedding.pt",
            "--sam2-model",
            "sam2.pt",
            "--prompt",
            "person.basketball",
            "--temporal-ball-label",
            "different-label",
            "--temporal-ball-class-id",
            "99",
        ]
    )

    config = build_cli_config(args)

    assert config["temporal_ball_enabled"] is False
    assert config["temporal_ball_label"] == "different-label"
    assert config["temporal_ball_class_id"] == 99


def test_sports_ball_is_guarded_by_default() -> None:
    """The common COCO ball label should receive propagation safeguards."""
    assert "sports ball" in VideoSchedulerConfig().propagation_guard_labels


def test_periodic_detection_and_intermediate_propagation_keep_identity() -> (
    None
):
    """SAM propagation should keep IDs between scheduled detector frames."""
    player = _detection("player", (2, 2, 8, 12), 0)
    shifted = _detection("player", (3, 2, 9, 12), 0)
    scheduler, detector, _ = _scheduler(
        [[player], [shifted]],
        [{1: _mask(3, 2, 9, 12)}, {1: _mask(3, 2, 9, 12)}],
        detection_interval=2,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    first = scheduler.process_frame(frame, 0)
    middle = scheduler.process_frame(frame, 1)
    keyframe = scheduler.process_frame(frame, 2)

    assert list(first.observations) == [1]
    assert list(middle.observations) == [1]
    assert list(keyframe.observations) == [1]
    assert middle.sources[1] == "sam2_propagation"
    assert detector.calls == ["player.ball", "player.ball"]


def test_temporal_candidate_does_not_make_yoloe_keyframe() -> None:
    """An auxiliary candidate should enter SAM without changing keyframe."""
    player = _detection("player", (2, 2, 8, 12), 0)
    temporal_ball = _detection(
        "ball", (20, 4, 24, 8), 1, source="temporal_ball"
    )
    scheduler, detector, predictor = _scheduler(
        [[player]],
        [{1: player.mask}],
        detection_interval=20,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    second = scheduler.process_frame(
        frame, 1, supplemental_detections=[temporal_ball]
    )

    assert second.keyframe is False
    assert detector.calls == ["player.ball"]
    assert second.sources[2] == "temporal_ball_new_sam2_object"
    assert predictor.reset_count == 1
    assert scheduler.tracks[2].last_detector_frame == -1
    assert scheduler.tracks[2].last_reliable_bbox is None
    assert scheduler.tracks[2].last_reliable_frame == -1


def test_yoloe_suppresses_overlapping_same_class_temporal_candidate() -> None:
    """Same-object temporal evidence should not create a duplicate identity."""
    ball = _detection("ball", (4, 4, 10, 10), 1)
    temporal_ball = _detection(
        "ball", (5, 4, 11, 10), 1, source="temporal_ball"
    )
    scheduler, _, _ = _scheduler(
        [[ball]],
        [],
        supplemental_nms_iou_threshold=0.50,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    first = scheduler.process_frame(
        frame, 0, supplemental_detections=[temporal_ball]
    )

    assert list(first.observations) == [1]
    assert list(scheduler.tracks) == [1]
    assert first.sources[1] == "yoloe_new_sam2_object"
    assert scheduler.tracks[1].last_reliable_frame == 0


def test_yoloe_claims_existing_identity_before_temporal_candidate() -> None:
    """YOLOE should keep the old ID when both sources can match it."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    moved_ball = _detection("ball", (7, 4, 11, 8), 1)
    temporal_ball = _detection("ball", (4, 4, 8, 8), 1, source="temporal_ball")
    scheduler, _, _ = _scheduler(
        [[ball], [moved_ball]],
        [{1: ball.mask}],
        detection_interval=1,
        reinitialize_cooldown=0,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    second = scheduler.process_frame(
        frame, 1, supplemental_detections=[temporal_ball]
    )

    assert second.sources[1] == "yoloe_reinitialized_sam2"
    assert scheduler.tracks[1].last_detector_frame == 1
    np.testing.assert_array_equal(
        scheduler.tracks[1].last_reliable_bbox, moved_ball.bbox
    )


def test_temporal_candidate_cannot_confirm_rejected_ball_propagation() -> None:
    """B protection should require YOLOE evidence before keeping a mask."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    player = _detection("player", (2, 2, 18, 28), 0)
    temporal_ball = _detection("ball", (4, 4, 8, 8), 1, source="temporal_ball")
    scheduler, detector, _ = _scheduler(
        [[ball, player], [player]],
        [{1: player.mask, 2: player.mask}],
        detection_interval=20,
        propagation_max_area_ratio=4.0,
        propagation_max_occluder_overlap=0.65,
        propagation_occluder_check_interval=1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    occluded = scheduler.process_frame(
        frame, 1, supplemental_detections=[temporal_ball]
    )

    assert occluded.keyframe is True
    assert len(detector.calls) == 2
    assert 1 not in occluded.observations
    assert scheduler.tracks[1].lost_frames == 1


def test_temporal_match_preserves_yoloe_reliable_history() -> None:
    """Temporal correction should not become a YOLOE motion reference."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    temporal_ball = _detection(
        "ball", (8, 4, 12, 8), 1, source="temporal_ball"
    )
    scheduler, detector, _ = _scheduler(
        [[ball]],
        [{1: ball.mask}],
        detection_interval=20,
        reinitialize_cooldown=0,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    corrected = scheduler.process_frame(
        frame, 1, supplemental_detections=[temporal_ball]
    )

    assert corrected.keyframe is False
    assert detector.calls == ["player.ball"]
    assert corrected.sources[1] == "temporal_ball_reinitialized_sam2"
    assert scheduler.tracks[1].last_detector_frame == 0
    assert scheduler.tracks[1].last_reliable_frame == 0
    np.testing.assert_array_equal(
        scheduler.tracks[1].last_reliable_bbox, ball.bbox
    )


def test_reordered_detector_results_do_not_swap_group_ids() -> None:
    """Hungarian association should be independent of detector ordering."""
    player = _detection("player", (2, 2, 8, 12), 0)
    ball = _detection("ball", (20, 4, 24, 8), 1)
    scheduler, _, _ = _scheduler(
        [[player, ball], [ball, player]],
        [{1: player.mask, 2: ball.mask}],
        detection_interval=1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    first = scheduler.process_frame(frame, 0)
    second = scheduler.process_frame(frame, 1)

    first_ids = {
        item.label: track_id for track_id, item in first.observations.items()
    }
    second_ids = {
        item.label: track_id for track_id, item in second.observations.items()
    }
    assert first_ids == second_ids == {"player": 1, "ball": 2}


def test_new_object_is_registered_after_sequence_start() -> None:
    """A later YOLOE discovery should be registered at the current frame."""
    player = _detection("player", (2, 2, 8, 12), 0)
    ball = _detection("ball", (20, 4, 24, 8), 1)
    scheduler, _, predictor = _scheduler(
        [[player], [player, ball]],
        [{1: player.mask}, {1: player.mask}],
        detection_interval=2,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    third = scheduler.process_frame(frame, 2)

    assert {item.label for item in third.observations.values()} == {
        "player",
        "ball",
    }
    assert (0, 2) in predictor.add_calls
    assert predictor.reset_count == 1


def test_drift_reseeds_same_identity_and_queues_disagreement() -> None:
    """Detector-to-mask drift should restart SAM with the original ID."""
    player = _detection("player", (2, 2, 8, 12), 0)
    scheduler, _, predictor = _scheduler(
        [[player], [player]],
        [{1: _mask(18, 18, 25, 30)}],
        detection_interval=1,
        association_center_threshold=5.0,
        association_iou_threshold=0.0,
        reinitialize_iou_threshold=0.5,
        reinitialize_cooldown=0,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    second = scheduler.process_frame(frame, 1)

    assert list(second.observations) == [1]
    assert second.sources[1] == "yoloe_reinitialized_sam2"
    assert predictor.reset_count == 1
    assert predictor.add_calls[-1] == (0, 1)
    assert any(
        event.event_type == QUALITY_MODEL_DISAGREEMENT
        for event in second.events
    )


def test_ball_drift_to_person_is_rejected_and_reseeded_with_same_id() -> None:
    """A person-sized ball mask should be replaced under its original ID."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    moved_ball = _detection("ball", (14, 4, 18, 8), 1)
    player = _detection("player", (2, 2, 18, 28), 0)
    scheduler, detector, predictor = _scheduler(
        [[ball, player], [moved_ball, player]],
        [{1: player.mask, 2: player.mask}],
        detection_interval=20,
        reinitialize_cooldown=0,
        propagation_max_area_ratio=4.0,
        propagation_max_occluder_overlap=0.65,
        propagation_occluder_check_interval=1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    corrected = scheduler.process_frame(frame, 1)

    assert corrected.keyframe is True
    assert len(detector.calls) == 2
    assert corrected.observations[1].label == "ball"
    assert corrected.sources[1] == "yoloe_reinitialized_sam2"
    assert predictor.reset_count == 1
    assert (0, 1) in predictor.add_calls[-2:]
    assert any(
        event.event_type == QUALITY_MODEL_DISAGREEMENT
        and event.metrics.get("reason") == "untrusted_sam2_propagation"
        for event in corrected.events
    )


def test_unconfirmed_drift_suppresses_polluted_ball_mask() -> None:
    """A rejected ball propagation should not survive a detector miss."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    player = _detection("player", (2, 2, 18, 28), 0)
    scheduler, detector, predictor = _scheduler(
        [[ball, player], [player]],
        [{1: player.mask, 2: player.mask}],
        detection_interval=20,
        propagation_max_area_ratio=4.0,
        propagation_max_occluder_overlap=0.65,
        propagation_occluder_check_interval=1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    occluded = scheduler.process_frame(frame, 1)

    assert occluded.keyframe is True
    assert len(detector.calls) == 2
    assert list(occluded.observations) == [2]
    assert scheduler.tracks[1].last_bbox.tolist() == [4.0, 4.0, 8.0, 8.0]
    assert scheduler.tracks[1].lost_frames == 1
    assert predictor.reset_count == 0
    assert any(
        event.event_type == QUALITY_MODEL_DISAGREEMENT
        and event.metrics.get("reason") == "untrusted_sam2_propagation"
        for event in occluded.events
    )


def test_person_overlap_with_ball_detection_keeps_propagation() -> None:
    """Detector confirmation should preserve a plausible overlapping ball."""
    ball = _detection("ball", (6, 6, 10, 10), 1)
    player = _detection("player", (2, 2, 18, 28), 0)
    scheduler, detector, predictor = _scheduler(
        [[ball, player], [ball, player]],
        [{1: ball.mask, 2: player.mask}],
        detection_interval=20,
        propagation_max_occluder_overlap=0.65,
        propagation_occluder_check_interval=1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    overlapping = scheduler.process_frame(frame, 1)

    assert overlapping.keyframe is True
    assert len(detector.calls) == 2
    assert list(overlapping.observations) == [1, 2]
    assert overlapping.sources[1] == "sam2_propagation"
    assert scheduler.tracks[1].lost_frames == 0
    assert predictor.reset_count == 0


def test_person_overlap_without_ball_detection_suppresses_ball() -> None:
    """An overlapping ball mask should be hidden without detector support."""
    ball = _detection("ball", (6, 6, 10, 10), 1)
    player = _detection("player", (2, 2, 18, 28), 0)
    scheduler, detector, _ = _scheduler(
        [[ball, player], [player]],
        [{1: ball.mask, 2: player.mask}],
        detection_interval=20,
        propagation_max_occluder_overlap=0.65,
        propagation_occluder_check_interval=1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    occluded = scheduler.process_frame(frame, 1)

    assert occluded.keyframe is True
    assert len(detector.calls) == 2
    assert list(occluded.observations) == [2]
    assert scheduler.tracks[1].lost_frames == 1
    assert any(
        event.event_type == QUALITY_MODEL_DISAGREEMENT
        and event.metrics.get("reason") == "possible_person_occlusion"
        for event in occluded.events
    )


def test_polluted_ball_retires_then_reactivates_with_original_id() -> None:
    """B rejection followed by C recovery should preserve one ball ID."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    player = _detection("player", (2, 2, 18, 28), 0)
    scheduler, detector, predictor = _scheduler(
        [
            [ball, player],
            [player],
            [player],
            [ball, player],
        ],
        [
            {1: player.mask, 2: player.mask},
            {1: player.mask, 2: player.mask},
            {2: player.mask},
        ],
        detection_interval=20,
        max_lost_frames=1,
        propagation_max_area_ratio=4.0,
        propagation_max_occluder_overlap=0.65,
        propagation_occluder_check_interval=1,
        retired_track_ttl=150,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    first_miss = scheduler.process_frame(frame, 1)
    second_miss = scheduler.process_frame(frame, 2)

    assert 1 not in first_miss.observations
    assert 1 not in second_miss.observations
    assert list(scheduler.retired_tracks) == [1]
    assert scheduler.retired_tracks[1].retired_frame == 2

    rediscovered = scheduler.process_frame(frame, 3, force_detect=True)

    assert sorted(rediscovered.observations) == [1, 2]
    assert rediscovered.sources[1] == "yoloe_reactivated_sam2"
    assert sorted(scheduler.tracks) == [1, 2]
    assert scheduler.retired_tracks == {}
    assert len(detector.calls) == 4
    assert predictor.reset_count == 1
    assert predictor.add_calls[-2:] == [(0, 1), (0, 2)]


def test_class_jitter_keeps_canonical_label_and_enters_review_queue() -> None:
    """A one-frame class change should retain ID and canonical output label."""
    player = _detection("player", (2, 2, 8, 12), 0)
    referee = _detection("referee", (2, 2, 8, 12), 2)
    scheduler, _, _ = _scheduler(
        [[player], [referee]],
        [{1: player.mask}],
        detection_interval=1,
        class_mismatch_iou_threshold=0.5,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    second = scheduler.process_frame(frame, 1)

    assert second.observations[1].label == "player"
    assert any(
        event.event_type == QUALITY_CLASS_JITTER for event in second.events
    )
    assert scheduler.review_queue()[0]["status"] == "pending"


def test_missing_masks_force_redetection_and_create_track_break() -> None:
    """A persistent propagation loss should create a review segment."""
    player = _detection("player", (2, 2, 8, 12), 0)
    scheduler, detector, _ = _scheduler(
        [[player], []],
        [{}, {}],
        detection_interval=20,
        max_lost_frames=1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    third = scheduler.process_frame(frame, 2)

    assert len(detector.calls) == 2
    assert any(
        event.event_type == QUALITY_TRACK_BREAK for event in third.events
    )
    queue = scheduler.review_queue()
    assert queue
    assert queue[0]["track_ids"] == [1]


def test_retired_track_recovers_same_class_within_ttl() -> None:
    """A compatible rediscovery should reactivate the retired identity."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    scheduler, detector, _ = _scheduler(
        [[ball], [], [ball]],
        [{}, {1: ball.mask}],
        detection_interval=20,
        max_lost_frames=0,
        retired_track_ttl=150,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    assert scheduler.tracks == {}
    assert list(scheduler.retired_tracks) == [1]

    rediscovered = scheduler.process_frame(frame, 2, force_detect=True)

    assert list(rediscovered.observations) == [1]
    assert rediscovered.sources[1] == "yoloe_reactivated_sam2"
    assert list(scheduler.tracks) == [1]
    assert scheduler.retired_tracks == {}
    assert len(detector.calls) == 3
    assert not any(
        event.event_type == QUALITY_TRACK_BREAK
        for event in rediscovered.events
    )
    assert (
        sum(
            event.event_type == QUALITY_TRACK_BREAK
            for event in scheduler.quality.events
        )
        == 1
    )


def test_temporal_reactivation_reports_source_without_rewriting_history() -> (
    None
):
    """Temporal evidence may restore an ID without becoming YOLOE history."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    temporal_ball = _detection("ball", (5, 4, 9, 8), 1, source="temporal_ball")
    scheduler, _, _ = _scheduler(
        [[ball], []],
        [{}, {1: temporal_ball.mask}],
        detection_interval=20,
        max_lost_frames=0,
        retired_track_ttl=150,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    recovered = scheduler.process_frame(
        frame, 2, supplemental_detections=[temporal_ball]
    )

    assert list(recovered.observations) == [1]
    assert recovered.sources[1] == "temporal_ball_reactivated_sam2"
    assert scheduler.tracks[1].last_detector_frame == 0
    assert scheduler.tracks[1].last_reliable_frame == 0
    np.testing.assert_array_equal(
        scheduler.tracks[1].last_reliable_bbox, ball.bbox
    )


def test_yoloe_reactivates_retired_identity_before_temporal_candidate() -> (
    None
):
    """YOLOE should claim a retired ID before supplemental evidence."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    moved_ball = _detection("ball", (7, 4, 11, 8), 1)
    temporal_ball = _detection("ball", (4, 4, 8, 8), 1, source="temporal_ball")
    scheduler, _, _ = _scheduler(
        [[ball], [], [moved_ball]],
        [{}, {}],
        detection_interval=20,
        max_lost_frames=0,
        retired_track_ttl=150,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    recovered = scheduler.process_frame(
        frame,
        2,
        force_detect=True,
        supplemental_detections=[temporal_ball],
    )

    assert recovered.sources[1] == "yoloe_reactivated_sam2"
    assert scheduler.tracks[1].last_detector_frame == 2
    np.testing.assert_array_equal(
        scheduler.tracks[1].last_reliable_bbox, moved_ball.bbox
    )


def test_retired_track_gets_new_identity_at_ttl_plus_one() -> None:
    """A rediscovery one frame after the TTL should allocate a new ID."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    scheduler, _, _ = _scheduler(
        [[ball], [], [ball]],
        [{}, {}, {}, {}],
        detection_interval=20,
        max_lost_frames=0,
        retired_track_ttl=2,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    scheduler.process_frame(frame, 2)
    scheduler.process_frame(frame, 3)
    rediscovered = scheduler.process_frame(frame, 4, force_detect=True)

    assert list(rediscovered.observations) == [2]
    assert list(scheduler.tracks) == [2]
    assert scheduler.retired_tracks == {}


def test_retired_ttl_starts_at_retirement_with_nonzero_lost_window() -> None:
    """Lost-frame grace should not consume the post-retirement TTL."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    scheduler, _, _ = _scheduler(
        [[ball], [], [], [], [ball]],
        [{}, {}, {}, {}, {1: ball.mask}],
        detection_interval=20,
        max_lost_frames=2,
        retired_track_ttl=2,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    scheduler.process_frame(frame, 2)
    scheduler.process_frame(frame, 3)
    assert scheduler.retired_tracks[1].retired_frame == 3

    scheduler.process_frame(frame, 4)
    rediscovered = scheduler.process_frame(frame, 5, force_detect=True)

    assert list(rediscovered.observations) == [1]
    assert rediscovered.sources[1] == "yoloe_reactivated_sam2"
    assert scheduler.retired_tracks == {}


def test_retired_track_rejects_class_mismatch() -> None:
    """A different class at the same position should receive a new ID."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    player = _detection("player", (4, 4, 8, 8), 0)
    scheduler, _, _ = _scheduler(
        [[ball], [], [player]],
        [{}, {}],
        detection_interval=20,
        max_lost_frames=0,
        retired_track_ttl=150,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    rediscovered = scheduler.process_frame(frame, 2, force_detect=True)

    assert list(rediscovered.observations) == [2]
    assert rediscovered.observations[2].label == "player"
    assert list(scheduler.tracks) == [2]
    assert list(scheduler.retired_tracks) == [1]


def test_reactivation_cost_selects_one_correct_same_label_identity() -> None:
    """Motion and retirement age should select one unique old ball ID."""
    older_ball = _detection("ball", (2, 4, 6, 8), 1)
    newer_ball = _detection("ball", (10, 4, 14, 8), 1)
    rediscovered_ball = _detection("ball", (9, 4, 13, 8), 1)
    scheduler, _, predictor = _scheduler(
        [
            [older_ball, newer_ball],
            [newer_ball],
            [],
            [rediscovered_ball],
        ],
        [
            {2: newer_ball.mask},
            {},
            {},
        ],
        detection_interval=20,
        max_lost_frames=0,
        retired_track_ttl=10,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    scheduler.process_frame(frame, 2)

    assert scheduler.retired_tracks[1].retired_frame == 1
    assert scheduler.retired_tracks[2].retired_frame == 2

    rediscovered = scheduler.process_frame(frame, 3, force_detect=True)

    assert list(rediscovered.observations) == [2]
    assert rediscovered.sources[2] == "yoloe_reactivated_sam2"
    assert list(scheduler.tracks) == [2]
    assert list(scheduler.retired_tracks) == [1]
    assert predictor.reset_count == 1
    assert predictor.add_calls[-1] == (0, 2)


def test_converged_masks_retire_duplicate_track() -> None:
    """Near-identical propagated masks should emit one stable identity."""
    first_ball = _detection("ball", (2, 2, 8, 8), 1)
    second_ball = _detection("ball", (20, 20, 26, 26), 1)
    converged = _mask(10, 10, 16, 16)
    scheduler, _, _ = _scheduler(
        [[first_ball, second_ball]],
        [{1: converged, 2: converged}],
        detection_interval=20,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    second = scheduler.process_frame(frame, 1)

    assert list(second.observations) == [1]
    assert list(scheduler.tracks) == [1]
    assert any(
        event.event_type == QUALITY_DUPLICATE_TRACK and event.track_id == 2
        for event in second.events
    )


def test_reset_clears_identity_and_review_state() -> None:
    """Starting another sequence should not leak IDs or review events."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    scheduler, _, _ = _scheduler(
        [[ball], []],
        [{}],
        detection_interval=20,
        max_lost_frames=0,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    assert list(scheduler.retired_tracks) == [1]

    scheduler.start_sequence("video-2", "player")

    assert scheduler.frame_index == -1
    assert scheduler.tracks == {}
    assert scheduler.retired_tracks == {}
    assert scheduler.review_queue() == []

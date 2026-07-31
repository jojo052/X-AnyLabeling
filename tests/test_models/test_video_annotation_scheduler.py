"""Tests for the YOLOE and SAM 2 video scheduler."""

from collections import deque

import numpy as np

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
) -> VideoDetection:
    """Create a detector observation with a matching mask.

    Args:
        label (str): Class label.
        bbox (tuple[int, int, int, int]): ``xyxy`` box.
        class_id (int): Numeric class ID.

    Returns:
        VideoDetection: Test observation.
    """
    return VideoDetection(
        bbox=np.asarray(bbox, dtype=np.float64),
        label=label,
        score=0.9,
        class_id=class_id,
        mask=_mask(*bbox).astype(bool),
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


def test_temporal_candidate_enters_scheduler_without_forcing_yoloe() -> None:
    """A per-frame temporal ball candidate should reuse normal ID handling."""
    player = _detection("player", (2, 2, 8, 12), 0)
    temporal_ball = VideoDetection(
        bbox=np.asarray((20, 4, 24, 8), dtype=np.float64),
        label="ball",
        score=0.8,
        class_id=1,
        mask=None,
        source="temporal_ball",
    )
    scheduler, detector, predictor = _scheduler(
        [[player]],
        [{1: player.mask}],
        detection_interval=15,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    second = scheduler.process_frame(
        frame, 1, supplemental_detections=[temporal_ball]
    )

    assert detector.calls == ["player.ball"]
    assert {item.label for item in second.observations.values()} == {
        "player",
        "ball",
    }
    assert second.sources[2] == "temporal_ball_new_sam2_object"
    assert predictor.reset_count == 1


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


def test_retired_track_recovers_identity_within_150_frames() -> None:
    """A compatible rediscovery should reactivate the retired identity."""
    player = _detection("player", (2, 2, 8, 12), 0)
    later_player = _detection("player", (2, 2, 8, 12), 0)
    scheduler, detector, _ = _scheduler(
        [[player], [], [later_player]],
        [{}, {}, {}, {1: later_player.mask}],
        detection_interval=20,
        max_lost_frames=1,
        retired_track_ttl=150,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    scheduler.process_frame(frame, 2)
    assert scheduler.tracks == {}
    assert list(scheduler.retired_tracks) == [1]

    rediscovered = scheduler.process_frame(frame, 3, force_detect=True)
    scheduler.process_frame(frame, 4)

    assert list(rediscovered.observations) == [1]
    assert rediscovered.sources[1] == "yoloe_reactivated_sam2"
    assert list(scheduler.tracks) == [1]
    assert scheduler.retired_tracks == {}
    assert len(detector.calls) == 3


def test_expired_retired_track_allocates_a_new_identity() -> None:
    """A rediscovery after the recovery TTL should receive a new ID."""
    ball = _detection("ball", (2, 2, 6, 6), 1)
    scheduler, _, _ = _scheduler(
        [[ball], [], [], [ball]],
        [{}, {}, {}],
        detection_interval=20,
        max_lost_frames=1,
        retired_track_ttl=0,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    scheduler.process_frame(frame, 2)
    rediscovered = scheduler.process_frame(frame, 3, force_detect=True)

    assert list(rediscovered.observations) == [2]
    assert list(scheduler.tracks) == [2]
    assert scheduler.retired_tracks == {}


def test_retired_track_ttl_starts_when_track_enters_pool() -> None:
    """The full retention window should begin on the retirement frame."""
    ball = _detection("ball", (2, 2, 6, 6), 1)
    scheduler, _, _ = _scheduler(
        [[ball], []],
        [{}, {}],
        detection_interval=20,
        max_lost_frames=1,
        retired_track_ttl=150,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.process_frame(frame, 1)
    scheduler.process_frame(frame, 2)
    assert scheduler.retired_tracks[1].retired_frame == 2

    scheduler._expire_retired_tracks(152)
    assert list(scheduler.retired_tracks) == [1]

    scheduler._expire_retired_tracks(153)
    assert scheduler.retired_tracks == {}


def test_ball_drift_to_person_is_rejected_and_reseeded_on_same_frame() -> None:
    """An implausibly enlarged ball mask should not replace track state."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    moved_ball = _detection("ball", (14, 4, 18, 8), 1)
    person_mask = _mask(2, 2, 18, 28)
    scheduler, detector, predictor = _scheduler(
        [[ball], [moved_ball]],
        [{1: person_mask}],
        detection_interval=20,
        reinitialize_cooldown=10,
        propagation_max_area_ratio=4.0,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    scheduler.tracks[1].last_reinitialize_frame = 0
    corrected = scheduler.process_frame(frame, 1)

    assert corrected.keyframe is True
    assert len(detector.calls) == 2
    assert list(corrected.observations) == [1]
    assert corrected.sources[1] == "yoloe_reinitialized_sam2"
    assert predictor.reset_count == 1
    assert predictor.add_calls[-1] == (0, 1)
    assert any(
        event.event_type == QUALITY_MODEL_DISAGREEMENT
        and event.metrics.get("reason") == "untrusted_sam2_propagation"
        for event in corrected.events
    )


def test_rejected_ball_mask_does_not_pollute_track_when_detector_misses() -> (
    None
):
    """A SAM restart should not reinsert a rejected detector miss."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    hoop = _detection("hoop", (20, 4, 28, 12), 2)
    person_mask = _mask(2, 2, 18, 28)
    scheduler, detector, predictor = _scheduler(
        [[ball], [hoop]],
        [{1: person_mask}],
        detection_interval=20,
        propagation_max_area_ratio=4.0,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    rejected = scheduler.process_frame(frame, 1)

    assert rejected.keyframe is True
    assert 1 not in rejected.observations
    assert 2 in rejected.observations
    assert len(detector.calls) == 2
    assert predictor.reset_count == 1
    assert scheduler.tracks[1].last_seen_frame == 0
    np.testing.assert_array_equal(scheduler.tracks[1].last_bbox, ball.bbox)


def test_person_overlap_with_detector_confirmation_keeps_propagation() -> None:
    """A detected ball beside a person should not trigger a SAM restart."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    person = _detection("person", (2, 2, 18, 28), 0)
    absorbed_ball = _mask(4, 4, 8, 8)
    person_mask = _mask(2, 2, 18, 28)
    scheduler, detector, predictor = _scheduler(
        [[ball, person], [ball, person]],
        [{1: absorbed_ball, 2: person_mask}],
        detection_interval=20,
        propagation_max_area_ratio=10.0,
        propagation_max_center_jump=10.0,
        propagation_max_occluder_overlap=0.60,
        propagation_occluder_check_interval=1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    corrected = scheduler.process_frame(frame, 1)

    assert corrected.keyframe is True
    assert len(detector.calls) == 2
    assert corrected.sources[1] == "sam2_propagation"
    assert predictor.reset_count == 0
    assert not any(
        event.metrics.get("reason") == "possible_person_occlusion"
        for event in corrected.events
    )


def test_person_overlap_without_ball_detection_suppresses_old_id() -> None:
    """A SAM restart should not reinsert an unconfirmed occluded ball."""
    ball = _detection("ball", (4, 4, 8, 8), 1)
    person = _detection("person", (2, 2, 18, 28), 0)
    hoop = _detection("hoop", (20, 4, 28, 12), 2)
    absorbed_ball = _mask(8, 8, 12, 12)
    person_mask = _mask(2, 2, 18, 28)
    scheduler, detector, predictor = _scheduler(
        [[ball, person], [person, hoop]],
        [{1: absorbed_ball, 2: person_mask}],
        detection_interval=20,
        propagation_max_area_ratio=10.0,
        propagation_max_center_jump=10.0,
        propagation_max_occluder_overlap=0.60,
        propagation_occluder_check_interval=1,
    )
    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    scheduler.process_frame(frame, 0)
    occluded = scheduler.process_frame(frame, 1)

    assert occluded.keyframe is True
    assert 1 not in occluded.observations
    assert 2 in occluded.observations
    assert len(detector.calls) == 2
    assert predictor.reset_count == 1
    assert scheduler.tracks[1].last_seen_frame == 0
    assert any(
        event.metrics.get("reason") == "possible_person_occlusion"
        for event in occluded.events
    )


def test_retired_identity_requires_matching_class() -> None:
    """A different class at the same location should receive a new ID."""
    player = _detection("player", (2, 2, 8, 12), 0)
    ball = _detection("ball", (2, 2, 8, 12), 1)
    scheduler, _, _ = _scheduler(
        [[player], [ball]],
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
    assert rediscovered.observations[2].label == "ball"
    assert list(scheduler.retired_tracks) == [1]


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
    player = _detection("player", (2, 2, 8, 12), 0)
    scheduler, _, _ = _scheduler([[player]], [], detection_interval=1)
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    scheduler.process_frame(frame, 0)

    scheduler.start_sequence("video-2", "player")

    assert scheduler.frame_index == -1
    assert scheduler.tracks == {}
    assert scheduler.retired_tracks == {}
    assert scheduler.review_queue() == []

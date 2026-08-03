import unittest
from typing import Optional, Sequence

import numpy as np

from anylabeling.services.auto_labeling.video_tracking import (
    QUALITY_AREA_JUMP,
    QUALITY_BBOX_DRIFT,
    QUALITY_CENTER_JUMP,
    QUALITY_CLASS_JITTER,
    QUALITY_MASK_DRIFT,
    QUALITY_MODEL_DISAGREEMENT,
    QUALITY_TRACK_BREAK,
    QualityEvent,
    QualityThresholds,
    SequenceState,
    VideoDetection,
    bbox_area_ratio,
    bbox_iou,
    evaluate_model_disagreement,
    mask_iou,
    merge_review_segments,
    normalized_center_jump,
)


def make_detection(
    bbox: Sequence[float] = (0, 0, 10, 10),
    label: str = "ball",
    score: float = 0.9,
    class_id: int = 0,
    mask: Optional[np.ndarray] = None,
) -> VideoDetection:
    """Build a compact video detection for unit tests.

    Args:
        bbox (Sequence[float]): Bounding box in ``xyxy`` coordinates.
        label (str): Detection class label.
        score (float): Detection confidence.
        class_id (int): Numeric detection class.
        mask (Optional[np.ndarray]): Optional instance mask.

    Returns:
        VideoDetection: Validated detection fixture.
    """
    return VideoDetection(
        bbox=np.asarray(bbox, dtype=np.float32),
        label=label,
        score=score,
        class_id=class_id,
        mask=mask,
    )


class TestVideoGeometry(unittest.TestCase):
    def test_bbox_metrics(self) -> None:
        """Box metrics should report known geometric values."""
        first = np.array([0, 0, 10, 10], dtype=np.float32)
        second = np.array([5, 0, 15, 10], dtype=np.float32)

        self.assertAlmostEqual(bbox_iou(first, second), 1 / 3)
        self.assertEqual(bbox_area_ratio(first, second), 1.0)
        self.assertAlmostEqual(
            normalized_center_jump(first, second), 5 / np.sqrt(200)
        )

    def test_mask_iou(self) -> None:
        """Mask IoU should handle overlap and empty masks."""
        first = np.array([[1, 1], [0, 0]], dtype=np.uint8)
        second = np.array([[0, 1], [1, 0]], dtype=np.uint8)

        self.assertAlmostEqual(mask_iou(first, second), 1 / 3)
        self.assertEqual(mask_iou(np.zeros((2, 2)), np.zeros((2, 2))), 1.0)

    def test_invalid_detection_is_rejected(self) -> None:
        """Malformed detection values should fail during construction."""
        with self.assertRaisesRegex(ValueError, "positive width"):
            make_detection(bbox=(0, 0, 0, 10))
        with self.assertRaisesRegex(ValueError, "range"):
            make_detection(score=1.5)

    def test_detection_source_defaults_and_rejects_empty_value(self) -> None:
        """Model provenance should default to YOLOE and remain nonempty."""
        self.assertEqual(make_detection().source, "yoloe")
        with self.assertRaisesRegex(ValueError, "source"):
            VideoDetection(
                bbox=np.asarray((0, 0, 10, 10), dtype=np.float32),
                label="ball",
                score=0.9,
                class_id=0,
                source="",
            )


class TestSequenceState(unittest.TestCase):
    def test_track_ids_start_at_one_and_preserve_identity(self) -> None:
        """Allocated identities should start at one and remain stable."""
        state = SequenceState()

        first_id = state.register_track(0, make_detection())
        second_id = state.register_track(0, make_detection())
        state.update_track(first_id, 1, make_detection(bbox=(1, 0, 11, 10)))

        self.assertEqual(first_id, 1)
        self.assertEqual(second_id, 2)
        self.assertEqual(state.next_track_id, 3)
        self.assertEqual(state.tracks[first_id].frame_indices, [0, 1])
        self.assertEqual(len(state.tracks[first_id].detections), 2)

    def test_explicit_track_id_advances_allocator(self) -> None:
        """An explicit high identity should advance automatic allocation."""
        state = SequenceState()

        state.register_track(0, make_detection(), track_id=8)

        self.assertEqual(state.allocate_track_id(), 9)

    def test_transition_reports_all_temporal_quality_problems(self) -> None:
        """One bad transition should expose every configured issue type."""
        thresholds = QualityThresholds(
            min_bbox_iou=0.5,
            min_mask_iou=0.5,
            max_area_ratio=2.0,
            max_center_jump=0.5,
            class_jitter_window=3,
            class_jitter_changes=1,
            max_missing_frames=0,
            review_merge_gap=0,
        )
        state = SequenceState(thresholds=thresholds)
        first_mask = np.array([[1, 0], [0, 0]], dtype=np.uint8)
        second_mask = np.array([[0, 0], [0, 1]], dtype=np.uint8)
        track_id = state.register_track(0, make_detection(mask=first_mask))

        events = state.update_track(
            track_id,
            2,
            make_detection(
                bbox=(30, 30, 50, 50),
                label="player",
                class_id=1,
                mask=second_mask,
            ),
        )

        self.assertEqual(
            {event.event_type for event in events},
            {
                QUALITY_TRACK_BREAK,
                QUALITY_BBOX_DRIFT,
                QUALITY_AREA_JUMP,
                QUALITY_CENTER_JUMP,
                QUALITY_MASK_DRIFT,
                QUALITY_CLASS_JITTER,
            },
        )
        self.assertEqual(len(state.review_segments), 1)
        self.assertEqual(state.review_segments[0].start_frame, 0)
        self.assertEqual(state.review_segments[0].end_frame, 2)
        self.assertEqual(state.review_segments[0].track_ids, {track_id})

    def test_missing_frames_within_threshold_do_not_break_track(self) -> None:
        """Missing frames within tolerance should preserve continuity."""
        thresholds = QualityThresholds(
            min_bbox_iou=0.0,
            min_mask_iou=0.0,
            max_area_ratio=10.0,
            max_center_jump=10.0,
            max_missing_frames=2,
        )
        state = SequenceState(thresholds=thresholds)
        track_id = state.register_track(0, make_detection())

        events = state.update_track(track_id, 3, make_detection())

        self.assertNotIn(
            QUALITY_TRACK_BREAK, {event.event_type for event in events}
        )

    def test_stable_label_after_change_does_not_repeat_jitter_event(
        self,
    ) -> None:
        """A stable new label should not repeat an old jitter event."""
        thresholds = QualityThresholds(
            min_bbox_iou=0.0,
            min_mask_iou=0.0,
            max_area_ratio=10.0,
            max_center_jump=10.0,
            class_jitter_window=4,
            class_jitter_changes=1,
        )
        state = SequenceState(thresholds=thresholds)
        track_id = state.register_track(0, make_detection(label="ball"))

        first_events = state.update_track(
            track_id, 1, make_detection(label="player", class_id=1)
        )
        second_events = state.update_track(
            track_id, 2, make_detection(label="player", class_id=1)
        )

        self.assertIn(
            QUALITY_CLASS_JITTER,
            {event.event_type for event in first_events},
        )
        self.assertNotIn(
            QUALITY_CLASS_JITTER,
            {event.event_type for event in second_events},
        )

    def test_multi_model_disagreement_is_aggregated(self) -> None:
        """Peer misses and conflicting predictions should share one event."""
        thresholds = QualityThresholds(
            min_bbox_iou=0.0,
            min_mask_iou=0.0,
            max_area_ratio=10.0,
            max_center_jump=10.0,
            min_model_bbox_iou=0.5,
            min_model_mask_iou=0.5,
        )
        state = SequenceState(thresholds=thresholds)
        track_id = state.register_track(0, make_detection())

        events = state.update_track(
            track_id,
            1,
            make_detection(),
            model_detections={
                "sam2": None,
                "verifier": make_detection(
                    bbox=(30, 30, 40, 40),
                    label="player",
                    class_id=1,
                ),
            },
        )

        disagreement = next(
            event
            for event in events
            if event.event_type == QUALITY_MODEL_DISAGREEMENT
        )
        self.assertEqual(disagreement.severity, 1.0)
        self.assertEqual(
            disagreement.metrics["models"]["sam2"],
            ("missing_detection",),
        )
        self.assertEqual(
            set(disagreement.metrics["models"]["verifier"]),
            {"class", "bbox"},
        )

    def test_unknown_track_cannot_be_updated(self) -> None:
        """Updates should reject identities absent from sequence state."""
        with self.assertRaisesRegex(KeyError, "unknown track_id"):
            SequenceState().update_track(99, 0, make_detection())

    def test_trailing_track_break_is_reported_before_reappearance(
        self,
    ) -> None:
        """Explicit missing updates should flag a track that never returns."""
        thresholds = QualityThresholds(
            min_bbox_iou=0.0,
            min_mask_iou=0.0,
            max_area_ratio=10.0,
            max_center_jump=10.0,
            max_missing_frames=1,
        )
        state = SequenceState(thresholds=thresholds)
        track_id = state.register_track(0, make_detection())

        tolerated = state.mark_missing(track_id, 1)
        first_break = state.mark_missing(track_id, 2)
        continued_break = state.mark_missing(track_id, 3)
        reappearance = state.update_track(track_id, 4, make_detection())

        self.assertIsNone(tolerated)
        self.assertEqual(
            (first_break.start_frame, first_break.end_frame), (2, 2)
        )
        self.assertEqual(
            (continued_break.start_frame, continued_break.end_frame), (3, 3)
        )
        self.assertNotIn(
            QUALITY_TRACK_BREAK,
            {event.event_type for event in reappearance},
        )
        self.assertEqual(len(state.review_segments), 1)

    def test_recorded_track_break_reports_tail_and_later_independent_gap(
        self,
    ) -> None:
        """A scheduler break should suppress only its reported interval."""
        thresholds = QualityThresholds(
            min_bbox_iou=0.0,
            min_mask_iou=0.0,
            max_area_ratio=10.0,
            max_center_jump=10.0,
            max_missing_frames=1,
        )
        state = SequenceState(thresholds=thresholds)
        track_id = state.register_track(0, make_detection())
        state.record_event(
            QualityEvent(
                QUALITY_TRACK_BREAK,
                1,
                2,
                track_id,
                0.5,
                {"missing_frames": 2},
            )
        )

        first_reappearance = state.update_track(track_id, 5, make_detection())
        second_reappearance = state.update_track(track_id, 9, make_detection())

        first_tail = next(
            event
            for event in first_reappearance
            if event.event_type == QUALITY_TRACK_BREAK
        )
        self.assertEqual(
            (first_tail.start_frame, first_tail.end_frame), (3, 4)
        )
        second_break = next(
            event
            for event in second_reappearance
            if event.event_type == QUALITY_TRACK_BREAK
        )
        self.assertEqual(
            (second_break.start_frame, second_break.end_frame), (6, 8)
        )

    def test_track_history_is_bounded_by_jitter_window(self) -> None:
        """Quality state should not retain masks for the whole video."""
        thresholds = QualityThresholds(
            min_bbox_iou=0.0,
            min_mask_iou=0.0,
            max_area_ratio=10.0,
            max_center_jump=10.0,
            class_jitter_window=3,
        )
        state = SequenceState(thresholds=thresholds)
        track_id = state.register_track(0, make_detection())

        for frame_index in range(1, 8):
            state.update_track(track_id, frame_index, make_detection())

        self.assertEqual(state.tracks[track_id].frame_indices, [5, 6, 7])
        self.assertEqual(len(state.tracks[track_id].detections), 3)

    def test_public_model_disagreement_helper(self) -> None:
        """The standalone helper should support composite-model callers."""
        primary = make_detection()

        event = evaluate_model_disagreement(
            1,
            4,
            primary,
            {"sam2": None},
            QualityThresholds(),
        )

        self.assertIsNotNone(event)
        self.assertEqual(event.event_type, QUALITY_MODEL_DISAGREEMENT)


class TestReviewSegments(unittest.TestCase):
    def test_nearby_events_merge_across_tracks(self) -> None:
        """Nearby cross-track issues should form one review clip."""
        events = [
            QualityEvent("bbox_drift", 1, 1, 1, 0.5),
            QualityEvent("mask_drift", 3, 3, 2, 0.5),
            QualityEvent("track_break", 6, 7, 1, 0.5),
        ]

        segments = merge_review_segments(events, merge_gap=1)

        self.assertEqual(len(segments), 2)
        self.assertEqual(
            (segments[0].start_frame, segments[0].end_frame), (1, 3)
        )
        self.assertEqual(segments[0].track_ids, {1, 2})
        self.assertEqual(segments[0].event_types, {"bbox_drift", "mask_drift"})
        self.assertEqual(
            (segments[1].start_frame, segments[1].end_frame), (6, 7)
        )

    def test_zero_gap_merges_directly_adjacent_events(self) -> None:
        """Directly adjacent events should merge with zero normal gap."""
        events = [
            QualityEvent("bbox_drift", 4, 4, 1, 0.5),
            QualityEvent("mask_drift", 5, 5, 1, 0.5),
        ]

        segments = merge_review_segments(events, merge_gap=0)

        self.assertEqual(len(segments), 1)
        self.assertEqual(
            (segments[0].start_frame, segments[0].end_frame), (4, 5)
        )


if __name__ == "__main__":
    unittest.main()

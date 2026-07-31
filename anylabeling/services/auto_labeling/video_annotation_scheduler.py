"""YOLOE and SAM 2 scheduling for identity-consistent video annotation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .sam2_video_adapter import SAM2VideoAdapter
from .video_tracking import (
    QUALITY_CLASS_JITTER,
    QUALITY_DUPLICATE_TRACK,
    QUALITY_MODEL_DISAGREEMENT,
    QUALITY_TRACK_BREAK,
    QualityEvent,
    QualityThresholds,
    ReviewSegment,
    SequenceState,
    VideoDetection,
    bbox_iou,
    mask_iou,
    normalized_center_jump,
)

Detector = Callable[[np.ndarray, str], Sequence[VideoDetection]]


@dataclass(slots=True)
class VideoSchedulerConfig:
    """Configuration for periodic detection and temporal association.

    Attributes:
        detection_interval (int): Frames between scheduled YOLOE detections.
        association_iou_threshold (float): Minimum box overlap for a normal
            association.
        association_center_threshold (float): Maximum normalized center jump
            used as a fallback association gate.
        class_mismatch_iou_threshold (float): Spatial overlap required to keep
            an identity when the detector class changes.
        reinitialize_iou_threshold (float): Detector-to-SAM box IoU below
            which the SAM object is refreshed.
        reinitialize_mask_iou_threshold (float): Detector-to-SAM mask IoU
            below which the SAM object is refreshed.
        reinitialize_cooldown (int): Minimum frames between refreshes of one
            object.
        drift_patience (int): Consecutive bad detector checks required before
            refreshing an object.
        max_lost_frames (int): Missing propagated masks tolerated before a
            track-break review event is emitted.
        mask_threshold (float): SAM logits threshold for binary masks.
    """

    detection_interval: int = 15
    association_iou_threshold: float = 0.30
    association_center_threshold: float = 1.50
    class_mismatch_iou_threshold: float = 0.70
    reinitialize_iou_threshold: float = 0.50
    reinitialize_mask_iou_threshold: float = 0.50
    reinitialize_cooldown: int = 3
    drift_patience: int = 1
    max_lost_frames: int = 10
    mask_threshold: float = 0.0
    duplicate_mask_iou_threshold: float = 0.92
    duplicate_bbox_iou_threshold: float = 0.95
    cross_class_duplicate_iou_threshold: float = 0.98

    def __post_init__(self) -> None:
        """Validate scheduling thresholds.

        Raises:
            ValueError: If an interval or threshold is outside its range.
        """
        if self.detection_interval < 1:
            raise ValueError("detection_interval must be positive")
        probability_fields = (
            "association_iou_threshold",
            "class_mismatch_iou_threshold",
            "reinitialize_iou_threshold",
            "reinitialize_mask_iou_threshold",
            "duplicate_mask_iou_threshold",
            "duplicate_bbox_iou_threshold",
            "cross_class_duplicate_iou_threshold",
        )
        for name in probability_fields:
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in the range [0, 1]")
        if self.association_center_threshold < 0.0:
            raise ValueError(
                "association_center_threshold must be non-negative"
            )
        if self.reinitialize_cooldown < 0:
            raise ValueError("reinitialize_cooldown must be non-negative")
        if self.drift_patience < 1:
            raise ValueError("drift_patience must be positive")
        if self.max_lost_frames < 0:
            raise ValueError("max_lost_frames must be non-negative")


@dataclass(slots=True)
class RuntimeTrack:
    """Mutable scheduler state for one persistent object identity.

    Attributes:
        track_id (int): Stable identity written to ``Shape.group_id``.
        sam_object_id (int): Explicit identity registered in SAM 2.
        label (str): Canonical label retained through short class jitter.
        class_id (int): Canonical detector class ID.
        detector_score (float): Most recent YOLOE confidence.
        last_bbox (np.ndarray): Most recent output box.
        last_mask (Optional[np.ndarray]): Most recent output mask.
        last_seen_frame (int): Most recent frame with a valid mask or box.
        last_detector_frame (int): Most recent YOLOE keyframe.
        last_reinitialize_frame (int): Most recent SAM refresh frame.
        lost_frames (int): Consecutive frames without a usable output.
        drift_count (int): Consecutive bad keyframe comparisons.
        break_reported (bool): Whether the current loss span was queued.
    """

    track_id: int
    sam_object_id: int
    label: str
    class_id: int
    detector_score: float
    last_bbox: np.ndarray
    last_mask: Optional[np.ndarray]
    last_seen_frame: int
    last_detector_frame: int
    last_reinitialize_frame: int = -1_000_000
    lost_frames: int = 0
    drift_count: int = 0
    break_reported: bool = False


@dataclass(slots=True)
class VideoFrameAnnotation:
    """Identity-safe annotations and quality state for one frame.

    Attributes:
        frame_index (int): Zero-based sequence frame.
        observations (dict[int, VideoDetection]): Final observation per stable
            track ID.
        sources (dict[int, str]): Observation source per stable track ID.
        keyframe (bool): Whether YOLOE ran on this frame.
        events (list[QualityEvent]): New quality events from this frame.
        review_segments (list[ReviewSegment]): Current merged review queue.
    """

    frame_index: int
    observations: dict[int, VideoDetection]
    sources: dict[int, str]
    keyframe: bool
    events: list[QualityEvent] = field(default_factory=list)
    review_segments: list[ReviewSegment] = field(default_factory=list)


class YOLOESAM2Scheduler:
    """Coordinate periodic YOLOE discovery with SAM 2 propagation.

    The scheduler owns global track IDs. SAM 2 receives the same integer as
    its object ID, and all outputs are looked up through explicit object-ID
    maps. Detector ordering therefore cannot change persistent identities.

    Args:
        detector (Detector): Callable returning YOLOE observations.
        propagator (SAM2VideoAdapter): Stateful SAM 2 adapter.
        config (Optional[VideoSchedulerConfig]): Scheduling thresholds.
        quality_thresholds (Optional[QualityThresholds]): Review thresholds.
    """

    def __init__(
        self,
        detector: Detector,
        propagator: SAM2VideoAdapter,
        config: Optional[VideoSchedulerConfig] = None,
        quality_thresholds: Optional[QualityThresholds] = None,
    ) -> None:
        """Initialize an idle video scheduler.

        Args:
            detector (Detector): Open-vocabulary detector callback.
            propagator (SAM2VideoAdapter): SAM 2 video propagation adapter.
            config (Optional[VideoSchedulerConfig]): Scheduling thresholds.
            quality_thresholds (Optional[QualityThresholds]): Quality limits.
        """
        self.detector = detector
        self.propagator = propagator
        self.config = config or VideoSchedulerConfig()
        self.quality_thresholds = quality_thresholds or QualityThresholds(
            max_missing_frames=self.config.max_lost_frames
        )
        self.sequence_id: Optional[str] = None
        self.text_prompt = ""
        self.frame_index = -1
        self.tracks: dict[int, RuntimeTrack] = {}
        self.quality = SequenceState(thresholds=self.quality_thresholds)
        self._force_redetect = False

    def start_sequence(self, sequence_id: str, text_prompt: str) -> None:
        """Reset temporal state and declare a new video sequence.

        Args:
            sequence_id (str): Stable video or frame-directory identifier.
            text_prompt (str): Dot-separated open-vocabulary class prompt.

        Raises:
            ValueError: If either identifier is empty.
        """
        if not sequence_id.strip():
            raise ValueError("sequence_id must not be empty")
        if not text_prompt.strip():
            raise ValueError("text_prompt must not be empty")
        self.reset()
        self.sequence_id = sequence_id
        self.text_prompt = text_prompt

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        force_detect: bool = False,
    ) -> VideoFrameAnnotation:
        """Process one sequential video frame.

        Args:
            frame (np.ndarray): Current RGB frame.
            frame_index (int): Zero-based sequence position.
            force_detect (bool): Run YOLOE regardless of interval.

        Returns:
            VideoFrameAnnotation: Final observations and review state.

        Raises:
            RuntimeError: If ``start_sequence`` has not been called.
            ValueError: If frames arrive out of order.
        """
        if self.sequence_id is None:
            raise RuntimeError("start_sequence() must be called first")
        expected = self.frame_index + 1
        if frame_index != expected:
            raise ValueError(
                f"expected frame_index {expected}, received {frame_index}"
            )
        if frame is None:
            raise ValueError("frame must not be None")

        first_frame = frame_index == 0
        propagated: dict[int, np.ndarray] = {}
        if first_frame:
            self.propagator.start(frame)
        else:
            propagated = self._binary_masks(
                self.propagator.propagate(frame).mask_logits_by_object_id
            )

        keyframe = (
            first_frame
            or force_detect
            or self._force_redetect
            or frame_index % self.config.detection_interval == 0
        )
        detections = (
            list(self.detector(frame, self.text_prompt)) if keyframe else []
        )
        observations, sources, detector_matches, frame_events = (
            self._reconcile_frame(
                frame_index, propagated, detections, keyframe
            )
        )
        quality_events = self._update_quality(
            frame_index, observations, detector_matches
        )
        frame_events.extend(quality_events)
        self.frame_index = frame_index
        self._force_redetect = any(
            track.lost_frames > 0 for track in self.tracks.values()
        )
        return VideoFrameAnnotation(
            frame_index=frame_index,
            observations=observations,
            sources=sources,
            keyframe=keyframe,
            events=frame_events,
            review_segments=list(self.quality.review_segments),
        )

    def reset(self) -> None:
        """Clear the active sequence, SAM state, identities, and review queue."""
        if self.propagator.started:
            self.propagator.reset()
        self.sequence_id = None
        self.text_prompt = ""
        self.frame_index = -1
        self.tracks = {}
        self.quality = SequenceState(thresholds=self.quality_thresholds)
        self._force_redetect = False

    def review_queue(self) -> list[dict[str, object]]:
        """Serialize the merged human-review queue.

        Returns:
            list[dict[str, object]]: JSON-compatible review intervals.
        """
        queue: list[dict[str, object]] = []
        for segment in self.quality.review_segments:
            queue.append(
                {
                    "sequence_id": self.sequence_id,
                    "start_frame": segment.start_frame,
                    "end_frame": segment.end_frame,
                    "track_ids": sorted(segment.track_ids),
                    "reasons": sorted(segment.event_types),
                    "severity": max(
                        (event.severity for event in segment.events),
                        default=0.0,
                    ),
                    "status": "pending",
                    "events": [
                        {
                            "type": event.event_type,
                            "start_frame": event.start_frame,
                            "end_frame": event.end_frame,
                            "track_id": event.track_id,
                            "severity": event.severity,
                            "metrics": event.metrics,
                        }
                        for event in segment.events
                    ],
                }
            )
        return queue

    def _reconcile_frame(  # noqa: C901
        self,
        frame_index: int,
        propagated: dict[int, np.ndarray],
        detections: list[VideoDetection],
        keyframe: bool,
    ) -> tuple[
        dict[int, VideoDetection],
        dict[int, str],
        dict[int, VideoDetection],
        list[QualityEvent],
    ]:
        """Associate detections, register new objects, and refresh drift.

        Args:
            frame_index (int): Current frame index.
            propagated (dict[int, np.ndarray]): SAM masks by object ID.
            detections (list[VideoDetection]): Current YOLOE detections.
            keyframe (bool): Whether detections were requested.

        Returns:
            tuple: Observations, source labels, detector matches, and events.
        """
        observations = self._observations_from_masks(propagated)
        sources = {track_id: "sam2_propagation" for track_id in observations}
        matches, _unmatched_tracks, unmatched_detections = self._associate(
            detections, observations
        )
        detector_matches: dict[int, VideoDetection] = {}
        events: list[QualityEvent] = []
        refresh_track_ids: set[int] = set()

        for track_id, detection_index in matches:
            detection = detections[detection_index]
            detector_matches[track_id] = detection
            track = self.tracks[track_id]
            track.last_detector_frame = frame_index
            track.detector_score = detection.score
            spatial_reference = observations.get(track_id)
            if detection.label != track.label:
                events.append(
                    self._record_event(
                        QualityEvent(
                            event_type=QUALITY_CLASS_JITTER,
                            start_frame=frame_index,
                            end_frame=frame_index,
                            track_id=track_id,
                            severity=1.0,
                            metrics={
                                "canonical_label": track.label,
                                "detector_label": detection.label,
                            },
                        )
                    )
                )
            needs_refresh, metrics = self._needs_reinitialize(
                track, detection, spatial_reference
            )
            if needs_refresh:
                track.drift_count += 1
                events.append(
                    self._record_event(
                        QualityEvent(
                            event_type=QUALITY_MODEL_DISAGREEMENT,
                            start_frame=frame_index,
                            end_frame=frame_index,
                            track_id=track_id,
                            severity=1.0 - float(metrics.get("bbox_iou", 0.0)),
                            metrics=metrics,
                        )
                    )
                )
            else:
                track.drift_count = 0

            cooldown_ready = (
                frame_index - track.last_reinitialize_frame
                >= self.config.reinitialize_cooldown
            )
            if (
                needs_refresh
                and track.drift_count >= self.config.drift_patience
                and cooldown_ready
            ):
                refresh_track_ids.add(track_id)
                observations[track_id] = self._canonical_detection(
                    track, detection
                )
                sources[track_id] = "yoloe_detection_pending_sam2_refresh"
                track.last_reinitialize_frame = frame_index
                track.drift_count = 0
            elif track_id not in observations:
                observations[track_id] = self._canonical_detection(
                    track, detection
                )
                sources[track_id] = "yoloe_detection"

        new_tracks: list[tuple[int, VideoDetection]] = []
        for detection_index in unmatched_detections:
            detection = detections[detection_index]
            track_id = self.quality.allocate_track_id()
            sam_object_id = track_id
            runtime = RuntimeTrack(
                track_id=track_id,
                sam_object_id=sam_object_id,
                label=detection.label,
                class_id=detection.class_id,
                detector_score=detection.score,
                last_bbox=detection.bbox.copy(),
                last_mask=(
                    detection.mask.copy()
                    if detection.mask is not None
                    else None
                ),
                last_seen_frame=frame_index,
                last_detector_frame=frame_index,
            )
            self.tracks[track_id] = runtime
            detector_matches[track_id] = detection
            new_tracks.append((track_id, detection))

        if new_tracks and frame_index == 0:
            for track_id, detection in new_tracks:
                track = self.tracks[track_id]
                prompt_result = self.propagator.add_object(
                    track.sam_object_id, bbox=detection.bbox
                )
                prompt_masks = self._binary_masks(
                    prompt_result.mask_logits_by_object_id
                )
                mask = prompt_masks.get(track.sam_object_id, detection.mask)
                observation = self._observation_from_mask(track, mask)
                if observation is None:
                    observation = detection
                observations[track_id] = observation
                sources[track_id] = "yoloe_new_sam2_object"
        elif new_tracks or refresh_track_ids:
            seed_boxes: dict[int, np.ndarray] = {}
            for track_id, track in self.tracks.items():
                detector_peer = detector_matches.get(track_id)
                current_observation = observations.get(track_id)
                if detector_peer is not None:
                    seed_boxes[track.sam_object_id] = detector_peer.bbox
                elif current_observation is not None:
                    seed_boxes[track.sam_object_id] = current_observation.bbox
                else:
                    seed_boxes[track.sam_object_id] = track.last_bbox

            restart_result = self.propagator.restart_current_frame(seed_boxes)
            restart_masks = self._binary_masks(
                restart_result.mask_logits_by_object_id
            )
            new_track_ids = {track_id for track_id, _ in new_tracks}
            for track_id, track in self.tracks.items():
                mask = restart_masks.get(track.sam_object_id)
                observation = self._observation_from_mask(track, mask)
                if observation is not None:
                    observations[track_id] = observation
                elif track_id in new_track_ids:
                    observations[track_id] = detector_matches[track_id]
                if track_id in new_track_ids:
                    sources[track_id] = "yoloe_new_sam2_object"
                elif track_id in refresh_track_ids:
                    sources[track_id] = "yoloe_reinitialized_sam2"
                elif track_id in observations:
                    sources[track_id] = (
                        "sam2_reseeded_for_new_object"
                        if new_tracks
                        else "sam2_reseeded_for_drift_correction"
                    )

        duplicate_events, duplicate_track_ids = self._suppress_duplicates(
            frame_index, observations, sources, detector_matches
        )
        events.extend(duplicate_events)

        tracks_to_remove: list[int] = []
        for track_id, track in self.tracks.items():
            observation = observations.get(track_id)
            if observation is None:
                track.lost_frames += 1
                if track.lost_frames > self.config.max_lost_frames:
                    if not track.break_reported:
                        start = max(
                            track.last_seen_frame + 1,
                            frame_index - track.lost_frames + 1,
                        )
                        events.append(
                            self._record_event(
                                QualityEvent(
                                    event_type=QUALITY_TRACK_BREAK,
                                    start_frame=start,
                                    end_frame=frame_index,
                                    track_id=track_id,
                                    severity=min(
                                        1.0,
                                        track.lost_frames
                                        / max(
                                            1,
                                            self.config.max_lost_frames + 1,
                                        ),
                                    ),
                                    metrics={
                                        "missing_frames": track.lost_frames
                                    },
                                )
                            )
                        )
                        track.break_reported = True
                    tracks_to_remove.append(track_id)
                continue
            track.last_bbox = observation.bbox.copy()
            track.last_mask = (
                observation.mask.copy()
                if observation.mask is not None
                else track.last_mask
            )
            track.last_seen_frame = frame_index
            track.lost_frames = 0
            track.break_reported = False
        tracks_to_remove.extend(duplicate_track_ids)
        for track_id in set(tracks_to_remove):
            self.tracks.pop(track_id, None)
        return observations, sources, detector_matches, events

    def _suppress_duplicates(
        self,
        frame_index: int,
        observations: dict[int, VideoDetection],
        sources: dict[int, str],
        detector_matches: dict[int, VideoDetection],
    ) -> tuple[list[QualityEvent], list[int]]:
        """Retire tracks whose propagated masks have converged.

        SAM can occasionally move several historical prompts onto the same
        visible object. Near-identical masks are therefore collapsed before
        they reach the label file. A current detector match wins; remaining
        ties prefer the track most recently confirmed by the detector and
        then the older stable ID.
        """
        events: list[QualityEvent] = []
        removed_track_ids: set[int] = set()
        track_ids = sorted(observations)
        for offset, first_id in enumerate(track_ids):
            if first_id in removed_track_ids:
                continue
            for second_id in track_ids[offset + 1 :]:
                if second_id in removed_track_ids:
                    continue
                first = observations[first_id]
                second = observations[second_id]
                box_overlap = bbox_iou(first.bbox, second.bbox)
                mask_overlap = 0.0
                if (
                    first.mask is not None
                    and second.mask is not None
                    and first.mask.shape == second.mask.shape
                ):
                    mask_overlap = mask_iou(first.mask, second.mask)
                same_class = first.label == second.label
                duplicate_threshold = (
                    self.config.duplicate_mask_iou_threshold
                    if same_class
                    else self.config.cross_class_duplicate_iou_threshold
                )
                if (
                    mask_overlap < duplicate_threshold
                    or box_overlap < self.config.duplicate_bbox_iou_threshold
                ):
                    continue
                winner_id, loser_id = self._choose_duplicate_winner(
                    first_id, second_id, detector_matches
                )
                removed_track_ids.add(loser_id)
                observations.pop(loser_id, None)
                sources.pop(loser_id, None)
                detector_matches.pop(loser_id, None)
                events.append(
                    self._record_event(
                        QualityEvent(
                            event_type=QUALITY_DUPLICATE_TRACK,
                            start_frame=frame_index,
                            end_frame=frame_index,
                            track_id=loser_id,
                            severity=max(mask_overlap, box_overlap),
                            metrics={
                                "kept_track_id": winner_id,
                                "removed_track_id": loser_id,
                                "bbox_iou": box_overlap,
                                "mask_iou": mask_overlap,
                                "same_class": same_class,
                            },
                        )
                    )
                )
                if loser_id == first_id:
                    first_id = winner_id
                    first = observations[winner_id]
        return events, sorted(removed_track_ids)

    def _choose_duplicate_winner(
        self,
        first_id: int,
        second_id: int,
        detector_matches: dict[int, VideoDetection],
    ) -> tuple[int, int]:
        """Choose the identity with the strongest current detector support."""

        def priority(track_id: int) -> tuple[int, int, float, int]:
            track = self.tracks[track_id]
            return (
                int(track_id in detector_matches),
                track.last_detector_frame,
                track.detector_score,
                -track_id,
            )

        if priority(first_id) >= priority(second_id):
            return first_id, second_id
        return second_id, first_id

    def _associate(
        self,
        detections: list[VideoDetection],
        propagated: dict[int, VideoDetection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Perform deterministic one-to-one detection-to-track matching.

        Args:
            detections (list[VideoDetection]): Current detector observations.
            propagated (dict[int, VideoDetection]): Current SAM observations.

        Returns:
            tuple: Accepted matches, unmatched track IDs, and unmatched
            detection indices.
        """
        track_ids = sorted(self.tracks)
        if not track_ids or not detections:
            return [], track_ids, list(range(len(detections)))
        invalid_cost = 1_000_000.0
        costs = np.full((len(track_ids), len(detections)), invalid_cost)
        for row, track_id in enumerate(track_ids):
            track = self.tracks[track_id]
            reference = propagated.get(track_id)
            reference_bbox = (
                reference.bbox if reference is not None else track.last_bbox
            )
            for column, detection in enumerate(detections):
                overlap = bbox_iou(reference_bbox, detection.bbox)
                center_jump = normalized_center_jump(
                    reference_bbox, detection.bbox
                )
                class_matches = detection.label == track.label
                if (
                    not class_matches
                    and overlap < self.config.class_mismatch_iou_threshold
                ):
                    continue
                if (
                    overlap < self.config.association_iou_threshold
                    and center_jump > self.config.association_center_threshold
                ):
                    continue
                class_penalty = 0.35 if not class_matches else 0.0
                costs[row, column] = (
                    1.0
                    - overlap
                    + min(center_jump, 3.0) * 0.15
                    + class_penalty
                )
        rows, columns = linear_sum_assignment(costs)
        matches: list[tuple[int, int]] = []
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for row, column in zip(rows.tolist(), columns.tolist()):
            if costs[row, column] >= invalid_cost:
                continue
            track_id = track_ids[row]
            matches.append((track_id, column))
            used_tracks.add(track_id)
            used_detections.add(column)
        return (
            matches,
            [
                track_id
                for track_id in track_ids
                if track_id not in used_tracks
            ],
            [
                index
                for index in range(len(detections))
                if index not in used_detections
            ],
        )

    def _needs_reinitialize(
        self,
        track: RuntimeTrack,
        detection: VideoDetection,
        propagated: Optional[VideoDetection],
    ) -> tuple[bool, dict[str, object]]:
        """Compare current detector and propagated observations.

        Args:
            track (RuntimeTrack): Matched persistent track.
            detection (VideoDetection): Current YOLOE observation.
            propagated (Optional[VideoDetection]): Current SAM observation.

        Returns:
            tuple: Refresh decision and explanatory metrics.
        """
        if propagated is None:
            return True, {"reason": "missing_sam2_mask", "bbox_iou": 0.0}
        box_overlap = bbox_iou(propagated.bbox, detection.bbox)
        metrics: dict[str, object] = {"bbox_iou": box_overlap}
        mask_overlap: Optional[float] = None
        if propagated.mask is not None and detection.mask is not None:
            if propagated.mask.shape == detection.mask.shape:
                mask_overlap = mask_iou(propagated.mask, detection.mask)
                metrics["mask_iou"] = mask_overlap
        needs_refresh = box_overlap < self.config.reinitialize_iou_threshold
        if mask_overlap is not None:
            needs_refresh = (
                needs_refresh
                or mask_overlap < self.config.reinitialize_mask_iou_threshold
            )
        if detection.label != track.label:
            metrics["class_conflict"] = {
                "canonical": track.label,
                "detector": detection.label,
            }
        return needs_refresh, metrics

    def _update_quality(
        self,
        frame_index: int,
        observations: dict[int, VideoDetection],
        detector_matches: dict[int, VideoDetection],
    ) -> list[QualityEvent]:
        """Update temporal quality state using final frame observations.

        Args:
            frame_index (int): Current sequence frame.
            observations (dict[int, VideoDetection]): Final observations.
            detector_matches (dict[int, VideoDetection]): YOLOE peers.

        Returns:
            list[QualityEvent]: New automatically detected quality problems.
        """
        events: list[QualityEvent] = []
        for track_id, observation in observations.items():
            if track_id not in self.quality.tracks:
                self.quality.register_track(
                    frame_index, observation, track_id=track_id
                )
                continue
            quality_track = self.quality.tracks[track_id]
            if quality_track.last_frame_index == frame_index:
                continue
            alternatives = None
            if track_id in detector_matches:
                alternatives = {"yoloe": detector_matches[track_id]}
            events.extend(
                self.quality.update_track(
                    track_id,
                    frame_index,
                    observation,
                    model_detections=alternatives,
                )
            )
        return events

    def _observations_from_masks(
        self, masks: dict[int, np.ndarray]
    ) -> dict[int, VideoDetection]:
        """Convert SAM object masks into canonical track observations.

        Args:
            masks (dict[int, np.ndarray]): Binary masks by SAM object ID.

        Returns:
            dict[int, VideoDetection]: Observations keyed by stable track ID.
        """
        observations: dict[int, VideoDetection] = {}
        for track_id, track in self.tracks.items():
            mask = masks.get(track.sam_object_id)
            observation = self._observation_from_mask(track, mask)
            if observation is not None:
                observations[track_id] = observation
        return observations

    @staticmethod
    def _observation_from_mask(
        track: RuntimeTrack, mask: Optional[np.ndarray]
    ) -> Optional[VideoDetection]:
        """Build a canonical observation from a binary instance mask.

        Args:
            track (RuntimeTrack): Metadata for the SAM object.
            mask (Optional[np.ndarray]): Binary mask.

        Returns:
            Optional[VideoDetection]: Observation, or ``None`` for empty mask.
        """
        if mask is None:
            return None
        rows, columns = np.nonzero(mask)
        if len(rows) == 0:
            return None
        bbox = np.array(
            [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1],
            dtype=np.float64,
        )
        return VideoDetection(
            bbox=bbox,
            label=track.label,
            score=float(track.detector_score),
            class_id=track.class_id,
            mask=mask,
        )

    @staticmethod
    def _canonical_detection(
        track: RuntimeTrack, detection: VideoDetection
    ) -> VideoDetection:
        """Keep stable class metadata while using a new detector geometry.

        Args:
            track (RuntimeTrack): Persistent metadata.
            detection (VideoDetection): Current detector geometry.

        Returns:
            VideoDetection: Canonically labeled observation.
        """
        return VideoDetection(
            bbox=detection.bbox.copy(),
            label=track.label,
            score=detection.score,
            class_id=track.class_id,
            mask=(
                detection.mask.copy() if detection.mask is not None else None
            ),
        )

    def _binary_masks(self, logits_by_id: object) -> dict[int, np.ndarray]:
        """Convert SAM logits or arrays to two-dimensional binary masks.

        Args:
            logits_by_id (object): Mapping from object ID to tensor-like logits.

        Returns:
            dict[int, np.ndarray]: Binary masks keyed by object ID.
        """
        masks: dict[int, np.ndarray] = {}
        for object_id, logits in dict(logits_by_id).items():
            if hasattr(logits, "detach"):
                logits = logits.detach()
            if hasattr(logits, "cpu"):
                logits = logits.cpu()
            if hasattr(logits, "numpy"):
                logits = logits.numpy()
            array = np.asarray(logits)
            array = np.squeeze(array)
            if array.ndim != 2:
                continue
            masks[int(object_id)] = array > self.config.mask_threshold
        return masks

    def _record_event(self, event: QualityEvent) -> QualityEvent:
        """Persist a scheduler-created event and return it.

        Args:
            event (QualityEvent): Event to add to the review queue.

        Returns:
            QualityEvent: The same event for convenient accumulation.
        """
        self.quality.record_event(event)
        return event


__all__ = [
    "RuntimeTrack",
    "VideoFrameAnnotation",
    "VideoSchedulerConfig",
    "YOLOESAM2Scheduler",
]

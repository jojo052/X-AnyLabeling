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
        propagation_guard_labels (tuple[str, ...]): Labels whose propagated
            masks receive detector-referenced geometry checks.
        propagation_max_area_ratio (float): Largest symmetric area change for
            a trusted guarded-object propagation.
        propagation_max_center_jump (float): Largest normalized center shift
            for a trusted guarded-object propagation.
        propagation_occluder_labels (tuple[str, ...]): Labels whose masks can
            invalidate a guarded-object propagation by containment.
        propagation_max_occluder_overlap (float): Largest fraction of a
            guarded mask allowed inside an occluder mask.
        propagation_occluder_check_interval (int): Minimum frames between
            detector checks caused only by occluder containment.
        retired_track_ttl (int): Frames after retirement that a lost identity
            remains eligible for detector-driven reactivation.
        reactivation_center_threshold (float): Base normalized distance gate
            for retired-track matching.
        reactivation_center_growth (float): Per-frame growth of the distance
            gate during a loss interval.
        reactivation_max_center_threshold (float): Upper bound on the growing
            retired-track distance gate.
        reactivation_max_area_ratio (float): Largest symmetric area change for
            retired-track matching.
        reactivation_time_penalty (float): Cost applied as a retired track
            approaches expiry.
        supplemental_nms_iou_threshold (float): Same-class overlap above
            which a YOLOE observation suppresses a supplemental candidate.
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
    propagation_guard_labels: tuple[str, ...] = (
        "ball",
        "basketball",
        "sports ball",
    )
    propagation_max_area_ratio: float = 6.0
    propagation_max_center_jump: float = 5.0
    propagation_occluder_labels: tuple[str, ...] = ("person", "player")
    propagation_max_occluder_overlap: float = 1.0
    propagation_occluder_check_interval: int = 3
    retired_track_ttl: int = 150
    reactivation_center_threshold: float = 3.0
    reactivation_center_growth: float = 0.06
    reactivation_max_center_threshold: float = 12.0
    reactivation_max_area_ratio: float = 4.0
    reactivation_time_penalty: float = 0.50
    supplemental_nms_iou_threshold: float = 0.50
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
            "supplemental_nms_iou_threshold",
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
        if self.propagation_max_area_ratio < 1.0:
            raise ValueError("propagation_max_area_ratio must be at least 1")
        if self.propagation_max_center_jump < 0.0:
            raise ValueError(
                "propagation_max_center_jump must be non-negative"
            )
        if not 0.0 <= self.propagation_max_occluder_overlap <= 1.0:
            raise ValueError(
                "propagation_max_occluder_overlap must be between 0 and 1"
            )
        if self.propagation_occluder_check_interval < 1:
            raise ValueError(
                "propagation_occluder_check_interval must be positive"
            )
        if self.retired_track_ttl < 0:
            raise ValueError("retired_track_ttl must be non-negative")
        for name in (
            "reactivation_center_threshold",
            "reactivation_center_growth",
            "reactivation_max_center_threshold",
            "reactivation_time_penalty",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.reactivation_max_area_ratio < 1.0:
            raise ValueError("reactivation_max_area_ratio must be at least 1")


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
        previous_reliable_bbox (Optional[np.ndarray]): Penultimate
            detector-confirmed box used for velocity estimation.
        previous_reliable_frame (int): Frame of the penultimate reliable box.
        last_reliable_bbox (Optional[np.ndarray]): Most recent
            detector-confirmed box, never updated from SAM propagation.
        last_reliable_frame (int): Frame of the most recent reliable box.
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
    previous_reliable_bbox: Optional[np.ndarray] = None
    previous_reliable_frame: int = -1
    last_reliable_bbox: Optional[np.ndarray] = None
    last_reliable_frame: int = -1


@dataclass(slots=True)
class RetiredTrack:
    """A lost identity retained for bounded detector reactivation.

    Attributes:
        track (RuntimeTrack): Preserved active-track state.
        retired_frame (int): Frame that removed the track from active state.
    """

    track: RuntimeTrack
    retired_frame: int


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
        self.retired_tracks: dict[int, RetiredTrack] = {}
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
        supplemental_detections: Optional[list[VideoDetection]] = None,
    ) -> VideoFrameAnnotation:
        """Process one sequential video frame.

        Args:
            frame (np.ndarray): Current RGB frame.
            frame_index (int): Zero-based sequence position.
            force_detect (bool): Run YOLOE regardless of interval.
            supplemental_detections (Optional[list[VideoDetection]]):
                Per-frame candidates from an auxiliary temporal detector.
                These candidates do not make the frame a YOLOE keyframe.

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

        guarded_track_ids, rejection_metrics = (
            self._reject_untrusted_propagation(frame_index, propagated)
        )
        for track_id, metrics in rejection_metrics.items():
            if bool(metrics.get("reject_before_detection")):
                propagated.pop(self.tracks[track_id].sam_object_id, None)

        yoloe_keyframe = (
            first_frame
            or force_detect
            or self._force_redetect
            or bool(guarded_track_ids)
            or frame_index % self.config.detection_interval == 0
        )
        yoloe_detections = (
            list(self.detector(frame, self.text_prompt))
            if yoloe_keyframe
            else []
        )
        supplemental = self._suppress_overlapping_supplemental(
            yoloe_detections,
            supplemental_detections or [],
        )
        detections = [*yoloe_detections, *supplemental]
        observations, sources, detector_matches, frame_events = (
            self._reconcile_frame(
                frame_index,
                propagated,
                detections,
                yoloe_keyframe,
                rejection_metrics,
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
            keyframe=yoloe_keyframe,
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
        self.retired_tracks = {}
        self.quality = SequenceState(thresholds=self.quality_thresholds)
        self._force_redetect = False

    def _suppress_overlapping_supplemental(
        self,
        yoloe_detections: Sequence[VideoDetection],
        supplemental_detections: Sequence[VideoDetection],
    ) -> list[VideoDetection]:
        """Prefer YOLOE when an auxiliary candidate covers the same object.

        Args:
            yoloe_detections (Sequence[VideoDetection]): Current YOLOE output.
            supplemental_detections (Sequence[VideoDetection]): Auxiliary
                candidates for the same frame.

        Returns:
            list[VideoDetection]: Supplemental candidates that are spatially
            distinct from same-class YOLOE observations.
        """
        threshold = self.config.supplemental_nms_iou_threshold
        retained: list[VideoDetection] = []
        for candidate in supplemental_detections:
            overlaps_yoloe = any(
                candidate.label == detection.label
                and bbox_iou(candidate.bbox, detection.bbox) >= threshold
                for detection in yoloe_detections
            )
            if not overlaps_yoloe:
                retained.append(candidate)
        return retained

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
        rejection_metrics: Optional[dict[int, dict[str, object]]] = None,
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
            rejection_metrics (Optional[dict[int, dict[str, object]]]):
                Diagnostics for guarded masks rejected before association.

        Returns:
            tuple: Observations, source labels, detector matches, and events.
        """
        self._expire_retired_tracks(frame_index)
        observations = self._observations_from_masks(propagated)
        sources = {track_id: "sam2_propagation" for track_id in observations}
        yoloe_detection_indices = [
            index
            for index, detection in enumerate(detections)
            if detection.source == "yoloe"
        ]
        supplemental_detection_indices = [
            index
            for index, detection in enumerate(detections)
            if detection.source != "yoloe"
        ]
        yoloe_matches, unmatched_tracks, unmatched_yoloe = self._associate(
            detections,
            observations,
            frame_index=frame_index,
            recovery_track_ids=set(rejection_metrics or {}),
            detection_indices=yoloe_detection_indices,
        )
        supplemental_matches, _unmatched_tracks, unmatched_supplemental = (
            self._associate(
                detections,
                observations,
                frame_index=frame_index,
                recovery_track_ids=set(rejection_metrics or {}),
                track_ids=unmatched_tracks,
                detection_indices=supplemental_detection_indices,
            )
        )
        matches = [*yoloe_matches, *supplemental_matches]
        unmatched_detections = [*unmatched_yoloe, *unmatched_supplemental]
        detector_matches: dict[int, VideoDetection] = {}
        events: list[QualityEvent] = []
        refresh_track_ids: set[int] = set()
        reactivated_track_ids: set[int] = set()
        suppressed_track_ids: set[int] = set()
        yoloe_confirmed_track_ids = {
            track_id
            for track_id, detection_index in matches
            if detections[detection_index].source == "yoloe"
        }

        for track_id, detection_index in matches:
            detection = detections[detection_index]
            detector_matches[track_id] = detection
            track = self.tracks[track_id]
            propagation_rejected = bool(
                (rejection_metrics or {})
                .get(track_id, {})
                .get("reject_before_detection")
            )
            if detection.source == "yoloe":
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
            if propagation_rejected or (
                needs_refresh
                and track.drift_count >= self.config.drift_patience
                and cooldown_ready
            ):
                refresh_track_ids.add(track_id)
                observations[track_id] = self._canonical_detection(
                    track, detection
                )
                sources[track_id] = (
                    f"{detection.source}_detection_pending_sam2_refresh"
                )
                track.last_reinitialize_frame = frame_index
                track.drift_count = 0
            elif track_id not in observations:
                observations[track_id] = self._canonical_detection(
                    track, detection
                )
                sources[track_id] = f"{detection.source}_detection"
            if detection.source == "yoloe":
                self._update_reliable_observation(
                    track, detection, frame_index
                )

        for track_id, metrics in (rejection_metrics or {}).items():
            detector_confirmed = track_id in yoloe_confirmed_track_ids
            overlap_suspected = bool(
                metrics.get("requires_detector_confirmation")
            )
            geometry_rejected = bool(metrics.get("reject_before_detection"))
            if (
                overlap_suspected
                and not geometry_rejected
                and detector_confirmed
            ):
                continue
            if not detector_confirmed:
                observations.pop(track_id, None)
                sources.pop(track_id, None)
                suppressed_track_ids.add(track_id)
            events.append(
                self._record_event(
                    QualityEvent(
                        event_type=QUALITY_MODEL_DISAGREEMENT,
                        start_frame=frame_index,
                        end_frame=frame_index,
                        track_id=track_id,
                        severity=1.0,
                        metrics=metrics,
                    )
                )
            )

        yoloe_reactivations, unmatched_yoloe = self._reactivate_tracks(
            frame_index,
            detections,
            unmatched_yoloe,
        )
        claimed_retired_ids = {track_id for track_id, _ in yoloe_reactivations}
        supplemental_reactivations, unmatched_supplemental = (
            self._reactivate_tracks(
                frame_index,
                detections,
                unmatched_supplemental,
                excluded_track_ids=claimed_retired_ids,
            )
        )
        reactivated_matches = [
            *yoloe_reactivations,
            *supplemental_reactivations,
        ]
        unmatched_detections = [*unmatched_yoloe, *unmatched_supplemental]
        for track_id, detection_index in reactivated_matches:
            detection = detections[detection_index]
            retired = self.retired_tracks.pop(track_id)
            track = retired.track
            self.tracks[track_id] = track
            track.lost_frames = 0
            track.drift_count = 0
            track.break_reported = False
            if detection.source == "yoloe":
                track.detector_score = detection.score
            track.last_reinitialize_frame = frame_index
            if detection.source == "yoloe":
                self._update_reliable_observation(
                    track, detection, frame_index
                )
            detector_matches[track_id] = detection
            observations[track_id] = self._canonical_detection(
                track, detection
            )
            sources[track_id] = (
                f"{detection.source}_reactivation_pending_sam2_refresh"
            )
            refresh_track_ids.add(track_id)
            reactivated_track_ids.add(track_id)

        new_tracks: list[tuple[int, VideoDetection]] = []
        for detection_index in unmatched_detections:
            detection = detections[detection_index]
            track_id = self.quality.allocate_track_id()
            sam_object_id = track_id
            yoloe_observation = detection.source == "yoloe"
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
                last_detector_frame=frame_index if yoloe_observation else -1,
                last_reliable_bbox=(
                    detection.bbox.copy() if yoloe_observation else None
                ),
                last_reliable_frame=frame_index if yoloe_observation else -1,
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
                sources[track_id] = f"{detection.source}_new_sam2_object"
        elif new_tracks or refresh_track_ids:
            seed_boxes: dict[int, np.ndarray] = {}
            for track_id, track in self.tracks.items():
                if track_id in suppressed_track_ids:
                    continue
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
                if track_id in suppressed_track_ids:
                    observations.pop(track_id, None)
                    sources.pop(track_id, None)
                    continue
                mask = restart_masks.get(track.sam_object_id)
                observation = self._observation_from_mask(track, mask)
                if observation is not None:
                    observations[track_id] = observation
                elif track_id in new_track_ids:
                    observations[track_id] = detector_matches[track_id]
                if track_id in new_track_ids:
                    sources[track_id] = (
                        f"{detector_matches[track_id].source}_new_sam2_object"
                    )
                elif track_id in refresh_track_ids:
                    detection_source = detector_matches[track_id].source
                    action = (
                        "reactivated"
                        if track_id in reactivated_track_ids
                        else "reinitialized"
                    )
                    sources[track_id] = f"{detection_source}_{action}_sam2"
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

        lost_track_ids: list[int] = []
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
                    lost_track_ids.append(track_id)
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
        for track_id in set(lost_track_ids):
            track = self.tracks.pop(track_id, None)
            if track is not None:
                self.retired_tracks[track_id] = RetiredTrack(
                    track=track,
                    retired_frame=frame_index,
                )
        for track_id in set(duplicate_track_ids):
            self.tracks.pop(track_id, None)
        return observations, sources, detector_matches, events

    def _reject_untrusted_propagation(
        self,
        frame_index: int,
        masks: dict[int, np.ndarray],
    ) -> tuple[set[int], dict[int, dict[str, object]]]:
        """Reject implausible guarded-object masks before association.

        The reliable reference is updated only by YOLOE. A rejected SAM 2
        mask is removed before it can replace track geometry, and its presence
        forces a detector pass on the current frame.

        Args:
            frame_index (int): Current sequence frame.
            masks (dict[int, np.ndarray]): Propagated masks by SAM object ID.

        Returns:
            tuple: Guarded stable IDs and diagnostic metrics by stable ID.
        """
        guarded_labels = {
            label.strip().lower()
            for label in self.config.propagation_guard_labels
            if label.strip()
        }
        guarded: set[int] = set()
        metrics_by_track: dict[int, dict[str, object]] = {}
        for track_id, track in self.tracks.items():
            if track.label.strip().lower() not in guarded_labels:
                continue
            reference = self._predict_reliable_bbox(track, frame_index)
            if reference is None:
                continue
            mask = masks.get(track.sam_object_id)
            observation = self._observation_from_mask(track, mask)
            if observation is None:
                guarded.add(track_id)
                metrics_by_track[track_id] = {
                    "reason": "missing_sam2_mask",
                    "memory_action": "reject_and_redetect",
                    "reject_before_detection": True,
                }
                continue
            reference_area = self._bbox_area(reference)
            observed_area = self._bbox_area(observation.bbox)
            area_ratio = max(
                observed_area / reference_area,
                reference_area / observed_area,
            )
            center_jump = normalized_center_jump(reference, observation.bbox)
            occluder_overlap = self._max_occluder_overlap(track, mask, masks)
            geometry_rejected = (
                area_ratio > self.config.propagation_max_area_ratio
                or center_jump > self.config.propagation_max_center_jump
            )
            overlap_suspected = (
                occluder_overlap > self.config.propagation_max_occluder_overlap
                and frame_index - track.last_detector_frame
                >= self.config.propagation_occluder_check_interval
            )
            if not geometry_rejected and not overlap_suspected:
                continue
            guarded.add(track_id)
            metrics_by_track[track_id] = {
                "reason": (
                    "untrusted_sam2_propagation"
                    if geometry_rejected
                    else "possible_person_occlusion"
                ),
                "area_ratio": area_ratio,
                "center_jump": center_jump,
                "occluder_overlap": occluder_overlap,
                "memory_action": (
                    "reject_and_redetect"
                    if geometry_rejected
                    else "redetect_then_reject_if_unconfirmed"
                ),
                "reject_before_detection": geometry_rejected,
                "requires_detector_confirmation": overlap_suspected,
            }
        return guarded, metrics_by_track

    def _max_occluder_overlap(
        self,
        track: RuntimeTrack,
        target_mask: np.ndarray,
        masks: dict[int, np.ndarray],
    ) -> float:
        """Measure how much of a guarded mask lies inside an occluder.

        Args:
            track (RuntimeTrack): Guarded target track.
            target_mask (np.ndarray): Current target propagation mask.
            masks (dict[int, np.ndarray]): All propagated masks by SAM ID.

        Returns:
            float: Maximum target-mask containment across occluder tracks.
        """
        occluder_labels = {
            label.strip().lower()
            for label in self.config.propagation_occluder_labels
            if label.strip()
        }
        target = np.asarray(target_mask, dtype=bool)
        target_area = int(np.count_nonzero(target))
        if target_area == 0:
            return 0.0
        maximum = 0.0
        for candidate in self.tracks.values():
            if (
                candidate.track_id == track.track_id
                or candidate.label.strip().lower() not in occluder_labels
            ):
                continue
            candidate_mask = masks.get(candidate.sam_object_id)
            if candidate_mask is None:
                continue
            occluder = np.asarray(candidate_mask, dtype=bool)
            if occluder.shape != target.shape:
                continue
            overlap = float(np.count_nonzero(target & occluder) / target_area)
            maximum = max(maximum, overlap)
        return maximum

    def _reactivate_tracks(
        self,
        frame_index: int,
        detections: list[VideoDetection],
        detection_indices: list[int],
        excluded_track_ids: Optional[set[int]] = None,
    ) -> tuple[list[tuple[int, int]], list[int]]:
        """Match unmatched detections to recently retired identities.

        Args:
            frame_index (int): Current sequence frame.
            detections (list[VideoDetection]): Current detector observations.
            detection_indices (list[int]): Detection indices not claimed by
                active tracks.
            excluded_track_ids (Optional[set[int]]): Retired IDs already
                claimed by a higher-priority detector source.

        Returns:
            tuple: Reactivated track-to-detection matches and remaining
            unmatched detection indices.
        """
        excluded_track_ids = excluded_track_ids or set()
        track_ids = sorted(
            track_id
            for track_id in self.retired_tracks
            if track_id not in excluded_track_ids
        )
        if not track_ids or not detection_indices:
            return [], detection_indices
        invalid_cost = 1_000_000.0
        costs = np.full(
            (len(track_ids), len(detection_indices)),
            invalid_cost,
            dtype=np.float64,
        )
        for row, track_id in enumerate(track_ids):
            retired = self.retired_tracks[track_id]
            track = retired.track
            retired_age = frame_index - retired.retired_frame
            if retired_age < 0 or retired_age > self.config.retired_track_ttl:
                continue
            reference = self._predict_reliable_bbox(track, frame_index)
            if reference is None:
                continue
            motion_gap = frame_index - max(
                track.last_seen_frame,
                track.last_reliable_frame,
            )
            if motion_gap < 0:
                continue
            allowed_jump = min(
                self.config.reactivation_max_center_threshold,
                self.config.reactivation_center_threshold
                + motion_gap * self.config.reactivation_center_growth,
            )
            for column, detection_index in enumerate(detection_indices):
                detection = detections[detection_index]
                if detection.label != track.label:
                    continue
                center_jump = normalized_center_jump(reference, detection.bbox)
                if center_jump > allowed_jump:
                    continue
                reference_area = self._bbox_area(reference)
                detection_area = self._bbox_area(detection.bbox)
                area_ratio = max(
                    detection_area / reference_area,
                    reference_area / detection_area,
                )
                if area_ratio > self.config.reactivation_max_area_ratio:
                    continue
                time_cost = (
                    retired_age / max(1, self.config.retired_track_ttl)
                ) * self.config.reactivation_time_penalty
                costs[row, column] = (
                    center_jump / max(allowed_jump, 1e-6)
                    + abs(float(np.log(area_ratio))) * 0.20
                    + time_cost
                )
        rows, columns = linear_sum_assignment(costs)
        matches: list[tuple[int, int]] = []
        used_detection_indices: set[int] = set()
        for row, column in zip(rows.tolist(), columns.tolist()):
            if costs[row, column] >= invalid_cost:
                continue
            detection_index = detection_indices[column]
            matches.append((track_ids[row], detection_index))
            used_detection_indices.add(detection_index)
        return (
            matches,
            [
                index
                for index in detection_indices
                if index not in used_detection_indices
            ],
        )

    def _expire_retired_tracks(self, frame_index: int) -> None:
        """Discard identities after their post-retirement recovery window.

        Args:
            frame_index (int): Current sequence frame.
        """
        expired = [
            track_id
            for track_id, retired in self.retired_tracks.items()
            if frame_index - retired.retired_frame
            > self.config.retired_track_ttl
        ]
        for track_id in expired:
            self.retired_tracks.pop(track_id, None)

    @staticmethod
    def _update_reliable_observation(
        track: RuntimeTrack,
        detection: VideoDetection,
        frame_index: int,
    ) -> None:
        """Store detector-confirmed geometry for motion prediction.

        Args:
            track (RuntimeTrack): Track receiving a reliable observation.
            detection (VideoDetection): Detector-confirmed geometry.
            frame_index (int): Frame containing the detection.
        """
        if track.last_reliable_frame != frame_index:
            if track.last_reliable_bbox is not None:
                track.previous_reliable_bbox = track.last_reliable_bbox.copy()
                track.previous_reliable_frame = track.last_reliable_frame
            track.last_reliable_bbox = detection.bbox.copy()
            track.last_reliable_frame = frame_index
        track.last_detector_frame = frame_index

    @staticmethod
    def _predict_reliable_bbox(
        track: RuntimeTrack, frame_index: int
    ) -> Optional[np.ndarray]:
        """Predict a box with constant detector-confirmed translation.

        Args:
            track (RuntimeTrack): Track with detector-confirmed history.
            frame_index (int): Frame for which geometry is predicted.

        Returns:
            Optional[np.ndarray]: Predicted ``xyxy`` box when available.
        """
        if track.last_reliable_bbox is None:
            return track.last_bbox.copy()
        predicted = track.last_reliable_bbox.copy()
        if (
            track.previous_reliable_bbox is None
            or track.previous_reliable_frame < 0
            or track.last_reliable_frame <= track.previous_reliable_frame
        ):
            return predicted
        elapsed = track.last_reliable_frame - track.previous_reliable_frame
        horizon = max(0, frame_index - track.last_reliable_frame)
        previous_center = (
            track.previous_reliable_bbox[:2] + track.previous_reliable_bbox[2:]
        ) / 2.0
        last_center = (
            track.last_reliable_bbox[:2] + track.last_reliable_bbox[2:]
        ) / 2.0
        shift = (last_center - previous_center) * (horizon / elapsed)
        predicted[:2] += shift
        predicted[2:] += shift
        return predicted

    @staticmethod
    def _bbox_area(bbox: np.ndarray) -> float:
        """Return positive box area for ratio gates.

        Args:
            bbox (np.ndarray): Input ``xyxy`` box.

        Returns:
            float: Positive box area.
        """
        return max(
            1e-6,
            float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])),
        )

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
        frame_index: Optional[int] = None,
        recovery_track_ids: Optional[set[int]] = None,
        track_ids: Optional[Sequence[int]] = None,
        detection_indices: Optional[Sequence[int]] = None,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Perform deterministic one-to-one detection-to-track matching.

        Args:
            detections (list[VideoDetection]): Current detector observations.
            propagated (dict[int, VideoDetection]): Current SAM observations.
            frame_index (Optional[int]): Current frame for motion prediction.
            recovery_track_ids (Optional[set[int]]): Active identities whose
                propagated masks were rejected on this frame.
            track_ids (Optional[Sequence[int]]): Candidate stable IDs. All
                active tracks are used when omitted.
            detection_indices (Optional[Sequence[int]]): Candidate indices
                into ``detections``. All detections are used when omitted.

        Returns:
            tuple: Accepted matches, unmatched track IDs, and unmatched
            detection indices.
        """
        candidate_track_ids = sorted(
            self.tracks if track_ids is None else track_ids
        )
        candidate_detection_indices = list(
            range(len(detections))
            if detection_indices is None
            else detection_indices
        )
        recovery_track_ids = recovery_track_ids or set()
        if not candidate_track_ids or not candidate_detection_indices:
            return (
                [],
                candidate_track_ids,
                candidate_detection_indices,
            )
        invalid_cost = 1_000_000.0
        costs = np.full(
            (
                len(candidate_track_ids),
                len(candidate_detection_indices),
            ),
            invalid_cost,
        )
        for row, track_id in enumerate(candidate_track_ids):
            track = self.tracks[track_id]
            reference = propagated.get(track_id)
            if track_id in recovery_track_ids and frame_index is not None:
                reference_bbox = self._predict_reliable_bbox(
                    track, frame_index
                )
            else:
                reference_bbox = (
                    reference.bbox
                    if reference is not None
                    else track.last_bbox
                )
            if reference_bbox is None:
                continue
            for column, detection_index in enumerate(
                candidate_detection_indices
            ):
                detection = detections[detection_index]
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
                center_threshold = self.config.association_center_threshold
                if (
                    track_id in recovery_track_ids
                    and frame_index is not None
                    and class_matches
                ):
                    gap = max(0, frame_index - track.last_reliable_frame)
                    center_threshold = min(
                        self.config.reactivation_max_center_threshold,
                        max(
                            self.config.propagation_max_center_jump,
                            self.config.reactivation_center_threshold
                            + gap * self.config.reactivation_center_growth,
                        ),
                    )
                if (
                    overlap < self.config.association_iou_threshold
                    and center_jump > center_threshold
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
            track_id = candidate_track_ids[row]
            detection_index = candidate_detection_indices[column]
            matches.append((track_id, detection_index))
            used_tracks.add(track_id)
            used_detections.add(detection_index)
        return (
            matches,
            [
                track_id
                for track_id in candidate_track_ids
                if track_id not in used_tracks
            ],
            [
                index
                for index in candidate_detection_indices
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
            detector_matches (dict[int, VideoDetection]): Independent model
                peers, retaining each observation's source name.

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
                peer = detector_matches[track_id]
                alternatives = {peer.source: peer}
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
            source="sam2",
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
            source=detection.source,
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

"""Video track state and quality-control primitives.

This module intentionally has no Qt or model-runtime dependencies. It accepts
already-associated detections, keeps their temporal state, reports quality
events, and groups nearby events into reviewable video segments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np

QUALITY_BBOX_DRIFT = "bbox_drift"
QUALITY_MASK_DRIFT = "mask_drift"
QUALITY_AREA_JUMP = "area_jump"
QUALITY_CENTER_JUMP = "center_jump"
QUALITY_CLASS_JITTER = "class_jitter"
QUALITY_TRACK_BREAK = "track_break"
QUALITY_MODEL_DISAGREEMENT = "model_disagreement"
QUALITY_DUPLICATE_TRACK = "duplicate_track_convergence"


def _validate_bbox(bbox: np.ndarray) -> np.ndarray:
    """Validate and normalize an ``xyxy`` bounding box.

    Args:
        bbox (np.ndarray): Bounding box with four finite ``xyxy`` values.

    Returns:
        np.ndarray: A one-dimensional float array.

    Raises:
        ValueError: If the box is malformed or has a non-positive area.
    """
    normalized = np.asarray(bbox, dtype=np.float64)
    if normalized.shape != (4,):
        raise ValueError("bbox must have shape (4,)")
    if not np.all(np.isfinite(normalized)):
        raise ValueError("bbox values must be finite")
    if normalized[2] <= normalized[0] or normalized[3] <= normalized[1]:
        raise ValueError("bbox must have a positive width and height")
    return normalized.copy()


def _validate_mask(mask: np.ndarray) -> np.ndarray:
    """Validate and normalize a two-dimensional instance mask.

    Args:
        mask (np.ndarray): Binary or numeric mask.

    Returns:
        np.ndarray: A two-dimensional boolean mask.

    Raises:
        ValueError: If the mask does not have two dimensions.
    """
    normalized = np.asarray(mask)
    if normalized.ndim != 2:
        raise ValueError("mask must be a two-dimensional array")
    return normalized.astype(bool, copy=True)


def bbox_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Calculate intersection over union for two ``xyxy`` boxes.

    Args:
        first (np.ndarray): First bounding box.
        second (np.ndarray): Second bounding box.

    Returns:
        float: Intersection over union in the inclusive range ``[0, 1]``.
    """
    box_a = _validate_bbox(first)
    box_b = _validate_bbox(second)
    left = max(box_a[0], box_b[0])
    top = max(box_a[1], box_b[1])
    right = min(box_a[2], box_b[2])
    bottom = min(box_a[3], box_b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return float(intersection / union)


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Calculate intersection over union for two instance masks.

    Args:
        first (np.ndarray): First binary or numeric mask.
        second (np.ndarray): Second binary or numeric mask.

    Returns:
        float: Intersection over union. Two empty masks have an IoU of one.

    Raises:
        ValueError: If the masks have different shapes.
    """
    mask_a = _validate_mask(first)
    mask_b = _validate_mask(second)
    if mask_a.shape != mask_b.shape:
        raise ValueError("masks must have identical shapes")
    intersection = np.logical_and(mask_a, mask_b).sum(dtype=np.int64)
    union = np.logical_or(mask_a, mask_b).sum(dtype=np.int64)
    if union == 0:
        return 1.0
    return float(intersection / union)


def bbox_area_ratio(first: np.ndarray, second: np.ndarray) -> float:
    """Calculate the symmetric area-change ratio between two boxes.

    Args:
        first (np.ndarray): First bounding box.
        second (np.ndarray): Second bounding box.

    Returns:
        float: Larger area divided by smaller area. The minimum is one.
    """
    box_a = _validate_bbox(first)
    box_b = _validate_bbox(second)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return float(max(area_a, area_b) / min(area_a, area_b))


def normalized_center_jump(first: np.ndarray, second: np.ndarray) -> float:
    """Measure box-center displacement relative to the first box diagonal.

    Args:
        first (np.ndarray): Earlier bounding box.
        second (np.ndarray): Later bounding box.

    Returns:
        float: Euclidean center displacement divided by the first diagonal.
    """
    box_a = _validate_bbox(first)
    box_b = _validate_bbox(second)
    center_a = np.array([(box_a[0] + box_a[2]) / 2, (box_a[1] + box_a[3]) / 2])
    center_b = np.array([(box_b[0] + box_b[2]) / 2, (box_b[1] + box_b[3]) / 2])
    diagonal = np.hypot(box_a[2] - box_a[0], box_a[3] - box_a[1])
    return float(np.linalg.norm(center_b - center_a) / diagonal)


# Concise aliases retained for scheduler code that describes generic metrics.
area_ratio = bbox_area_ratio
center_jump = normalized_center_jump


@dataclass(slots=True)
class VideoDetection:
    """One model observation for a single video object.

    Attributes:
        bbox (np.ndarray): Object bounding box in ``xyxy`` coordinates.
        label (str): Human-readable class label.
        score (float): Model confidence in the inclusive range ``[0, 1]``.
        class_id (int): Numeric class identifier.
        mask (Optional[np.ndarray]): Optional two-dimensional instance mask.
        source (str): Detector family that produced the observation.
    """

    bbox: np.ndarray
    label: str
    score: float
    class_id: int
    mask: Optional[np.ndarray] = None
    source: str = "yoloe"

    def __post_init__(self) -> None:
        """Validate mutable array inputs and scalar metadata.

        Raises:
            ValueError: If an input has an invalid shape or value.
        """
        self.bbox = _validate_bbox(self.bbox)
        if not self.label:
            raise ValueError("label must not be empty")
        if not np.isfinite(self.score) or not 0.0 <= self.score <= 1.0:
            raise ValueError("score must be finite and in the range [0, 1]")
        if self.class_id < 0:
            raise ValueError("class_id must be non-negative")
        if not self.source:
            raise ValueError("source must not be empty")
        if self.mask is not None:
            self.mask = _validate_mask(self.mask)


# Backward-compatible semantic alias for callers that use the shorter name.
Detection = VideoDetection


@dataclass(slots=True)
class QualityThresholds:
    """Configurable thresholds used by temporal quality checks.

    Attributes:
        min_bbox_iou (float): Minimum IoU with the previous track box.
        min_mask_iou (float): Minimum IoU with the previous track mask.
        max_area_ratio (float): Maximum symmetric box area ratio.
        max_center_jump (float): Maximum normalized center displacement.
        class_jitter_window (int): Number of recent labels to inspect.
        class_jitter_changes (int): Label transitions needed for an event.
        max_missing_frames (int): Missing frames tolerated before a break.
        min_model_bbox_iou (float): Minimum cross-model box IoU.
        min_model_mask_iou (float): Minimum cross-model mask IoU.
        review_merge_gap (int): Maximum gap when merging review segments.
    """

    min_bbox_iou: float = 0.10
    min_mask_iou: float = 0.10
    max_area_ratio: float = 3.0
    max_center_jump: float = 2.0
    class_jitter_window: int = 4
    class_jitter_changes: int = 1
    max_missing_frames: int = 1
    min_model_bbox_iou: float = 0.50
    min_model_mask_iou: float = 0.50
    review_merge_gap: int = 2

    def __post_init__(self) -> None:
        """Validate all configured thresholds.

        Raises:
            ValueError: If a threshold is outside its valid range.
        """
        probability_fields = (
            "min_bbox_iou",
            "min_mask_iou",
            "min_model_bbox_iou",
            "min_model_mask_iou",
        )
        for name in probability_fields:
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in the range [0, 1]")
        if self.max_area_ratio < 1.0:
            raise ValueError("max_area_ratio must be at least 1")
        if self.max_center_jump < 0.0:
            raise ValueError("max_center_jump must be non-negative")
        if self.class_jitter_window < 2:
            raise ValueError("class_jitter_window must be at least 2")
        if self.class_jitter_changes < 1:
            raise ValueError("class_jitter_changes must be at least 1")
        if self.class_jitter_changes >= self.class_jitter_window:
            raise ValueError(
                "class_jitter_changes must be less than " "class_jitter_window"
            )
        if self.max_missing_frames < 0:
            raise ValueError("max_missing_frames must be non-negative")
        if self.review_merge_gap < 0:
            raise ValueError("review_merge_gap must be non-negative")


@dataclass(slots=True)
class QualityEvent:
    """One temporal quality problem detected in a video track.

    Attributes:
        event_type (str): Stable machine-readable issue type.
        start_frame (int): First affected frame, inclusive.
        end_frame (int): Last affected frame, inclusive.
        track_id (Optional[int]): Affected identity, when applicable.
        severity (float): Normalized issue severity in ``[0, 1]``.
        metrics (dict[str, object]): Measurements explaining the event.
    """

    event_type: str
    start_frame: int
    end_frame: int
    track_id: Optional[int]
    severity: float
    metrics: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the event interval and severity.

        Raises:
            ValueError: If the event contains invalid temporal values.
        """
        if self.start_frame < 0:
            raise ValueError("start_frame must be non-negative")
        if self.end_frame < self.start_frame:
            raise ValueError("end_frame must not precede start_frame")
        if not 0.0 <= self.severity <= 1.0:
            raise ValueError("severity must be in the range [0, 1]")


@dataclass(slots=True)
class ReviewSegment:
    """A contiguous video interval that requires human review.

    Attributes:
        start_frame (int): First frame to review, inclusive.
        end_frame (int): Last frame to review, inclusive.
        events (list[QualityEvent]): Quality events merged into the interval.
        track_ids (set[int]): Object identities involved in the interval.
        event_types (set[str]): Unique issue types in the interval.
    """

    start_frame: int
    end_frame: int
    events: list[QualityEvent] = field(default_factory=list)
    track_ids: set[int] = field(default_factory=set)
    event_types: set[str] = field(default_factory=set)

    @classmethod
    def from_event(cls, event: QualityEvent) -> "ReviewSegment":
        """Create a review segment containing one quality event.

        Args:
            event (QualityEvent): Event that starts the review segment.

        Returns:
            ReviewSegment: Newly initialized review segment.
        """
        track_ids = set()
        if event.track_id is not None:
            track_ids.add(event.track_id)
        return cls(
            start_frame=event.start_frame,
            end_frame=event.end_frame,
            events=[event],
            track_ids=track_ids,
            event_types={event.event_type},
        )

    def add_event(self, event: QualityEvent) -> None:
        """Merge one quality event into this review interval.

        Args:
            event (QualityEvent): Event close enough to this segment.
        """
        self.start_frame = min(self.start_frame, event.start_frame)
        self.end_frame = max(self.end_frame, event.end_frame)
        self.events.append(event)
        self.events.sort(key=lambda item: (item.start_frame, item.end_frame))
        if event.track_id is not None:
            self.track_ids.add(event.track_id)
        self.event_types.add(event.event_type)


@dataclass(slots=True)
class TrackState:
    """Temporal observations belonging to one stable object identity.

    Attributes:
        track_id (int): Stable identity assigned by the scheduler.
        frame_indices (list[int]): Ordered frame numbers with observations.
        detections (list[VideoDetection]): Recent detections matching frames.
        history_limit (int): Maximum observations retained for quality checks.
        missing_reported_through (Optional[int]): Last missing frame already
            reported to the review queue.
    """

    track_id: int
    frame_indices: list[int] = field(default_factory=list)
    detections: list[VideoDetection] = field(default_factory=list)
    history_limit: int = 4
    missing_reported_through: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate track identity and history capacity.

        Raises:
            ValueError: If the identity or history capacity is invalid.
        """
        if self.track_id <= 0:
            raise ValueError("track_id must be positive")
        if self.history_limit < 2:
            raise ValueError("history_limit must be at least 2")

    @property
    def last_frame_index(self) -> Optional[int]:
        """Return the most recent frame number, if the track is non-empty."""
        if not self.frame_indices:
            return None
        return self.frame_indices[-1]

    @property
    def last_detection(self) -> Optional[VideoDetection]:
        """Return the most recent observation, if the track is non-empty."""
        if not self.detections:
            return None
        return self.detections[-1]

    def add(self, frame_index: int, detection: VideoDetection) -> None:
        """Append a later detection while preserving temporal order.

        Args:
            frame_index (int): Frame containing the observation.
            detection (VideoDetection): Observation associated with this ID.

        Raises:
            ValueError: If the frame is negative or does not move forward.
        """
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if self.frame_indices and frame_index <= self.frame_indices[-1]:
            raise ValueError("track frames must be strictly increasing")
        self.frame_indices.append(frame_index)
        self.detections.append(detection)
        if len(self.frame_indices) > self.history_limit:
            del self.frame_indices[: -self.history_limit]
            del self.detections[: -self.history_limit]
        self.missing_reported_through = None


def evaluate_model_disagreement(
    track_id: int,
    frame_index: int,
    primary: VideoDetection,
    alternatives: Mapping[str, Optional[VideoDetection]],
    thresholds: QualityThresholds,
) -> Optional[QualityEvent]:
    """Compare a primary observation with named peer-model outputs.

    Args:
        track_id (int): Stable identity under comparison.
        frame_index (int): Frame containing all observations.
        primary (VideoDetection): Reference observation.
        alternatives (Mapping[str, Optional[VideoDetection]]): Named peer
            outputs. Missing detections are represented with ``None``.
        thresholds (QualityThresholds): Cross-model quality thresholds.

    Returns:
        Optional[QualityEvent]: One aggregated disagreement event, or ``None``
        when every available model agrees.

    Raises:
        ValueError: If the track ID or frame index is invalid.
    """
    if track_id <= 0:
        raise ValueError("track_id must be positive")
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    disagreements: dict[str, tuple[str, ...]] = {}
    measurements: dict[str, dict[str, object]] = {}
    severities: list[float] = []
    for model_name, alternative in alternatives.items():
        reasons: list[str] = []
        metrics: dict[str, object] = {}
        if alternative is None:
            disagreements[model_name] = ("missing_detection",)
            severities.append(1.0)
            continue
        if (
            alternative.class_id != primary.class_id
            or alternative.label != primary.label
        ):
            reasons.append("class")
            metrics["label"] = alternative.label
            metrics["class_id"] = alternative.class_id
            severities.append(1.0)
        overlap = bbox_iou(primary.bbox, alternative.bbox)
        metrics["bbox_iou"] = overlap
        if overlap < thresholds.min_model_bbox_iou:
            reasons.append("bbox")
            severities.append(
                _lower_bound_severity(overlap, thresholds.min_model_bbox_iou)
            )
        if primary.mask is not None and alternative.mask is not None:
            overlap_mask = mask_iou(primary.mask, alternative.mask)
            metrics["mask_iou"] = overlap_mask
            if overlap_mask < thresholds.min_model_mask_iou:
                reasons.append("mask")
                severities.append(
                    _lower_bound_severity(
                        overlap_mask,
                        thresholds.min_model_mask_iou,
                    )
                )
        measurements[model_name] = metrics
        if reasons:
            disagreements[model_name] = tuple(reasons)
    if not disagreements:
        return None
    return QualityEvent(
        event_type=QUALITY_MODEL_DISAGREEMENT,
        start_frame=frame_index,
        end_frame=frame_index,
        track_id=track_id,
        severity=max(severities, default=0.0),
        metrics={
            "models": disagreements,
            "measurements": measurements,
        },
    )


def _lower_bound_severity(value: float, threshold: float) -> float:
    """Normalize how far a value falls below a lower-bound threshold.

    Args:
        value (float): Measured value.
        threshold (float): Required lower bound.

    Returns:
        float: Severity in the inclusive range ``[0, 1]``.
    """
    if threshold <= 0.0:
        return 0.0
    return float(np.clip((threshold - value) / threshold, 0.0, 1.0))


def _upper_bound_severity(value: float, threshold: float) -> float:
    """Normalize how far a value exceeds an upper-bound threshold.

    Args:
        value (float): Measured value.
        threshold (float): Permitted upper bound.

    Returns:
        float: Severity in the inclusive range ``[0, 1]``.
    """
    if threshold <= 0.0:
        return 1.0 if value > 0.0 else 0.0
    return float(np.clip((value - threshold) / threshold, 0.0, 1.0))


@dataclass(slots=True)
class SequenceState:
    """Track collection, quality events, and the derived review queue.

    The caller remains responsible for association. Each call to
    :meth:`update_track` supplies the stable ``track_id`` chosen by the video
    scheduler. This class validates temporal continuity for that identity.

    Attributes:
        thresholds (QualityThresholds): Active quality configuration.
        tracks (dict[int, TrackState]): State indexed by stable track ID.
        events (list[QualityEvent]): All detected quality problems.
        review_segments (list[ReviewSegment]): Merged human-review queue.
        next_track_id (int): Next automatically allocated identity.
    """

    thresholds: QualityThresholds = field(default_factory=QualityThresholds)
    tracks: dict[int, TrackState] = field(default_factory=dict)
    events: list[QualityEvent] = field(default_factory=list)
    review_segments: list[ReviewSegment] = field(default_factory=list)
    next_track_id: int = 1

    def allocate_track_id(self) -> int:
        """Allocate a positive track ID that has not been used.

        Returns:
            int: Newly reserved track ID.
        """
        while self.next_track_id in self.tracks:
            self.next_track_id += 1
        track_id = self.next_track_id
        self.next_track_id += 1
        return track_id

    def register_track(
        self,
        frame_index: int,
        detection: VideoDetection,
        track_id: Optional[int] = None,
    ) -> int:
        """Register a new stable identity and its first observation.

        Args:
            frame_index (int): Frame containing the first observation.
            detection (VideoDetection): First observation for the track.
            track_id (Optional[int]): Explicit identity or ``None`` to allocate.

        Returns:
            int: Registered stable identity.

        Raises:
            ValueError: If the requested ID already exists or is invalid.
        """
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if track_id is None:
            track_id = self.allocate_track_id()
        if track_id <= 0:
            raise ValueError("track_id must be positive")
        if track_id in self.tracks:
            raise ValueError(f"track_id {track_id} is already registered")
        track = TrackState(
            track_id=track_id,
            history_limit=self.thresholds.class_jitter_window,
        )
        track.add(frame_index, detection)
        self.tracks[track_id] = track
        self.next_track_id = max(self.next_track_id, track_id + 1)
        return track_id

    def update_track(
        self,
        track_id: int,
        frame_index: int,
        detection: VideoDetection,
        model_detections: Optional[
            Mapping[str, Optional[VideoDetection]]
        ] = None,
    ) -> list[QualityEvent]:
        """Append an associated observation and run temporal checks.

        Args:
            track_id (int): Stable identity assigned to the observation.
            frame_index (int): Frame containing the observation.
            detection (VideoDetection): Primary-model observation.
            model_detections (Optional[Mapping[str, Optional[VideoDetection]]]):
                Other model observations for disagreement checks. ``None``
                values represent models that missed the object.

        Returns:
            list[QualityEvent]: Events generated by this update.

        Raises:
            KeyError: If the track has not been registered.
        """
        if track_id not in self.tracks:
            raise KeyError(f"unknown track_id {track_id}")
        track = self.tracks[track_id]
        previous = track.last_detection
        previous_frame = track.last_frame_index
        if previous is None or previous_frame is None:
            raise RuntimeError("registered tracks must contain a detection")

        generated = self._evaluate_transition(
            track, previous, previous_frame, detection, frame_index
        )
        if model_detections:
            disagreement = evaluate_model_disagreement(
                track_id,
                frame_index,
                detection,
                model_detections,
                self.thresholds,
            )
            if disagreement is not None:
                generated.append(disagreement)
        track.add(frame_index, detection)
        for event in generated:
            self.record_event(event)
        return generated

    def mark_missing(
        self, track_id: int, frame_index: int
    ) -> Optional[QualityEvent]:
        """Report an unmatched track after its missing-frame tolerance.

        This method covers tracks that disappear and never reappear. A video
        scheduler can call it for every unmatched active identity. Consecutive
        calls emit only the newly observed missing range, and the review queue
        merges those ranges into one segment.

        Args:
            track_id (int): Stable identity absent from the current frame.
            frame_index (int): Current frame without a matching observation.

        Returns:
            Optional[QualityEvent]: Newly reportable break interval, or
            ``None`` while the configured tolerance has not been exceeded.

        Raises:
            KeyError: If the track has not been registered.
            ValueError: If the missing frame is not later than track state.
        """
        if track_id not in self.tracks:
            raise KeyError(f"unknown track_id {track_id}")
        track = self.tracks[track_id]
        last_frame = track.last_frame_index
        if last_frame is None:
            raise RuntimeError("registered tracks must contain a detection")
        if frame_index <= last_frame:
            raise ValueError(
                "missing frame must be later than the last detection"
            )
        if (
            track.missing_reported_through is not None
            and frame_index <= track.missing_reported_through
        ):
            raise ValueError("missing frames must be reported in order")

        first_reportable = last_frame + self.thresholds.max_missing_frames + 1
        previous_report = track.missing_reported_through
        start_frame = max(
            first_reportable,
            (
                previous_report + 1
                if previous_report is not None
                else first_reportable
            ),
        )
        if frame_index < first_reportable:
            return None
        missing_frames = frame_index - last_frame
        event = QualityEvent(
            event_type=QUALITY_TRACK_BREAK,
            start_frame=start_frame,
            end_frame=frame_index,
            track_id=track_id,
            severity=float(
                np.clip(
                    (missing_frames - self.thresholds.max_missing_frames)
                    / max(1, missing_frames),
                    0.0,
                    1.0,
                )
            ),
            metrics={"missing_frames": missing_frames},
        )
        track.missing_reported_through = frame_index
        self.record_event(event)
        return event

    def record_event(self, event: QualityEvent) -> None:
        """Store an event and update the merged human-review queue.

        A track break extending beyond the latest observation also advances
        missing-report progress so its later reappearance cannot duplicate it.

        Args:
            event (QualityEvent): Quality problem to persist.
        """
        if (
            event.event_type == QUALITY_TRACK_BREAK
            and event.track_id in self.tracks
        ):
            track = self.tracks[event.track_id]
            last_frame = track.last_frame_index
            if last_frame is not None and event.end_frame > last_frame:
                previous_report = track.missing_reported_through
                if (
                    previous_report is None
                    or event.end_frame > previous_report
                ):
                    track.missing_reported_through = event.end_frame
        event_key = (event.start_frame, event.end_frame)
        last_key = (
            (self.events[-1].start_frame, self.events[-1].end_frame)
            if self.events
            else None
        )
        self.events.append(event)
        if last_key is not None and event_key < last_key:
            self.events.sort(
                key=lambda item: (item.start_frame, item.end_frame)
            )
            self.review_segments = merge_review_segments(
                self.events, self.thresholds.review_merge_gap
            )
            return
        if (
            not self.review_segments
            or event.start_frame
            > self.review_segments[-1].end_frame
            + self.thresholds.review_merge_gap
            + 1
        ):
            self.review_segments.append(ReviewSegment.from_event(event))
            return
        self.review_segments[-1].add_event(event)

    def _evaluate_transition(
        self,
        track: TrackState,
        previous: VideoDetection,
        previous_frame: int,
        current: VideoDetection,
        frame_index: int,
    ) -> list[QualityEvent]:
        """Evaluate temporal continuity between two observations.

        Args:
            track (TrackState): Track receiving the current observation.
            previous (VideoDetection): Previous observation.
            previous_frame (int): Frame of the previous observation.
            current (VideoDetection): Current observation.
            frame_index (int): Frame of the current observation.

        Returns:
            list[QualityEvent]: Detected transition problems.
        """
        if frame_index <= previous_frame:
            raise ValueError("track frames must be strictly increasing")
        events: list[QualityEvent] = []
        missing_frames = frame_index - previous_frame - 1
        first_unreported_frame = previous_frame + 1
        if track.missing_reported_through is not None:
            first_unreported_frame = max(
                first_unreported_frame,
                track.missing_reported_through + 1,
            )
        last_missing_frame = frame_index - 1
        if (
            missing_frames > self.thresholds.max_missing_frames
            and first_unreported_frame <= last_missing_frame
        ):
            events.append(
                QualityEvent(
                    event_type=QUALITY_TRACK_BREAK,
                    start_frame=first_unreported_frame,
                    end_frame=last_missing_frame,
                    track_id=track.track_id,
                    severity=float(
                        np.clip(
                            (
                                missing_frames
                                - self.thresholds.max_missing_frames
                            )
                            / max(1, missing_frames),
                            0.0,
                            1.0,
                        )
                    ),
                    metrics={"missing_frames": missing_frames},
                )
            )

        box_overlap = bbox_iou(previous.bbox, current.bbox)
        if box_overlap < self.thresholds.min_bbox_iou:
            events.append(
                QualityEvent(
                    event_type=QUALITY_BBOX_DRIFT,
                    start_frame=previous_frame,
                    end_frame=frame_index,
                    track_id=track.track_id,
                    severity=_lower_bound_severity(
                        box_overlap, self.thresholds.min_bbox_iou
                    ),
                    metrics={"bbox_iou": box_overlap},
                )
            )

        area_change = bbox_area_ratio(previous.bbox, current.bbox)
        if area_change > self.thresholds.max_area_ratio:
            events.append(
                QualityEvent(
                    event_type=QUALITY_AREA_JUMP,
                    start_frame=previous_frame,
                    end_frame=frame_index,
                    track_id=track.track_id,
                    severity=_upper_bound_severity(
                        area_change, self.thresholds.max_area_ratio
                    ),
                    metrics={"bbox_area_ratio": area_change},
                )
            )

        center_displacement = normalized_center_jump(
            previous.bbox, current.bbox
        )
        if center_displacement > self.thresholds.max_center_jump:
            events.append(
                QualityEvent(
                    event_type=QUALITY_CENTER_JUMP,
                    start_frame=previous_frame,
                    end_frame=frame_index,
                    track_id=track.track_id,
                    severity=_upper_bound_severity(
                        center_displacement, self.thresholds.max_center_jump
                    ),
                    metrics={"normalized_center_jump": center_displacement},
                )
            )

        if previous.mask is not None and current.mask is not None:
            mask_overlap = mask_iou(previous.mask, current.mask)
            if mask_overlap < self.thresholds.min_mask_iou:
                events.append(
                    QualityEvent(
                        event_type=QUALITY_MASK_DRIFT,
                        start_frame=previous_frame,
                        end_frame=frame_index,
                        track_id=track.track_id,
                        severity=_lower_bound_severity(
                            mask_overlap, self.thresholds.min_mask_iou
                        ),
                        metrics={"mask_iou": mask_overlap},
                    )
                )

        labels = [item.label for item in track.detections]
        labels.append(current.label)
        labels = labels[-self.thresholds.class_jitter_window :]
        changes = sum(
            first != second for first, second in zip(labels, labels[1:])
        )
        if (
            current.label != previous.label
            and changes >= self.thresholds.class_jitter_changes
        ):
            events.append(
                QualityEvent(
                    event_type=QUALITY_CLASS_JITTER,
                    start_frame=(
                        track.frame_indices[-len(labels) + 1]
                        if len(labels) > 1
                        else frame_index
                    ),
                    end_frame=frame_index,
                    track_id=track.track_id,
                    severity=min(
                        1.0,
                        changes
                        / max(1, self.thresholds.class_jitter_window - 1),
                    ),
                    metrics={
                        "label_changes": changes,
                        "labels": tuple(labels),
                    },
                )
            )
        return events


def merge_review_segments(
    events: Sequence[QualityEvent], merge_gap: int
) -> list[ReviewSegment]:
    """Merge overlapping or nearby events into chronological review clips.

    Events from different identities share a segment when their frame ranges
    overlap or are at most ``merge_gap`` frames apart. This produces a compact
    global review queue for the source video.

    Args:
        events (Sequence[QualityEvent]): Quality events to merge.
        merge_gap (int): Maximum number of frames between merged events.

    Returns:
        list[ReviewSegment]: Sorted, non-overlapping review intervals.

    Raises:
        ValueError: If ``merge_gap`` is negative.
    """
    if merge_gap < 0:
        raise ValueError("merge_gap must be non-negative")
    ordered = sorted(
        events, key=lambda item: (item.start_frame, item.end_frame)
    )
    segments: list[ReviewSegment] = []
    for event in ordered:
        if (
            not segments
            or event.start_frame > segments[-1].end_frame + merge_gap + 1
        ):
            segments.append(ReviewSegment.from_event(event))
            continue
        segments[-1].add_event(event)
    return segments


__all__ = [
    "Detection",
    "QUALITY_AREA_JUMP",
    "QUALITY_BBOX_DRIFT",
    "QUALITY_CENTER_JUMP",
    "QUALITY_CLASS_JITTER",
    "QUALITY_MASK_DRIFT",
    "QUALITY_MODEL_DISAGREEMENT",
    "QUALITY_TRACK_BREAK",
    "QualityEvent",
    "QualityThresholds",
    "ReviewSegment",
    "SequenceState",
    "TrackState",
    "VideoDetection",
    "area_ratio",
    "bbox_area_ratio",
    "bbox_iou",
    "center_jump",
    "evaluate_model_disagreement",
    "mask_iou",
    "merge_review_segments",
    "normalized_center_jump",
]

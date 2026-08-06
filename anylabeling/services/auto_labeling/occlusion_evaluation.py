"""Evaluate basketball identity continuity on reviewed occlusion events."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass(frozen=True, slots=True)
class OcclusionEvent:
    """One reviewed disappearance and reappearance interval.

    Attributes:
        event_id (str): Stable event identifier within the evaluation set.
        video_id (str): Source-video identifier.
        last_visible_frame (int): Last frame with a visible target ball.
        first_missing_frame (int): First frame without a visible target ball.
        reappear_frame (int): First frame where the target ball reappears.
        same_ball (bool): Whether the reappeared ball is the original target.
        disappear_reason (str): Reviewed reason for target disappearance.
        review_status (str): Human-review status for the event.
        last_visible_bbox_index (Optional[int]): Optional zero-based target-ball
            index within the last-visible frame's class-filtered YOLO boxes.
        reappear_bbox_index (Optional[int]): Optional zero-based target-ball
            index within the reappearance frame's class-filtered YOLO boxes.
            Legacy files may contain a global annotation index; an out-of-range
            value is preserved and reported as an ambiguous fallback.
    """

    event_id: str
    video_id: str
    last_visible_frame: int
    first_missing_frame: int
    reappear_frame: int
    same_ball: bool
    disappear_reason: str
    review_status: str
    last_visible_bbox_index: Optional[int] = None
    reappear_bbox_index: Optional[int] = None

    @property
    def missing_frames(self) -> int:
        """Return the number of frames without a visible ball.

        Returns:
            int: Number of frames from first missing through pre-reappearance.
        """
        return self.reappear_frame - self.first_missing_frame


def load_occlusion_events(paths: Iterable[str | Path]) -> list[OcclusionEvent]:
    """Load whitespace-separated JSON objects from one or more files.

    The reviewed files may contain one compact object per line or one
    pretty-printed object per paragraph.

    Args:
        paths (Iterable[str | Path]): Event annotation files.

    Returns:
        list[OcclusionEvent]: Validated confirmed events in file order.

    Raises:
        ValueError: If an event has inconsistent frame boundaries.
    """
    decoder = json.JSONDecoder()
    events: list[OcclusionEvent] = []
    for path_value in paths:
        path = Path(path_value)
        content = path.read_text(encoding="utf-8")
        offset = 0
        while offset < len(content):
            while offset < len(content) and content[offset].isspace():
                offset += 1
            if offset >= len(content):
                break
            item, offset = decoder.raw_decode(content, offset)
            event = OcclusionEvent(
                event_id=str(item["event_id"]),
                video_id=str(item["video_id"]),
                last_visible_frame=int(item["last_visible_frame"]),
                first_missing_frame=int(item["first_missing_frame"]),
                reappear_frame=int(item["reappear_frame"]),
                same_ball=bool(item["same_ball"]),
                disappear_reason=str(item["disappear_reason"]),
                review_status=str(item["review_status"]),
                last_visible_bbox_index=_optional_int(
                    item.get("last_visible_bbox_index")
                ),
                reappear_bbox_index=_optional_int(
                    item.get("reappear_bbox_index")
                ),
            )
            if event.first_missing_frame != event.last_visible_frame + 1:
                raise ValueError(
                    f"{event.event_id}: first_missing_frame must follow "
                    "last_visible_frame"
                )
            if event.reappear_frame <= event.last_visible_frame:
                raise ValueError(
                    f"{event.event_id}: reappear_frame must be later"
                )
            if event.same_ball and event.review_status == "confirmed":
                events.append(event)
    return events


def evaluate_occlusion_events(
    events: Iterable[OcclusionEvent],
    prediction_dir: str | Path,
    ground_truth_dir: str | Path,
    image_width: int = 1920,
    image_height: int = 1080,
    ball_class_id: int = 0,
    match_iou: float = 0.10,
    retired_track_ttl: int = 150,
    max_lost_frames: int = 10,
) -> dict[str, Any]:
    """Measure detector recall, ID recovery, and hidden-frame pollution.

    Args:
        events (Iterable[OcclusionEvent]): Confirmed evaluation intervals.
        prediction_dir (str | Path): X-AnyLabeling per-frame JSON directory.
        ground_truth_dir (str | Path): YOLO label directory.
        image_width (int): Source frame width.
        image_height (int): Source frame height.
        ball_class_id (int): YOLO class ID for the visible basketball.
        match_iou (float): Minimum prediction-to-truth box IoU.
        retired_track_ttl (int): Configured ID recovery window in frames.
        max_lost_frames (int): Missing-frame grace before track retirement.

    Returns:
        dict[str, Any]: Aggregate, reason-level, and event-level metrics.

    Raises:
        ValueError: If events span videos or recovery limits are negative.
    """
    event_list = list(events)
    video_ids = {event.video_id for event in event_list}
    if len(video_ids) > 1:
        raise ValueError(
            "events span multiple videos but prediction_dir and "
            "ground_truth_dir each identify only one video; evaluate each "
            "video separately"
        )
    if retired_track_ttl < 0:
        raise ValueError("retired_track_ttl must be non-negative")
    if max_lost_frames < 0:
        raise ValueError("max_lost_frames must be non-negative")

    prediction_root = Path(prediction_dir)
    truth_root = Path(ground_truth_dir)
    rows: list[dict[str, Any]] = []
    for event in event_list:
        before_id, before_iou, before_selection = _matched_track(
            prediction_root,
            truth_root,
            event.last_visible_frame,
            image_width,
            image_height,
            ball_class_id,
            match_iou,
            event.last_visible_bbox_index,
        )
        after_id, after_iou, after_selection = _matched_track(
            prediction_root,
            truth_root,
            event.reappear_frame,
            image_width,
            image_height,
            ball_class_id,
            match_iou,
            event.reappear_bbox_index,
        )
        polluted_frames = 0
        if before_id is not None:
            polluted_frames = sum(
                _frame_contains_track(prediction_root, frame, before_id)
                for frame in range(
                    event.first_missing_frame, event.reappear_frame
                )
            )
        identity_recovered: Optional[bool] = None
        if before_id is not None and after_id is not None:
            identity_recovered = before_id == after_id
        retired_age_at_reappearance = max(
            0, event.missing_frames - max_lost_frames
        )
        rows.append(
            {
                **asdict(event),
                "missing_frames": event.missing_frames,
                "retired_age_at_reappearance": retired_age_at_reappearance,
                "within_retired_track_ttl": (
                    retired_age_at_reappearance <= retired_track_ttl
                ),
                "last_visible_track_id": before_id,
                "last_visible_match_iou": before_iou,
                "last_visible_target_selection": before_selection,
                "reappear_track_id": after_id,
                "reappear_match_iou": after_iou,
                "reappear_target_selection": after_selection,
                "identity_recovered": identity_recovered,
                "old_id_output_during_missing_frames": polluted_frames,
                "old_id_suppression_rate": (
                    1.0 - polluted_frames / event.missing_frames
                    if before_id is not None and event.missing_frames > 0
                    else None
                ),
            }
        )

    return {
        "event_count": len(rows),
        "retired_track_ttl": retired_track_ttl,
        "max_lost_frames": max_lost_frames,
        "match_iou": match_iou,
        "overall": _summarize(rows),
        "by_reason": {
            reason: _summarize(
                [row for row in rows if row["disappear_reason"] == reason]
            )
            for reason in sorted(
                {str(row["disappear_reason"]) for row in rows}
            )
        },
        "events": rows,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize event rows with explicit metric denominators.

    Args:
        rows (list[dict[str, Any]]): Per-event evaluation records.

    Returns:
        dict[str, Any]: Detection, identity, suppression, and target-selection
        aggregates for the supplied records.
    """
    total = len(rows)
    before_detected = sum(
        row["last_visible_track_id"] is not None for row in rows
    )
    after_detected = sum(row["reappear_track_id"] is not None for row in rows)
    evaluable = [row for row in rows if row["identity_recovered"] is not None]
    recovered = sum(row["identity_recovered"] is True for row in evaluable)
    suppression_rows = [
        row
        for row in rows
        if row["last_visible_track_id"] is not None
        and row["missing_frames"] > 0
    ]
    missing_frames = sum(row["missing_frames"] for row in suppression_rows)
    polluted_frames = sum(
        row["old_id_output_during_missing_frames"] for row in suppression_rows
    )
    return {
        "events": total,
        "last_visible_detection_rate": _ratio(before_detected, total),
        "reappear_detection_rate": _ratio(after_detected, total),
        "identity_recovery_evaluable_events": len(evaluable),
        "identity_recovery_rate": _ratio(recovered, len(evaluable)),
        "end_to_end_identity_recovery_rate": _ratio(recovered, total),
        "old_id_missing_frames_evaluated": missing_frames,
        "old_id_polluted_frames": polluted_frames,
        "old_id_suppression_rate": _ratio(
            missing_frames - polluted_frames, missing_frames
        ),
        "last_visible_target_selection": _selection_counts(
            rows, "last_visible_target_selection"
        ),
        "reappear_target_selection": _selection_counts(
            rows, "reappear_target_selection"
        ),
    }


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    """Return a safe metric ratio.

    Args:
        numerator (int): Count represented by the ratio.
        denominator (int): Total count for the ratio.

    Returns:
        Optional[float]: Ratio, or ``None`` when the denominator is zero.
    """
    return numerator / denominator if denominator else None


def _selection_counts(
    rows: list[dict[str, Any]], field_name: str
) -> dict[str, int]:
    """Count target-selection outcomes without hiding ambiguous fallbacks.

    Args:
        rows (list[dict[str, Any]]): Per-event evaluation records.
        field_name (str): Selection field to aggregate.

    Returns:
        dict[str, int]: Outcome name to event count.
    """
    outcomes = {str(row[field_name]) for row in rows}
    return {
        outcome: sum(str(row[field_name]) == outcome for row in rows)
        for outcome in sorted(outcomes)
    }


def _matched_track(
    prediction_dir: Path,
    truth_dir: Path,
    frame_index: int,
    image_width: int,
    image_height: int,
    ball_class_id: int,
    match_iou: float,
    truth_box_index: Optional[int] = None,
) -> tuple[Optional[int], Optional[float], str]:
    """Find the predicted basketball identity matching visible truth.

    Args:
        prediction_dir (Path): Directory containing frame prediction JSON.
        truth_dir (Path): Directory containing YOLO detection labels.
        frame_index (int): Source-video frame to evaluate.
        image_width (int): Source-frame width in pixels.
        image_height (int): Source-frame height in pixels.
        ball_class_id (int): YOLO class ID for target-ball boxes.
        match_iou (float): Minimum accepted prediction-to-truth box IoU.
        truth_box_index (Optional[int]): Zero-based index within the frame's
            class-filtered target-ball boxes. Out-of-range legacy values fall
            back to all target boxes and are reported in the return value.

    Returns:
        tuple: Matched group ID, best IoU, and target-selection outcome.
    """
    truth_boxes = _load_yolo_boxes(
        truth_dir / f"frame_{frame_index:06d}.txt",
        image_width,
        image_height,
        ball_class_id,
    )
    if truth_box_index is None:
        selected_truth_boxes = truth_boxes
        target_selection = "max_iou_fallback_missing_index"
    elif 0 <= truth_box_index < len(truth_boxes):
        selected_truth_boxes = [truth_boxes[truth_box_index]]
        target_selection = "explicit_index"
    else:
        selected_truth_boxes = truth_boxes
        target_selection = "max_iou_fallback_out_of_range"
    if not truth_boxes:
        target_selection = "no_ground_truth"
    predictions = _load_prediction_shapes(
        prediction_dir / f"frame_{frame_index:06d}.json"
    )
    best_id: Optional[int] = None
    best_iou = 0.0
    for shape in predictions:
        if str(shape.get("label", "")).strip().lower() not in {
            "ball",
            "basketball",
            "sports ball",
        }:
            continue
        group_id = shape.get("group_id")
        points = shape.get("points") or []
        if group_id is None or not points:
            continue
        predicted_box = _points_bbox(points)
        overlap = max(
            (
                _bbox_iou(predicted_box, truth_box)
                for truth_box in selected_truth_boxes
            ),
            default=0.0,
        )
        if overlap > best_iou:
            best_iou = overlap
            best_id = int(group_id)
    if best_id is None or best_iou < match_iou:
        return None, best_iou if best_iou else None, target_selection
    return best_id, best_iou, target_selection


def _frame_contains_track(
    prediction_dir: Path, frame_index: int, track_id: int
) -> int:
    """Return one when a prediction frame emits the requested ID.

    Args:
        prediction_dir (Path): Directory containing frame prediction JSON.
        frame_index (int): Source-video frame to inspect.
        track_id (int): Persistent identity to find.

    Returns:
        int: One when the identity is present, otherwise zero.
    """
    shapes = _load_prediction_shapes(
        prediction_dir / f"frame_{frame_index:06d}.json"
    )
    return int(
        any(
            shape.get("group_id") is not None
            and int(shape["group_id"]) == track_id
            for shape in shapes
        )
    )


def _load_prediction_shapes(path: Path) -> list[dict[str, Any]]:
    """Load shapes from one X-AnyLabeling frame JSON when present.

    Args:
        path (Path): Frame annotation path.

    Returns:
        list[dict[str, Any]]: Serialized shapes, or an empty list when absent.
    """
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("shapes", []))


def _load_yolo_boxes(
    path: Path,
    image_width: int,
    image_height: int,
    class_id: int,
) -> list[tuple[float, float, float, float]]:
    """Load one YOLO detection class as absolute ``xyxy`` boxes.

    Args:
        path (Path): YOLO detection label file.
        image_width (int): Source-frame width in pixels.
        image_height (int): Source-frame height in pixels.
        class_id (int): Class ID to retain.

    Returns:
        list[tuple[float, float, float, float]]: Class-filtered absolute boxes
        in their original file order.

    Raises:
        ValueError: If a non-empty row does not contain exactly five columns.
    """
    if not path.exists():
        return []
    boxes = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        values = line.split()
        if not values:
            continue
        if len(values) != 5:
            raise ValueError(
                f"{path}:{line_number}: expected a 5-column YOLO detection "
                f"row, received {len(values)} columns"
            )
        if int(values[0]) != class_id:
            continue
        center_x, center_y, width, height = map(float, values[1:5])
        boxes.append(
            (
                (center_x - width / 2.0) * image_width,
                (center_y - height / 2.0) * image_height,
                (center_x + width / 2.0) * image_width,
                (center_y + height / 2.0) * image_height,
            )
        )
    return boxes


def _points_bbox(
    points: list[list[float]],
) -> tuple[float, float, float, float]:
    """Convert arbitrary shape points to an axis-aligned box.

    Args:
        points (list[list[float]]): Polygon or rectangle points.

    Returns:
        tuple[float, float, float, float]: Axis-aligned ``xyxy`` box.
    """
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Return intersection over union for two ``xyxy`` boxes.

    Args:
        first (tuple[float, float, float, float]): First ``xyxy`` box.
        second (tuple[float, float, float, float]): Second ``xyxy`` box.

    Returns:
        float: Intersection over union in the range from zero to one.
    """
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(
        0.0, second[3] - second[1]
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _optional_int(value: Any) -> Optional[int]:
    """Convert an optional JSON value to an integer.

    Args:
        value (Any): JSON field value.

    Returns:
        Optional[int]: Converted integer, or ``None`` for a null field.
    """
    return None if value is None else int(value)

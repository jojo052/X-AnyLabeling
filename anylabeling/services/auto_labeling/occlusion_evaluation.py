"""Evaluate basketball identity continuity on reviewed occlusion events."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass(frozen=True, slots=True)
class OcclusionEvent:
    """One reviewed disappearance and reappearance interval."""

    event_id: str
    video_id: str
    last_visible_frame: int
    first_missing_frame: int
    reappear_frame: int
    same_ball: bool
    disappear_reason: str
    review_status: str

    @property
    def missing_frames(self) -> int:
        """Return the number of frames without a visible ball."""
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

    Returns:
        dict[str, Any]: Aggregate, reason-level, and event-level metrics.
    """
    prediction_root = Path(prediction_dir)
    truth_root = Path(ground_truth_dir)
    rows: list[dict[str, Any]] = []
    for event in events:
        before_id, before_iou = _matched_track(
            prediction_root,
            truth_root,
            event.last_visible_frame,
            image_width,
            image_height,
            ball_class_id,
            match_iou,
        )
        after_id, after_iou = _matched_track(
            prediction_root,
            truth_root,
            event.reappear_frame,
            image_width,
            image_height,
            ball_class_id,
            match_iou,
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
        rows.append(
            {
                **asdict(event),
                "missing_frames": event.missing_frames,
                "within_retired_track_ttl": (
                    event.missing_frames <= retired_track_ttl
                ),
                "last_visible_track_id": before_id,
                "last_visible_match_iou": before_iou,
                "reappear_track_id": after_id,
                "reappear_match_iou": after_iou,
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
    """Summarize event rows with explicit metric denominators."""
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
        row["old_id_output_during_missing_frames"]
        for row in suppression_rows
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
    }


def _ratio(numerator: int, denominator: int) -> Optional[float]:
    """Return a safe metric ratio."""
    return numerator / denominator if denominator else None


def _matched_track(
    prediction_dir: Path,
    truth_dir: Path,
    frame_index: int,
    image_width: int,
    image_height: int,
    ball_class_id: int,
    match_iou: float,
) -> tuple[Optional[int], Optional[float]]:
    """Find the predicted basketball identity matching visible truth."""
    truth_boxes = _load_yolo_boxes(
        truth_dir / f"frame_{frame_index:06d}.txt",
        image_width,
        image_height,
        ball_class_id,
    )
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
            (_bbox_iou(predicted_box, truth_box) for truth_box in truth_boxes),
            default=0.0,
        )
        if overlap > best_iou:
            best_iou = overlap
            best_id = int(group_id)
    if best_id is None or best_iou < match_iou:
        return None, best_iou if best_iou else None
    return best_id, best_iou


def _frame_contains_track(
    prediction_dir: Path, frame_index: int, track_id: int
) -> int:
    """Return one when a prediction frame emits the requested ID."""
    shapes = _load_prediction_shapes(
        prediction_dir / f"frame_{frame_index:06d}.json"
    )
    return int(any(shape.get("group_id") == track_id for shape in shapes))


def _load_prediction_shapes(path: Path) -> list[dict[str, Any]]:
    """Load shapes from one X-AnyLabeling frame JSON when present."""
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
    """Load one YOLO class as absolute ``xyxy`` boxes."""
    if not path.exists():
        return []
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        values = line.split()
        if len(values) < 5 or int(values[0]) != class_id:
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


def _points_bbox(points: list[list[float]]) -> tuple[float, float, float, float]:
    """Convert arbitrary polygon or rectangle points to an axis-aligned box."""
    xs = [float(point[0]) for point in points]
    ys = [float(point[1]) for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """Return intersection over union for two ``xyxy`` boxes."""
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(
        0.0, first[3] - first[1]
    )
    second_area = max(0.0, second[2] - second[0]) * max(
        0.0, second[3] - second[1]
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0

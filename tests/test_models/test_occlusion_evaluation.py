"""Tests for reviewed basketball occlusion evaluation."""

import json
from pathlib import Path

from anylabeling.services.auto_labeling.occlusion_evaluation import (
    evaluate_occlusion_events,
    load_occlusion_events,
)


def _write_prediction(
    directory: Path,
    frame: int,
    track_id: int,
    points: list[list[float]],
) -> None:
    """Write one minimal X-AnyLabeling prediction frame."""
    data = {
        "shapes": [
            {
                "label": "basketball",
                "group_id": track_id,
                "points": points,
            }
        ]
    }
    (directory / f"frame_{frame:06d}.json").write_text(
        json.dumps(data), encoding="utf-8"
    )


def test_pretty_printed_event_stream_and_identity_metrics(tmp_path: Path) -> None:
    """Reviewed object streams should produce explicit recovery metrics."""
    event_path = tmp_path / "events.jsonl"
    event_path.write_text(
        json.dumps(
            {
                "event_id": "010_occ_0001",
                "video_id": "010",
                "last_visible_frame": 1,
                "first_missing_frame": 2,
                "reappear_frame": 4,
                "same_ball": True,
                "disappear_reason": "person_occlusion",
                "review_status": "confirmed",
            },
            indent=2,
        )
        + "\n\n"
        + json.dumps(
            {
                "event_id": "ignored",
                "video_id": "010",
                "last_visible_frame": 8,
                "first_missing_frame": 9,
                "reappear_frame": 10,
                "same_ball": True,
                "disappear_reason": "person_occlusion",
                "review_status": "pending",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions"
    truths = tmp_path / "truths"
    predictions.mkdir()
    truths.mkdir()
    for frame in (1, 4):
        (truths / f"frame_{frame:06d}.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
        )
    _write_prediction(predictions, 1, 7, [[40, 40], [60, 60]])
    _write_prediction(predictions, 2, 7, [[10, 10], [90, 90]])
    _write_prediction(predictions, 4, 7, [[40, 40], [60, 60]])

    events = load_occlusion_events([event_path])
    result = evaluate_occlusion_events(
        events,
        predictions,
        truths,
        image_width=100,
        image_height=100,
    )

    assert len(events) == 1
    assert result["overall"]["identity_recovery_rate"] == 1.0
    assert result["overall"]["end_to_end_identity_recovery_rate"] == 1.0
    assert result["overall"]["old_id_polluted_frames"] == 1
    assert result["overall"]["old_id_suppression_rate"] == 0.5

"""Tests for reviewed basketball occlusion evaluation."""

import json
from pathlib import Path

import pytest

from anylabeling.services.auto_labeling.occlusion_evaluation import (
    OcclusionEvent,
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


def test_pretty_printed_event_stream_and_identity_metrics(
    tmp_path: Path,
) -> None:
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
    assert result["events"][0]["reappear_bbox_index"] is None
    assert (
        result["events"][0]["reappear_target_selection"]
        == "max_iou_fallback_missing_index"
    )


def test_explicit_reappear_box_index_selects_target_in_multi_ball_frame(
    tmp_path: Path,
) -> None:
    """A frame-local box index should disambiguate multiple basketballs."""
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
                "reappear_bbox_index": 1,
            }
        ),
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions"
    truths = tmp_path / "truths"
    predictions.mkdir()
    truths.mkdir()
    (truths / "frame_000001.txt").write_text(
        "0 0.2 0.2 0.2 0.2\n", encoding="utf-8"
    )
    (truths / "frame_000004.txt").write_text(
        "0 0.2 0.2 0.2 0.2\n0 0.8 0.8 0.2 0.2\n",
        encoding="utf-8",
    )
    _write_prediction(predictions, 1, 7, [[10, 10], [30, 30]])
    prediction = {
        "shapes": [
            {
                "label": "basketball",
                "group_id": 7,
                "points": [[10, 10], [30, 30]],
            },
            {
                "label": "basketball",
                "group_id": 11,
                "points": [[70, 70], [90, 90]],
            },
        ]
    }
    (predictions / "frame_000004.json").write_text(
        json.dumps(prediction), encoding="utf-8"
    )

    result = evaluate_occlusion_events(
        load_occlusion_events([event_path]),
        predictions,
        truths,
        image_width=100,
        image_height=100,
    )

    row = result["events"][0]
    assert row["reappear_bbox_index"] == 1
    assert row["reappear_track_id"] == 11
    assert row["identity_recovered"] is False
    assert row["reappear_target_selection"] == "explicit_index"
    assert result["overall"]["reappear_target_selection"] == {
        "explicit_index": 1
    }


def test_out_of_range_legacy_box_index_is_preserved_and_reported(
    tmp_path: Path,
) -> None:
    """A global legacy index should remain parseable and expose fallback."""
    event_path = tmp_path / "events.jsonl"
    event_path.write_text(
        json.dumps(
            {
                "event_id": "001_occ_0001",
                "video_id": "001",
                "last_visible_frame": 1,
                "first_missing_frame": 2,
                "reappear_frame": 4,
                "same_ball": True,
                "disappear_reason": "person_occlusion",
                "review_status": "confirmed",
                "reappear_bbox_index": 606,
            }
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
        _write_prediction(predictions, frame, 7, [[40, 40], [60, 60]])

    events = load_occlusion_events([event_path])
    result = evaluate_occlusion_events(
        events,
        predictions,
        truths,
        image_width=100,
        image_height=100,
    )

    assert events[0].reappear_bbox_index == 606
    assert result["events"][0]["reappear_track_id"] == 7
    assert (
        result["events"][0]["reappear_target_selection"]
        == "max_iou_fallback_out_of_range"
    )
    assert result["overall"]["reappear_target_selection"] == {
        "max_iou_fallback_out_of_range": 1
    }


def test_segmentation_rows_are_rejected_in_detection_evaluation(
    tmp_path: Path,
) -> None:
    """Polygon labels should fail before their coordinates mimic xywh."""
    predictions = tmp_path / "predictions"
    truths = tmp_path / "truths"
    predictions.mkdir()
    truths.mkdir()
    (truths / "frame_000001.txt").write_text(
        "0 0.1 0.1 0.2 0.1 0.2 0.2 0.1 0.2\n", encoding="utf-8"
    )
    event_path = tmp_path / "events.jsonl"
    event_path.write_text(
        json.dumps(
            {
                "event_id": "bad_format",
                "video_id": "010",
                "last_visible_frame": 1,
                "first_missing_frame": 2,
                "reappear_frame": 3,
                "same_ball": True,
                "disappear_reason": "person_occlusion",
                "review_status": "confirmed",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="5-column YOLO detection row"):
        evaluate_occlusion_events(
            load_occlusion_events([event_path]),
            predictions,
            truths,
            image_width=100,
            image_height=100,
        )


def test_retired_ttl_starts_after_lost_frame_grace(tmp_path: Path) -> None:
    """Evaluator eligibility should match scheduler retirement timing."""
    predictions = tmp_path / "predictions"
    truths = tmp_path / "truths"
    predictions.mkdir()
    truths.mkdir()
    events = [
        OcclusionEvent(
            event_id="at_ttl",
            video_id="010",
            last_visible_frame=0,
            first_missing_frame=1,
            reappear_frame=13,
            same_ball=True,
            disappear_reason="person_occlusion",
            review_status="confirmed",
        ),
        OcclusionEvent(
            event_id="after_ttl",
            video_id="010",
            last_visible_frame=20,
            first_missing_frame=21,
            reappear_frame=34,
            same_ball=True,
            disappear_reason="person_occlusion",
            review_status="confirmed",
        ),
    ]

    result = evaluate_occlusion_events(
        events,
        predictions,
        truths,
        retired_track_ttl=2,
        max_lost_frames=10,
    )

    assert result["max_lost_frames"] == 10
    assert result["events"][0]["missing_frames"] == 12
    assert result["events"][0]["retired_age_at_reappearance"] == 2
    assert result["events"][0]["within_retired_track_ttl"] is True
    assert result["events"][1]["missing_frames"] == 13
    assert result["events"][1]["retired_age_at_reappearance"] == 3
    assert result["events"][1]["within_retired_track_ttl"] is False


def test_multiple_video_ids_require_separate_evaluations(
    tmp_path: Path,
) -> None:
    """One prediction directory cannot silently serve multiple videos."""
    events = [
        OcclusionEvent(
            event_id=f"{video_id}_event",
            video_id=video_id,
            last_visible_frame=0,
            first_missing_frame=1,
            reappear_frame=2,
            same_ball=True,
            disappear_reason="person_occlusion",
            review_status="confirmed",
        )
        for video_id in ("010", "001")
    ]

    with pytest.raises(ValueError, match="events span multiple videos"):
        evaluate_occlusion_events(events, tmp_path, tmp_path)

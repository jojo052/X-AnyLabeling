"""Tests for the lightweight temporal basketball branch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anylabeling.services.auto_labeling.temporal_ball import (
    BallFrameTarget,
    TemporalBallPredictor,
    TemporalBallTransformer,
    TemporalBallWindowDataset,
    VISIBILITY_OCCLUDED,
    VISIBILITY_OUT_OF_FRAME,
    VISIBILITY_UNKNOWN,
    VISIBILITY_VISIBLE,
    config_for_scale,
    load_ball_targets,
    save_temporal_checkpoint,
    temporal_ball_loss,
)


def test_model_scales_forward_and_grow_parameter_count() -> None:
    """All controlled scales should preserve outputs and increase capacity."""
    counts: list[int] = []
    for scale in ("tiny", "small", "base"):
        config = config_for_scale(scale, window_size=5, image_size=64)
        model = TemporalBallTransformer(config)
        output = model(torch.zeros(2, 5, 3, 64, 64))
        assert output["heatmap_logits"].shape == (2, 1, 16, 16)
        assert output["box"].shape == (2, 4)
        assert output["visibility_logits"].shape == (2, 3)
        counts.append(model.parameter_count())
    assert counts == sorted(counts)
    assert len(set(counts)) == 3


def test_window_dataset_builds_causal_sample_and_loss() -> None:
    """The training path should produce a finite multi-task loss."""
    config = config_for_scale("tiny", window_size=5, image_size=64)
    frames = np.zeros((3, 64, 64, 3), dtype=np.uint8)
    targets = [
        BallFrameTarget(None, VISIBILITY_OUT_OF_FRAME),
        BallFrameTarget((0.5, 0.4, 0.1, 0.1), VISIBILITY_VISIBLE),
        BallFrameTarget(None, VISIBILITY_OCCLUDED),
    ]
    dataset = TemporalBallWindowDataset(frames, targets, config)
    sample = dataset[1]
    assert sample["frames"].shape == (5, 3, 64, 64)
    assert sample["heatmap"].amax() > 0.9
    assert bool(sample["box_valid"]) is True
    batch = {key: value.unsqueeze(0) for key, value in sample.items()}
    output = TemporalBallTransformer(config)(batch["frames"])
    loss, components = temporal_ball_loss(output, batch)
    assert torch.isfinite(loss)
    assert set(components) == {
        "heatmap_loss",
        "visibility_loss",
        "box_loss",
    }


def test_yolo_and_reviewed_events_create_visibility_targets(
    tmp_path: Path,
) -> None:
    """Reviewed missing intervals should distinguish occlusion and exit."""
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "frame_000000.txt").write_text(
        "1 0.5 0.4 0.1 0.1\n", encoding="utf-8"
    )
    (labels / "frame_000001.txt").write_text(
        "1 0.6 0.4 0.1 0.1\n", encoding="utf-8"
    )
    events = tmp_path / "events.jsonl"
    rows = [
        {
            "event_id": "occ-1",
            "video_id": "demo",
            "last_visible_frame": 0,
            "first_missing_frame": 1,
            "reappear_frame": 3,
            "same_ball": True,
            "disappear_reason": "person_occlusion",
            "review_status": "confirmed",
        }
    ]
    events.write_text(json.dumps(rows[0], indent=2), encoding="utf-8")
    targets = load_ball_targets(4, labels, event_paths=[events])
    assert targets[0].visibility == VISIBILITY_VISIBLE
    assert targets[1].visibility == VISIBILITY_OCCLUDED
    assert targets[1].bbox is None
    assert targets[2].visibility == VISIBILITY_OCCLUDED
    assert targets[3].visibility == VISIBILITY_UNKNOWN
    assert targets[3].supervision_valid is False


def test_unknown_event_reason_does_not_create_false_visibility_target(
    tmp_path: Path,
) -> None:
    """Unsupported review reasons should remain unsupervised."""
    labels = tmp_path / "labels"
    labels.mkdir()
    events = tmp_path / "events.jsonl"
    event = {
        "event_id": "other-1",
        "video_id": "demo",
        "last_visible_frame": 0,
        "first_missing_frame": 1,
        "reappear_frame": 3,
        "same_ball": True,
        "disappear_reason": "camera_cut",
        "review_status": "confirmed",
    }
    events.write_text(json.dumps(event), encoding="utf-8")

    targets = load_ball_targets(4, labels, event_paths=[events])

    assert targets[1].visibility == VISIBILITY_UNKNOWN
    assert targets[1].supervision_valid is False


def test_event_video_id_must_match_manifest_identity(tmp_path: Path) -> None:
    """A misplaced event file should fail before creating supervision."""
    labels = tmp_path / "labels"
    labels.mkdir()
    events = tmp_path / "events.jsonl"
    event = {
        "event_id": "wrong-video-1",
        "video_id": "other-video",
        "last_visible_frame": 0,
        "first_missing_frame": 1,
        "reappear_frame": 3,
        "same_ball": True,
        "disappear_reason": "person_occlusion",
        "review_status": "confirmed",
    }
    events.write_text(json.dumps(event), encoding="utf-8")

    try:
        load_ball_targets(
            4,
            labels,
            event_paths=[events],
            expected_video_id="expected-video",
        )
    except ValueError as error:
        assert "expected expected-video" in str(error)
    else:
        raise AssertionError("cross-video event supervision was accepted")


def test_unknown_and_ambiguous_yolo_frames_are_ignored(
    tmp_path: Path,
) -> None:
    """Missing or multi-ball labels must not become negative supervision."""
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "frame_000000.txt").write_text(
        "1 0.3 0.4 0.1 0.1\n1 0.7 0.4 0.1 0.1\n",
        encoding="utf-8",
    )
    (labels / "frame_000001.txt").write_text(
        "1 0.5 0.4 0.1 0.1 0.25\n",
        encoding="utf-8",
    )
    (labels / "frame_000002.txt").write_text(
        "1 0.6 0.4 0.1 0.1\n",
        encoding="utf-8",
    )
    (labels / "frame_000003.txt").write_text(
        "1.5 0.5 0.4 0.1 0.1\n",
        encoding="utf-8",
    )
    (labels / "frame_000004.txt").write_text(
        "1 nan 0.4 0.1 0.1\n",
        encoding="utf-8",
    )
    (labels / "frame_000005.txt").write_text(
        "1 1.2 0.4 0.1 0.1\n",
        encoding="utf-8",
    )

    targets = load_ball_targets(6, labels)

    assert targets[0].visibility == VISIBILITY_UNKNOWN
    assert targets[0].supervision_valid is False
    assert targets[1].visibility == VISIBILITY_UNKNOWN
    assert targets[1].supervision_valid is False
    assert targets[2].visibility == VISIBILITY_VISIBLE
    assert targets[2].supervision_valid is True
    assert targets[3].visibility == VISIBILITY_UNKNOWN
    assert targets[3].supervision_valid is False
    assert targets[4].supervision_valid is False
    assert targets[5].supervision_valid is False


def test_unknown_sample_is_masked_from_all_losses() -> None:
    """Unreviewed frames should contribute zero heatmap and class loss."""
    config = config_for_scale("tiny", window_size=3, image_size=64)
    frames = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    target = BallFrameTarget(
        None,
        VISIBILITY_UNKNOWN,
        supervision_valid=False,
    )
    sample = TemporalBallWindowDataset(frames, [target], config)[0]
    batch = {key: value.unsqueeze(0) for key, value in sample.items()}
    model = TemporalBallTransformer(config)

    loss, components = temporal_ball_loss(model(batch["frames"]), batch)

    assert float(loss.detach()) == 0.0
    assert components == {
        "heatmap_loss": 0.0,
        "visibility_loss": 0.0,
        "box_loss": 0.0,
    }


def test_checkpoint_loads_streaming_predictor(tmp_path: Path) -> None:
    """A saved checkpoint should execute through the causal wrapper."""
    config = config_for_scale("tiny", window_size=3, image_size=64)
    model = TemporalBallTransformer(config)
    checkpoint = tmp_path / "temporal.pt"
    save_temporal_checkpoint(checkpoint, model, {"test": True})
    predictor = TemporalBallPredictor(checkpoint, confidence_threshold=0.0)
    detection = predictor.update(np.zeros((80, 120, 3), dtype=np.uint8))
    assert detection is not None
    assert detection.label == "basketball"
    assert detection.bbox.shape == (4,)
    predictor.reset()
    assert len(predictor.frames) == 0

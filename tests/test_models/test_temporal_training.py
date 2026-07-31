"""CPU smoke tests for the experimental temporal training workflow."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from anylabeling.services.auto_labeling.temporal_ball import (
    TemporalBallPredictor,
)
from examples.grounding.yoloe.run_temporal_ball_scaling import run_grid
from examples.grounding.yoloe.train_temporal_ball import (
    train,
    validate_whole_video_splits,
)


def _write_tiny_video(path: Path, offset: int) -> None:
    """Write four deterministic frames with a moving bright target.

    Args:
        path (Path): Destination AVI path.
        offset (int): Horizontal offset differentiating each sequence.

    Raises:
        RuntimeError: If OpenCV cannot initialize the video writer.
    """
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (32, 32)
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV MJPG writer is unavailable")
    try:
        for frame_index in range(4):
            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            center_x = min(27, 6 + offset + frame_index * 3)
            cv2.circle(frame, (center_x, 16), 2, (255, 255, 255), -1)
            writer.write(frame)
    finally:
        writer.release()


def _write_sequence(
    root: Path, sequence_id: str, offset: int
) -> dict[str, object]:
    """Create one tiny video, sparse labels, and a reviewed occlusion event.

    Args:
        root (Path): Dataset root.
        sequence_id (str): Sequence filename prefix.
        offset (int): Motion offset for synthetic frames.

    Returns:
        dict[str, object]: Manifest fields shared by either data split.
    """
    video = root / f"{sequence_id}.avi"
    labels = root / f"{sequence_id}-labels"
    events = root / f"{sequence_id}.jsonl"
    labels.mkdir()
    _write_tiny_video(video, offset)
    (labels / "frame_000000.txt").write_text(
        "1 0.25 0.5 0.125 0.125\n", encoding="utf-8"
    )
    (labels / "frame_000002.txt").write_text(
        "1 0.45 0.5 0.125 0.125\n", encoding="utf-8"
    )
    event = {
        "event_id": f"{sequence_id}-occ-1",
        "video_id": sequence_id,
        "last_visible_frame": 0,
        "first_missing_frame": 1,
        "reappear_frame": 2,
        "same_ball": True,
        "disappear_reason": "person_occlusion",
        "review_status": "confirmed",
    }
    events.write_text(json.dumps(event) + "\n", encoding="utf-8")
    return {
        "id": sequence_id,
        "video": video.name,
        "labels": labels.name,
        "events": [events.name],
    }


def _write_manifest(root: Path) -> Path:
    """Create a two-video whole-sequence train and validation manifest.

    Args:
        root (Path): Dataset root.

    Returns:
        Path: Written manifest path.
    """
    train_sequence = _write_sequence(root, "train", 0)
    train_sequence["split"] = "train"
    validation_sequence = _write_sequence(root, "validation", 2)
    validation_sequence["split"] = "validation"
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "ball_class_id": 1,
                "sequences": [train_sequence, validation_sequence],
            }
        ),
        encoding="utf-8",
    )
    return manifest


def _training_args(manifest: Path, output: Path) -> Namespace:
    """Build one minimal CPU trainer namespace.

    Args:
        manifest (Path): Synthetic manifest.
        output (Path): Training output directory.

    Returns:
        Namespace: Arguments accepted by ``train``.
    """
    return Namespace(
        manifest=str(manifest),
        output=str(output),
        scale="tiny",
        window_size=3,
        image_size=32,
        epochs=1,
        batch_size=2,
        learning_rate=3e-4,
        weight_decay=1e-4,
        device="cpu",
        num_workers=0,
        seed=5,
        center_radius=0.25,
        train_samples_per_epoch=2,
    )


def test_temporal_training_checkpoint_and_scaling_grid(tmp_path: Path) -> None:
    """A tiny manifest should train, load, infer, and aggregate one grid run."""
    manifest = _write_manifest(tmp_path)
    training_output = tmp_path / "single-run"

    summary = train(_training_args(manifest, training_output))

    checkpoint = training_output / "best.pt"
    assert checkpoint.is_file()
    assert summary["checkpoint"]["kind"] == "inference_only"
    assert summary["ignored_supervision"] == {"train": 1, "validation": 1}
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert payload["metadata"]["manifest_sha256"] == summary["manifest_sha256"]
    assert payload["metadata"]["training_config"]["scale"] == "tiny"
    predictor = TemporalBallPredictor(
        checkpoint, device="cpu", confidence_threshold=0.0
    )
    detection = predictor.update(np.zeros((32, 32, 3), dtype=np.uint8))
    assert detection is not None
    assert detection.source == "temporal_ball"

    grid_output = tmp_path / "grid"
    grid = run_grid(
        Namespace(
            manifest=str(manifest),
            output=str(grid_output),
            scales=["tiny"],
            optimization_budgets=[2],
            seeds=[11],
            epochs=1,
            batch_size=2,
            window_size=3,
            image_size=32,
            device="cpu",
            num_workers=0,
        )
    )
    assert len(grid["runs"]) == 1
    assert len(grid["aggregates"]) == 1
    assert grid["aggregates"][0]["seeds"] == [11]
    assert (grid_output / "scaling_summary.json").is_file()


def test_whole_video_split_validation_rejects_leakage(tmp_path: Path) -> None:
    """One canonical video path cannot appear in both dataset splits."""
    manifest = {
        "sequences": [
            {
                "id": "train",
                "split": "train",
                "video": "same.avi",
                "labels": "train-labels",
            },
            {
                "id": "validation",
                "split": "validation",
                "video": "same.avi",
                "labels": "validation-labels",
            },
        ]
    }

    try:
        validate_whole_video_splits(manifest, tmp_path)
    except ValueError as error:
        assert "both train and validation" in str(error)
    else:
        raise AssertionError("cross-split video leakage was accepted")


def test_split_validation_rejects_shared_labels_and_events(
    tmp_path: Path,
) -> None:
    """Supervision resources cannot leak across whole-video splits."""
    for resource_type in ("labels", "events"):
        train = {
            "id": f"train-{resource_type}",
            "split": "train",
            "video": f"train-{resource_type}.avi",
            "labels": "train-labels",
            "events": ["train.events.jsonl"],
        }
        validation = {
            "id": f"validation-{resource_type}",
            "split": "validation",
            "video": f"validation-{resource_type}.avi",
            "labels": "validation-labels",
            "events": ["validation.events.jsonl"],
        }
        if resource_type == "labels":
            validation["labels"] = train["labels"]
        else:
            validation["events"] = train["events"]
        manifest = {"sequences": [train, validation]}

        try:
            validate_whole_video_splits(manifest, tmp_path)
        except ValueError as error:
            assert f"{resource_type} appears in both" in str(error)
        else:
            raise AssertionError(
                f"cross-split {resource_type} leakage was accepted"
            )

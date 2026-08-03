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
    VISIBILITY_VISIBLE,
)
from examples.grounding.yoloe.run_temporal_ball_scaling import run_grid
from examples.grounding.yoloe.train_temporal_ball import (
    evaluate,
    fingerprint_manifest_resources,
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
        confidence_threshold=0.25,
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
    assert (
        payload["metadata"]["dataset_fingerprint"]
        == summary["dataset_fingerprint"]
    )
    assert payload["metadata"]["training_config"]["scale"] == "tiny"
    assert summary["dataset_fingerprint"]["files"] == {
        "videos": 2,
        "labels": 4,
        "events": 2,
    }
    videos_by_split = summary["dataset_fingerprint"]["video_files_by_split"]
    assert set(videos_by_split) == {"train", "validation"}
    assert len(videos_by_split["train"]) == 1
    assert len(videos_by_split["validation"]) == 1
    assert len(videos_by_split["train"][0]["sha256"]) == 64
    assert str(tmp_path) not in json.dumps(summary["dataset_fingerprint"])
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


def test_split_validation_rejects_shared_semantic_video_id(
    tmp_path: Path,
) -> None:
    """Distinct paths and sequence IDs cannot hide one cross-split video."""
    manifest = {
        "sequences": [
            {
                "id": "train-clip",
                "video_id": "shared-source-video",
                "split": "train",
                "video": "train.avi",
                "labels": "train-labels",
            },
            {
                "id": "validation-clip",
                "video_id": "shared-source-video",
                "split": "validation",
                "video": "validation.avi",
                "labels": "validation-labels",
            },
        ]
    }

    with pytest.raises(ValueError, match="video_id appears in both"):
        validate_whole_video_splits(manifest, tmp_path)


def test_split_validation_rejects_identical_video_bytes(
    tmp_path: Path,
) -> None:
    """Renamed copies of one video cannot cross the dataset split boundary."""
    train_video = tmp_path / "train-copy.avi"
    validation_video = tmp_path / "validation-copy.avi"
    train_video.write_bytes(b"identical-video-content")
    validation_video.write_bytes(train_video.read_bytes())
    manifest = {
        "sequences": [
            {
                "id": "train-copy",
                "video_id": "train-semantic-id",
                "split": "train",
                "video": train_video.name,
                "labels": "train-labels",
            },
            {
                "id": "validation-copy",
                "video_id": "validation-semantic-id",
                "split": "validation",
                "video": validation_video.name,
                "labels": "validation-labels",
            },
        ]
    }

    with pytest.raises(ValueError, match="video content appears in both"):
        validate_whole_video_splits(manifest, tmp_path)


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


def test_dataset_fingerprint_covers_every_referenced_file_type(
    tmp_path: Path,
) -> None:
    """Video, label, and event byte changes must alter the data digest."""
    manifest_path = _write_manifest(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    baseline = fingerprint_manifest_resources(manifest, tmp_path)
    assert baseline == fingerprint_manifest_resources(manifest, tmp_path)

    resources = [
        tmp_path / "train.avi",
        tmp_path / "train-labels" / "frame_000000.txt",
        tmp_path / "train.jsonl",
    ]
    for resource in resources:
        original = resource.read_bytes()
        resource.write_bytes(original + b"fingerprint-change")
        try:
            changed = fingerprint_manifest_resources(manifest, tmp_path)
            assert changed["sha256"] != baseline["sha256"]
        finally:
            resource.write_bytes(original)


class _FixedConfidenceModel(torch.nn.Module):
    """Emit a visible argmax with a low deployment detection score."""

    def forward(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return fixed predictions for a validation batch."""
        batch_size = len(frames)
        return {
            "heatmap_logits": torch.full(
                (batch_size, 1, 8, 8), -2.0, device=frames.device
            ),
            "box": torch.tensor(
                [0.5, 0.5, 0.2, 0.2], device=frames.device
            ).repeat(batch_size, 1),
            "visibility_logits": torch.tensor(
                [4.0, -4.0, -4.0], device=frames.device
            ).repeat(batch_size, 1),
        }


def test_visible_center_recall_uses_deployment_confidence() -> None:
    """Validation recall should apply the predictor's joint score threshold."""
    sample = {
        "frames": torch.zeros(3, 3, 32, 32),
        "heatmap": torch.zeros(1, 8, 8),
        "box": torch.tensor([0.5, 0.5, 0.2, 0.2]),
        "box_valid": torch.tensor(True),
        "visibility": torch.tensor(VISIBILITY_VISIBLE),
        "supervision_valid": torch.tensor(True),
    }
    loader = torch.utils.data.DataLoader([sample], batch_size=1)
    model = _FixedConfidenceModel()

    default_metrics = evaluate(
        model,
        loader,
        torch.device("cpu"),
        center_radius=0.01,
    )
    permissive_metrics = evaluate(
        model,
        loader,
        torch.device("cpu"),
        center_radius=0.01,
        confidence_threshold=0.1,
    )

    assert default_metrics["confidence_threshold"] == 0.25
    assert default_metrics["visibility_accuracy"] == 1.0
    assert default_metrics["visible_center_recall"] == 0.0
    assert permissive_metrics["visible_center_recall"] == 1.0

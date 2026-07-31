"""Train and evaluate the experimental temporal basketball model."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Dataset,
    Subset,
    WeightedRandomSampler,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from anylabeling.services.auto_labeling.temporal_ball import (
    BallFrameTarget,
    TemporalBallTransformer,
    TemporalBallWindowDataset,
    VISIBILITY_VISIBLE,
    config_for_scale,
    load_ball_targets,
    load_manifest,
    load_video_frames,
    save_temporal_checkpoint,
    temporal_ball_loss,
)


def parse_args() -> argparse.Namespace:
    """Parse training and finite-capacity experiment arguments.

    Returns:
        argparse.Namespace: Parsed command-line values.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Train an experimental shared-CNN Temporal Transformer. Whole "
            "videos must be assigned to train or validation in the manifest."
        )
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--scale", choices=("tiny", "small", "base"), default="small"
    )
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--center-radius", type=float, default=0.05)
    parser.add_argument(
        "--train-samples-per-epoch",
        type=int,
        help=(
            "Samples drawn with replacement per epoch. This controls the "
            "optimization budget and does not add unique training data."
        ),
    )
    return parser.parse_args()


def resolve_path(value: str, base: Path) -> Path:
    """Resolve a manifest value relative to its manifest directory.

    Args:
        value (str): Absolute or relative path from the manifest.
        base (Path): Manifest parent directory.

    Returns:
        Path: Normalized path.
    """
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def repository_revision() -> Optional[str]:
    """Read the current Git revision without requiring a clean worktree.

    Returns:
        Optional[str]: Commit SHA when the repository metadata is available.
    """
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    revision = result.stdout.strip()
    return revision if result.returncode == 0 and revision else None


def validate_whole_video_splits(
    manifest: dict[str, Any], manifest_root: Path
) -> None:
    """Reject manifests that place one video in multiple data splits.

    Args:
        manifest (dict[str, Any]): Parsed dataset manifest.
        manifest_root (Path): Directory used to resolve relative paths.

    Raises:
        ValueError: If IDs repeat, splits are invalid, or a video leaks across
            train and validation.
    """
    ids: set[str] = set()
    resource_splits: dict[tuple[str, Path], str] = {}
    for sequence in manifest["sequences"]:
        sequence_id = str(sequence.get("id", "")).strip()
        if not sequence_id:
            raise ValueError("every manifest sequence needs a non-empty id")
        if sequence_id in ids:
            raise ValueError(f"duplicate sequence id: {sequence_id}")
        ids.add(sequence_id)
        split = str(sequence.get("split", "train"))
        if split not in {"train", "validation"}:
            raise ValueError("sequence split must be train or validation")
        resources: dict[str, list[str]] = {
            "video": [str(sequence["video"])],
            "labels": [str(sequence["labels"])],
        }
        event_values = sequence.get("events", [])
        if isinstance(event_values, str):
            event_values = [event_values]
        resources["events"] = [str(value) for value in event_values]
        for resource_type, values in resources.items():
            for value in values:
                path = resolve_path(value, manifest_root)
                key = (resource_type, path)
                previous_split = resource_splits.get(key)
                if previous_split is not None and previous_split != split:
                    raise ValueError(
                        f"{resource_type} appears in both {previous_split} "
                        f"and {split}: {path.name}"
                    )
                resource_splits[key] = split


def _has_valid_supervision(target: BallFrameTarget) -> bool:
    """Return whether a frame target is safe to use for loss computation.

    Args:
        target (BallFrameTarget): Target created by the temporal data loader.

    Returns:
        bool: ``True`` for an unambiguous box or reviewed visibility state.
    """
    return bool(getattr(target, "supervision_valid", True))


def build_datasets(
    manifest_path: Path,
    image_size: int,
    window_size: int,
) -> tuple[
    ConcatDataset,
    ConcatDataset,
    list[int],
    Counter[int],
    dict[str, int],
    dict[str, int],
]:
    """Decode sequences and build whole-video train and validation sets.

    Frames with absent or ambiguous supervision remain available as temporal
    context inside neighboring windows. They are excluded as target frames.

    Args:
        manifest_path (Path): Dataset manifest.
        image_size (int): Square temporal-model input size.
        window_size (int): Consecutive causal frames per sample.

    Returns:
        tuple: Train dataset, validation dataset, train visibility targets,
        visibility counts, decoded-frame counts, and ignored-target counts.

    Raises:
        ValueError: If either split has no valid supervised target.
    """
    manifest = load_manifest(manifest_path)
    root = manifest_path.parent
    validate_whole_video_splits(manifest, root)
    config = config_for_scale("tiny", window_size, image_size)
    train_sets: list[Dataset[dict[str, torch.Tensor]]] = []
    validation_sets: list[Dataset[dict[str, torch.Tensor]]] = []
    train_visibilities: list[int] = []
    class_counts: Counter[int] = Counter()
    frame_counts: Counter[str] = Counter()
    ignored_counts: Counter[str] = Counter()
    default_ball_class = int(manifest.get("ball_class_id", 1))

    for sequence in manifest["sequences"]:
        split = str(sequence.get("split", "train"))
        video = resolve_path(str(sequence["video"]), root)
        labels = resolve_path(str(sequence["labels"]), root)
        event_values = sequence.get("events", [])
        if isinstance(event_values, str):
            event_values = [event_values]
        events = [resolve_path(str(value), root) for value in event_values]
        frames = load_video_frames(video, image_size)
        targets = load_ball_targets(
            len(frames),
            labels,
            ball_class_id=int(
                sequence.get("ball_class_id", default_ball_class)
            ),
            event_paths=events,
            expected_video_id=str(sequence.get("video_id", sequence["id"])),
        )
        dataset = TemporalBallWindowDataset(
            frames, targets, config, causal=True
        )
        valid_indices = [
            index
            for index, target in enumerate(targets)
            if _has_valid_supervision(target)
        ]
        frame_counts[split] += len(targets)
        ignored_counts[split] += len(targets) - len(valid_indices)
        if not valid_indices:
            continue
        supervised_dataset = Subset(dataset, valid_indices)
        if split == "train":
            train_sets.append(supervised_dataset)
            sequence_visibilities = [
                targets[index].visibility for index in valid_indices
            ]
            train_visibilities.extend(sequence_visibilities)
            class_counts.update(sequence_visibilities)
        else:
            validation_sets.append(supervised_dataset)

    if not train_sets or not validation_sets:
        raise ValueError(
            "manifest needs valid supervised targets in both train and "
            "validation videos"
        )
    return (
        ConcatDataset(train_sets),
        ConcatDataset(validation_sets),
        train_visibilities,
        class_counts,
        dict(frame_counts),
        dict(ignored_counts),
    )


def build_sampler(
    visibilities: list[int],
    counts: Counter[int],
    seed: int,
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    """Balance supervised visibility states with deterministic sampling.

    Args:
        visibilities (list[int]): Visibility target for every train sample.
        counts (Counter[int]): Frequency of each visibility state.
        seed (int): Random sampler seed.
        num_samples (Optional[int]): Draws per training epoch.

    Returns:
        WeightedRandomSampler: Inverse-frequency replacement sampler.

    Raises:
        ValueError: If the requested optimization budget is not positive.
    """
    sample_count = len(visibilities) if num_samples is None else num_samples
    if sample_count < 1:
        raise ValueError("train_samples_per_epoch must be positive")
    generator = torch.Generator()
    generator.manual_seed(seed)
    weights = [1.0 / counts[state] for state in visibilities]
    return WeightedRandomSampler(
        weights,
        sample_count,
        replacement=True,
        generator=generator,
    )


def _move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> Optional[dict[str, torch.Tensor]]:
    """Move one batch and remove targets marked supervision-invalid.

    Args:
        batch (dict[str, torch.Tensor]): Data-loader batch.
        device (torch.device): Training or evaluation device.

    Returns:
        Optional[dict[str, torch.Tensor]]: Filtered device batch, or ``None``
        when no supervised target remains.
    """
    moved = {key: value.to(device) for key, value in batch.items()}
    valid = moved.get("supervision_valid")
    if valid is None:
        return moved
    mask = valid.bool()
    if not mask.any():
        return None
    return {
        key: (
            value[mask]
            if value.ndim > 0 and value.shape[0] == mask.shape[0]
            else value
        )
        for key, value in moved.items()
    }


@torch.inference_mode()
def evaluate(
    model: TemporalBallTransformer,
    loader: DataLoader,
    device: torch.device,
    center_radius: float,
) -> dict[str, float | int | None]:
    """Measure loss, visibility accuracy, and visible center recall.

    Args:
        model (TemporalBallTransformer): Model under evaluation.
        loader (DataLoader): Whole-video validation loader.
        device (torch.device): Evaluation device.
        center_radius (float): Normalized center-error hit radius.

    Returns:
        dict[str, float | int | None]: Aggregate validation metrics.
    """
    model.eval()
    total_loss = 0.0
    samples = 0
    visibility_correct = 0
    visible_count = 0
    visible_detected = 0
    center_error_sum = 0.0
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        if batch is None:
            continue
        outputs = model(batch["frames"])
        loss, _ = temporal_ball_loss(outputs, batch)
        batch_size = len(batch["frames"])
        total_loss += float(loss) * batch_size
        samples += batch_size
        visibility = outputs["visibility_logits"].argmax(-1)
        visibility_correct += int((visibility == batch["visibility"]).sum())
        visible = batch["visibility"] == VISIBILITY_VISIBLE
        if visible.any():
            errors = torch.linalg.vector_norm(
                outputs["box"][visible, :2] - batch["box"][visible, :2],
                dim=-1,
            )
            predicted_visible = visibility[visible] == VISIBILITY_VISIBLE
            hits = predicted_visible & (errors <= center_radius)
            visible_count += int(visible.sum())
            visible_detected += int(hits.sum())
            center_error_sum += float(errors.sum())
    if not samples:
        raise ValueError("validation split contains no supervised samples")
    return {
        "loss": total_loss / samples,
        "samples": samples,
        "visibility_accuracy": visibility_correct / samples,
        "visible_frames": visible_count,
        "visible_center_recall": (
            visible_detected / visible_count if visible_count else None
        ),
        "visible_mean_center_error": (
            center_error_sum / visible_count if visible_count else None
        ),
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Run one experimental temporal capacity training job.

    Args:
        args (argparse.Namespace): Command-line settings.

    Returns:
        dict[str, Any]: Machine-readable experiment summary.

    Raises:
        ValueError: If the epoch or batch budget is invalid.
    """
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    requested_device = args.device
    if requested_device == "cuda" and not torch.cuda.is_available():
        requested_device = "cpu"
    device = torch.device(requested_device)
    manifest_path = Path(args.manifest).expanduser().resolve()
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (
        train_dataset,
        validation_dataset,
        train_visibilities,
        counts,
        frame_counts,
        ignored_counts,
    ) = build_datasets(manifest_path, args.image_size, args.window_size)
    config = config_for_scale(args.scale, args.window_size, args.image_size)
    model = TemporalBallTransformer(config).to(device)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=build_sampler(
            train_visibilities,
            counts,
            args.seed,
            args.train_samples_per_epoch,
        ),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    training_config = {
        "scale": args.scale,
        "window_size": args.window_size,
        "image_size": args.image_size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "train_samples_per_epoch": args.train_samples_per_epoch,
        "center_radius": args.center_radius,
        "seed": args.seed,
    }
    git_revision = repository_revision()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for raw_batch in train_loader:
            batch = _move_batch(raw_batch, device)
            if batch is None:
                continue
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["frames"])
            loss, _ = temporal_ball_loss(outputs, batch)
            loss.backward()
            optimizer.step()
            batch_size = len(batch["frames"])
            running_loss += float(loss.detach()) * batch_size
            seen += batch_size
        if not seen:
            raise ValueError("training split contains no supervised samples")
        validation = evaluate(
            model, validation_loader, device, args.center_radius
        )
        row = {
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "validation": validation,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if float(validation["loss"]) < best_loss:
            best_loss = float(validation["loss"])
            save_temporal_checkpoint(
                output / "best.pt",
                model,
                metadata={
                    "epoch": epoch,
                    "scale": args.scale,
                    "seed": args.seed,
                    "checkpoint_kind": "inference_only",
                    "optimizer_state_included": False,
                    "manifest_name": manifest_path.name,
                    "manifest_sha256": manifest_sha256,
                    "git_revision": git_revision,
                    "training_config": training_config,
                },
            )
    summary = {
        "scale": args.scale,
        "seed": args.seed,
        "parameter_count": model.parameter_count(),
        "window_size": args.window_size,
        "image_size": args.image_size,
        "train_frames_decoded": frame_counts.get("train", 0),
        "train_supervised_samples": len(train_dataset),
        "train_samples_per_epoch": (
            args.train_samples_per_epoch or len(train_dataset)
        ),
        "validation_frames_decoded": frame_counts.get("validation", 0),
        "validation_supervised_samples": len(validation_dataset),
        "ignored_supervision": ignored_counts,
        "visibility_train_counts": dict(sorted(counts.items())),
        "epochs": args.epochs,
        "device": str(device),
        "manifest_name": manifest_path.name,
        "manifest_sha256": manifest_sha256,
        "git_revision": git_revision,
        "training_config": training_config,
        "history": history,
        "best_validation_loss": best_loss,
        "checkpoint": {
            "file": "best.pt",
            "kind": "inference_only",
            "resumable_training_state": False,
        },
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    """Run the training command-line entry point."""
    summary = train(parse_args())
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

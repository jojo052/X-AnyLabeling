"""Train and evaluate the lightweight temporal basketball model."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

from anylabeling.services.auto_labeling.temporal_ball import (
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
    """Parse training and controlled-scaling arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Train a shared-CNN Temporal Transformer on video and YOLO ball "
            "labels. Each run writes parameter and data-scale metrics."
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
        help="Effective data budget used for controlled scaling experiments.",
    )
    return parser.parse_args()


def resolve_path(value: str, base: Path) -> Path:
    """Resolve a manifest path relative to its own directory.

    Args:
        value (str): Absolute or relative manifest value.
        base (Path): Manifest parent directory.

    Returns:
        Path: Resolved filesystem path.
    """
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def build_datasets(
    manifest_path: Path,
    image_size: int,
    window_size: int,
) -> tuple[ConcatDataset, ConcatDataset, Counter[int], dict[str, int]]:
    """Decode manifest sequences and build leakage-safe train/validation sets.

    Sequence entries carry an explicit ``split`` field. This prevents adjacent
    windows from one video appearing on both sides of evaluation.

    Args:
        manifest_path (Path): Dataset manifest.
        image_size (int): Square network input size.
        window_size (int): Consecutive frames per sample.

    Returns:
        tuple: Train dataset, validation dataset, training class counts, and
        decoded frame counts by split.
    """
    manifest = load_manifest(manifest_path)
    config = config_for_scale("tiny", window_size, image_size)
    root = manifest_path.parent
    train_sets: list[TemporalBallWindowDataset] = []
    validation_sets: list[TemporalBallWindowDataset] = []
    class_counts: Counter[int] = Counter()
    frame_counts: Counter[str] = Counter()
    default_ball_class = int(manifest.get("ball_class_id", 1))
    for sequence in manifest["sequences"]:
        split = str(sequence.get("split", "train"))
        if split not in {"train", "validation"}:
            raise ValueError("sequence split must be train or validation")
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
        )
        dataset = TemporalBallWindowDataset(
            frames, targets, config, causal=True
        )
        frame_counts[split] += len(dataset)
        if split == "train":
            train_sets.append(dataset)
            class_counts.update(target.visibility for target in targets)
        else:
            validation_sets.append(dataset)
    if not train_sets or not validation_sets:
        raise ValueError(
            "manifest needs at least one train and validation sequence"
        )
    return (
        ConcatDataset(train_sets),
        ConcatDataset(validation_sets),
        class_counts,
        dict(frame_counts),
    )


def build_sampler(
    dataset: ConcatDataset,
    counts: Counter[int],
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    """Balance visible, occluded, and out-of-frame training states.

    Args:
        dataset (ConcatDataset): Concatenated temporal datasets.
        counts (Counter[int]): Target visibility counts.
        num_samples (int | None): Effective samples drawn per epoch.

    Returns:
        WeightedRandomSampler: Inverse-frequency sampler.
    """
    weights: list[float] = []
    for child in dataset.datasets:
        for target in child.targets:
            weights.append(1.0 / max(1, counts[target.visibility]))
    return WeightedRandomSampler(
        weights,
        len(weights) if num_samples is None else num_samples,
        replacement=True,
    )


@torch.inference_mode()
def evaluate(
    model: TemporalBallTransformer,
    loader: DataLoader,
    device: torch.device,
    center_radius: float,
) -> dict[str, float | int | None]:
    """Measure loss, visibility accuracy, and visible-ball center recall.

    Args:
        model (TemporalBallTransformer): Model under evaluation.
        loader (DataLoader): Validation batches.
        device (torch.device): Evaluation device.
        center_radius (float): Normalized center-error recall threshold.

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
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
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
                outputs["box"][visible, :2] - batch["box"][visible, :2], dim=-1
            )
            predicted_visible = visibility[visible] == VISIBILITY_VISIBLE
            hits = predicted_visible & (errors <= center_radius)
            visible_count += int(visible.sum())
            visible_detected += int(hits.sum())
            center_error_sum += float(errors.sum())
    return {
        "loss": total_loss / max(1, samples),
        "samples": samples,
        "visibility_accuracy": visibility_correct / max(1, samples),
        "visible_frames": visible_count,
        "visible_center_recall": (
            visible_detected / visible_count if visible_count else None
        ),
        "visible_mean_center_error": (
            center_error_sum / visible_count if visible_count else None
        ),
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    """Run one temporal parameter-scale experiment.

    Args:
        args (argparse.Namespace): Command-line settings.

    Returns:
        dict[str, Any]: Full experiment summary.
    """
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
    train_dataset, validation_dataset, counts, frame_counts = build_datasets(
        manifest_path, args.image_size, args.window_size
    )
    config = config_for_scale(args.scale, args.window_size, args.image_size)
    model = TemporalBallTransformer(config).to(device)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=build_sampler(
            train_dataset, counts, args.train_samples_per_epoch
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
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["frames"])
            loss, _ = temporal_ball_loss(outputs, batch)
            loss.backward()
            optimizer.step()
            batch_size = len(batch["frames"])
            running_loss += float(loss.detach()) * batch_size
            seen += batch_size
        validation = evaluate(
            model, validation_loader, device, args.center_radius
        )
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, seen),
            "validation": validation,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if float(validation["loss"]) < best_loss:
            best_loss = float(validation["loss"])
            save_temporal_checkpoint(
                output / "best.pt",
                model,
                metadata={"epoch": epoch, "scale": args.scale},
            )
    summary = {
        "scale": args.scale,
        "parameter_count": model.parameter_count(),
        "window_size": args.window_size,
        "image_size": args.image_size,
        "train_frames": frame_counts.get("train", 0),
        "train_samples_per_epoch": (
            args.train_samples_per_epoch or frame_counts.get("train", 0)
        ),
        "validation_frames": frame_counts.get("validation", 0),
        "visibility_train_counts": dict(sorted(counts.items())),
        "epochs": args.epochs,
        "device": str(device),
        "history": history,
        "best_validation_loss": best_loss,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    """Run training from command-line arguments."""
    summary = train(parse_args())
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

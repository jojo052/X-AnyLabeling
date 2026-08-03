"""Run YOLOE + SAM 2 identity-consistent annotation on a video clip."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

import cv2
from PyQt6.QtCore import QCoreApplication

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from anylabeling import config as app_config
from anylabeling.app_info import __version__
from anylabeling.services.auto_labeling.yoloe_sam2_video import (
    YOLOESAM2Video,
)


def _parse_class_conf_threshold(value: str) -> tuple[str, float]:
    """Parse one repeatable ``LABEL=CONFIDENCE`` CLI value.

    Args:
        value (str): Class label and threshold separated by ``=``.

    Returns:
        tuple[str, float]: Normalized label and confidence threshold.

    Raises:
        argparse.ArgumentTypeError: If the value is malformed or out of range.
    """
    label, separator, threshold_text = value.rpartition("=")
    label = label.strip()
    if not separator or not label or not threshold_text.strip():
        raise argparse.ArgumentTypeError(
            "class thresholds must use LABEL=CONFIDENCE"
        )
    try:
        threshold = float(threshold_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "class confidence must be a number"
        ) from error
    if not 0.0 <= threshold <= 1.0:
        raise argparse.ArgumentTypeError(
            "class confidence must be in the range [0, 1]"
        )
    return label, threshold


def parse_args(
    argv: Optional[Sequence[str]] = None,
) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv (Optional[Sequence[str]]): Explicit arguments for callers and
            tests, or ``None`` to read the process command line.

    Returns:
        argparse.Namespace: Validated command-line values.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Annotate sequential video frames with periodic YOLOE discovery, "
            "SAM 2 propagation, and bounded identity recovery."
        )
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--yoloe-model", required=True)
    parser.add_argument("--yoloe-pf-model", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--sam2-model", required=True)
    parser.add_argument("--sam2-config", default="sam2_hiera_t.yaml")
    parser.add_argument("--prompt", default="person.ball")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=180)
    parser.add_argument("--redetect-interval", type=int, default=15)
    parser.add_argument("--max-lost-frames", type=int, default=10)
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument(
        "--class-conf-threshold",
        action="append",
        default=[],
        type=_parse_class_conf_threshold,
        metavar="LABEL=CONFIDENCE",
        help=(
            "Repeat for class-specific YOLOE thresholds. Labels containing "
            "spaces should be quoted."
        ),
    )
    parser.add_argument(
        "--temporal-ball-model",
        help=(
            "Optional inference checkpoint created by train_temporal_ball.py. "
            "Omit this argument to preserve the YOLOE + SAM 2 baseline."
        ),
    )
    parser.add_argument("--temporal-ball-conf", type=float, default=0.25)
    parser.add_argument("--temporal-ball-label", default="ball")
    parser.add_argument("--temporal-ball-class-id", type=int, default=1)
    parser.add_argument(
        "--propagation-guard-labels",
        nargs="+",
        default=["ball", "basketball", "sports ball"],
    )
    parser.add_argument(
        "--propagation-max-area-ratio", type=float, default=6.0
    )
    parser.add_argument(
        "--propagation-max-center-jump", type=float, default=5.0
    )
    parser.add_argument(
        "--propagation-occluder-labels",
        nargs="+",
        default=["person", "player"],
    )
    parser.add_argument(
        "--propagation-max-occluder-overlap", type=float, default=1.0
    )
    parser.add_argument(
        "--propagation-occluder-check-interval", type=int, default=3
    )
    parser.add_argument("--retired-track-ttl", type=int, default=150)
    parser.add_argument(
        "--reactivation-center-threshold", type=float, default=3.0
    )
    parser.add_argument(
        "--reactivation-center-growth", type=float, default=0.06
    )
    parser.add_argument(
        "--reactivation-max-center-threshold", type=float, default=12.0
    )
    parser.add_argument(
        "--reactivation-max-area-ratio", type=float, default=4.0
    )
    parser.add_argument(
        "--reactivation-time-penalty", type=float, default=0.50
    )
    parser.add_argument(
        "--output-mode", choices=("polygon", "rectangle"), default="polygon"
    )
    return parser.parse_args(argv)


def _parse_prompt_labels(text_prompt: str) -> list[str]:
    """Return YOLOE prompt labels in their zero-based runtime order.

    Args:
        text_prompt (str): Dot- or comma-separated open-vocabulary prompt.

    Returns:
        list[str]: Non-empty prompt labels in detector class-ID order.

    Raises:
        ValueError: If the prompt contains no usable labels.
    """
    normalized = text_prompt.strip().replace(",", ".")
    labels = [item.strip() for item in normalized.split(".") if item.strip()]
    if not labels:
        raise ValueError("--prompt must contain at least one class label")
    return labels


def _validate_temporal_ball_prompt(args: argparse.Namespace) -> None:
    """Validate temporal output semantics against the active YOLOE prompt.

    The temporal detector emits a label and class ID into the same scheduler
    vocabulary as YOLOE. Validation is limited to enabled checkpoint runs so
    the existing YOLOE and SAM 2 baseline keeps all previous CLI behavior.

    Args:
        args (argparse.Namespace): Parsed command-line values.

    Raises:
        ValueError: If the class ID is outside the prompt vocabulary or the
            temporal label differs from the prompt label at that index.
    """
    if not getattr(args, "temporal_ball_model", None):
        return
    labels = _parse_prompt_labels(str(args.prompt))
    class_id = int(getattr(args, "temporal_ball_class_id", 1))
    if class_id < 0 or class_id >= len(labels):
        raise ValueError(
            "--temporal-ball-class-id must be a zero-based index into "
            f"--prompt when --temporal-ball-model is enabled; got {class_id} "
            f"for prompt labels {labels}"
        )
    temporal_label = str(getattr(args, "temporal_ball_label", "ball"))
    expected_label = labels[class_id]
    if temporal_label != expected_label:
        raise ValueError(
            "--temporal-ball-label must match the --prompt label at "
            f"zero-based index {class_id}; expected {expected_label!r}, "
            f"got {temporal_label!r}"
        )


def build_config(args: argparse.Namespace) -> dict[str, Any]:
    """Build a local-path composite model configuration.

    Args:
        args (argparse.Namespace): Parsed command-line values.

    Returns:
        dict[str, Any]: Configuration accepted by ``YOLOESAM2Video``.
    """
    _validate_temporal_ball_prompt(args)
    temporal_model = getattr(args, "temporal_ball_model", None)
    class_conf_thresholds = dict(
        getattr(args, "class_conf_threshold", None) or []
    )
    return {
        "type": "yoloe_sam2_video",
        "name": "yoloe_11s_sam2_tiny_video-cli",
        "display_name": "YOLOE-11-S + SAM 2 Video (Tiny)",
        "model_path": os.path.abspath(args.yoloe_model),
        "model_pf_path": os.path.abspath(args.yoloe_pf_model),
        "embedding_model_path": os.path.abspath(args.embedding_model),
        "sam2_model_cfg": args.sam2_config,
        "sam2_model_path": os.path.abspath(args.sam2_model),
        "device_type": "cuda",
        "input_height": args.input_size,
        "input_width": args.input_size,
        "iou_threshold": args.iou,
        "conf_threshold": args.conf,
        "class_conf_thresholds": class_conf_thresholds,
        "max_det": 1000,
        "redetect_interval": args.redetect_interval,
        "association_iou_threshold": 0.30,
        "association_center_threshold": 1.50,
        "class_mismatch_iou_threshold": 0.70,
        "reinitialize_iou_threshold": 0.50,
        "reinitialize_mask_iou_threshold": 0.50,
        "reinitialize_cooldown": 3,
        "drift_patience": 1,
        "max_lost_frames": args.max_lost_frames,
        "propagation_guard_labels": args.propagation_guard_labels,
        "propagation_max_area_ratio": args.propagation_max_area_ratio,
        "propagation_max_center_jump": args.propagation_max_center_jump,
        "propagation_occluder_labels": args.propagation_occluder_labels,
        "propagation_max_occluder_overlap": (
            args.propagation_max_occluder_overlap
        ),
        "propagation_occluder_check_interval": (
            args.propagation_occluder_check_interval
        ),
        "retired_track_ttl": args.retired_track_ttl,
        "reactivation_center_threshold": args.reactivation_center_threshold,
        "reactivation_center_growth": args.reactivation_center_growth,
        "reactivation_max_center_threshold": (
            args.reactivation_max_center_threshold
        ),
        "reactivation_max_area_ratio": args.reactivation_max_area_ratio,
        "reactivation_time_penalty": args.reactivation_time_penalty,
        "duplicate_mask_iou_threshold": 0.92,
        "duplicate_bbox_iou_threshold": 0.95,
        "cross_class_duplicate_iou_threshold": 0.98,
        "sam2_mask_threshold": 0.0,
        "min_temporal_bbox_iou": 0.10,
        "min_temporal_mask_iou": 0.10,
        "max_area_ratio": 3.0,
        "max_center_jump": 2.0,
        "class_jitter_window": 4,
        "class_jitter_changes": 1,
        "min_model_bbox_iou": 0.50,
        "min_model_mask_iou": 0.50,
        "review_merge_gap": 3,
        "mask_fineness": 0.001,
        "temporal_ball_enabled": bool(temporal_model),
        "temporal_ball_model_path": (
            os.path.abspath(temporal_model) if temporal_model else ""
        ),
        "temporal_ball_conf_threshold": float(
            getattr(args, "temporal_ball_conf", 0.25)
        ),
        "temporal_ball_label": str(
            getattr(args, "temporal_ball_label", "ball")
        ),
        "temporal_ball_class_id": int(
            getattr(args, "temporal_ball_class_id", 1)
        ),
    }


def extract_frames(
    video_path: str,
    frame_dir: Path,
    start_frame: int,
    max_frames: int,
) -> tuple[list[Path], float]:
    """Extract one consecutive test range as numbered JPEG frames.

    Args:
        video_path (str): Source video path.
        frame_dir (Path): Directory receiving extracted frames.
        start_frame (int): First source-video frame index.
        max_frames (int): Maximum number of consecutive frames.

    Returns:
        tuple[list[Path], float]: Extracted paths and source-video FPS.

    Raises:
        RuntimeError: If the video cannot be read or no frames are extracted.
    """
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: list[Path] = []
    try:
        for relative_index in range(max_frames):
            ok, frame = capture.read()
            if not ok:
                break
            absolute_index = start_frame + relative_index
            frame_path = frame_dir / f"frame_{absolute_index:06d}.jpg"
            if not cv2.imwrite(str(frame_path), frame):
                raise RuntimeError(f"Could not write frame: {frame_path}")
            frame_paths.append(frame_path)
    finally:
        capture.release()
    if not frame_paths:
        raise RuntimeError("The requested video range contains no frames")
    return frame_paths, fps


def save_frame_result(
    frame_path: Path,
    label_dir: Path,
    result: Any,
) -> None:
    """Save one X-AnyLabeling JSON frame annotation.

    Args:
        frame_path (Path): Extracted source-frame path.
        label_dir (Path): Directory receiving frame annotations.
        result (Any): Auto-labeling result containing shapes and metadata.

    Raises:
        RuntimeError: If the extracted frame cannot be reloaded.
    """
    image = cv2.imread(str(frame_path))
    if image is None:
        raise RuntimeError(f"Could not reload frame: {frame_path}")
    height, width = image.shape[:2]
    metadata = dict(getattr(result, "metadata", {}) or {})
    metadata.pop("review_queue", None)
    data = {
        "version": __version__,
        "flags": {},
        "shapes": [shape.to_dict() for shape in result.shapes],
        "imagePath": str(frame_path),
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
        "description": result.description,
        "autoLabeling": metadata,
    }
    label_dir.mkdir(parents=True, exist_ok=True)
    label_path = label_dir / f"{frame_path.stem}.json"
    label_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run extraction, inference, annotation saving, and summarization.

    Args:
        args (argparse.Namespace): Parsed command-line values.

    Returns:
        dict[str, Any]: Machine-readable run summary.
    """
    output_dir = Path(args.output).resolve()
    frame_dir = output_dir / "frames"
    label_dir = output_dir / "labels"
    frame_paths, fps = extract_frames(
        args.video,
        frame_dir,
        args.start_frame,
        args.max_frames,
    )

    app_config.current_config_file = str(
        REPOSITORY_ROOT / "anylabeling/configs/xanylabeling_config.yaml"
    )
    QCoreApplication.instance() or QCoreApplication([])
    runtime_config = build_config(args)
    model = YOLOESAM2Video(runtime_config, print)
    model.output_mode = args.output_mode
    track_frames: dict[int, list[int]] = defaultdict(list)
    track_labels: dict[int, str] = {}
    source_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    keyframe_count = 0
    started_at = time.perf_counter()
    try:
        for relative_index, frame_path in enumerate(frame_paths):
            result = model.predict_shapes(
                object(),
                str(frame_path),
                text_prompt=args.prompt,
                run_tracker=True,
                frame_index=relative_index,
            )
            save_frame_result(frame_path, label_dir, result)
            metadata = getattr(result, "metadata", {}) or {}
            keyframe_count += int(bool(metadata.get("keyframe")))
            source_counts.update(
                str(source) for source in metadata.get("sources", {}).values()
            )
            event_counts.update(
                str(event.get("type"))
                for event in metadata.get("events", [])
                if event.get("type")
            )
            for shape in result.shapes:
                if shape.group_id is None:
                    continue
                track_id = int(shape.group_id)
                track_frames[track_id].append(relative_index)
                track_labels[track_id] = shape.label
        review_queue = model.get_review_queue()
    finally:
        model.unload()

    review_path = label_dir / "xanylabeling_review_queue.json"
    review_path.write_text(
        json.dumps(
            {
                "version": 1,
                "sequence_id": str(frame_dir),
                "segments": review_queue,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    tracks = []
    for track_id, indices in sorted(track_frames.items()):
        gaps = sum(
            current - previous - 1
            for previous, current in zip(indices, indices[1:])
            if current > previous + 1
        )
        tracks.append(
            {
                "track_id": track_id,
                "label": track_labels[track_id],
                "first_frame": min(indices),
                "last_frame": max(indices),
                "annotated_frames": len(indices),
                "missing_frames_inside_span": gaps,
            }
        )
    elapsed = time.perf_counter() - started_at
    summary = {
        "video": str(Path(args.video).resolve()),
        "start_frame": args.start_frame,
        "frames_processed": len(frame_paths),
        "fps": fps,
        "elapsed_seconds": elapsed,
        "processing_fps": len(frame_paths) / elapsed if elapsed else None,
        "prompt": args.prompt,
        "redetect_interval": args.redetect_interval,
        "keyframes": keyframe_count,
        "input_shape": [
            runtime_config["input_height"],
            runtime_config["input_width"],
        ],
        "confidence_threshold": runtime_config["conf_threshold"],
        "class_conf_thresholds": runtime_config["class_conf_thresholds"],
        "temporal_ball": {
            "enabled": runtime_config["temporal_ball_enabled"],
            "checkpoint": (
                Path(runtime_config["temporal_ball_model_path"]).name
                if runtime_config["temporal_ball_enabled"]
                else None
            ),
            "confidence_threshold": runtime_config[
                "temporal_ball_conf_threshold"
            ],
            "label": runtime_config["temporal_ball_label"],
            "class_id": runtime_config["temporal_ball_class_id"],
        },
        "occlusion_recovery_config": {
            name: runtime_config[name]
            for name in (
                "max_lost_frames",
                "propagation_guard_labels",
                "propagation_max_area_ratio",
                "propagation_max_center_jump",
                "propagation_occluder_labels",
                "propagation_max_occluder_overlap",
                "propagation_occluder_check_interval",
                "retired_track_ttl",
                "reactivation_center_threshold",
                "reactivation_center_growth",
                "reactivation_max_center_threshold",
                "reactivation_max_area_ratio",
                "reactivation_time_penalty",
            )
        },
        "source_counts": dict(sorted(source_counts.items())),
        "event_counts": dict(sorted(event_counts.items())),
        "tracks": tracks,
        "review_segments": len(review_queue),
        "review_queue": str(review_path),
        "labels": str(label_dir),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    """Run the command-line entry point."""
    args = parse_args()
    print(json.dumps(run(args), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

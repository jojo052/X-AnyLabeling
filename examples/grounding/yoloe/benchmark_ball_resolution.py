"""Benchmark YOLOE basketball recall at full-frame and tiled resolutions."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from PyQt6.QtCore import QCoreApplication

from anylabeling import config as app_config
from anylabeling.services.auto_labeling.video_tracking import bbox_iou
from anylabeling.services.auto_labeling.yoloe import YOLOE


def parse_args() -> argparse.Namespace:
    """Parse benchmark arguments."""
    parser = argparse.ArgumentParser(
        description="Compare 640, 1280, and overlapping tiled YOLOE inference."
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--yoloe-model", required=True)
    parser.add_argument("--yoloe-pf-model", required=True)
    parser.add_argument("--embedding-model", required=True)
    parser.add_argument("--prompt", default="basketball")
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--min-speed", type=float, default=30.0)
    parser.add_argument("--max-speed", type=float, default=100.0)
    parser.add_argument("--tile-size", type=int, default=960)
    parser.add_argument("--tile-overlap", type=float, default=0.20)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument(
        "--sweep-thresholds",
        type=float,
        nargs="+",
        default=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("full_640", "full_1280", "tiled"),
        default=("full_640", "full_1280", "tiled"),
    )
    return parser.parse_args()


def read_ball_labels(
    labels_dir: Path, width: int, height: int
) -> dict[int, np.ndarray]:
    """Read class-zero YOLO boxes as absolute ``xyxy`` coordinates."""
    labels: dict[int, np.ndarray] = {}
    for label_path in labels_dir.glob("*.txt"):
        if label_path.name.startswith("."):
            continue
        try:
            frame_index = int(label_path.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) < 5 or fields[0] != "0":
                continue
            center_x, center_y, box_width, box_height = map(
                float, fields[1:5]
            )
            center_x *= width
            center_y *= height
            box_width *= width
            box_height *= height
            labels[frame_index] = np.asarray(
                [
                    center_x - box_width / 2,
                    center_y - box_height / 2,
                    center_x + box_width / 2,
                    center_y + box_height / 2,
                ],
                dtype=np.float64,
            )
            break
    return labels


def select_high_speed_frames(
    labels: dict[int, np.ndarray], min_speed: float, max_speed: float
) -> tuple[list[int], dict[int, float]]:
    """Select frames using consecutive ground-truth center displacement."""
    selected: list[int] = []
    speeds: dict[int, float] = {}
    for frame_index in sorted(labels):
        previous = labels.get(frame_index - 1)
        if previous is None:
            continue
        current_center = np.asarray(
            [
                (labels[frame_index][0] + labels[frame_index][2]) / 2,
                (labels[frame_index][1] + labels[frame_index][3]) / 2,
            ]
        )
        previous_center = np.asarray(
            [
                (previous[0] + previous[2]) / 2,
                (previous[1] + previous[3]) / 2,
            ]
        )
        speed = float(np.linalg.norm(current_center - previous_center))
        if min_speed <= speed <= max_speed:
            selected.append(frame_index)
            speeds[frame_index] = speed
    return selected, speeds


def axis_origins(length: int, tile_size: int, overlap: float) -> list[int]:
    """Return origins that cover one image axis including the final edge."""
    if length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    origins = list(range(0, length - tile_size + 1, stride))
    final_origin = length - tile_size
    if origins[-1] != final_origin:
        origins.append(final_origin)
    return origins


def nms(boxes: list[np.ndarray], scores: list[float], threshold: float) -> list[int]:
    """Apply class-agnostic NMS and return retained prediction indices."""
    order = sorted(range(len(boxes)), key=lambda index: scores[index], reverse=True)
    retained: list[int] = []
    while order:
        current = order.pop(0)
        retained.append(current)
        order = [
            index
            for index in order
            if bbox_iou(boxes[current], boxes[index]) < threshold
        ]
    return retained


def predict_full(
    detector: YOLOE,
    image: Image.Image,
    prompt: str,
    size: int,
) -> list[dict[str, Any]]:
    """Run one square letterbox resolution."""
    detector.input_shape = (size, size)
    return [
        {"bbox": item.bbox.tolist(), "score": item.score}
        for item in detector.predict_detections(image, prompt)
        if item.label == prompt
    ]


def predict_tiled(
    detector: YOLOE,
    image: Image.Image,
    prompt: str,
    tile_size: int,
    overlap: float,
) -> list[dict[str, Any]]:
    """Run overlapping square tiles and merge detections in source space."""
    width, height = image.size
    boxes: list[np.ndarray] = []
    scores: list[float] = []
    detector.input_shape = (tile_size, tile_size)
    for top in axis_origins(height, tile_size, overlap):
        for left in axis_origins(width, tile_size, overlap):
            right = min(width, left + tile_size)
            bottom = min(height, top + tile_size)
            crop = image.crop((left, top, right, bottom))
            for item in detector.predict_detections(crop, prompt):
                if item.label != prompt:
                    continue
                box = item.bbox.copy()
                box[[0, 2]] += left
                box[[1, 3]] += top
                boxes.append(box)
                scores.append(item.score)
    retained = nms(boxes, scores, threshold=0.50)
    return [
        {"bbox": boxes[index].tolist(), "score": scores[index]}
        for index in retained
    ]


def center_hit(ground_truth: np.ndarray, prediction: np.ndarray) -> bool:
    """Check whether a prediction center is near the tiny ground-truth box."""
    gt_center = np.asarray(
        [
            (ground_truth[0] + ground_truth[2]) / 2,
            (ground_truth[1] + ground_truth[3]) / 2,
        ]
    )
    prediction_center = np.asarray(
        [
            (prediction[0] + prediction[2]) / 2,
            (prediction[1] + prediction[3]) / 2,
        ]
    )
    gt_diagonal = float(
        np.hypot(
            ground_truth[2] - ground_truth[0],
            ground_truth[3] - ground_truth[1],
        )
    )
    tolerance = max(16.0, 0.75 * gt_diagonal)
    return float(np.linalg.norm(prediction_center - gt_center)) <= tolerance


def calculate_metrics(
    frame_indices: list[int],
    ground_truth: dict[int, np.ndarray],
    predictions: dict[int, list[dict[str, Any]]],
    elapsed: float,
) -> dict[str, Any]:
    """Calculate recall, false-positive rate, miss runs, and speed."""
    hits_01: list[bool] = []
    hits_05: list[bool] = []
    center_hits: list[bool] = []
    false_positives = 0
    best_ious: list[float] = []
    for frame_index in frame_indices:
        boxes = [
            np.asarray(item["bbox"], dtype=np.float64)
            for item in predictions.get(frame_index, [])
        ]
        overlaps = [bbox_iou(ground_truth[frame_index], box) for box in boxes]
        best_iou = max(overlaps, default=0.0)
        best_ious.append(best_iou)
        hit_01 = best_iou >= 0.10
        hit_05 = best_iou >= 0.50
        hit_center = any(center_hit(ground_truth[frame_index], box) for box in boxes)
        hits_01.append(hit_01)
        hits_05.append(hit_05)
        center_hits.append(hit_center)
        false_positives += max(0, len(boxes) - int(hit_01))

    longest_miss_run = 0
    current_run = 0
    previous_frame: int | None = None
    for frame_index, hit in zip(frame_indices, hits_01):
        if hit or (previous_frame is not None and frame_index != previous_frame + 1):
            current_run = 0
        if not hit:
            current_run += 1
            longest_miss_run = max(longest_miss_run, current_run)
        previous_frame = frame_index
    count = len(frame_indices)
    return {
        "frames": count,
        "recall_iou_0_1": sum(hits_01) / count,
        "recall_iou_0_5": sum(hits_05) / count,
        "center_recall": sum(center_hits) / count,
        "mean_best_iou": float(np.mean(best_ious)),
        "false_positives": false_positives,
        "false_positives_per_frame": false_positives / count,
        "longest_consecutive_miss_run": longest_miss_run,
        "elapsed_seconds": elapsed,
        "inference_fps": count / elapsed,
    }


def build_detector(args: argparse.Namespace) -> YOLOE:
    """Build one detector reused by all benchmark modes."""
    config = {
        "type": "yoloe",
        "name": "yoloe-ball-resolution-benchmark",
        "display_name": "YOLOE Ball Resolution Benchmark",
        "model_path": os.path.abspath(args.yoloe_model),
        "model_pf_path": os.path.abspath(args.yoloe_pf_model),
        "embedding_model_path": os.path.abspath(args.embedding_model),
        "iou_threshold": args.iou,
        "conf_threshold": args.conf,
        "input_width": 640,
        "input_height": 640,
        "with_mask": True,
        "max_det": 1000,
    }
    return YOLOE(config, print)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Run all requested resolution modes on the same high-speed frames."""
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    labels = read_ball_labels(Path(args.labels), width, height)
    frame_indices, speeds = select_high_speed_frames(
        labels, args.min_speed, args.max_speed
    )
    if args.max_frames > 0:
        frame_indices = frame_indices[: args.max_frames]
    if not frame_indices:
        raise RuntimeError("No ground-truth frames satisfy the speed range")

    repository_root = Path(__file__).resolve().parents[3]
    app_config.current_config_file = str(
        repository_root / "anylabeling/configs/xanylabeling_config.yaml"
    )
    QCoreApplication.instance() or QCoreApplication([])
    detector = build_detector(args)
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "video": str(Path(args.video).resolve()),
        "labels": str(Path(args.labels).resolve()),
        "speed_range_pixels_per_frame": [args.min_speed, args.max_speed],
        "selected_frames": len(frame_indices),
        "mean_selected_speed": float(np.mean([speeds[i] for i in frame_indices])),
        "confidence_threshold": args.conf,
        "metrics": {},
        "confidence_sweep": {},
    }
    try:
        for mode in args.modes:
            predictions: dict[int, list[dict[str, Any]]] = {}
            started_at = time.perf_counter()
            for frame_index in frame_indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, bgr = capture.read()
                if not ok:
                    predictions[frame_index] = []
                    continue
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                if mode == "full_640":
                    result = predict_full(detector, image, args.prompt, 640)
                elif mode == "full_1280":
                    result = predict_full(detector, image, args.prompt, 1280)
                else:
                    result = predict_tiled(
                        detector,
                        image,
                        args.prompt,
                        args.tile_size,
                        args.tile_overlap,
                    )
                predictions[frame_index] = result
            elapsed = time.perf_counter() - started_at
            report["metrics"][mode] = calculate_metrics(
                frame_indices, labels, predictions, elapsed
            )
            mode_sweep: dict[str, Any] = {}
            for threshold in args.sweep_thresholds:
                if threshold < args.conf:
                    continue
                filtered = {
                    frame_index: [
                        item
                        for item in frame_predictions
                        if item["score"] >= threshold
                    ]
                    for frame_index, frame_predictions in predictions.items()
                }
                threshold_metrics = calculate_metrics(
                    frame_indices, labels, filtered, elapsed
                )
                mode_sweep[f"{threshold:.2f}"] = {
                    key: value
                    for key, value in threshold_metrics.items()
                    if key not in {"elapsed_seconds", "inference_fps"}
                }
            report["confidence_sweep"][mode] = mode_sweep
            (output_dir / f"{mode}_predictions.json").write_text(
                json.dumps(predictions, ensure_ascii=False), encoding="utf-8"
            )
            print(json.dumps({mode: report["metrics"][mode]}, indent=2))
    finally:
        detector.unload()
        capture.release()

    (output_dir / "benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    """CLI entry point."""
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

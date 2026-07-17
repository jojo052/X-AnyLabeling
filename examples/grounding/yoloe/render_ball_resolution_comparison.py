"""Render a side-by-side video for the YOLOE ball-resolution benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Render 640, 1280, and tiled basketball predictions."
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--confidence", type=float, default=0.05)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--panel-width", type=int, default=640)
    return parser.parse_args()


def read_ground_truth(path: Path, width: int, height: int) -> np.ndarray | None:
    """Read class-zero YOLO ground truth as an absolute ``xyxy`` box."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 5 or fields[0] != "0":
            continue
        center_x, center_y, box_width, box_height = map(float, fields[1:5])
        center_x *= width
        center_y *= height
        box_width *= width
        box_height *= height
        return np.asarray(
            [
                center_x - box_width / 2,
                center_y - box_height / 2,
                center_x + box_width / 2,
                center_y + box_height / 2,
            ],
            dtype=np.float64,
        )
    return None


def intersection_over_union(first: np.ndarray, second: np.ndarray) -> float:
    """Calculate IoU for two valid ``xyxy`` boxes."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return float(intersection / (first_area + second_area - intersection))


def draw_box(
    image: np.ndarray,
    box: np.ndarray,
    color: tuple[int, int, int],
    text: str,
    thickness: int = 2,
) -> None:
    """Draw one labeled source-resolution box."""
    left, top, right, bottom = np.rint(box).astype(int)
    cv2.rectangle(image, (left, top), (right, bottom), color, thickness)
    text_y = max(22, top - 7)
    cv2.putText(
        image,
        text,
        (left, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        (left, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )


def render_panel(
    frame: np.ndarray,
    title: str,
    ground_truth: np.ndarray,
    predictions: list[dict],
    confidence: float,
    panel_width: int,
    frame_index: int,
) -> np.ndarray:
    """Overlay ground truth and predictions on one comparison panel."""
    panel = frame.copy()
    draw_box(panel, ground_truth, (0, 255, 0), "GT", thickness=3)
    for prediction in predictions:
        score = float(prediction["score"])
        if score < confidence:
            continue
        box = np.asarray(prediction["bbox"], dtype=np.float64)
        overlap = intersection_over_union(ground_truth, box)
        color = (255, 255, 0) if overlap >= 0.10 else (0, 0, 255)
        prefix = "HIT" if overlap >= 0.10 else "FP"
        draw_box(panel, box, color, f"{prefix} {score:.2f}")
    height, width = panel.shape[:2]
    panel_height = max(2, int(height * panel_width / width) // 2 * 2)
    panel = cv2.resize(
        panel, (panel_width, panel_height), interpolation=cv2.INTER_AREA
    )
    cv2.rectangle(panel, (0, 0), (panel_width, 42), (20, 20, 20), -1)
    cv2.putText(
        panel,
        f"{title}  frame {frame_index}",
        (14, 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return panel


def run(args: argparse.Namespace) -> dict:
    """Render every benchmarked frame into one three-panel MP4."""
    prediction_dir = Path(args.predictions).resolve()
    mode_files = {
        "640 full frame": prediction_dir / "full_640_predictions.json",
        "1280 full frame": prediction_dir / "full_1280_predictions.json",
        "960 tiled": prediction_dir / "tiled_predictions.json",
    }
    predictions = {
        title: json.loads(path.read_text(encoding="utf-8"))
        for title, path in mode_files.items()
    }
    frame_indices = sorted(
        int(frame_index)
        for frame_index in next(iter(predictions.values())).keys()
    )
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {args.video}")
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    panel_height = max(
        2, int(source_height * args.panel_width / source_width) // 2 * 2
    )
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (args.panel_width * len(mode_files), panel_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create video: {output_path}")
    written = 0
    try:
        for frame_index in frame_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                continue
            label_path = Path(args.labels) / f"frame_{frame_index:06d}.txt"
            ground_truth = read_ground_truth(
                label_path, source_width, source_height
            )
            if ground_truth is None:
                continue
            panels = [
                render_panel(
                    frame,
                    title,
                    ground_truth,
                    mode_predictions.get(str(frame_index), []),
                    args.confidence,
                    args.panel_width,
                    frame_index,
                )
                for title, mode_predictions in predictions.items()
            ]
            writer.write(np.hstack(panels))
            written += 1
    finally:
        writer.release()
        capture.release()
    return {
        "output": str(output_path),
        "frames": written,
        "fps": args.fps,
        "duration_seconds": written / args.fps,
        "confidence": args.confidence,
    }


def main() -> None:
    """CLI entry point."""
    print(json.dumps(run(parse_args()), indent=2))


if __name__ == "__main__":
    main()

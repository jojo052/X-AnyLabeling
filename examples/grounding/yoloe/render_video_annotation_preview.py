"""Render X-AnyLabeling frame JSON files as an identity preview video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Render stable group IDs from an annotation run directory."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--fps", type=float, default=15.0)
    return parser.parse_args()


def color_for_id(group_id: int) -> tuple[int, int, int]:
    """Return a repeatable bright BGR color for one group ID."""
    rng = np.random.default_rng(group_id + 2026)
    return tuple(int(value) for value in rng.integers(80, 256, size=3))


def draw_shape(image: np.ndarray, shape: dict) -> None:
    """Draw one polygon or rectangle with its semantic label and group ID."""
    points = np.asarray(shape.get("points", []), dtype=np.float32)
    if len(points) < 2:
        return
    group_id = int(shape.get("group_id") or 0)
    color = color_for_id(group_id)
    if shape.get("shape_type") == "rectangle" and len(points) >= 2:
        point1 = tuple(np.rint(points[0]).astype(int))
        point2 = tuple(np.rint(points[1]).astype(int))
        cv2.rectangle(image, point1, point2, color, 2)
        anchor = point1
    else:
        polygon = np.rint(points).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [polygon], True, color, 2)
        anchor = tuple(polygon[:, 0, :].min(axis=0))
    text = f"{shape.get('label', 'object')} #{group_id}"
    cv2.putText(
        image,
        text,
        (int(anchor[0]), max(18, int(anchor[1]) - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        (int(anchor[0]), max(18, int(anchor[1]) - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def render(run_dir: Path, output: Path, width: int, fps: float) -> dict:
    """Render every extracted frame and return compact output statistics."""
    frame_paths = sorted((run_dir / "frames").glob("*.jpg"))
    if not frame_paths:
        raise RuntimeError(f"No frames found under {run_dir / 'frames'}")
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise RuntimeError(f"Could not read {frame_paths[0]}")
    source_height, source_width = first.shape[:2]
    output_height = max(2, int(source_height * width / source_width) // 2 * 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, output_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create preview: {output}")
    annotated_frames = 0
    try:
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue
            label_path = run_dir / "labels" / f"{frame_path.stem}.json"
            shapes = []
            if label_path.exists():
                data = json.loads(label_path.read_text(encoding="utf-8"))
                shapes = data.get("shapes", [])
            if shapes:
                annotated_frames += 1
            for shape in shapes:
                draw_shape(frame, shape)
            resized = cv2.resize(
                frame, (width, output_height), interpolation=cv2.INTER_AREA
            )
            writer.write(resized)
    finally:
        writer.release()
    return {
        "frames": len(frame_paths),
        "annotated_frames": annotated_frames,
        "output": str(output),
    }


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    output = (
        Path(args.output).resolve()
        if args.output
        else run_dir / "identity_preview.mp4"
    )
    print(json.dumps(render(run_dir, output, args.width, args.fps), indent=2))


if __name__ == "__main__":
    main()

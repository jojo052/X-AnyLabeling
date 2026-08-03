"""Evaluate X-AnyLabeling tracks on reviewed basketball occlusions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from anylabeling.services.auto_labeling.occlusion_evaluation import (
    evaluate_occlusion_events,
    load_occlusion_events,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Validated evaluation paths and thresholds.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", nargs="+", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output")
    parser.add_argument("--image-width", type=int, default=1920)
    parser.add_argument("--image-height", type=int, default=1080)
    parser.add_argument("--ball-class-id", type=int, default=0)
    parser.add_argument("--match-iou", type=float, default=0.10)
    parser.add_argument("--retired-track-ttl", type=int, default=150)
    parser.add_argument("--max-lost-frames", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """Load reviewed events, evaluate predictions, and print JSON.

    The optional output file receives the same JSON document printed to
    standard output.
    """
    args = parse_args()
    result = evaluate_occlusion_events(
        load_occlusion_events(args.events),
        args.predictions,
        args.ground_truth,
        image_width=args.image_width,
        image_height=args.image_height,
        ball_class_id=args.ball_class_id,
        match_iou=args.match_iou,
        retired_track_ttl=args.retired_track_ttl,
        max_lost_frames=args.max_lost_frames,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

"""Run controlled model-parameter and training-data scaling experiments."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse scaling grid arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Train Temporal Ball tiny/small/base models across effective "
            "sample budgets and aggregate their metrics."
        )
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--scales", nargs="+", default=["tiny", "small", "base"]
    )
    parser.add_argument(
        "--sample-budgets", nargs="+", type=int, default=[500, 1000, 2000]
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def run_grid(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the requested model and data budget grid.

    Args:
        args (argparse.Namespace): Scaling grid arguments.

    Returns:
        dict[str, Any]: Aggregated run summaries.
    """
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    trainer = Path(__file__).with_name("train_temporal_ball.py")
    runs: list[dict[str, Any]] = []
    for scale in args.scales:
        for budget in args.sample_budgets:
            run_dir = output / f"{scale}-n{budget}"
            command = [
                sys.executable,
                str(trainer),
                "--manifest",
                args.manifest,
                "--output",
                str(run_dir),
                "--scale",
                scale,
                "--train-samples-per-epoch",
                str(budget),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--window-size",
                str(args.window_size),
                "--image-size",
                str(args.image_size),
                "--device",
                args.device,
            ]
            subprocess.run(command, check=True)
            summary = json.loads(
                (run_dir / "summary.json").read_text(encoding="utf-8")
            )
            best = min(
                summary["history"],
                key=lambda row: row["validation"]["loss"],
            )
            runs.append(
                {
                    "scale": scale,
                    "parameter_count": summary["parameter_count"],
                    "train_samples_per_epoch": budget,
                    "epochs": args.epochs,
                    "best_epoch": best["epoch"],
                    **best["validation"],
                }
            )
    result = {
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "runs": runs,
        "interpretation": (
            "This grid is a finite-data capacity study. A plateau or reversal "
            "at larger parameter counts is evidence of data or optimization "
            "limits within this setup, not a universal scaling law."
        ),
    }
    (output / "scaling_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def main() -> None:
    """Run the scaling grid and print its aggregate JSON."""
    print(json.dumps(run_grid(parse_args()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

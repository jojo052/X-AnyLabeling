"""Run finite-capacity and optimization-budget temporal experiments."""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    """Parse parameter-scale, optimization-budget, and seed grids.

    Returns:
        argparse.Namespace: Parsed grid settings.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Measure finite-data model capacity across parameter scales, "
            "optimization sample budgets, and random seeds."
        )
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--scales", nargs="+", default=["tiny", "small", "base"]
    )
    parser.add_argument(
        "--optimization-budgets",
        "--sample-budgets",
        dest="optimization_budgets",
        nargs="+",
        type=int,
        default=[500, 1000, 2000],
        help=(
            "Samples drawn with replacement per epoch. The legacy name "
            "--sample-budgets is retained as an alias."
        ),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 29])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def _best_validation(summary: dict[str, Any]) -> dict[str, Any]:
    """Select validation metrics from the lowest-loss epoch.

    Args:
        summary (dict[str, Any]): One trainer summary.

    Returns:
        dict[str, Any]: Best epoch and its validation metrics.
    """
    best = min(summary["history"], key=lambda row: row["validation"]["loss"])
    return {"best_epoch": best["epoch"], **best["validation"]}


def _aggregate_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate repeated seeds for each scale and budget pair.

    Args:
        runs (list[dict[str, Any]]): Per-seed results.

    Returns:
        list[dict[str, Any]]: Mean and population standard deviation metrics.
    """
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        grouped[(run["scale"], run["optimization_budget"])].append(run)
    aggregates: list[dict[str, Any]] = []
    excluded = {
        "scale",
        "optimization_budget",
        "seed",
        "parameter_count",
        "best_epoch",
    }
    for (scale, budget), members in sorted(grouped.items()):
        metric_names = sorted(
            set().union(*(member.keys() for member in members))
        )
        metrics: dict[str, dict[str, float | int]] = {}
        for name in metric_names:
            if name in excluded:
                continue
            values = [
                float(member[name])
                for member in members
                if isinstance(member.get(name), (int, float))
                and not isinstance(member.get(name), bool)
            ]
            if not values:
                continue
            metrics[name] = {
                "mean": statistics.fmean(values),
                "std": statistics.pstdev(values),
                "count": len(values),
            }
        aggregates.append(
            {
                "scale": scale,
                "parameter_count": members[0]["parameter_count"],
                "optimization_budget": budget,
                "seeds": [member["seed"] for member in members],
                "metrics": metrics,
            }
        )
    return aggregates


def run_grid(args: argparse.Namespace) -> dict[str, Any]:
    """Execute and aggregate the requested finite-capacity experiment grid.

    Args:
        args (argparse.Namespace): Grid settings.

    Returns:
        dict[str, Any]: Per-seed and aggregate experiment summaries.

    Raises:
        ValueError: If a scale, seed list, or budget is invalid.
    """
    allowed_scales = {"tiny", "small", "base"}
    unknown_scales = set(args.scales) - allowed_scales
    if unknown_scales:
        raise ValueError(f"unknown model scales: {sorted(unknown_scales)}")
    if not args.seeds:
        raise ValueError("at least one seed is required")
    if not args.optimization_budgets or any(
        budget < 1 for budget in args.optimization_budgets
    ):
        raise ValueError("optimization budgets must be positive")

    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    trainer = Path(__file__).with_name("train_temporal_ball.py")
    runs: list[dict[str, Any]] = []
    for scale in args.scales:
        for budget in args.optimization_budgets:
            for seed in args.seeds:
                run_dir = output / f"{scale}-n{budget}-seed{seed}"
                command = [
                    sys.executable,
                    str(trainer),
                    "--manifest",
                    str(args.manifest),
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
                    str(args.device),
                    "--num-workers",
                    str(args.num_workers),
                    "--seed",
                    str(seed),
                ]
                subprocess.run(command, check=True)
                summary = json.loads(
                    (run_dir / "summary.json").read_text(encoding="utf-8")
                )
                runs.append(
                    {
                        "scale": scale,
                        "parameter_count": summary["parameter_count"],
                        "optimization_budget": budget,
                        "seed": seed,
                        **_best_validation(summary),
                    }
                )
    result = {
        "manifest_name": Path(args.manifest).name,
        "study_type": "finite_data_capacity_and_optimization_budget",
        "evaluation_protocol": (
            "validation_selects_checkpoint_and_compares_grid; exploratory; "
            "no_independent_test_split"
        ),
        "runs": runs,
        "aggregates": _aggregate_runs(runs),
        "interpretation": (
            "The sample budget controls draws with replacement and therefore "
            "changes optimization steps. Parameter trends are specific to "
            "this dataset, split, objective, and training budget. A plateau "
            "does not establish a universal scaling law. Final comparisons "
            "require an untouched test split."
        ),
    }
    (output / "scaling_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return result


def main() -> None:
    """Run the experiment grid and print aggregate JSON."""
    print(json.dumps(run_grid(parse_args()), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

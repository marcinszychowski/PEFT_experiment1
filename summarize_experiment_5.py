#!/usr/bin/env python3
"""
Summarize Experiment #5 multi-slice validation results.

The validation script writes one JSON file per adapter/multiplier. This helper
reads those files and prints the two metrics we care about most:
  - class-1 F1 at threshold 0.42
  - balanced accuracy at threshold 0.50
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_RESULTS_DIR = "./benchmark_results/experiment_5"
DEFAULT_PATTERN = "*_multi_slice.json"


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the Experiment #5 summary."""
    parser = argparse.ArgumentParser(
        description="Summarize Experiment #5 validation JSON files.",
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing Experiment #5 multi-slice JSON files.",
    )
    parser.add_argument(
        "--pattern",
        default=DEFAULT_PATTERN,
        help="Glob pattern used to find validation JSON files.",
    )
    return parser.parse_args()


def load_result(path: Path) -> Dict[str, Any]:
    """Read one validation telemetry JSON file."""
    with path.open("r", encoding="utf-8") as file:
        result = json.load(file)
    result["_path"] = str(path)
    return result


def metric_block(result: Dict[str, Any], threshold_key: str) -> Dict[str, float]:
    """Return aggregate metrics for one threshold."""
    return result.get("aggregate", {}).get(threshold_key, {})


def print_summary(results: List[Dict[str, Any]]) -> None:
    """Print a compact comparison table."""
    print("Experiment #5 multiplier comparison")
    print(
        f"{'file':<32} {'adapter':<34} "
        f"{'f1@0.42':>9} {'f1_std':>9} "
        f"{'bal@0.50':>9} {'bal_std':>9}"
    )
    print("-" * 106)

    for result in results:
        path = Path(result["_path"])
        adapter = result.get("adapter_dir", "unknown")
        threshold_042 = metric_block(result, "threshold_0.42")
        threshold_050 = metric_block(result, "threshold_0.5")
        print(
            f"{path.name:<32} {adapter:<34} "
            f"{threshold_042.get('f1_label_1_mean', 0.0):>9.4f} "
            f"{threshold_042.get('f1_label_1_std', 0.0):>9.4f} "
            f"{threshold_050.get('balanced_accuracy_mean', 0.0):>9.4f} "
            f"{threshold_050.get('balanced_accuracy_std', 0.0):>9.4f}"
        )


def main() -> None:
    """Load validation files and print the Experiment #5 comparison."""
    args = parse_args()
    results_dir = Path(args.results_dir)
    paths = sorted(results_dir.glob(args.pattern))

    if not paths:
        raise FileNotFoundError(
            f"No validation JSON files matched {args.pattern!r} in {results_dir}"
        )

    results = [load_result(path) for path in paths]
    print_summary(results)


if __name__ == "__main__":
    main()

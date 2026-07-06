#!/usr/bin/env python3
"""
Validate whether an optimized decision threshold is stable across dataset slices.

Experiment #3 found that lowering the class-1 decision threshold from 0.50 to
0.42 improved recall and F1 on one held-out slice. This script evaluates both
thresholds across multiple deterministic, non-overlapping shuffled slices so we
can check whether that improvement is stable rather than slice-specific.
"""

# Enable Apple Silicon fallback before importing torch. Some operators may fall
# back to CPU when MPS does not implement them.
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer

from benchmark_esm2_lora import (
    DATASET_NAME,
    DEFAULT_ADAPTER_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_BENCHMARK_SIZE,
    DEFAULT_MAX_SEQ_LENGTH,
    MODEL_NAME,
    SEED,
    compute_confusion_metrics,
    get_device,
    load_benchmark_dataset,
    load_model,
    run_inference,
)


DEFAULT_OFFSETS = [2400, 2800, 3200, 3600]
DEFAULT_RESULTS_PATH = "./benchmark_results/experiment_4_multi_slice.json"
DEFAULT_STANDARD_THRESHOLD = 0.50
DEFAULT_OPTIMIZED_THRESHOLD = 0.42


def parse_args() -> argparse.Namespace:
    """Parse CLI options for multi-slice threshold validation."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate class-1 metrics at two fixed thresholds across multiple "
            "held-out slices of the protein solubility dataset."
        )
    )
    parser.add_argument(
        "--offsets",
        nargs="+",
        type=int,
        default=DEFAULT_OFFSETS,
        help=(
            "Starting offsets into the deterministically shuffled dataset. "
            "Keep these outside training rows and prior benchmark rows."
        ),
    )
    parser.add_argument(
        "--benchmark-size",
        type=int,
        default=DEFAULT_BENCHMARK_SIZE,
        help="Number of examples to evaluate per offset.",
    )
    parser.add_argument(
        "--adapter-dir",
        default=DEFAULT_ADAPTER_DIR,
        help="Directory containing the Experiment #3 PEFT/LoRA adapter.",
    )
    parser.add_argument(
        "--threshold-a",
        type=float,
        default=DEFAULT_STANDARD_THRESHOLD,
        help="First class-1 probability threshold to evaluate.",
    )
    parser.add_argument(
        "--threshold-b",
        type=float,
        default=DEFAULT_OPTIMIZED_THRESHOLD,
        help="Second class-1 probability threshold to evaluate.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=DEFAULT_MAX_SEQ_LENGTH,
        help="Maximum tokenized protein sequence length.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Small inference batch size for constrained local hardware.",
    )
    parser.add_argument(
        "--results-path",
        default=DEFAULT_RESULTS_PATH,
        help="JSON file path for detailed multi-slice telemetry.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Fail early for invalid slice or threshold settings."""
    if not args.offsets:
        raise ValueError("--offsets must include at least one offset")
    if any(offset < 0 for offset in args.offsets):
        raise ValueError("--offsets values must be >= 0")
    if args.benchmark_size <= 0:
        raise ValueError("--benchmark-size must be > 0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if args.max_seq_length <= 0:
        raise ValueError("--max-seq-length must be > 0")
    for name in ("threshold_a", "threshold_b"):
        threshold = getattr(args, name)
        if threshold < 0.0 or threshold > 1.0:
            raise ValueError(f"--{name.replace('_', '-')} must be between 0 and 1")


def threshold_key(threshold: float) -> str:
    """Create a compact, stable key for threshold-specific JSON blocks."""
    return f"threshold_{threshold:g}"


def threshold_predictions(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Convert class-1 softmax probabilities into binary predictions."""
    return (probabilities[:, 1] >= threshold).astype(np.int64)


def label_counts(labels: np.ndarray) -> Dict[str, int]:
    """Count labels in a slice using string keys for JSON readability."""
    return {
        "0": int((labels == 0).sum()),
        "1": int((labels == 1).sum()),
    }


def probability_summary(probabilities: np.ndarray) -> Dict[str, float]:
    """Summarize the class-1 probability distribution for each slice."""
    label_1_probabilities = probabilities[:, 1]
    quantiles = np.quantile(label_1_probabilities, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "min": float(label_1_probabilities.min()),
        "mean": float(label_1_probabilities.mean()),
        "max": float(label_1_probabilities.max()),
        "p05": float(quantiles[0]),
        "p25": float(quantiles[1]),
        "p50": float(quantiles[2]),
        "p75": float(quantiles[3]),
        "p95": float(quantiles[4]),
    }


def evaluate_thresholds(
    labels: np.ndarray,
    probabilities: np.ndarray,
    thresholds: List[float],
) -> Dict[str, Dict[str, Any]]:
    """Calculate confusion-derived metrics for each requested threshold."""
    metrics_by_threshold: Dict[str, Dict[str, Any]] = {}
    for threshold in thresholds:
        predictions = threshold_predictions(probabilities, threshold)
        metrics_by_threshold[threshold_key(threshold)] = compute_confusion_metrics(
            labels,
            predictions,
        )
    return metrics_by_threshold


def aggregate_threshold_metrics(
    slice_results: List[Dict[str, Any]],
    thresholds: List[float],
) -> Dict[str, Dict[str, float]]:
    """Aggregate balanced accuracy and label-1 F1 across all evaluated slices."""
    aggregate: Dict[str, Dict[str, float]] = {}
    metric_names = ["balanced_accuracy", "f1_label_1"]

    for threshold in thresholds:
        key = threshold_key(threshold)
        aggregate[key] = {}
        for metric_name in metric_names:
            values = np.array(
                [slice_result["metrics"][key][metric_name] for slice_result in slice_results],
                dtype=np.float64,
            )
            aggregate[key][f"{metric_name}_mean"] = float(values.mean())
            aggregate[key][f"{metric_name}_std"] = float(values.std())
            aggregate[key][f"{metric_name}_min"] = float(values.min())
            aggregate[key][f"{metric_name}_max"] = float(values.max())

    return aggregate


def print_per_slice_report(
    slice_results: List[Dict[str, Any]],
    threshold_a: float,
    threshold_b: float,
) -> None:
    """Print fixed-width per-slice metrics for both thresholds."""
    key_a = threshold_key(threshold_a)
    key_b = threshold_key(threshold_b)
    print("\nPer-slice threshold validation")
    print(
        f"{'offset':>8} {'n':>5} "
        f"{'acc@' + str(threshold_a):>10} {'bal@' + str(threshold_a):>10} {'f1@' + str(threshold_a):>10} "
        f"{'acc@' + str(threshold_b):>10} {'bal@' + str(threshold_b):>10} {'f1@' + str(threshold_b):>10}"
    )
    print("-" * 83)

    for slice_result in slice_results:
        metrics_a = slice_result["metrics"][key_a]
        metrics_b = slice_result["metrics"][key_b]
        print(
            f"{slice_result['offset']:>8} {slice_result['size']:>5} "
            f"{metrics_a['accuracy']:>10.4f} {metrics_a['balanced_accuracy']:>10.4f} {metrics_a['f1_label_1']:>10.4f} "
            f"{metrics_b['accuracy']:>10.4f} {metrics_b['balanced_accuracy']:>10.4f} {metrics_b['f1_label_1']:>10.4f}"
        )


def print_aggregate_report(aggregate: Dict[str, Dict[str, float]], thresholds: List[float]) -> None:
    """Print stability summary for each threshold across all slices."""
    print("\nAggregate stability across slices")
    for threshold in thresholds:
        key = threshold_key(threshold)
        metrics = aggregate[key]
        print(
            f"Threshold {threshold:.2f}: "
            f"balanced_accuracy = {metrics['balanced_accuracy_mean']:.4f} "
            f"+/- {metrics['balanced_accuracy_std']:.4f} "
            f"(min={metrics['balanced_accuracy_min']:.4f}, max={metrics['balanced_accuracy_max']:.4f}) | "
            f"f1_label_1 = {metrics['f1_label_1_mean']:.4f} "
            f"+/- {metrics['f1_label_1_std']:.4f} "
            f"(min={metrics['f1_label_1_min']:.4f}, max={metrics['f1_label_1_max']:.4f})"
        )


def write_telemetry(path: Path, telemetry: Dict[str, Any]) -> None:
    """Write detailed experiment telemetry to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(telemetry, file, indent=2)
        file.write("\n")


def main() -> None:
    """Run Experiment #4 multi-slice threshold validation."""
    args = parse_args()
    validate_args(args)

    thresholds = [args.threshold_a, args.threshold_b]
    device = get_device()
    results_path = Path(args.results_path)

    print(f"Using device: {device}")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Model: {MODEL_NAME}")
    print(f"Adapter: {args.adapter_dir}")
    print(f"Offsets: {args.offsets}")
    print(f"Benchmark size per slice: {args.benchmark_size}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = load_model("adapter", args.adapter_dir, device)
    model.eval()

    slice_results: List[Dict[str, Any]] = []
    total_start_time = time.perf_counter()

    for offset in args.offsets:
        print(f"\nLoading benchmark slice offset={offset}, size={args.benchmark_size}")
        dataset_slice = load_benchmark_dataset(offset, args.benchmark_size)

        labels, _, probabilities, elapsed_seconds = run_inference(
            model=model,
            tokenizer=tokenizer,
            dataset=dataset_slice,
            device=device,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
        )

        metrics_by_threshold = evaluate_thresholds(labels, probabilities, thresholds)
        slice_result = {
            "offset": offset,
            "size": int(len(labels)),
            "label_counts": label_counts(labels),
            "elapsed_seconds": elapsed_seconds,
            "examples_per_second": float(len(labels) / elapsed_seconds)
            if elapsed_seconds > 0
            else 0.0,
            "class_1_probability": probability_summary(probabilities),
            "metrics": metrics_by_threshold,
        }
        slice_results.append(slice_result)

        print(
            f"Finished offset={offset}: "
            f"{len(labels)} examples in {elapsed_seconds:.2f}s "
            f"({slice_result['examples_per_second']:.2f} examples/s)"
        )

        if device.type == "mps":
            torch.mps.empty_cache()

    aggregate = aggregate_threshold_metrics(slice_results, thresholds)
    total_elapsed_seconds = time.perf_counter() - total_start_time

    telemetry = {
        "experiment": "experiment_4_multi_slice_threshold_validation",
        "model_name": MODEL_NAME,
        "dataset_name": DATASET_NAME,
        "adapter_dir": args.adapter_dir,
        "offsets": args.offsets,
        "benchmark_size": args.benchmark_size,
        "threshold_a": args.threshold_a,
        "threshold_b": args.threshold_b,
        "max_seq_length": args.max_seq_length,
        "batch_size": args.batch_size,
        "seed": SEED,
        "device": str(device),
        "total_elapsed_seconds": total_elapsed_seconds,
        "slices": slice_results,
        "aggregate": aggregate,
    }
    write_telemetry(results_path, telemetry)

    print_per_slice_report(slice_results, args.threshold_a, args.threshold_b)
    print_aggregate_report(aggregate, thresholds)
    print(f"\nWrote telemetry: {results_path}")


if __name__ == "__main__":
    main()

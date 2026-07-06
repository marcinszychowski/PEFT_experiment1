#!/usr/bin/env python3
"""
Benchmark the ESM-2 sequence classifier before and after LoRA fine-tuning.

Run this script twice:
  1. Before training, with --mode baseline.
  2. After training, with --mode adapter --adapter-dir ./lora-esm2-adapter.

Both modes evaluate the same deterministic held-out slice of the protein
solubility dataset, so the resulting metrics are directly comparable.
"""

# Enable Apple Silicon fallback before importing torch. Some operations are not
# implemented on MPS and will transparently run on CPU instead.
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
from datasets import Dataset, load_dataset
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_NAME = "facebook/esm2_t30_150M_UR50D"
DATASET_NAME = "dmedinaortiz92/protein_solubility_class"
NUM_LABELS = 2
SEED = 42

DEFAULT_ADAPTER_DIR = "./lora-esm2-adapter"
DEFAULT_RESULTS_DIR = "./benchmark_results"
DEFAULT_BENCHMARK_OFFSET = 2000
DEFAULT_BENCHMARK_SIZE = 400
DEFAULT_MAX_SEQ_LENGTH = 256
DEFAULT_BATCH_SIZE = 2
DEFAULT_THRESHOLD_MIN = 0.35
DEFAULT_THRESHOLD_MAX = 0.60
DEFAULT_THRESHOLD_STEP = 0.01


def parse_args() -> argparse.Namespace:
    """Parse CLI options for baseline-vs-adapter benchmarking."""
    parser = argparse.ArgumentParser(
        description="Benchmark base ESM-2 vs a trained LoRA adapter.",
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "adapter"],
        required=True,
        help="Evaluate the fresh base classifier or the trained LoRA adapter.",
    )
    parser.add_argument(
        "--adapter-dir",
        default=DEFAULT_ADAPTER_DIR,
        help="Directory containing a trained PEFT/LoRA adapter.",
    )
    parser.add_argument(
        "--results-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Directory where JSON metrics and CSV predictions are written.",
    )
    parser.add_argument(
        "--benchmark-offset",
        type=int,
        default=DEFAULT_BENCHMARK_OFFSET,
        help="Offset into the shuffled dataset. Keep this after training rows.",
    )
    parser.add_argument(
        "--benchmark-size",
        type=int,
        default=DEFAULT_BENCHMARK_SIZE,
        help="Number of held-out examples to evaluate.",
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
        "--threshold-min",
        type=float,
        default=DEFAULT_THRESHOLD_MIN,
        help="Minimum label-1 probability threshold to evaluate.",
    )
    parser.add_argument(
        "--threshold-max",
        type=float,
        default=DEFAULT_THRESHOLD_MAX,
        help="Maximum label-1 probability threshold to evaluate.",
    )
    parser.add_argument(
        "--threshold-step",
        type=float,
        default=DEFAULT_THRESHOLD_STEP,
        help="Step size for label-1 probability threshold sweep.",
    )
    return parser.parse_args()


def get_device() -> torch.device:
    """Choose MPS on Apple Silicon when available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_benchmark_dataset(offset: int, size: int) -> Dataset:
    """
    Load a deterministic held-out benchmark slice.

    The training script uses shuffled rows 0..1999 by default for Experiment #3.
    The benchmark default starts at row 2000 after the same shuffle seed, so it
    avoids overlap with training examples while remaining small enough locally.
    """
    raw_dataset = load_dataset(DATASET_NAME, split="train")
    shuffled = raw_dataset.shuffle(seed=SEED)

    if offset < 0:
        raise ValueError("--benchmark-offset must be >= 0")
    if size <= 0:
        raise ValueError("--benchmark-size must be > 0")
    if offset >= len(shuffled):
        raise ValueError(
            f"--benchmark-offset={offset} is outside dataset of size {len(shuffled)}"
        )

    end = min(offset + size, len(shuffled))
    dataset = shuffled.select(range(offset, end))

    required_columns = {"sequence", "solubility"}
    missing_columns = required_columns.difference(dataset.column_names)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    return dataset


def load_model(mode: str, adapter_dir: str, device: torch.device) -> torch.nn.Module:
    """Load either the fresh baseline classifier or the LoRA-adapted model."""
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
    )

    if mode == "adapter":
        adapter_path = Path(adapter_dir)
        if not adapter_path.exists():
            raise FileNotFoundError(
                f"Adapter directory not found: {adapter_path}. "
                "Run training first, or pass --adapter-dir."
            )
        model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        model = base_model

    model.to(device)
    model.eval()
    return model


def batch_iterable(items: List[str], batch_size: int) -> Iterable[List[str]]:
    """Yield small batches from a list."""
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def run_inference(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    max_seq_length: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run model inference and return labels, predictions, probabilities, time."""
    sequences = list(dataset["sequence"])
    labels = np.array(dataset["solubility"], dtype=np.int64)
    all_probabilities: List[np.ndarray] = []

    start_time = time.perf_counter()
    with torch.no_grad():
        for batch_sequences in batch_iterable(sequences, batch_size):
            inputs = tokenizer(
                batch_sequences,
                padding=True,
                truncation=True,
                max_length=max_seq_length,
                return_tensors="pt",
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1).detach().cpu().numpy()
            all_probabilities.append(probabilities)

    elapsed_seconds = time.perf_counter() - start_time
    probabilities = np.concatenate(all_probabilities, axis=0)
    predictions = np.argmax(probabilities, axis=-1)
    return labels, predictions, probabilities, elapsed_seconds


def safe_divide(numerator: float, denominator: float) -> float:
    """Avoid ZeroDivisionError for small or imbalanced benchmark slices."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_confusion_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
) -> Dict[str, Any]:
    """Compute confusion-derived metrics for a set of binary predictions."""
    true_negative = int(((labels == 0) & (predictions == 0)).sum())
    false_positive = int(((labels == 0) & (predictions == 1)).sum())
    false_negative = int(((labels == 1) & (predictions == 0)).sum())
    true_positive = int(((labels == 1) & (predictions == 1)).sum())

    accuracy = float((predictions == labels).mean())
    recall_positive = safe_divide(true_positive, true_positive + false_negative)
    recall_negative = safe_divide(true_negative, true_negative + false_positive)
    balanced_accuracy = (recall_positive + recall_negative) / 2.0
    precision_positive = safe_divide(true_positive, true_positive + false_positive)
    f1_positive = safe_divide(
        2 * precision_positive * recall_positive,
        precision_positive + recall_positive,
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision_label_1": precision_positive,
        "recall_label_1": recall_positive,
        "f1_label_1": f1_positive,
        "confusion_matrix": {
            "true_negative": true_negative,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "true_positive": true_positive,
        },
    }


def compute_probability_diagnostics(probabilities: np.ndarray) -> Dict[str, Any]:
    """Summarize how class-1 probabilities are distributed."""
    label_1_probabilities = probabilities[:, 1]
    quantiles = np.quantile(label_1_probabilities, [0.05, 0.25, 0.5, 0.75, 0.95])

    return {
        "label_1_probability": {
            "min": float(label_1_probabilities.min()),
            "mean": float(label_1_probabilities.mean()),
            "max": float(label_1_probabilities.max()),
            "p05": float(quantiles[0]),
            "p25": float(quantiles[1]),
            "p50": float(quantiles[2]),
            "p75": float(quantiles[3]),
            "p95": float(quantiles[4]),
            "count_above_0_25": int((label_1_probabilities >= 0.25).sum()),
            "count_above_0_50": int((label_1_probabilities >= 0.50).sum()),
            "count_above_0_75": int((label_1_probabilities >= 0.75).sum()),
        }
    }


def compute_threshold_sweep(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
) -> Dict[str, Any]:
    """Evaluate label-1 decision thresholds for calibration diagnostics."""
    if threshold_step <= 0:
        raise ValueError("--threshold-step must be > 0")
    if threshold_min < 0 or threshold_max > 1:
        raise ValueError("Threshold range must stay within [0, 1]")
    if threshold_min > threshold_max:
        raise ValueError("--threshold-min must be <= --threshold-max")

    label_1_probabilities = probabilities[:, 1]
    thresholds = np.round(
        np.arange(threshold_min, threshold_max + threshold_step / 2.0, threshold_step),
        6,
    )
    rows = []

    for threshold in thresholds:
        threshold_predictions = (label_1_probabilities >= threshold).astype(np.int64)
        metrics = compute_confusion_metrics(labels, threshold_predictions)
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_label_1": metrics["precision_label_1"],
                "recall_label_1": metrics["recall_label_1"],
                "f1_label_1": metrics["f1_label_1"],
                "predicted_label_1_count": int(threshold_predictions.sum()),
            }
        )

    best_f1 = max(rows, key=lambda row: row["f1_label_1"])
    best_balanced_accuracy = max(rows, key=lambda row: row["balanced_accuracy"])
    return {
        "thresholds": rows,
        "best_f1": best_f1,
        "best_balanced_accuracy": best_balanced_accuracy,
    }


def compute_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    elapsed_seconds: float,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
) -> Dict[str, Any]:
    """Compute classification metrics without adding scikit-learn."""
    confusion_metrics = compute_confusion_metrics(labels, predictions)
    predicted_confidences = probabilities[np.arange(len(predictions)), predictions]
    label_counts = {
        "0": int((labels == 0).sum()),
        "1": int((labels == 1).sum()),
    }

    metrics = {
        "num_examples": int(len(labels)),
        "label_counts": label_counts,
        "average_predicted_confidence": float(predicted_confidences.mean()),
        "elapsed_seconds": elapsed_seconds,
        "examples_per_second": safe_divide(len(labels), elapsed_seconds),
    }
    metrics.update(confusion_metrics)
    metrics["probability_diagnostics"] = compute_probability_diagnostics(probabilities)
    metrics["threshold_sweep"] = compute_threshold_sweep(
        labels,
        probabilities,
        threshold_min,
        threshold_max,
        threshold_step,
    )
    return metrics


def write_metrics(path: Path, metrics: Dict[str, Any]) -> None:
    """Write summary metrics as pretty JSON."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, sort_keys=True)
        file.write("\n")


def write_predictions(
    path: Path,
    dataset: Dataset,
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    """Write one row per benchmark example for manual inspection."""
    fieldnames = [
        "example_index",
        "true_label",
        "predicted_label",
        "probability_label_0",
        "probability_label_1",
        "sequence_length",
        "sequence_preview",
    ]

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for index, sequence in enumerate(dataset["sequence"]):
            writer.writerow(
                {
                    "example_index": index,
                    "true_label": int(labels[index]),
                    "predicted_label": int(predictions[index]),
                    "probability_label_0": float(probabilities[index][0]),
                    "probability_label_1": float(probabilities[index][1]),
                    "sequence_length": len(sequence),
                    "sequence_preview": sequence[:80],
                }
            )


def print_metrics(mode: str, metrics: Dict[str, Any]) -> None:
    """Print a compact, readable console summary."""
    confusion = metrics["confusion_matrix"]
    print(f"\nBenchmark mode: {mode}")
    print(f"Examples: {metrics['num_examples']}")
    print(f"Label counts: {metrics['label_counts']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Precision label 1: {metrics['precision_label_1']:.4f}")
    print(f"Recall label 1: {metrics['recall_label_1']:.4f}")
    print(f"F1 label 1: {metrics['f1_label_1']:.4f}")
    print(
        "Confusion matrix: "
        f"TN={confusion['true_negative']} "
        f"FP={confusion['false_positive']} "
        f"FN={confusion['false_negative']} "
        f"TP={confusion['true_positive']}"
    )
    print(
        "Average predicted confidence: "
        f"{metrics['average_predicted_confidence']:.4f}"
    )
    probability_diagnostics = metrics["probability_diagnostics"][
        "label_1_probability"
    ]
    print(
        "Label-1 probability: "
        f"min={probability_diagnostics['min']:.4f}, "
        f"mean={probability_diagnostics['mean']:.4f}, "
        f"max={probability_diagnostics['max']:.4f}, "
        f"p50={probability_diagnostics['p50']:.4f}"
    )
    print(
        "Label-1 probability counts: "
        f">=0.25: {probability_diagnostics['count_above_0_25']}, "
        f">=0.50: {probability_diagnostics['count_above_0_50']}, "
        f">=0.75: {probability_diagnostics['count_above_0_75']}"
    )
    best_f1 = metrics["threshold_sweep"]["best_f1"]
    best_balanced_accuracy = metrics["threshold_sweep"]["best_balanced_accuracy"]
    print(
        "Best threshold by F1: "
        f"{best_f1['threshold']:.2f} "
        f"(F1={best_f1['f1_label_1']:.4f}, "
        f"balanced_accuracy={best_f1['balanced_accuracy']:.4f})"
    )
    print(
        "Best threshold by balanced accuracy: "
        f"{best_balanced_accuracy['threshold']:.2f} "
        f"(balanced_accuracy={best_balanced_accuracy['balanced_accuracy']:.4f}, "
        f"F1={best_balanced_accuracy['f1_label_1']:.4f})"
    )
    print(
        f"Runtime: {metrics['elapsed_seconds']:.2f}s "
        f"({metrics['examples_per_second']:.2f} examples/s)"
    )


def maybe_print_delta(results_dir: Path) -> None:
    """If baseline and adapter results both exist, print before/after deltas."""
    baseline_path = results_dir / "baseline_metrics.json"
    adapter_path = results_dir / "adapter_metrics.json"

    if not baseline_path.exists() or not adapter_path.exists():
        return

    with baseline_path.open("r", encoding="utf-8") as file:
        baseline = json.load(file)
    with adapter_path.open("r", encoding="utf-8") as file:
        adapter = json.load(file)

    print("\nBefore/after delta summary")
    for metric_name in ["accuracy", "balanced_accuracy", "f1_label_1"]:
        delta = adapter[metric_name] - baseline[metric_name]
        print(
            f"{metric_name}: "
            f"{baseline[metric_name]:.4f} -> {adapter[metric_name]:.4f} "
            f"(delta {delta:+.4f})"
        )


def add_run_metadata(
    metrics: Dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    """Attach run configuration so saved JSON files are self-describing."""
    metrics = dict(metrics)
    metrics["mode"] = args.mode
    metrics["model_name"] = MODEL_NAME
    metrics["dataset_name"] = DATASET_NAME
    metrics["adapter_dir"] = args.adapter_dir if args.mode == "adapter" else None
    metrics["benchmark_offset"] = args.benchmark_offset
    metrics["benchmark_size"] = args.benchmark_size
    metrics["max_seq_length"] = args.max_seq_length
    metrics["batch_size"] = args.batch_size
    metrics["threshold_min"] = args.threshold_min
    metrics["threshold_max"] = args.threshold_max
    metrics["threshold_step"] = args.threshold_step
    metrics["seed"] = SEED
    metrics["device"] = str(device)
    return metrics


def main() -> None:
    """Run the requested benchmark mode and write result artifacts."""
    args = parse_args()
    device = get_device()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Loading benchmark dataset: {DATASET_NAME}")
    dataset = load_benchmark_dataset(args.benchmark_offset, args.benchmark_size)

    print(f"Loading tokenizer and model for mode: {args.mode}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = load_model(args.mode, args.adapter_dir, device)

    labels, predictions, probabilities, elapsed_seconds = run_inference(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        device=device,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
    )
    metrics = compute_metrics(
        labels,
        predictions,
        probabilities,
        elapsed_seconds,
        args.threshold_min,
        args.threshold_max,
        args.threshold_step,
    )
    metrics = add_run_metadata(metrics, args, device)

    metrics_path = results_dir / f"{args.mode}_metrics.json"
    predictions_path = results_dir / f"{args.mode}_predictions.csv"
    write_metrics(metrics_path, metrics)
    write_predictions(predictions_path, dataset, labels, predictions, probabilities)

    print_metrics(args.mode, metrics)
    print(f"\nWrote metrics: {metrics_path}")
    print(f"Wrote predictions: {predictions_path}")
    maybe_print_delta(results_dir)


if __name__ == "__main__":
    main()

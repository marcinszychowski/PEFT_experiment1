---
name: Experiment 4 Multi-Slice Validation
overview: "Add a new script, validate_threshold_multi_slice.py, that reuses the existing benchmark helpers to test whether the 0.42 decision threshold found in Experiment #3 holds up across multiple non-overlapping held-out slices, then update the docs to record the plan and (later) its results."
todos:
  - id: create-script
    content: Create validate_threshold_multi_slice.py importing helpers from benchmark_esm2_lora.py, with CLI args, per-slice dual-threshold metrics, mps cache clearing, aggregation, console table, and JSON output
    status: completed
  - id: verify-syntax
    content: Run a syntax/import check (python -m py_compile) before any heavy run
    status: completed
  - id: docs-exp4-plan
    content: Copy the approved plan into docs/plans and add stub sections to docs/programs.md and docs/runbook.md
    status: in_progress
  - id: run-and-document
    content: "Run the script against the Experiment #3 adapter and record results in docs/experiment-history.md as Experiment #4"
    status: pending
isProject: false
---

# Experiment #4: Multi-Slice Threshold Validation

## One correction to the requester's prompt
The original prompt describes extracting "raw sigmoidal probabilities." The actual model (`AutoModelForSequenceClassification`, `NUM_LABELS = 2`) outputs two logits and probabilities are computed with `torch.softmax(logits, dim=-1)` — this is exactly what [benchmark_esm2_lora.py](benchmark_esm2_lora.py) already does (see `run_inference`, lines 196-213). Experiment #4 will keep using softmax-derived class-1 probability, not `torch.sigmoid`, to stay consistent with the trained model and all prior experiments.

## Approach: reuse, don't duplicate
Per your choice, the new script will `import` directly from `benchmark_esm2_lora.py` (same directory, so a plain module import works) instead of re-implementing tested logic:

- `MODEL_NAME`, `DATASET_NAME`, `NUM_LABELS`, `SEED`
- `get_device()`
- `load_benchmark_dataset(offset, size)` — already uses the same `shuffle(seed=SEED)` scheme, so slices for new offsets (2400, 2800, 3200, 3600) stay deterministic and non-overlapping with training rows (0..1999) and the Experiment #3 benchmark slice (2000..2399).
- `load_model("adapter", adapter_dir, device)` — already loads the base model, wraps it with `PeftModel.from_pretrained`, and calls `model.eval()`.
- `run_inference(model, tokenizer, dataset, device, batch_size, max_seq_length)` — already wraps inference in `torch.no_grad()`, batches sequences, and returns `(labels, predictions, probabilities, elapsed_seconds)`. Experiment #4 only needs `labels` and `probabilities`; the returned `predictions` (argmax) are equivalent to a 0.50 threshold on the class-1 probability, but the new script will compute both thresholds explicitly from `probabilities[:, 1]` for clarity.
- `compute_confusion_metrics(labels, predictions)` — already returns accuracy, balanced accuracy, precision/recall/F1 for label 1, and the four confusion-matrix counts. This will be called twice per slice (once per threshold).

## New file: validate_threshold_multi_slice.py

### CLI arguments (argparse)
- `--offsets` (nargs="+", type=int, required) — e.g. `2400 2800 3200 3600`
- `--benchmark-size` (type=int, default=400)
- `--adapter-dir` (default `./lora-esm2-adapter`, i.e. the Experiment #3 adapter already on disk)
- `--threshold-a` (type=float, default=0.50) and `--threshold-b` (type=float, default=0.42) — kept configurable but default exactly to the requested pair
- `--max-seq-length` (default 256), `--batch-size` (default 2) — mirrors benchmark script defaults for the same hardware constraints
- `--results-path` (default `./benchmark_results/experiment_4_multi_slice.json`)

### Validation loop
```python
device = get_device()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = load_model("adapter", args.adapter_dir, device).to(device)
model.eval()

slice_results = []
for offset in args.offsets:
    dataset_slice = load_benchmark_dataset(offset, args.benchmark_size)
    labels, _, probabilities, elapsed = run_inference(
        model, tokenizer, dataset_slice, device, args.batch_size, args.max_seq_length
    )
    class1_probs = probabilities[:, 1]

    metrics_a = compute_confusion_metrics(labels, (class1_probs >= args.threshold_a).astype(int))
    metrics_b = compute_confusion_metrics(labels, (class1_probs >= args.threshold_b).astype(int))
    slice_results.append({"offset": offset, "size": len(labels), "elapsed_seconds": elapsed,
                           f"threshold_{args.threshold_a}": metrics_a,
                           f"threshold_{args.threshold_b}": metrics_b})

    if device.type == "mps":
        torch.mps.empty_cache()
```
Each slice is loaded, inferred, scored, and released before moving to the next offset, so memory stays bounded regardless of how many offsets are passed.

### Aggregation
For each threshold, compute mean and standard deviation (via `numpy`, no `scikit-learn`) across slices for:
- `balanced_accuracy`
- `f1_label_1`

Also report min/max across slices for those two metrics, to make stability/instability visible at a glance.

### Console report
Print two things:
1. A per-slice table (fixed-width `f-string` formatting, no new dependency) with columns: `offset`, `n`, `acc@0.50`, `bal_acc@0.50`, `f1@0.50`, `acc@0.42`, `bal_acc@0.42`, `f1@0.42`.
2. A summary block comparing the two thresholds:
   ```
   Threshold 0.50: balanced_accuracy = 0.xxx ± 0.xxx | f1_label_1 = 0.xxx ± 0.xxx
   Threshold 0.42: balanced_accuracy = 0.xxx ± 0.xxx | f1_label_1 = 0.xxx ± 0.xxx
   ```

### JSON telemetry
Write to `benchmark_results/experiment_4_multi_slice.json` (directory created if missing, matching `add_run_metadata`'s pattern in the existing benchmark script):
```json
{
  "adapter_dir": "...",
  "offsets": [2400, 2800, 3200, 3600],
  "benchmark_size": 400,
  "threshold_a": 0.5,
  "threshold_b": 0.42,
  "slices": [ { "offset": 2400, "size": 400, "elapsed_seconds": ..., "threshold_0.5": {...}, "threshold_0.42": {...} }, ... ],
  "aggregate": {
    "threshold_0.5": {"balanced_accuracy_mean": ..., "balanced_accuracy_std": ..., "f1_label_1_mean": ..., "f1_label_1_std": ...},
    "threshold_0.42": {"balanced_accuracy_mean": ..., "balanced_accuracy_std": ..., "f1_label_1_mean": ..., "f1_label_1_std": ...}
  }
}
```

## Flow diagram
```mermaid
flowchart TD
    Start["validate_threshold_multi_slice.py"] --> LoadModel["load_model + tokenizer -> mps, eval mode"]
    LoadModel --> Loop["for offset in --offsets"]
    Loop --> LoadSlice["load_benchmark_dataset(offset, size)"]
    LoadSlice --> Infer["run_inference -> labels, probabilities"]
    Infer --> Thresh["compute_confusion_metrics at 0.50 and 0.42"]
    Thresh --> Cache["torch.mps.empty_cache()"]
    Cache --> Loop
    Loop --> Aggregate["Aggregate mean/std across slices"]
    Aggregate --> Report["Print table + summary"]
    Aggregate --> SaveJson["Save experiment_4_multi_slice.json"]
```

## Documentation updates (after the script is written, before/after running)
- Copy this plan file into `docs/plans/` once approved (same convention as Experiments #1-#3).
- Add a short "Experiment #4" section stub to [docs/experiment-history.md](docs/experiment-history.md) describing the objective and method; results get filled in once the script is actually run (running it is a separate step from writing the plan/code).
- Add a short entry to [docs/programs.md](docs/programs.md) describing `validate_threshold_multi_slice.py`.
- Add example invocation to [docs/runbook.md](docs/runbook.md), e.g.:
  ```bash
  python validate_threshold_multi_slice.py \
    --offsets 2400 2800 3200 3600 \
    --benchmark-size 400 \
    --adapter-dir ./lora-esm2-adapter
  ```

## Out of scope for this plan
- No retraining — this only evaluates the existing Experiment #3 adapter already saved at `./lora-esm2-adapter`.
- Actually executing the script (network/model download, runtime) is a follow-up step after the code is reviewed, same as prior experiments.

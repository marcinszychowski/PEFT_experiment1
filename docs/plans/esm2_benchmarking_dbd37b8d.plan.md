---
name: ESM2 Benchmarking
overview: Add a separate benchmarking script that evaluates the untrained base classifier and the trained LoRA adapter on the same deterministic, held-out protein solubility examples, producing console metrics and saved result files for before/after comparison.
todos:
  - id: benchmark-script
    content: Create benchmark_esm2_lora.py with baseline/adapter modes, deterministic held-out dataset slice, metrics, and saved results
    status: completed
  - id: benchmark-verify
    content: Run lightweight syntax/import checks for the benchmark script without starting full model download unless requested
    status: completed
  - id: benchmark-instructions
    content: Explain before-training and after-training benchmark commands and how to interpret the metrics
    status: completed
isProject: false
---

# ESM2 LoRA Benchmarking Plan

## Recommendation

Add a new script, [`benchmark_esm2_lora.py`](/Users/marcinszychowski/PEFT_experiment1/benchmark_esm2_lora.py), instead of mixing benchmarking into [`peft_esm2_lora_finetune.py`](/Users/marcinszychowski/PEFT_experiment1/peft_esm2_lora_finetune.py). This keeps training and evaluation separate and lets you run the exact same benchmark before and after training.

The benchmark will compare:
- **Before training**: `facebook/esm2_t30_150M_UR50D` loaded as a fresh sequence classifier with random classification head.
- **After training**: the same base model plus the saved LoRA adapter from `./lora-esm2-adapter`.

Important caveat: the base model has never been trained for solubility classification, so its initial classifier head is random. The useful proof is whether the LoRA-trained model improves on a deterministic held-out benchmark set.

## Test Scenarios

Use one primary benchmark scenario:
- **Real held-out protein solubility benchmark** from `dmedinaortiz92/protein_solubility_class`.
- The training script uses shuffled rows `0..199` before train/eval split, so the benchmark script will use the same shuffle seed but a disjoint slice, e.g. rows `200..399` after shuffle.
- This avoids leakage from the tiny training subset while keeping downloads small.
- The benchmark set will include real `sequence` strings and real binary `solubility` labels.

Optionally include a small smoke-test scenario:
- A few synthetic protein-like strings only to confirm inference does not crash.
- These will not be used for accuracy/F1 claims because their labels would not be scientifically meaningful.

## Metrics To Report

The script will print a compact console summary:
- Number of benchmark examples.
- Label balance.
- Accuracy.
- Balanced accuracy.
- Precision, recall, and F1 for label `1`.
- Confusion matrix: true negatives, false positives, false negatives, true positives.
- Average confidence for predicted class.
- Runtime and examples per second.

These are implementable with `numpy`, so no new dependency like `scikit-learn` is needed.

## Output Files

Create a `benchmark_results/` directory when the benchmark runs.

Each run writes:
- `benchmark_results/baseline_metrics.json` for base model mode.
- `benchmark_results/adapter_metrics.json` for LoRA adapter mode.
- `benchmark_results/baseline_predictions.csv` and `benchmark_results/adapter_predictions.csv` with per-example labels, predictions, probabilities, sequence length, and truncated sequence preview.

If both metrics files exist, the script will also print a before/after delta summary, e.g. accuracy improvement and F1 improvement.

## CLI Design

The benchmark script will support:

```bash
python benchmark_esm2_lora.py --mode baseline
python benchmark_esm2_lora.py --mode adapter --adapter-dir ./lora-esm2-adapter
```

Suggested workflow:

```bash
# Before training
python benchmark_esm2_lora.py --mode baseline

# Train the adapter
python peft_esm2_lora_finetune.py

# After training
python benchmark_esm2_lora.py --mode adapter --adapter-dir ./lora-esm2-adapter
```

Useful optional flags:
- `--benchmark-size 200`
- `--benchmark-offset 200`
- `--max-seq-length 256`
- `--batch-size 2`

## Implementation Details

The new script will reuse the same constants and assumptions as the training script:
- `MODEL_NAME = "facebook/esm2_t30_150M_UR50D"`
- `DATASET_NAME = "dmedinaortiz92/protein_solubility_class"`
- `SEED = 42`
- `MAX_SEQ_LENGTH = 256`

Model loading:
- Baseline mode: `AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)`.
- Adapter mode: load the same base model, then `PeftModel.from_pretrained(base_model, adapter_dir)`.

Dataset loading:
- `load_dataset(DATASET_NAME, split="train")`
- `.shuffle(seed=42)`
- `.select(range(offset, offset + benchmark_size))`
- rename/use `sequence` and `solubility` as benchmark inputs/labels.

Evaluation loop:
- Use `torch.no_grad()` and `model.eval()`.
- Tokenize in small batches with padding/truncation.
- Move tensors to `mps` if available, otherwise CPU.
- Collect logits, probabilities, predictions, labels, and timing.

## Dependency Impact

No new Python packages are required beyond the existing [`requirements.txt`](/Users/marcinszychowski/PEFT_experiment1/requirements.txt): `torch`, `transformers`, `peft`, `datasets`, `accelerate`, and `numpy` are enough.

## Files To Change

- Add [`benchmark_esm2_lora.py`](/Users/marcinszychowski/PEFT_experiment1/benchmark_esm2_lora.py).
- Do not change the existing plan file.
- No dependency changes expected.

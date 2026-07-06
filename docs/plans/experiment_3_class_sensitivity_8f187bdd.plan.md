---
name: Experiment 3 Class Sensitivity
overview: "Plan Experiment #3 to improve class-1 sensitivity by adding weighted cross-entropy, increasing the training subset to 2000, and making threshold selection more precise in benchmarking."
todos:
  - id: weighted-trainer
    content: Add weighted CrossEntropyLoss via custom Trainer and configurable class-1 multiplier
    status: completed
  - id: increase-2000
    content: "Increase training subset to 2000 while keeping Experiment #2 optimizer settings"
    status: completed
  - id: fine-threshold-sweep
    content: Add fine-grained threshold sweep CLI options and metrics to benchmark script
    status: completed
  - id: docs-exp3
    content: "Update documentation and copy Experiment #3 plan into docs/plans"
    status: in_progress
  - id: verify-exp3
    content: "Run syntax/lint checks before asking whether to run the heavy Experiment #3 cycle"
    status: pending
isProject: false
---

# Experiment #3: Unlock Class-1 Sensitivity

## Goal

Improve label-1 recall/F1 for soluble proteins without losing the balanced-accuracy gains from Experiment #2.

Experiment #2 proved the stabilized optimizer works, but the adapter still predicts label `1` too conservatively on the held-out benchmark:

- Class-1 probability range was narrow: `0.3691..0.5584`.
- At threshold/argmax behavior, only `55/300` examples were predicted as label `1`.
- Recall label 1 was only `0.2692`.

Experiment #3 should push the model to learn label-1 evidence more aggressively and make the benchmark threshold diagnostics fine-grained enough to expose useful operating points.

## Key Design Choices

### 1. Add Class-Weighted Loss

Update [`/Users/marcinszychowski/PEFT_experiment1/peft_esm2_lora_finetune.py`](/Users/marcinszychowski/PEFT_experiment1/peft_esm2_lora_finetune.py) to use a custom `Trainer` subclass with weighted `CrossEntropyLoss`.

Implementation approach:

- Compute class counts from `tokenized_dataset["train"]["labels"]`.
- Compute balanced weights directly with `numpy`/`torch`, avoiding a new `scikit-learn` dependency:

```python
weight_for_class = total_examples / (num_classes * class_count)
```

- Add a configurable `CLASS_1_WEIGHT_MULTIPLIER`, default `1.25`, so we can deliberately penalize false negatives more strongly than plain balanced weighting would. Since the data is only mildly imbalanced, pure balanced weights would barely move the loss.
- Move the weight tensor to the same device as the logits inside `compute_loss`, so it works on `mps` or `cpu`.
- Override `compute_loss(...)` compatibly with the installed Transformers version.

Why not add `sklearn`:

- The current project intentionally has a small dependency set.
- The class-weight formula is simple enough to implement directly.

### 2. Increase Training Data To 2000

Update training constants in [`/Users/marcinszychowski/PEFT_experiment1/peft_esm2_lora_finetune.py`](/Users/marcinszychowski/PEFT_experiment1/peft_esm2_lora_finetune.py):

- Change `TOY_SUBSET_SIZE = 1000` to `TOY_SUBSET_SIZE = 2000`.
- Keep the successful Experiment #2 optimizer settings:
  - `LEARNING_RATE = 5e-5`
  - `WEIGHT_DECAY = 0.01`
  - `WARMUP_RATIO = 0.1`
  - `LORA_DROPOUT = 0.1`
  - `LORA_R = 8`

Expected split:

- About `1600` training examples.
- About `400` eval examples.

### 3. Fine-Grained Threshold Sweep

Update [`/Users/marcinszychowski/PEFT_experiment1/benchmark_esm2_lora.py`](/Users/marcinszychowski/PEFT_experiment1/benchmark_esm2_lora.py):

- Keep `softmax(logits)`, because this is a two-logit `CrossEntropyLoss` classifier.
- Replace or supplement the current coarse threshold sweep (`0.1, 0.2, ...`) with finer thresholds around the observed probability band:
  - default min: `0.35`
  - default max: `0.60`
  - default step: `0.01`
- Add CLI options:
  - `--threshold-min 0.35`
  - `--threshold-max 0.60`
  - `--threshold-step 0.01`
- Continue saving best threshold by F1 and best threshold by balanced accuracy in the metrics JSON.
- Print the best threshold summary in the terminal output.

This gives us an immediate way to evaluate whether the current and next adapters are useful under a different decision threshold, even when the default `0.5` threshold is too strict.

### 4. Benchmark On Non-Overlapping Slice

For Experiment #3, use benchmark offset `2000`, because training will use shuffled rows `0..1999`.

Recommended benchmark size:

- `400` examples by default.
- This matches the expected eval split size and gives a more stable held-out estimate than 300.

Use a separate result directory:

- [`/Users/marcinszychowski/PEFT_experiment1/benchmark_results/experiment_3`](/Users/marcinszychowski/PEFT_experiment1/benchmark_results/experiment_3)

## Execution Workflow

After implementation, run:

```bash
cd /Users/marcinszychowski/PEFT_experiment1
source PEFT/bin/activate

# Optional immediate diagnostic on the current Experiment #2 adapter
python benchmark_esm2_lora.py \
  --mode adapter \
  --adapter-dir ./lora-esm2-adapter \
  --benchmark-offset 1000 \
  --benchmark-size 300 \
  --threshold-min 0.35 \
  --threshold-max 0.60 \
  --threshold-step 0.01 \
  --results-dir benchmark_results/experiment_3/current_adapter_threshold_check

# Experiment #3 baseline on a non-overlapping slice
python benchmark_esm2_lora.py \
  --mode baseline \
  --benchmark-offset 2000 \
  --benchmark-size 400 \
  --threshold-min 0.35 \
  --threshold-max 0.60 \
  --threshold-step 0.01 \
  --results-dir benchmark_results/experiment_3

# Train Experiment #3 adapter
python peft_esm2_lora_finetune.py

# Experiment #3 adapter benchmark
python benchmark_esm2_lora.py \
  --mode adapter \
  --adapter-dir ./lora-esm2-adapter \
  --benchmark-offset 2000 \
  --benchmark-size 400 \
  --threshold-min 0.35 \
  --threshold-max 0.60 \
  --threshold-step 0.01 \
  --results-dir benchmark_results/experiment_3
```

## Documentation Updates

Update [`/Users/marcinszychowski/PEFT_experiment1/docs/experiment-history.md`](/Users/marcinszychowski/PEFT_experiment1/docs/experiment-history.md):

- Add `Experiment #3: Class-Weighted 2000-Example Run` after Experiment #2 once run results are available.
- Record class balance, weighted-loss settings, training metrics, threshold sweep summaries, and benchmark deltas.

Update [`/Users/marcinszychowski/PEFT_experiment1/docs/runbook.md`](/Users/marcinszychowski/PEFT_experiment1/docs/runbook.md):

- Add Experiment #3 commands and explain threshold sweep arguments.

Update [`/Users/marcinszychowski/PEFT_experiment1/docs/programs.md`](/Users/marcinszychowski/PEFT_experiment1/docs/programs.md):

- Mention weighted loss and fine-grained threshold sweep.

Copy this plan into [`/Users/marcinszychowski/PEFT_experiment1/docs/plans`](/Users/marcinszychowski/PEFT_experiment1/docs/plans) after implementation so it is GitHub-visible.

## Success Criteria

Experiment #3 is successful if, on the non-overlapping benchmark slice:

- Balanced accuracy improves over Experiment #3 baseline.
- Label-1 recall improves over Experiment #2 adapter benchmark (`0.2692`).
- Label-1 F1 improves at either the default threshold or the best F1 threshold.
- The fine threshold sweep identifies a usable operating point, ideally around `0.40..0.50`, with better recall without destroying precision.

## Risks And Checks

- Weighted loss may overcorrect and cause too many false positives. The threshold sweep and confusion matrix will reveal this.
- Training runtime will increase roughly from ~22 minutes to perhaps ~40-50 minutes on the same Mac, because the train split doubles from 800 to about 1600 examples.
- If recall still remains low, the next change should be class-1 multiplier tuning (`1.5`, `2.0`) or a model/head diagnostic, not simply increasing the data again.

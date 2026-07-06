---
name: Experiment 5 Scale And Weight Sweep
overview: Scale training to a 5000-example subset, tune the class-1 weight multiplier across a small set of values, and validate the resulting adapters with the same multi-slice threshold protocol while avoiding overlap with the larger training slice.
todos:
  - id: parameterize-training
    content: "Add argparse support to peft_esm2_lora_finetune.py for --subset-size and --class-1-weight, plus unique output/adapter directories for Experiment #5 runs"
    status: completed
  - id: run-exp5-baseline
    content: "Train Experiment #5 continuity baseline with subset size 5000 and class-1 weight multiplier 1.25 into unique experiment_5 output directories"
    status: completed
  - id: validate-exp5-baseline
    content: Run multi-slice validation for the 1.25 adapter using unseen offsets 6000 6400 6800 7200 and save JSON telemetry under benchmark_results/experiment_5
    status: completed
  - id: run-exp5-sweep
    content: If runtime and memory are acceptable, train additional adapters for multipliers 1.0, 1.5, and 2.0 using unique output and adapter directories
    status: cancelled
  - id: validate-exp5-sweep
    content: Validate each additional adapter with the same multi-slice protocol and save per-multiplier telemetry
    status: cancelled
  - id: summarize-exp5
    content: Create or manually compile a comparison summary across multipliers for F1 at threshold 0.42 and balanced accuracy at threshold 0.50
    status: completed
  - id: document-exp5
    content: Update docs/programs.md, docs/runbook.md, docs/experiment-history.md, and copy the approved plan into docs/plans
    status: completed
isProject: false
---

# Experiment #5: 5000-Example Scale-Up And Class-Weight Sweep

## Goal
Use Experiment #4's conclusion as the starting point:

- `0.42` is stable as a class-1 F1/recall threshold.
- `0.50` is stronger for balanced accuracy.
- The next question is whether more training data plus class-weight tuning can improve the model enough to reduce the trade-off.

## Key Constraint
Experiment #5 should not reuse Experiment #4 validation offsets. If `TOY_SUBSET_SIZE` becomes `5000`, training uses shuffled rows `0..4999`, so offsets `2400 2800 3200 3600` would leak training examples into validation.

Use post-training offsets comfortably after the new training range:

```bash
--offsets 6000 6400 6800 7200
```

This preserves the Experiment #4 multi-slice protocol while keeping evaluation unseen. Starting at `6000` gives a buffer after training rows `0..4999`, which makes the no-leakage guarantee easier to reason about.

## Implementation Approach

### 1. Parameterize training instead of editing constants repeatedly
Update [`peft_esm2_lora_finetune.py`](peft_esm2_lora_finetune.py) so Experiment #5 can run multiple variants safely:

- Add CLI arguments:
  - `--subset-size`, defaulting to current `TOY_SUBSET_SIZE` (`2000`) for backwards compatibility.
  - `--class-1-weight`, defaulting to current `CLASS_1_WEIGHT_MULTIPLIER` (`1.25`).
  - `--output-dir`, defaulting to current `./esm2-lora-training-output` unless an experiment-specific path is provided.
  - `--adapter-save-dir`, defaulting to current `./lora-esm2-adapter` unless an experiment-specific path is provided.
- Thread these values into:
  - dataset selection in `load_toy_dataset()`.
  - class-weight calculation in `compute_class_weights()`.
  - `TrainingArguments(output_dir=...)`.
  - final adapter save path.
- Ensure the existing `train_test_split(test_size=0.2, seed=SEED)` remains dynamic, so `--subset-size 5000` produces roughly `4000` train / `1000` eval examples.
- Keep the Experiment #2/#3 safeguards unchanged:
  - `LEARNING_RATE = 5e-5`
  - `WEIGHT_DECAY = 0.01`
  - `WARMUP_RATIO = 0.1`
  - `LORA_R = 8`
  - `LORA_DROPOUT = 0.1`
- Keep existing MPS fallback and cache-management behavior intact, because a 5000-example run will put more pressure on memory.

This avoids overwriting Experiment #3 unless explicitly requested.

### 2. Run a staged 5000-example sweep
Experiment #3 training took about `2014` seconds for `2000` examples. A `5000`-example run may take roughly 2.5x longer, and a full four-run sweep may take several hours. The plan should therefore be staged:

1. First run `subset_size=5000`, `class_1_weight=1.25` as the continuity baseline from Experiment #3.
2. If runtime and memory are acceptable, run the full sweep:
   - `1.0`: no extra positive-class push beyond balanced weights.
   - `1.25`: current Experiment #3 setting.
   - `1.5`: stronger recall bias.
   - `2.0`: aggressive recall bias, likely more false positives.

Each adapter should write to a unique directory, for example:

```text
lora-esm2-adapter-exp5-w1_00
lora-esm2-adapter-exp5-w1_25
lora-esm2-adapter-exp5-w1_50
lora-esm2-adapter-exp5-w2_00
```

Training outputs should also be separated:

```text
esm2-lora-training-output/experiment_5/w1_00
esm2-lora-training-output/experiment_5/w1_25
esm2-lora-training-output/experiment_5/w1_50
esm2-lora-training-output/experiment_5/w2_00
```

Exact continuity-baseline command:

```bash
python peft_esm2_lora_finetune.py \
  --subset-size 5000 \
  --class-1-weight 1.25 \
  --output-dir ./esm2-lora-training-output/experiment_5/w1_25 \
  --adapter-save-dir ./lora-esm2-adapter-exp5-w1_25
```

Sweep commands, if runtime and memory are acceptable:

```bash
python peft_esm2_lora_finetune.py --subset-size 5000 --class-1-weight 1.0 --output-dir ./esm2-lora-training-output/experiment_5/w1_00 --adapter-save-dir ./lora-esm2-adapter-exp5-w1_00
python peft_esm2_lora_finetune.py --subset-size 5000 --class-1-weight 1.5 --output-dir ./esm2-lora-training-output/experiment_5/w1_50 --adapter-save-dir ./lora-esm2-adapter-exp5-w1_50
python peft_esm2_lora_finetune.py --subset-size 5000 --class-1-weight 2.0 --output-dir ./esm2-lora-training-output/experiment_5/w2_00 --adapter-save-dir ./lora-esm2-adapter-exp5-w2_00
```

### 3. Validate every adapter with the Experiment #4 protocol
Use [`validate_threshold_multi_slice.py`](validate_threshold_multi_slice.py) unchanged unless small output ergonomics are useful.

For each adapter, run:

```bash
python validate_threshold_multi_slice.py \
  --offsets 6000 6400 6800 7200 \
  --benchmark-size 400 \
  --adapter-dir ./lora-esm2-adapter-exp5-w1_25 \
  --results-path ./benchmark_results/experiment_5/w1_25_multi_slice.json
```

Repeat for `w1_00`, `w1_50`, and `w2_00`.

### 4. Add a small comparison summary
Add either:

- a lightweight `summarize_experiment_5.py` script that reads all `benchmark_results/experiment_5/*_multi_slice.json` files and prints a comparison, or
- a concise manual summary in docs after the runs.

Recommended implementation: add the small summary script if all four runs are completed, because it reduces copy/paste mistakes and gives a repeatable comparison artifact.

Compare each multiplier on:

- mean `f1_label_1` at threshold `0.42`.
- mean `balanced_accuracy` at threshold `0.50`.
- mean recall and precision for class `1` at both thresholds.
- standard deviation across slices.

### 5. Training-log checks for plateauing
During the 5000-example run, watch the Trainer logs for:

- `loss`: should generally trend downward after warmup, even if noisy.
- `eval_loss`: should not steadily rise while training loss falls; that pattern would suggest overfitting.
- `eval_balanced_accuracy`: should improve above the Experiment #3 neighborhood rather than stay flat.
- `eval_f1_label_1` and `eval_recall_label_1`: should not collapse as training progresses.
- `grad_norm`: occasional movement is normal, but repeated large spikes may indicate unstable optimization.
- Runtime and memory symptoms: if MPS errors or severe slowdown appear, stop after the `1.25` baseline and document runtime limits before running the full sweep.

### 6. Document operating thresholds explicitly
Update [`docs/experiment-history.md`](docs/experiment-history.md), [`docs/programs.md`](docs/programs.md), and [`docs/runbook.md`](docs/runbook.md):

- Record Experiment #5 setup: `TOY_SUBSET_SIZE=5000`, tested multipliers, output directories, and validation offsets.
- Preserve the two operating thresholds:
  - `0.42` for class-1 F1/recall.
  - `0.50` for stronger balanced accuracy.
- If a multiplier changes that recommendation, document the change with the multi-slice evidence.

## Success Criteria
Experiment #5 is successful if it answers these questions clearly:

- Does `5000` examples improve average F1 or balanced accuracy versus Experiment #4?
- Which `CLASS_1_WEIGHT_MULTIPLIER` gives the best class-1 F1 at `0.42`?
- Which multiplier gives the best balanced accuracy at `0.50`?
- Does the threshold recommendation remain stable across unseen slices after scaling training data?

## Flow
```mermaid
flowchart TD
    Start["Experiment #5"] --> ParamTrain["Parameterize training script"]
    ParamTrain --> Run125["Train 5000 examples, weight 1.25"]
    Run125 --> RuntimeGate["Runtime and memory acceptable?"]
    RuntimeGate -->|"Yes"| Sweep["Train weights 1.0, 1.5, 2.0"]
    RuntimeGate -->|"No"| Validate125["Validate only weight 1.25"]
    Sweep --> ValidateAll["Validate all adapters on offsets 6000, 6400, 6800, 7200"]
    Validate125 --> Summarize["Summarize metrics"]
    ValidateAll --> Summarize
    Summarize --> Docs["Document thresholds and recommendation"]
```

# Runbook

This guide explains how to run the ESM-2 LoRA training and benchmarking workflow locally on your Mac.

## Recommended File Format

Documentation is written in Markdown (`.md`) because it is easy to read in Cursor, GitHub, and any terminal editor. It is also easy to diff in Git.

## Environment Setup

From the repository root:

```bash
cd /Users/marcinszychowski/PEFT_experiment1
```

If the `PEFT` virtual environment already exists, activate it:

```bash
source PEFT/bin/activate
```

If it does not exist, create it and install dependencies:

```bash
python3 -m venv PEFT
source PEFT/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your prompt shows both `(PEFT)` and `(base)`, Conda base is also active. That is usually okay, but for a cleaner shell you can run:

```bash
conda deactivate
source PEFT/bin/activate
```

## Full Benchmark And Training Workflow

Run all commands from the repository root with the `PEFT` virtual environment activated.

### 1. Pre-training baseline benchmark

```bash
python benchmark_esm2_lora.py \
  --mode baseline \
  --benchmark-offset 2000 \
  --benchmark-size 400 \
  --threshold-min 0.35 \
  --threshold-max 0.60 \
  --threshold-step 0.01 \
  --results-dir benchmark_results/experiment_3
```

This evaluates the base `facebook/esm2_t30_150M_UR50D` sequence classifier before LoRA training.

Outputs:

- [`../benchmark_results/baseline_metrics.json`](../benchmark_results/baseline_metrics.json)
- [`../benchmark_results/baseline_predictions.csv`](../benchmark_results/baseline_predictions.csv)

### 2. Train the LoRA adapter

```bash
python peft_esm2_lora_finetune.py
```

This trains LoRA adapters on a 2000-example shuffled subset of the protein solubility dataset. It keeps the stabilized optimizer settings from Experiment #2 and adds weighted cross-entropy with a class-1 multiplier to improve soluble-protein recall.

Outputs:

- [`../lora-esm2-adapter/`](../lora-esm2-adapter/) - final adapter and tokenizer files
- [`../esm2-lora-training-output/`](../esm2-lora-training-output/) - Trainer checkpoints and state

For Experiment #5, run the 5000-example continuity baseline without overwriting the Experiment #3 adapter:

```bash
python peft_esm2_lora_finetune.py \
  --subset-size 5000 \
  --class-1-weight 1.25 \
  --output-dir ./esm2-lora-training-output/experiment_5/w1_25 \
  --adapter-save-dir ./lora-esm2-adapter-exp5-w1_25
```

If runtime and memory are acceptable, run the additional class-1 weight sweep:

```bash
python peft_esm2_lora_finetune.py --subset-size 5000 --class-1-weight 1.0 --output-dir ./esm2-lora-training-output/experiment_5/w1_00 --adapter-save-dir ./lora-esm2-adapter-exp5-w1_00
python peft_esm2_lora_finetune.py --subset-size 5000 --class-1-weight 1.5 --output-dir ./esm2-lora-training-output/experiment_5/w1_50 --adapter-save-dir ./lora-esm2-adapter-exp5-w1_50
python peft_esm2_lora_finetune.py --subset-size 5000 --class-1-weight 2.0 --output-dir ./esm2-lora-training-output/experiment_5/w2_00 --adapter-save-dir ./lora-esm2-adapter-exp5-w2_00
```

During the 5000-example run, watch the logs for:

- `loss` trending down after warmup, even if individual steps are noisy.
- `eval_loss` not steadily rising while training loss falls.
- `eval_balanced_accuracy` not staying flat near the previous experiment's level.
- `eval_f1_label_1` and `eval_recall_label_1` not collapsing during later epochs.
- `grad_norm` not repeatedly spiking to unusually large values.
- MPS memory errors or severe slowdown; if these appear, stop after the `1.25` baseline and document the runtime limit.

### 3. Post-training adapter benchmark

```bash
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

This evaluates the trained LoRA adapter on the same held-out benchmark slice used by the baseline run.

Outputs:

- [`../benchmark_results/adapter_metrics.json`](../benchmark_results/adapter_metrics.json)
- [`../benchmark_results/adapter_predictions.csv`](../benchmark_results/adapter_predictions.csv)

If both baseline and adapter metrics exist, the script prints a before/after delta summary.

### 4. Multi-slice threshold validation

```bash
python validate_threshold_multi_slice.py \
  --offsets 2400 2800 3200 3600 \
  --benchmark-size 400 \
  --adapter-dir ./lora-esm2-adapter
```

This evaluates the Experiment #3 adapter on multiple unseen shuffled slices and compares the default `0.50` class-1 threshold with the Experiment #3 F1-optimized `0.42` threshold.

Output:

- [`../benchmark_results/experiment_4_multi_slice.json`](../benchmark_results/experiment_4_multi_slice.json)

For Experiment #5, validate the 5000-example adapter on offsets after the `0..4999` training range:

```bash
python validate_threshold_multi_slice.py \
  --offsets 6000 6400 6800 7200 \
  --benchmark-size 400 \
  --adapter-dir ./lora-esm2-adapter-exp5-w1_25 \
  --results-path ./benchmark_results/experiment_5/w1_25_multi_slice.json
```

If the full multiplier sweep was run, repeat the same command with each adapter directory and results path:

```bash
python validate_threshold_multi_slice.py --offsets 6000 6400 6800 7200 --benchmark-size 400 --adapter-dir ./lora-esm2-adapter-exp5-w1_00 --results-path ./benchmark_results/experiment_5/w1_00_multi_slice.json
python validate_threshold_multi_slice.py --offsets 6000 6400 6800 7200 --benchmark-size 400 --adapter-dir ./lora-esm2-adapter-exp5-w1_50 --results-path ./benchmark_results/experiment_5/w1_50_multi_slice.json
python validate_threshold_multi_slice.py --offsets 6000 6400 6800 7200 --benchmark-size 400 --adapter-dir ./lora-esm2-adapter-exp5-w2_00 --results-path ./benchmark_results/experiment_5/w2_00_multi_slice.json
```

Summarize completed Experiment #5 validation files:

```bash
python summarize_experiment_5.py --results-dir ./benchmark_results/experiment_5
```

## Useful Benchmark Options

Use a smaller benchmark if you want faster feedback:

```bash
python benchmark_esm2_lora.py --mode baseline --benchmark-size 50
python benchmark_esm2_lora.py --mode adapter --adapter-dir ./lora-esm2-adapter --benchmark-size 50
```

Use a different held-out slice:

```bash
python benchmark_esm2_lora.py --mode baseline --benchmark-offset 2400 --benchmark-size 400
python benchmark_esm2_lora.py --mode adapter --adapter-dir ./lora-esm2-adapter --benchmark-offset 2400 --benchmark-size 400
```

The default offset is now `2000` because the training script uses shuffled rows `0..1999` by default. Keep benchmark offsets outside the training range to avoid leakage.

For threshold diagnostics, the benchmark defaults to a fine sweep from `0.35` to `0.60` in `0.01` increments. You can override that range:

```bash
python benchmark_esm2_lora.py \
  --mode adapter \
  --adapter-dir ./lora-esm2-adapter \
  --threshold-min 0.40 \
  --threshold-max 0.55 \
  --threshold-step 0.005
```

## How To Interpret Metrics

The most important metrics are:

- `accuracy`: overall fraction of correct predictions.
- `balanced_accuracy`: average of class-0 recall and class-1 recall; useful when labels are imbalanced.
- `precision_label_1`: when the model predicts label `1`, how often it is right.
- `recall_label_1`: of all true label-1 examples, how many the model finds.
- `f1_label_1`: harmonic mean of precision and recall for label `1`.
- `probability_diagnostics`: distribution of softmax probability for label `1`, useful for spotting calibration issues.
- `threshold_sweep`: metrics at multiple label-1 probability thresholds, useful when default argmax is too conservative or too aggressive.
- confusion matrix:
  - `TN`: true label `0`, predicted `0`
  - `FP`: true label `0`, predicted `1`
  - `FN`: true label `1`, predicted `0`
  - `TP`: true label `1`, predicted `1`

In the first completed run, accuracy improved after training, but label-1 recall dropped sharply. The exact class balance was not severely skewed: `111/89` in the selected 200-example subset, `90/70` in train, and `21/19` in eval. Experiment #3 uses 2000 examples, weighted cross-entropy, and fine threshold sweeps to target class-1 sensitivity.

## Common Issues

### `ModuleNotFoundError: No module named 'numpy'`

Install dependencies into the same Python environment that runs the script:

```bash
source PEFT/bin/activate
python -m pip install -r requirements.txt
```

### Hugging Face unauthenticated warning

You may see:

```text
Warning: You are sending unauthenticated requests to the HF Hub.
```

The scripts can still run. Authentication may improve rate limits and download reliability.

### MPS warnings

You may see:

```text
'pin_memory' argument is set as true but not supported on MPS now
```

This is harmless for this experiment.

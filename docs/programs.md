# Program Overview

This project contains four Python programs for a local PEFT/LoRA experiment on the ESM-2 protein language model.

## `peft_esm2_lora_finetune.py`

[`../peft_esm2_lora_finetune.py`](../peft_esm2_lora_finetune.py) fine-tunes `facebook/esm2_t30_150M_UR50D` for binary protein sequence classification.

What it does:

- Enables Apple Silicon MPS fallback with `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Loads `dmedinaortiz92/protein_solubility_class` from Hugging Face Hub.
- Shuffles the dataset with seed `42`, takes a local subset, and splits it into train/eval.
- Accepts CLI options for larger experiments:
  - `--subset-size`, default `2000`.
  - `--class-1-weight`, default `1.25`.
  - `--output-dir`, default [`../esm2-lora-training-output/`](../esm2-lora-training-output/).
  - `--adapter-save-dir`, default [`../lora-esm2-adapter/`](../lora-esm2-adapter/).
- Falls back to a tiny synthetic amino-acid dataset if the Hub dataset cannot be loaded.
- Loads `facebook/esm2_t30_150M_UR50D` as a sequence classifier with two labels.
- Injects LoRA adapters with `peft`, targeting ESM attention `query` and `value` modules.
- Freezes the base model and trains only about `0.69%` of parameters.
- Uses small Mac-friendly training settings:
  - batch size `2`
  - gradient accumulation `4`
  - `3` epochs
  - learning rate `5e-5`
  - warmup ratio `0.1`
  - weight decay `0.01`
  - no fp16/bf16
- Selects the best checkpoint by `balanced_accuracy` rather than raw accuracy.
- Prints class balance for the selected subset, train split, and eval split.
- Uses weighted cross-entropy with a configurable class-1 multiplier to improve soluble-protein sensitivity.
- Saves adapter weights and tokenizer files to [`../lora-esm2-adapter/`](../lora-esm2-adapter/).
- Writes Trainer checkpoints to [`../esm2-lora-training-output/`](../esm2-lora-training-output/).
- Clears the MPS cache at safe boundaries when Apple Silicon MPS is available.

Important implementation note:

- The installed Transformers version uses `Trainer(..., processing_class=tokenizer)` instead of the older `Trainer(..., tokenizer=tokenizer)`. The script detects the installed API and passes the correct argument.

## `benchmark_esm2_lora.py`

[`../benchmark_esm2_lora.py`](../benchmark_esm2_lora.py) benchmarks the model before and after LoRA training.

What it does:

- Evaluates the same deterministic held-out dataset slice in both modes.
- Uses the real solubility dataset `dmedinaortiz92/protein_solubility_class`.
- Shuffles with the same seed `42`, then defaults to rows `2000..2399` after shuffle.
- Avoids overlap with the training script's default rows `0..1999`.
- Supports two modes:
  - `baseline`: base `facebook/esm2_t30_150M_UR50D` sequence classifier with a newly initialized classification head.
  - `adapter`: base model plus the trained LoRA adapter from [`../lora-esm2-adapter/`](../lora-esm2-adapter/).
- Reports:
  - accuracy
  - balanced accuracy
  - precision, recall, and F1 for label `1`
  - confusion matrix
  - average predicted confidence
  - class-1 probability distribution diagnostics
  - fine-grained threshold-sweep diagnostics for label `1`
  - runtime and examples per second
- Writes machine-readable outputs to [`../benchmark_results/`](../benchmark_results/):
  - `baseline_metrics.json`
  - `adapter_metrics.json`
  - `baseline_predictions.csv`
  - `adapter_predictions.csv`

## `validate_threshold_multi_slice.py`

[`../validate_threshold_multi_slice.py`](../validate_threshold_multi_slice.py) validates whether the Experiment #3 threshold finding is stable across multiple unseen dataset slices.

What it does:

- Reuses the benchmark script's existing model-loading, dataset-slicing, inference, and metric helpers.
- Loads the trained LoRA adapter from [`../lora-esm2-adapter/`](../lora-esm2-adapter/) and keeps it in `model.eval()` mode.
- Evaluates deterministic shuffled holdout slices such as rows `2400..2799`, `2800..3199`, `3200..3599`, and `3600..3999`.
- Scores each slice at two class-1 probability thresholds:
  - `0.50`, the standard argmax-equivalent threshold.
  - `0.42`, the Experiment #3 F1-optimized threshold.
- Reports per-slice accuracy, balanced accuracy, and class-1 F1 for both thresholds.
- Aggregates mean, standard deviation, min, and max for balanced accuracy and class-1 F1 across slices.
- Calls `torch.mps.empty_cache()` between slices when running on Apple Silicon MPS.
- Writes detailed telemetry to [`../benchmark_results/experiment_4_multi_slice.json`](../benchmark_results/experiment_4_multi_slice.json).

## `summarize_experiment_5.py`

[`../summarize_experiment_5.py`](../summarize_experiment_5.py) summarizes Experiment #5 multi-slice validation JSON files.

What it does:

- Reads files matching `benchmark_results/experiment_5/*_multi_slice.json`.
- Prints one comparison row per adapter/multiplier.
- Focuses on the two operating goals established in Experiment #4:
  - class-1 F1 at threshold `0.42`.
  - balanced accuracy at threshold `0.50`.
- Works with partial results, so it can summarize the initial `1.25` baseline before the full multiplier sweep is complete.

## Plans

The implementation plans have been moved into [`plans/`](plans/) so they are visible in normal repository/GitHub views:

- [`plans/peft_lora_esm2_script_6f305a0c.plan.md`](plans/peft_lora_esm2_script_6f305a0c.plan.md)
- [`plans/esm2_benchmarking_dbd37b8d.plan.md`](plans/esm2_benchmarking_dbd37b8d.plan.md)
- [`plans/stabilize_esm2_lora_f33289eb.plan.md`](plans/stabilize_esm2_lora_f33289eb.plan.md)
- [`plans/experiment_3_class_sensitivity_8f187bdd.plan.md`](plans/experiment_3_class_sensitivity_8f187bdd.plan.md)
- [`plans/experiment_4_multi-slice_validation_2994c4f2.plan.md`](plans/experiment_4_multi-slice_validation_2994c4f2.plan.md)
- [`plans/experiment_5_scale_and_weight_sweep_02a5f524.plan.md`](plans/experiment_5_scale_and_weight_sweep_02a5f524.plan.md)

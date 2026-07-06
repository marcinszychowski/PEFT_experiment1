---
name: Stabilize ESM2 LoRA
overview: Improve the next ESM-2 LoRA run by making training less prone to overfitting/collapse and making benchmark diagnostics richer, while keeping the project lightweight and Mac-friendly.
todos:
  - id: train-stability
    content: Update fine-tuning script with larger subset, lower LR, warmup, weight decay, stronger dropout, richer metrics, and class-balance logging
    status: completed
  - id: benchmark-diagnostics
    content: Update benchmark script with probability diagnostics and threshold sweep while keeping softmax probabilities
    status: completed
  - id: docs-update
    content: Update docs with class-balance finding, remediation rationale, and rerun workflow
    status: in_progress
  - id: verify-only
    content: Run syntax/lint checks only before asking whether to run the heavier training and benchmark cycle
    status: pending
isProject: false
---

# Stabilize ESM2 LoRA Fine-Tuning

## Findings

I verified the deterministic dataset slices used by the current scripts:

- Training subset rows `0..199` after shuffle: `class 0 = 111`, `class 1 = 89`.
- Actual train split: `class 0 = 90`, `class 1 = 70`.
- Training eval split: `class 0 = 21`, `class 1 = 19`.
- Benchmark slice rows `200..399`: `class 0 = 109`, `class 1 = 91`.

So the failure is not caused by extreme class imbalance. The stronger signals are:

- The dataset is extremely small for ESM-2 150M (`160` train examples after split).
- Learning rate `5e-4` is probably too high for this adapter setup.
- LoRA dropout `0.05` is light for such a small subset.
- The benchmark showed post-training class collapse toward label `0`: `TN=108`, `FP=1`, `FN=84`, `TP=7`.

The Hugging Face dataset itself has `153,545` rows; the `200`-example size was a deliberate smoke-test limit, not a dataset limitation. The next run should increase the subset to `1000` examples first. That produces roughly `800` train / `200` eval examples, which is much healthier while still likely manageable on the older Mac. Larger sizes like `2000` or `5000` should be treated as follow-up experiments after confirming the `1000`-example configuration improves recall and balanced accuracy.

One correction to the suggested diagnostic: because this model is a two-logit `CrossEntropyLoss` classifier, benchmark probabilities should stay as `softmax(logits)`, not `sigmoid(logits)`. `sigmoid` would be appropriate for a single-logit binary classifier or multi-label setup.

## Code Changes

Update [`/Users/marcinszychowski/PEFT_experiment1/peft_esm2_lora_finetune.py`](/Users/marcinszychowski/PEFT_experiment1/peft_esm2_lora_finetune.py):

- Increase default data size from `TOY_SUBSET_SIZE = 200` to `1000` for the next real run. Do not jump straight to `5000+` until this configuration is benchmarked.
- Lower `LEARNING_RATE` from `5e-4` to `5e-5`.
- Increase `LORA_DROPOUT` from `0.05` to `0.1`.
- Keep `LORA_R = 8` for now because it is already modest; do not reduce rank until after testing the lower learning rate and larger data subset.
- Add `WEIGHT_DECAY = 0.01`.
- Add `WARMUP_RATIO = 0.1`.
- Change `metric_for_best_model` from `accuracy` to `balanced_accuracy`.
- Expand `compute_metrics(...)` to return `accuracy`, `balanced_accuracy`, precision/recall/F1 for label `1`, and confusion counts.
- Print class balance for the full selected subset, train split, and eval split before training.
- Use a custom weighted Trainer only if needed after verifying larger-data results. For this next run, avoid adding `scikit-learn`; if class weighting is added, compute weights directly from label counts with numpy/torch.

Update [`/Users/marcinszychowski/PEFT_experiment1/benchmark_esm2_lora.py`](/Users/marcinszychowski/PEFT_experiment1/benchmark_esm2_lora.py):

- Keep `softmax(logits)` probabilities.
- Add probability distribution diagnostics:
  - min/mean/max probability for label `1`
  - quantiles for probability label `1` (`p05`, `p25`, `p50`, `p75`, `p95`)
  - counts above thresholds `0.25`, `0.50`, `0.75`
- Add an optional threshold sweep for label `1` over thresholds like `0.1..0.9`, reporting best F1 and best balanced accuracy. This will show whether the trained model is useful but poorly calibrated at the default `0.5`/argmax decision threshold.
- Keep writing JSON and CSV outputs under [`/Users/marcinszychowski/PEFT_experiment1/benchmark_results`](/Users/marcinszychowski/PEFT_experiment1/benchmark_results).

Update docs:

- Update [`/Users/marcinszychowski/PEFT_experiment1/docs/experiment-history.md`](/Users/marcinszychowski/PEFT_experiment1/docs/experiment-history.md) with the class-balance finding.
- Update [`/Users/marcinszychowski/PEFT_experiment1/docs/runbook.md`](/Users/marcinszychowski/PEFT_experiment1/docs/runbook.md) with the new recommended rerun workflow.

## Next Run Workflow

After implementation, run:

```bash
cd /Users/marcinszychowski/PEFT_experiment1
source PEFT/bin/activate
python benchmark_esm2_lora.py --mode baseline --benchmark-offset 1000 --benchmark-size 300
python peft_esm2_lora_finetune.py
python benchmark_esm2_lora.py --mode adapter --adapter-dir ./lora-esm2-adapter --benchmark-offset 1000 --benchmark-size 300
```

Use benchmark offset `1000` because the new training subset will use shuffled rows `0..999`, so the benchmark must move beyond that range to avoid leakage.

If this run improves balanced accuracy and avoids label-1 recall collapse, the next planned size should be `2000`, then `5000` if runtime and memory remain acceptable. If `1000` still collapses, prioritize loss/threshold/classifier diagnostics before increasing the dataset further.

## Success Criteria

The next run should be considered healthier if:

- Eval balanced accuracy improves above `0.50` during training.
- Post-training benchmark balanced accuracy improves over baseline.
- Label-1 recall does not collapse near zero.
- Threshold sweep shows a usable threshold even if default argmax is not optimal.

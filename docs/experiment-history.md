# Experiment History

This document records completed benchmark-training-benchmark cycles for the local ESM-2 LoRA experiment.

## Repository Artifacts

Programs:

- [`../peft_esm2_lora_finetune.py`](../peft_esm2_lora_finetune.py)
- [`../benchmark_esm2_lora.py`](../benchmark_esm2_lora.py)
- [`../validate_threshold_multi_slice.py`](../validate_threshold_multi_slice.py)
- [`../summarize_experiment_5.py`](../summarize_experiment_5.py)

Environment and dependencies:

- [`../requirements.txt`](../requirements.txt)
- local virtualenv: `../PEFT/`

Generated model/training artifacts:

- [`../lora-esm2-adapter/`](../lora-esm2-adapter/)
- [`../esm2-lora-training-output/`](../esm2-lora-training-output/)

Benchmark artifacts:

- [`../benchmark_results/baseline_metrics.json`](../benchmark_results/baseline_metrics.json)
- [`../benchmark_results/baseline_predictions.csv`](../benchmark_results/baseline_predictions.csv)
- [`../benchmark_results/adapter_metrics.json`](../benchmark_results/adapter_metrics.json)
- [`../benchmark_results/adapter_predictions.csv`](../benchmark_results/adapter_predictions.csv)
- [`../benchmark_results/experiment_4_multi_slice.json`](../benchmark_results/experiment_4_multi_slice.json)

Plans:

- [`plans/peft_lora_esm2_script_6f305a0c.plan.md`](plans/peft_lora_esm2_script_6f305a0c.plan.md)
- [`plans/esm2_benchmarking_dbd37b8d.plan.md`](plans/esm2_benchmarking_dbd37b8d.plan.md)
- [`plans/experiment_4_multi-slice_validation_2994c4f2.plan.md`](plans/experiment_4_multi-slice_validation_2994c4f2.plan.md)
- [`plans/experiment_5_scale_and_weight_sweep_02a5f524.plan.md`](plans/experiment_5_scale_and_weight_sweep_02a5f524.plan.md)

## Experiment #1: 200-Example Smoke-Test Run

This first experiment intentionally used only `200` shuffled dataset rows. The goal was to prove that the local workflow worked end to end: dependency setup, dataset loading, ESM-2 loading, LoRA injection, training, adapter saving, and pre/post benchmarking.

### 1.1 Pre-training Baseline Benchmark

Command:

```bash
/Users/marcinszychowski/PEFT_experiment1/PEFT/bin/python \
  /Users/marcinszychowski/PEFT_experiment1/benchmark_esm2_lora.py \
  --mode baseline
```

Context:

- Device: `mps`
- Dataset: `dmedinaortiz92/protein_solubility_class`
- Benchmark slice: shuffled rows `200..399`
- Number of benchmark examples: `200`
- Label counts: `0 = 109`, `1 = 91`
- Model: `facebook/esm2_t30_150M_UR50D` as sequence classifier
- Classification head status: newly initialized, because ESM-2 base checkpoint is not a solubility classifier

Relevant console output:

```text
Using device: mps
Loading benchmark dataset: dmedinaortiz92/protein_solubility_class
Generating train split: 100%|██████████| 153545/153545 [...]
Loading tokenizer and model for mode: baseline
[transformers] EsmForSequenceClassification LOAD REPORT from: facebook/esm2_t30_150M_UR50D
MISSING: classifier.out_proj.weight, classifier.out_proj.bias, classifier.dense.bias, classifier.dense.weight
Notes:
- MISSING: those params were newly initialized because missing from the checkpoint. Consider training on your downstream task.

Benchmark mode: baseline
Examples: 200
Label counts: {'0': 109, '1': 91}
Accuracy: 0.4450
Balanced accuracy: 0.4736
Precision label 1: 0.4390
Recall label 1: 0.7912
F1 label 1: 0.5647
Confusion matrix: TN=17 FP=92 FN=19 TP=72
Average predicted confidence: 0.5075
Runtime: 29.03s (6.89 examples/s)

Wrote metrics: benchmark_results/baseline_metrics.json
Wrote predictions: benchmark_results/baseline_predictions.csv
```

Metrics from [`../benchmark_results/baseline_metrics.json`](../benchmark_results/baseline_metrics.json):

```json
{
  "accuracy": 0.445,
  "balanced_accuracy": 0.4735860469805424,
  "f1_label_1": 0.5647058823529412,
  "precision_label_1": 0.43902439024390244,
  "recall_label_1": 0.7912087912087912,
  "confusion_matrix": {
    "true_negative": 17,
    "false_positive": 92,
    "false_negative": 19,
    "true_positive": 72
  }
}
```

### 1.2 Training Run

Initial attempt:

- Training initially failed because this installed Transformers version no longer accepts `Trainer(..., tokenizer=tokenizer)`.
- The script was patched to detect the installed API and pass `processing_class=tokenizer` when required.

Compatibility fix:

```text
TypeError: Trainer.__init__() got an unexpected keyword argument 'tokenizer'
```

Resolution:

- Added `make_trainer_tokenizer_kwargs(...)` in [`../peft_esm2_lora_finetune.py`](../peft_esm2_lora_finetune.py).
- It checks `inspect.signature(Trainer.__init__)`.
- It uses `processing_class` if available, otherwise falls back to `tokenizer`.

Successful training command:

```bash
/Users/marcinszychowski/PEFT_experiment1/PEFT/bin/python \
  /Users/marcinszychowski/PEFT_experiment1/peft_esm2_lora_finetune.py
```

Training configuration:

- Device: `mps`
- Dataset: `dmedinaortiz92/protein_solubility_class`
- Training subset: shuffled first `200` examples
- Train/eval split: `160/40`
- LoRA target modules: `query`, `value`
- LoRA rank: `8`
- Trainable parameters: `1,025,922`
- Total parameters: `149,166,045`
- Trainable percentage: `0.6878%`
- Epochs: `3`
- Total optimizer steps: `60`
- Per-device batch size: `2`
- Gradient accumulation steps: `4`

Relevant console output:

```text
Using device: mps
Loading real dataset from Hugging Face Hub: dmedinaortiz92/protein_solubility_class
Loading weights: 100%|██████████| 486/486 [...]
[transformers] EsmForSequenceClassification LOAD REPORT from: facebook/esm2_t30_150M_UR50D
MISSING: classifier.out_proj.bias, classifier.dense.weight, classifier.dense.bias, classifier.out_proj.weight
trainable params: 1,025,922 || all params: 149,166,045 || trainable%: 0.6878
Starting training...
```

Training log excerpts:

```text
{'loss': '0.7573', 'grad_norm': '0.8169', 'learning_rate': '0.0004667', 'epoch': '0.25'}
{'loss': '0.7085', 'grad_norm': '2.636', 'learning_rate': '0.000425', 'epoch': '0.5'}
{'loss': '0.633', 'grad_norm': '1.745', 'learning_rate': '0.0003833', 'epoch': '0.75'}
{'loss': '0.7321', 'grad_norm': '1.384', 'learning_rate': '0.0003417', 'epoch': '1'}
{'eval_loss': '0.7021', 'eval_accuracy': '0.5', 'eval_runtime': '5.686', 'eval_samples_per_second': '7.035', 'eval_steps_per_second': '3.518', 'epoch': '1'}

{'loss': '0.655', 'grad_norm': '1.741', 'learning_rate': '0.0003', 'epoch': '1.25'}
{'loss': '0.6498', 'grad_norm': '1.625', 'learning_rate': '0.0002583', 'epoch': '1.5'}
{'loss': '0.6346', 'grad_norm': '0.5823', 'learning_rate': '0.0002167', 'epoch': '1.75'}
{'loss': '0.6148', 'grad_norm': '0.531', 'learning_rate': '0.000175', 'epoch': '2'}
{'eval_loss': '0.707', 'eval_accuracy': '0.5', 'eval_runtime': '5.363', 'eval_samples_per_second': '7.459', 'eval_steps_per_second': '3.729', 'epoch': '2'}

{'loss': '0.5837', 'grad_norm': '1.269', 'learning_rate': '0.0001333', 'epoch': '2.25'}
{'loss': '0.6528', 'grad_norm': '1.389', 'learning_rate': '9.167e-05', 'epoch': '2.5'}
{'loss': '0.5564', 'grad_norm': '0.5144', 'learning_rate': '5e-05', 'epoch': '2.75'}
{'loss': '0.6271', 'grad_norm': '1.993', 'learning_rate': '8.333e-06', 'epoch': '3'}
{'eval_loss': '0.7245', 'eval_accuracy': '0.5', 'eval_runtime': '5.885', 'eval_samples_per_second': '6.797', 'eval_steps_per_second': '3.399', 'epoch': '3'}
{'train_runtime': '221.7', 'train_samples_per_second': '2.165', 'train_steps_per_second': '0.271', 'train_loss': '0.6504', 'epoch': '3'}
```

Final training evaluation:

```text
Running final evaluation...
{'eval_loss': 0.7020536661148071, 'eval_accuracy': 0.5, 'eval_runtime': 6.6998, 'eval_samples_per_second': 5.97, 'eval_steps_per_second': 2.985, 'epoch': 3.0}
Saving LoRA adapter to: ./lora-esm2-adapter
Done.
```

Training output:

- Final adapter: [`../lora-esm2-adapter/`](../lora-esm2-adapter/)
- Trainer checkpoints/state: [`../esm2-lora-training-output/`](../esm2-lora-training-output/)

### 1.3 Post-training Adapter Benchmark

Command:

```bash
/Users/marcinszychowski/PEFT_experiment1/PEFT/bin/python \
  /Users/marcinszychowski/PEFT_experiment1/benchmark_esm2_lora.py \
  --mode adapter \
  --adapter-dir /Users/marcinszychowski/PEFT_experiment1/lora-esm2-adapter
```

Context:

- Device: `mps`
- Dataset: `dmedinaortiz92/protein_solubility_class`
- Benchmark slice: same shuffled rows `200..399`
- Number of benchmark examples: `200`
- Label counts: `0 = 109`, `1 = 91`
- Model: `facebook/esm2_t30_150M_UR50D` plus adapter from [`../lora-esm2-adapter/`](../lora-esm2-adapter/)

Relevant console output:

```text
Using device: mps
Loading benchmark dataset: dmedinaortiz92/protein_solubility_class
Loading tokenizer and model for mode: adapter
Loading weights: 100%|██████████| 486/486 [...]

Benchmark mode: adapter
Examples: 200
Label counts: {'0': 109, '1': 91}
Accuracy: 0.5750
Balanced accuracy: 0.5339
Precision label 1: 0.8750
Recall label 1: 0.0769
F1 label 1: 0.1414
Confusion matrix: TN=108 FP=1 FN=84 TP=7
Average predicted confidence: 0.5748
Runtime: 24.96s (8.01 examples/s)

Wrote metrics: benchmark_results/adapter_metrics.json
Wrote predictions: benchmark_results/adapter_predictions.csv

Before/after delta summary
accuracy: 0.4450 -> 0.5750 (delta +0.1300)
balanced_accuracy: 0.4736 -> 0.5339 (delta +0.0603)
f1_label_1: 0.5647 -> 0.1414 (delta -0.4233)
```

Metrics from [`../benchmark_results/adapter_metrics.json`](../benchmark_results/adapter_metrics.json):

```json
{
  "accuracy": 0.575,
  "balanced_accuracy": 0.5338743824982357,
  "f1_label_1": 0.14141414141414144,
  "precision_label_1": 0.875,
  "recall_label_1": 0.07692307692307693,
  "confusion_matrix": {
    "true_negative": 108,
    "false_positive": 1,
    "false_negative": 84,
    "true_positive": 7
  }
}
```

### 1.4 Interpretation

The adapter improved:

- Accuracy: `0.4450 -> 0.5750` (`+0.1300`)
- Balanced accuracy: `0.4736 -> 0.5339` (`+0.0603`)

But it worsened label-1 retrieval:

- F1 label 1: `0.5647 -> 0.1414` (`-0.4233`)
- Recall label 1: `0.7912 -> 0.0769`

This means the adapter learned something useful for overall accuracy, but the tiny training setup pushed it toward predicting class `0` very often. On the held-out benchmark, it produced only one false positive but missed most true label-1 examples.

### 1.5 Class-Balance Check

After the first run, the exact deterministic class balances were checked from the cached Hugging Face dataset:

```text
training subset 0..199: Counter({0: 111, 1: 89})
train split: Counter({0: 90, 1: 70})
eval split: Counter({0: 21, 1: 19})
benchmark slice 200..399: Counter({0: 109, 1: 91})
```

This means the collapse toward class `0` was not caused by severe class imbalance. The more likely causes were:

- the tiny training set (`160` train examples after split)
- an overly aggressive learning rate (`5e-4`)
- light LoRA regularization (`lora_dropout = 0.05`)
- using raw accuracy as the best-checkpoint metric

The Hugging Face dataset itself has `153,545` rows. The 200-example setup was only a smoke-test limit.

### 1.6 Remediation Plan For Experiment #2

The next code version changes the default run to:

- `TOY_SUBSET_SIZE = 1000`
- expected split: roughly `800` train / `200` eval
- `LEARNING_RATE = 5e-5`
- `LORA_DROPOUT = 0.1`
- `WEIGHT_DECAY = 0.01`
- `WARMUP_RATIO = 0.1`
- best checkpoint selected by `balanced_accuracy`
- train/eval metrics include balanced accuracy, precision, recall, F1, and confusion counts
- benchmark diagnostics include class-1 softmax probability distribution and threshold sweep

Recommended next run:

```bash
cd /Users/marcinszychowski/PEFT_experiment1
source PEFT/bin/activate
python benchmark_esm2_lora.py --mode baseline --benchmark-offset 1000 --benchmark-size 300
python peft_esm2_lora_finetune.py
python benchmark_esm2_lora.py --mode adapter --adapter-dir ./lora-esm2-adapter --benchmark-offset 1000 --benchmark-size 300
```

Use offset `1000` because the training subset now uses shuffled rows `0..999`.

## Experiment #2: Stabilized 1000-Example Run

After implementing the stabilization changes, the workflow was rerun with:

- `TOY_SUBSET_SIZE = 1000`
- benchmark offset `1000`
- benchmark size `300`
- result directory: [`../benchmark_results/stabilized_1000/`](../benchmark_results/stabilized_1000/)

The new selected subset was moderately balanced:

```text
selected subset: total=1000, class_0=531, class_1=469
train split:     total=800, class_0=415, class_1=385
eval split:      total=200, class_0=116, class_1=84
```

### 2.1 Stabilized Baseline Benchmark

Command:

```bash
python benchmark_esm2_lora.py \
  --mode baseline \
  --benchmark-offset 1000 \
  --benchmark-size 300 \
  --results-dir benchmark_results/stabilized_1000
```

Summary:

```text
Examples: 300
Label counts: {'0': 144, '1': 156}
Accuracy: 0.5200
Balanced accuracy: 0.5005
Precision label 1: 0.5203
Recall label 1: 0.9872
F1 label 1: 0.6814
Confusion matrix: TN=2 FP=142 FN=2 TP=154
Label-1 probability: min=0.4986, mean=0.5155, max=0.5319, p50=0.5154
```

The baseline still behaves like an untrained classifier: almost all examples are predicted as label `1`, and class-1 probabilities are tightly clustered around `0.5`.

### 2.2 Stabilized Training

Final training metrics:

```text
eval_loss: 0.6664
eval_accuracy: 0.65
eval_balanced_accuracy: 0.6047
eval_precision_label_1: 0.675
eval_recall_label_1: 0.3214
eval_f1_label_1: 0.4355
eval_true_negative: 103
eval_false_positive: 13
eval_false_negative: 57
eval_true_positive: 27
train_runtime: 1298 seconds
train_loss: 0.6795
```

Compared with the first run, this is a healthier training signal: balanced accuracy moved above `0.60`, and label-1 recall no longer collapsed to near zero during eval.

### 2.3 Stabilized Adapter Benchmark

Command:

```bash
python benchmark_esm2_lora.py \
  --mode adapter \
  --adapter-dir ./lora-esm2-adapter \
  --benchmark-offset 1000 \
  --benchmark-size 300 \
  --results-dir benchmark_results/stabilized_1000
```

Summary:

```text
Examples: 300
Label counts: {'0': 144, '1': 156}
Accuracy: 0.5767
Balanced accuracy: 0.5895
Precision label 1: 0.7636
Recall label 1: 0.2692
F1 label 1: 0.3981
Confusion matrix: TN=131 FP=13 FN=114 TP=42
Label-1 probability: min=0.3691, mean=0.4720, max=0.5584, p50=0.4687
```

Before/after delta on the 300-example held-out benchmark:

```text
accuracy: 0.5200 -> 0.5767 (delta +0.0567)
balanced_accuracy: 0.5005 -> 0.5895 (delta +0.0889)
f1_label_1: 0.6814 -> 0.3981 (delta -0.2833)
```

Interpretation:

- The stabilized adapter improves overall accuracy and balanced accuracy over the untrained baseline.
- The model no longer predicts almost everything as label `1`; it now identifies class `0` much better.
- Label-1 recall is still low (`0.2692`), so the next experiment should focus on improving class-1 sensitivity.
- The threshold sweep shows that the probability distribution is still narrow; calibration remains an issue.

Recommended next step:

- Try `TOY_SUBSET_SIZE = 2000`, keeping the stabilized optimizer settings.
- Benchmark on a non-overlapping offset such as `2000`.
- If recall remains low, then add class-weighted loss or a finer threshold sweep around `0.40-0.55`.

## Experiment #3: Class-Weighted 2000-Example Run

Experiment #3 was designed to unlock class-1 sensitivity after Experiment #2 improved balanced accuracy but still had low label-1 recall.

Implemented changes:

- Increase `TOY_SUBSET_SIZE` from `1000` to `2000`.
- Actual split: `1600` train / `400` eval.
- Keep Experiment #2 optimizer settings:
  - `LEARNING_RATE = 5e-5`
  - `WEIGHT_DECAY = 0.01`
  - `WARMUP_RATIO = 0.1`
  - `LORA_DROPOUT = 0.1`
  - `LORA_R = 8`
- Add weighted cross-entropy through a custom Trainer.
- Use direct balanced class weights without adding `scikit-learn`.
- Apply `CLASS_1_WEIGHT_MULTIPLIER = 1.25` to penalize missed soluble proteins more strongly.
- Benchmark on shuffled rows `2000..2399`, which do not overlap with the training subset.
- Use a fine threshold sweep from `0.35` to `0.60` in `0.01` increments.

Dataset balance and class weights:

```text
selected subset: total=2000, class_0=1038, class_1=962
train split:     total=1600, class_0=845, class_1=755
eval split:      total=400, class_0=193, class_1=207

Class weights for weighted CrossEntropyLoss:
class_0=0.9467
class_1=1.3245
class_1_weight_multiplier=1.25
```

Commands:

```bash
cd /Users/marcinszychowski/PEFT_experiment1
source PEFT/bin/activate

python benchmark_esm2_lora.py \
  --mode baseline \
  --benchmark-offset 2000 \
  --benchmark-size 400 \
  --threshold-min 0.35 \
  --threshold-max 0.60 \
  --threshold-step 0.01 \
  --results-dir benchmark_results/experiment_3

python peft_esm2_lora_finetune.py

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

Success criteria:

- Balanced accuracy improves over the Experiment #3 baseline.
- Label-1 recall improves over Experiment #2 adapter benchmark (`0.2692`).
- Label-1 F1 improves at either default threshold or best-F1 threshold.
- The fine threshold sweep identifies a usable operating point around `0.40..0.50`.

### 3.1 Baseline Benchmark

Result directory:

- [`../benchmark_results/experiment_3/`](../benchmark_results/experiment_3/)

Summary:

```text
Examples: 400
Label counts: {'0': 201, '1': 199}
Accuracy: 0.5025
Balanced accuracy: 0.5000
Precision label 1: 0.0000
Recall label 1: 0.0000
F1 label 1: 0.0000
Confusion matrix: TN=201 FP=0 FN=199 TP=0
Label-1 probability: min=0.4107, mean=0.4368, max=0.4657, p50=0.4367
Best threshold by F1: 0.35 (F1=0.6644, balanced_accuracy=0.5000)
Best threshold by balanced accuracy: 0.44 (balanced_accuracy=0.5468, F1=0.4754)
```

Interpretation:

- The baseline classifier predicted every example as class `0` at the default decision threshold.
- The probability band was compressed below `0.5`, which confirms why the fine threshold sweep is useful.

### 3.2 Weighted Training

Final training metrics:

```text
eval_loss: 0.6400
eval_accuracy: 0.6400
eval_balanced_accuracy: 0.6378
eval_precision_label_1: 0.6388
eval_recall_label_1: 0.7005
eval_f1_label_1: 0.6682
eval_true_negative: 111
eval_false_positive: 82
eval_false_negative: 62
eval_true_positive: 145
train_runtime: 2014 seconds
train_loss: 0.6645
```

Interpretation:

- Weighted loss achieved the intended effect during eval: label-1 recall rose to `0.7005`.
- The model became substantially more willing to predict class `1`, trading some false positives for far fewer false negatives.

### 3.3 Adapter Benchmark

Summary:

```text
Examples: 400
Label counts: {'0': 201, '1': 199}
Accuracy: 0.6150
Balanced accuracy: 0.6151
Precision label 1: 0.6066
Recall label 1: 0.6432
F1 label 1: 0.6244
Confusion matrix: TN=118 FP=83 FN=71 TP=128
Label-1 probability: min=0.2814, mean=0.5105, max=0.7224, p50=0.5061
Best threshold by F1: 0.42 (F1=0.7026, balanced_accuracy=0.6017)
Best threshold by balanced accuracy: 0.56 (balanced_accuracy=0.6290, F1=0.5404)
```

Before/after delta on the Experiment #3 held-out benchmark:

```text
accuracy: 0.5025 -> 0.6150 (delta +0.1125)
balanced_accuracy: 0.5000 -> 0.6151 (delta +0.1151)
f1_label_1: 0.0000 -> 0.6244 (delta +0.6244)
```

Interpretation:

- Experiment #3 achieved its main goal: class-1 recall improved from Experiment #2 adapter recall `0.2692` to `0.6432` at the default threshold.
- The default-threshold class-1 F1 improved to `0.6244`.
- The fine threshold sweep found an even better class-1 F1 operating point at threshold `0.42`, with F1 `0.7026` and recall `0.9497`.
- The best balanced-accuracy threshold was `0.56`, with balanced accuracy `0.6290`.

Conclusion:

- Weighted loss plus 2000 examples materially improved class-1 sensitivity.
- The next experiment should preserve weighted loss and tune either `CLASS_1_WEIGHT_MULTIPLIER` or decision threshold depending on whether the desired deployment target prioritizes recall, F1, or balanced accuracy.

## Experiment #4: Multi-Slice Threshold Validation

Objective:

- Validate whether the Experiment #3 threshold `0.42` is stable across multiple unseen shuffled dataset slices rather than overfitted to rows `2000..2399`.
- Compare the default class-1 threshold `0.50` with the Experiment #3 F1-optimized threshold `0.42`.
- Aggregate balanced accuracy and class-1 F1 across slices so the threshold choice can be judged by mean performance and variance.

Planned command:

```bash
python validate_threshold_multi_slice.py \
  --offsets 2400 2800 3200 3600 \
  --benchmark-size 400 \
  --adapter-dir ./lora-esm2-adapter
```

Implementation notes:

- The script reuses the existing benchmark helpers in [`../benchmark_esm2_lora.py`](../benchmark_esm2_lora.py).
- The model remains in `model.eval()` mode and inference runs under `torch.no_grad()`.
- Class-1 probabilities remain softmax probabilities from the two-logit classifier, matching Experiments #1-#3.
- On MPS, the script clears the MPS cache between slices to reduce memory pressure on the Mac.

Results:

```text
Using device: mps
Offsets: [2400, 2800, 3200, 3600]
Benchmark size per slice: 400

Per-slice threshold validation
  offset     n    acc@0.5    bal@0.5     f1@0.5   acc@0.42   bal@0.42    f1@0.42
-----------------------------------------------------------------------------------
    2400   400     0.6750     0.6736     0.6948     0.5925     0.5798     0.7052
    2800   400     0.6725     0.6714     0.6975     0.6075     0.6020     0.7151
    3200   400     0.6275     0.6250     0.6590     0.5950     0.5824     0.7065
    3600   400     0.6175     0.6162     0.6450     0.6400     0.6036     0.7447

Aggregate stability across slices
Threshold 0.50: balanced_accuracy = 0.6465 +/- 0.0261 | f1_label_1 = 0.6741 +/- 0.0226
Threshold 0.42: balanced_accuracy = 0.5920 +/- 0.0109 | f1_label_1 = 0.7179 +/- 0.0159
```

Telemetry:

- [`../benchmark_results/experiment_4_multi_slice.json`](../benchmark_results/experiment_4_multi_slice.json)

Interpretation:

- The `0.42` threshold improved class-1 F1 on all four unseen slices, from mean F1 `0.6741` at threshold `0.50` to mean F1 `0.7179` at threshold `0.42`.
- The `0.42` threshold also had lower F1 variance across slices (`0.0159` vs. `0.0226`), which supports the hypothesis that it is a stable high-recall operating point rather than a one-slice artifact.
- The trade-off is visible: threshold `0.50` produced better mean balanced accuracy (`0.6465` vs. `0.5920`). This means `0.42` is best justified when the operating goal is class-1 F1/recall, not balanced accuracy.
- Threshold `0.42` strongly increased class-1 recall on every slice, but it did so by creating more false positives. This is consistent with Experiment #3's confidence-compression finding.

Conclusion:

- Experiment #4 validates `0.42` as a stable F1-oriented threshold across multiple unseen slices.
- It does not validate `0.42` as the globally best balanced-accuracy threshold; for balanced accuracy, threshold `0.50` was stronger across this multi-slice run.

## Experiment #5: 5000-Example Scale-Up And Class-Weight Sweep

Objective:

- Scale training from `2000` selected examples to `5000` selected examples.
- Keep the stabilized Experiment #2/#3 safeguards: `LEARNING_RATE = 5e-5`, `WEIGHT_DECAY = 0.01`, `WARMUP_RATIO = 0.1`, `LORA_R = 8`, and `LORA_DROPOUT = 0.1`.
- Preserve two operating thresholds from Experiment #4:
  - `0.42` for class-1 F1/recall.
  - `0.50` for stronger balanced accuracy.
- Start with the continuity baseline `--class-1-weight 1.25`, then optionally sweep `1.0`, `1.5`, and `2.0` if runtime and memory are acceptable.

Code changes:

- [`../peft_esm2_lora_finetune.py`](../peft_esm2_lora_finetune.py) now accepts:
  - `--subset-size`
  - `--class-1-weight`
  - `--output-dir`
  - `--adapter-save-dir`
- The default values preserve Experiment #3 behavior: `--subset-size 2000`, `--class-1-weight 1.25`, `./esm2-lora-training-output`, and `./lora-esm2-adapter`.
- The script clears MPS cache at safe boundaries on Apple Silicon.
- [`../summarize_experiment_5.py`](../summarize_experiment_5.py) summarizes any completed Experiment #5 validation JSON files.

Baseline training command:

```bash
python peft_esm2_lora_finetune.py \
  --subset-size 5000 \
  --class-1-weight 1.25 \
  --output-dir ./esm2-lora-training-output/experiment_5/w1_25 \
  --adapter-save-dir ./lora-esm2-adapter-exp5-w1_25
```

Validation command:

```bash
python validate_threshold_multi_slice.py \
  --offsets 6000 6400 6800 7200 \
  --benchmark-size 400 \
  --adapter-dir ./lora-esm2-adapter-exp5-w1_25 \
  --results-path ./benchmark_results/experiment_5/w1_25_multi_slice.json
```

Training-log checks:

- `loss` should generally trend downward after warmup.
- `eval_loss` should not steadily rise while training loss falls.
- `eval_balanced_accuracy` should not plateau early.
- `eval_f1_label_1` and `eval_recall_label_1` should not collapse late in training.
- `grad_norm` should not repeatedly spike to unusually large values.
- MPS memory errors or severe slowdown should stop the sweep after the baseline run.

Results:

Training completed successfully.

Final training/eval summary:

```text
subset_size: 5000
train/eval split: 4000 / 1000
selected subset label counts: class_0=2504, class_1=2496
train split label counts: class_0=1978, class_1=2022
eval split label counts: class_0=526, class_1=474
class_1_weight: 1.25
class weights: class_0=1.0111, class_1=1.2364
train_runtime: 6289 seconds
train_loss: 0.6094
eval_loss: 0.6192
eval_accuracy: 0.6320
eval_balanced_accuracy: 0.6341
eval_precision_label_1: 0.5993
eval_recall_label_1: 0.6751
eval_f1_label_1: 0.6349
eval confusion matrix: TN=312 FP=214 FN=154 TP=320
```

Interpretation of training logs:

- The training loss moved down from the early `0.69..0.71` range into lower values around `0.59..0.65`, so it did not plateau immediately.
- The final eval metrics are close to Experiment #3's eval metrics, with balanced accuracy `0.6341` and class-1 F1 `0.6349`.
- Runtime was long enough that the full multiplier sweep was deferred: one `5000`-example baseline took about `1h 45m`, so four full training runs would likely take most of a workday on this Mac.

Multi-slice validation:

```text
Using device: mps
Offsets: [6000, 6400, 6800, 7200]
Benchmark size per slice: 400

Per-slice threshold validation
  offset     n    acc@0.5    bal@0.5     f1@0.5   acc@0.42   bal@0.42    f1@0.42
-----------------------------------------------------------------------------------
    6000   400     0.6900     0.6899     0.6976     0.6575     0.6535     0.7028
    6400   400     0.6425     0.6407     0.6651     0.6175     0.6086     0.6832
    6800   400     0.6900     0.6940     0.7033     0.6800     0.6892     0.7217
    7200   400     0.6625     0.6623     0.6699     0.6400     0.6373     0.6870

Aggregate stability across slices
Threshold 0.50: balanced_accuracy = 0.6717 +/- 0.0216 | f1_label_1 = 0.6840 +/- 0.0167
Threshold 0.42: balanced_accuracy = 0.6472 +/- 0.0291 | f1_label_1 = 0.6987 +/- 0.0152
```

Telemetry:

- [`../benchmark_results/experiment_5/w1_25_multi_slice.json`](../benchmark_results/experiment_5/w1_25_multi_slice.json)
- [`../lora-esm2-adapter-exp5-w1_25/`](../lora-esm2-adapter-exp5-w1_25/)
- [`../esm2-lora-training-output/experiment_5/w1_25/`](../esm2-lora-training-output/experiment_5/w1_25/)

Summary helper output:

```text
Experiment #5 multiplier comparison
file                             adapter                              f1@0.42    f1_std  bal@0.50   bal_std
----------------------------------------------------------------------------------------------------------
w1_25_multi_slice.json           ./lora-esm2-adapter-exp5-w1_25        0.6987    0.0152    0.6717    0.0216
```

Conclusion:

- Scaling to `5000` examples improved the balanced-accuracy operating point: threshold `0.50` rose from Experiment #4 mean balanced accuracy `0.6465` to Experiment #5 mean balanced accuracy `0.6717`.
- Threshold `0.42` still produced the better class-1 F1 operating point, but its mean F1 `0.6987` was slightly lower than Experiment #4's `0.7179`.
- The current recommendation remains two-threshold deployment:
  - use `0.50` when balanced accuracy is the priority.
  - use `0.42` when class-1 F1/recall is the priority.
- Because the baseline runtime was high, the `1.0`, `1.5`, and `2.0` class-weight sweep was not run in this pass.

## Next Experiment Ideas

The next useful experiments are:

- Run the deferred class-1 weight sweep (`1.0`, `1.5`, `2.0`) only if you can leave the Mac training for several additional hours.
- If the `5000`-example run improves stability, consider a later `10000`-example run with the best multiplier.
- If class-1 recall becomes too aggressive, narrow the threshold search around `0.45..0.55`.
- Save a final recommended operating profile for both goals: F1/recall-oriented and balanced-accuracy-oriented.

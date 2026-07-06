# ESM-2 LoRA Fine-Tuning Project Summary

This project explores local Parameter-Efficient Fine-Tuning (PEFT) of a protein language model on an Apple Silicon Mac. The goal is to adapt a general biological foundation model to a practical binary protein sequence classification task while keeping memory and runtime manageable.

For reusable model/dataset selection and PEFT training guidance, see [`peft-model-dataset-selection-and-training-guide.md`](peft-model-dataset-selection-and-training-guide.md). For detailed execution commands, see [`runbook.md`](runbook.md). For full experiment logs and results, see [`experiment-history.md`](experiment-history.md). For script-level details, see [`programs.md`](programs.md).

## What We Are Fine-Tuning

We are fine-tuning `facebook/esm2_t30_150M_UR50D`, an ESM-2 protein language model from Meta/Facebook.

ESM-2 is trained on large collections of protein sequences. Like language models for text, it learns useful representations from raw sequence data before being adapted to a downstream task. In this project, we attach a binary sequence-classification head and train LoRA adapters rather than updating the whole base model.

The base model has about `150M` parameters. With LoRA, only about `0.69%` of parameters are trainable, which makes local experimentation realistic on the Mac.

## Why Fine-Tune It

The base ESM-2 model understands protein sequence patterns, but it is not already specialized for this project's downstream label: protein solubility classification.

Fine-tuning lets us ask: can a general protein foundation model be adapted to predict whether a protein sequence belongs to class `0` or class `1` in the selected solubility dataset?

The project focuses on:

- Running PEFT/LoRA locally on constrained hardware.
- Measuring whether fine-tuning improves over an untrained classification head.
- Understanding class-1 recall and F1 behavior.
- Finding useful decision thresholds for different operating goals.

## Data Used

The training and benchmark data comes from the Hugging Face dataset `dmedinaortiz92/protein_solubility_class`.

This dataset is useful for the project because:

- It is directly loadable from the Hugging Face Hub with `datasets.load_dataset`.
- It contains real amino-acid protein sequences.
- It has binary labels in the `solubility` column.
- It is much larger than our local subsets, with about `153,545` rows.
- It supports controlled local experiments by shuffling with seed `42` and selecting deterministic slices.

The project deliberately uses subsets rather than the full dataset:

- Experiment #1: `200` examples, smoke test.
- Experiment #2: `1000` examples, stabilization.
- Experiment #3: `2000` examples, weighted loss and threshold sweep.
- Experiment #5: `5000` examples, scale-up baseline.

Held-out benchmark slices are selected after the training range to avoid leakage. For example, when training uses shuffled rows `0..4999`, validation uses later offsets such as `6000`, `6400`, `6800`, and `7200`.

## Why This Model

`facebook/esm2_t30_150M_UR50D` was selected because it balances biological relevance and local feasibility.

Reasons for selecting it:

- It is a known protein foundation model trained specifically on protein sequences.
- It is available through Hugging Face Transformers.
- It is large enough to contain useful sequence representations.
- It is small enough to run locally with careful settings on Apple Silicon MPS.
- Its architecture exposes attention modules named `query` and `value`, which are appropriate LoRA targets.
- It supports sequence classification through `AutoModelForSequenceClassification`.

The key practical constraint was local hardware. Larger biological foundation models may be more capable, but they can be much harder to train or even load on an older Mac.

## Model Alternatives

Reasonable alternatives include:

- Smaller ESM-2 checkpoints, such as `facebook/esm2_t6_8M_UR50D` or `facebook/esm2_t12_35M_UR50D`, if runtime or memory is the main constraint.
- Larger ESM-2 checkpoints, such as `facebook/esm2_t33_650M_UR50D`, if better representations are needed and hardware allows it.
- ProtBERT-style models, which are also protein sequence language models and can be used for classification tasks.
- ProtT5-style models, which are powerful protein sequence models but often heavier to run locally.
- Newer protein foundation models such as ESM-C or other modern protein language models, depending on local support, memory, and Hugging Face availability.

For this project, the `150M` ESM-2 checkpoint is a practical middle ground: more capable than tiny smoke-test models, but still usable for local PEFT experiments.

## Why This Dataset

`dmedinaortiz92/protein_solubility_class` was selected because it matched the project needs:

- Binary classification target.
- Real protein sequences.
- Hugging Face Hub availability.
- Large enough to support multiple training sizes and unseen validation slices.
- Simple schema: `sequence` plus `solubility`.

The originally discussed example dataset, `AmelieSchreiber/subcellular_localization`, was not usable because it did not exist under that name. That led us to choose a dataset that could be loaded reliably and used immediately.

## Dataset Alternatives

Other possible datasets or task families include:

- Protein subcellular localization datasets, if the goal is localization rather than solubility.
- Protein function classification datasets, such as enzyme class or Gene Ontology style labels.
- Stability or thermostability datasets, if the downstream task is protein engineering.
- Binding or interaction datasets, if the goal is protein-protein or protein-ligand behavior.
- ProteinGym-style benchmark tasks, if the goal is broader mutation-effect or fitness prediction.
- Custom internal protein datasets, if the goal is domain-specific performance rather than public reproducibility.

For a first local PEFT workflow, solubility classification was a good fit because it is binary, easy to benchmark, and simple enough to expose optimization problems like overfitting, class sensitivity, and threshold calibration.

## How The Experiments Evolved

Experiment #1 proved the workflow worked end to end, but the tiny `200`-example run overfit and failed to generalize.

Experiment #2 increased the subset to `1000` examples, lowered the learning rate, added warmup and weight decay, increased LoRA dropout, and switched model selection to `balanced_accuracy`.

Experiment #3 increased the subset to `2000` examples and added weighted cross-entropy with `CLASS_1_WEIGHT_MULTIPLIER = 1.25`. This improved class-1 sensitivity and revealed that threshold `0.42` was better for class-1 F1/recall than the default `0.50`.

Experiment #4 validated thresholds across multiple held-out slices. It confirmed two stable operating points:

- `0.50` for stronger balanced accuracy.
- `0.42` for stronger class-1 F1/recall.

Experiment #5 scaled to `5000` examples with the same `1.25` class-1 weight. It improved the balanced-accuracy operating point at threshold `0.50`, while `0.42` remained better for class-1 F1.

## Current Recommendation

The project currently has two recommended thresholds:

- Use threshold `0.50` when balanced accuracy is the priority.
- Use threshold `0.42` when class-1 F1 or recall is the priority.

The `5000`-example run took about `1h 45m`, so broader class-weight sweeps should only be run when the Mac can be left training for several additional hours.

## Main Project Files

- [`../peft_esm2_lora_finetune.py`](../peft_esm2_lora_finetune.py): trains the LoRA adapter.
- [`../benchmark_esm2_lora.py`](../benchmark_esm2_lora.py): benchmarks baseline or adapter models on one slice.
- [`../validate_threshold_multi_slice.py`](../validate_threshold_multi_slice.py): validates thresholds across multiple slices.
- [`../summarize_experiment_5.py`](../summarize_experiment_5.py): summarizes Experiment #5 validation JSON files.
- [`runbook.md`](runbook.md): commands for setup, training, benchmarking, and validation.
- [`experiment-history.md`](experiment-history.md): detailed experiment record.

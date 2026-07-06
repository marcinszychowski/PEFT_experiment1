# PEFT Model, Dataset Selection, And Training Guide

This guide is a reusable checklist for selecting a model, selecting a dataset, training with PEFT/LoRA, and proving that the fine-tuned model actually improved. It is written for practical experiments with open-source models, including LLaMA/Mistral-style language models and domain-specific models such as ESM-2 for proteins.

The ESM-2 protein solubility work in this repository is used only as a short example. The general process should transfer to other model families and tasks.

## Core Principle

Fine-tuning should not be the first reflex. Start with the cheapest method that can plausibly solve the problem, then move toward more expensive adaptation only when evidence says it is needed.

A good decision order is:

1. Prompting or feature extraction.
2. Retrieval-Augmented Generation (RAG), if the issue is missing knowledge.
3. Classification or task head training, if the base representation is strong.
4. PEFT/LoRA, if the model needs task/domain adaptation but full fine-tuning is too expensive.
5. QLoRA, if the base model is too large for available VRAM and quantization is supported.
6. Full fine-tuning, only when maximum quality justifies the cost and operational complexity.

## Step 1: Define The Problem

Before selecting a model or dataset, write down the task in operational terms:

- What input does the model receive?
- What output should it produce?
- Is this classification, generation, extraction, ranking, embedding, retrieval, or sequence labeling?
- What is the real success metric?
- What failure is most costly: false positives, false negatives, hallucination, latency, privacy leakage, or poor calibration?
- Is the output judged by a metric, a human review process, downstream business impact, or all three?

Do not optimize only for training loss. Select metrics that match the decision you will make from the model output.

Examples:

- Medical triage: prioritize recall and calibrated uncertainty.
- Fraud detection: balance false positives against missed fraud.
- Customer support generation: evaluate factuality, tone, policy compliance, and resolution rate.
- Protein solubility classification: track balanced accuracy, class-1 precision/recall/F1, and confusion matrix.

## Step 2: Decide Whether Fine-Tuning Is Needed

Fine-tuning is useful when the model must change behavior, output format, decision boundaries, or domain-specific representations.

Fine-tuning may not be needed when:

- The model already performs well with prompting.
- The main gap is access to external facts, where RAG may be better.
- The task can be solved with a smaller classifier on top of embeddings.
- The dataset is too small or too noisy to teach the desired behavior.
- The expected usage changes frequently and would require repeated retraining.

Choose fine-tuning when:

- You have stable task requirements.
- You have enough representative training examples.
- You can define a reliable evaluation set.
- You need repeatable behavior, not just ad hoc prompt improvements.
- You can manage versioning, monitoring, and rollback.

## Step 3: Select The Model Family

Select the base model by matching the model's pretraining domain and architecture to the problem.

Use this decision frame:

- Modality: text, protein sequence, image, audio, multimodal, tabular, time series.
- Task type: generation, classification, retrieval, extraction, reasoning, ranking, token classification.
- Domain match: general text, code, biomedical, legal, finance, proteins, chemistry, multilingual, vision.
- Model size: can it run on your hardware at your required sequence length and batch size?
- Framework support: does it work cleanly with `transformers`, `peft`, PyTorch, and your accelerator?
- Fine-tuning head: does it support the task head you need, such as sequence classification?
- Target modules: can you identify the LoRA target modules for that architecture?
- License: can you use it for your intended research, commercial, or public release?
- Deployment path: can you serve it, quantize it, merge adapters, or push it to your target platform?

Examples:

- General text generation: Mistral, LLaMA-family, Qwen, Gemma-style models, depending on license, model size, and language/task fit.
- Instruction following: an instruction-tuned base can be a better starting point than a raw pretrained checkpoint.
- Code generation: choose a code-specialized model rather than a general chat model if code quality is the main objective.
- Protein sequence tasks: ESM-2, ProtBERT, ProtT5, ESM-C, or other protein foundation models.
- Small local hardware: prefer smaller checkpoints, LoRA, and possibly QLoRA where the hardware/library stack supports it.

In this repository, the task is protein sequence classification, so `facebook/esm2_t30_150M_UR50D` was a better fit than a general text model such as Mistral or LLaMA.

## Step 4: Select The Dataset

Dataset quality usually matters more than small changes in LoRA configuration.

Evaluate candidate datasets against these criteria:

- Label alignment: labels must directly match the task you want to learn.
- Input realism: examples should look like real production or research inputs.
- Output realism: labels or target responses should represent the desired behavior.
- Quality: inspect examples manually; look for broken records, conflicting labels, bad formatting, and duplicated rows.
- Coverage: include the range of classes, domains, difficulty levels, lengths, edge cases, and expected deployment patterns.
- Balance: measure class balance and minority-class coverage.
- Leakage: prevent train/eval/test overlap, including near-duplicates.
- Size: start small for smoke tests, then scale only after the pipeline and metrics are stable.
- License and privacy: ensure you can use and redistribute the data or derived artifacts.
- Reproducibility: record source, version, shuffle seed, split method, and exact offsets.

For supervised LLM fine-tuning, also check:

- Instruction format consistency.
- Prompt and response quality.
- Whether examples teach the desired style, reasoning, safety policy, or tool-use behavior.
- Whether the validation set includes realistic hard cases.

For classification, also check:

- Label definitions are unambiguous.
- Classes are not accidentally encoded in metadata or ordering.
- Metrics are chosen for imbalance, such as balanced accuracy, F1, recall, precision, AUROC, or AUPRC.

In this project, `dmedinaortiz92/protein_solubility_class` was selected because it is directly loadable from Hugging Face, contains real protein sequences, has binary labels, and is large enough for staged training plus unseen validation slices.

## Step 5: Choose The Training Method

Use the simplest training strategy that can meet the metric.

### Prompting Or RAG

Use prompting or RAG when the base model already knows the behavior, but needs better instructions or access to external knowledge.

Prefer RAG over fine-tuning when:

- The knowledge changes often.
- You need citations or source grounding.
- The issue is factual recall rather than behavior adaptation.

### Classification Head Training

Use a task head when:

- The base model already has useful representations.
- The task is classification or regression.
- You do not need to change the entire model's behavior.

This is common for encoder models and domain models such as ESM-2.

### LoRA

LoRA is a strong default when:

- Full fine-tuning is too expensive.
- You want task adaptation with a small number of trainable parameters.
- You need to keep multiple task adapters.
- You want to preserve the base model and train only adapter weights.

The LoRA paper introduced the core idea: freeze the pretrained weights and train low-rank adapter matrices. This can dramatically reduce trainable parameters and memory requirements compared with full fine-tuning.

### QLoRA

Use QLoRA when:

- The model is too large to fit normally.
- Quantization is supported on your hardware and library stack.
- You can accept the added complexity of quantized loading and training.

QLoRA is common for 7B+ LLM fine-tuning on constrained GPUs. It may be less straightforward on some non-CUDA environments.

### Full Fine-Tuning

Use full fine-tuning only when:

- The quality target cannot be met with PEFT.
- You have sufficient data.
- You have enough hardware.
- You can manage larger checkpoints, longer training, and higher risk of forgetting.

## Step 6: Configure LoRA Conservatively

Start with a conservative configuration, then increase capacity only when evaluation says the adapter is underfitting.

Common starting points:

- Rank `r`: use `8..16` for simple classification, small data, or constrained hardware.
- `lora_alpha`: often start around `2 * r`.
- `lora_dropout`: start around `0.05..0.1`; increase if overfitting appears.
- Target modules: query/value projections are memory-efficient; broader linear targeting can improve learning when hardware allows.
- Bias: start with `none` unless there is a specific reason to train bias terms.
- Learning rate: tune by model family and method; small/domain models may need lower rates than typical LLM LoRA recipes.
- Warmup: use a short warmup, often around `5..10%`, to reduce early instability.
- Weight decay: use modest regularization when overfitting is likely.
- Batch size: use small batches plus gradient accumulation on limited hardware.

For LLaMA/Mistral-style causal language models:

- Use `AutoModelForCausalLM`.
- Common target modules include `q_proj`, `v_proj`, and sometimes `k_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`.
- Query/value-only is a low-memory baseline.
- Broader module targeting can improve quality for domain adaptation, but increases memory and runtime.
- QLoRA may be useful for larger checkpoints on limited VRAM.

For BERT/ESM-style encoder models:

- Use the task-appropriate model class, such as `AutoModelForSequenceClassification`.
- Target module names may differ; ESM-2 uses BERT-style names such as `query` and `value`.
- Save and train the classification head along with adapters when needed.

In this repository, the conservative setup was `r=8`, `lora_alpha=16`, `lora_dropout=0.1`, and target modules `query` and `value`.

## Step 7: Establish Baselines

Always measure before training.

Baselines can include:

- Zero-shot or prompted model performance.
- Base model with a newly initialized classification head.
- Existing production system.
- Smaller classical ML model.
- Embedding model plus simple classifier.

Record:

- Dataset split and size.
- Metrics.
- Confusion matrix where relevant.
- Thresholds.
- Runtime.
- Exact command and model version.

Without a baseline, it is hard to prove that fine-tuning helped.

## Step 8: Run A Small Smoke Test

Do not start with the largest training run.

A smoke test should prove:

- Dependencies install correctly.
- Dataset loads and preprocesses correctly.
- Labels are present and balanced enough to train.
- Model loads on the intended hardware.
- LoRA target modules are valid.
- The training loop runs.
- Adapter saving and reloading works.
- Evaluation produces useful metrics.

The first run does not need to be good. Its job is to catch pipeline errors cheaply.

## Step 9: Train, Monitor, And Diagnose

During training, watch both optimization and generalization.

Useful signals:

- Training loss: should generally trend down, though individual steps may be noisy.
- Eval loss: should not steadily rise while training loss falls.
- Task metric: should improve on held-out data.
- Confusion matrix: shows whether the model collapses to one class.
- Class-specific precision/recall/F1: critical for imbalanced or asymmetric-risk tasks.
- Gradient norm: repeated large spikes can indicate instability.
- Runtime and memory: confirm the setup is practical, not just theoretically correct.

Common failure modes:

- Overfitting: training loss decreases, eval loss increases.
- Majority-class collapse: accuracy looks acceptable but minority recall is poor.
- Threshold mismatch: probabilities are useful, but default `0.50` is not the best operating point.
- Data leakage: validation looks too good because train and eval overlap.
- Underfitting: neither train nor eval metrics improve.
- Misaligned dataset: the model learns formatting artifacts or labels that do not match the real goal.

## Step 10: Evaluate Like A Product Decision

Evaluation should answer whether the model is useful for the intended decision.

Recommended evaluation practices:

- Use a fixed validation set for iteration.
- Keep a final test set untouched until candidate selection.
- Use multiple slices, time splits, customer/domain splits, or geography splits when distribution shift matters.
- Track mean and standard deviation across slices.
- Evaluate both default and tuned thresholds for classifiers.
- Report precision, recall, F1, balanced accuracy, and confusion matrix when classes are imbalanced.
- For generation, combine automatic metrics with human or rubric-based evaluation.
- For RAG or instruction models, evaluate factuality, refusal behavior, formatting compliance, and latency.

Pick thresholds based on the operating objective:

- Use a higher threshold when false positives are expensive.
- Use a lower threshold when recall is more important.
- Document the threshold together with the metric it optimizes.

## Repeatable PEFT Experiment Workflow

Use this list for future experiments.

1. Define the task, output format, success metric, and failure cost.
2. Decide whether fine-tuning is necessary, or whether prompting, RAG, embeddings, or a simple classifier is enough.
3. Select candidate model families by modality, domain, size, license, and deployment target.
4. Confirm the model works with your framework stack: `transformers`, `peft`, tokenizer/processor, task head, and hardware accelerator.
5. Select or build a dataset with clean labels, representative examples, and enough coverage of hard cases.
6. Check data quality: duplicates, class balance, label noise, schema issues, privacy, license, and distribution match.
7. Create deterministic train/eval/test splits, or multi-slice validation splits, with no leakage.
8. Run a baseline before training.
9. Start with a small smoke-test subset to prove the pipeline works.
10. Configure LoRA or QLoRA conservatively: rank, alpha, dropout, target modules, learning rate, warmup, and batch strategy.
11. Train and monitor loss, eval metrics, class-specific metrics, gradient norms, runtime, and memory.
12. Benchmark the adapter against the baseline on the same evaluation data.
13. Tune thresholds, class weights, or data sampling if the target metric requires it.
14. Validate on multiple unseen slices or domain/time splits.
15. Scale data, model size, rank, or target modules only after the smaller run is stable.
16. Save exact commands, seeds, dataset offsets, metrics, artifacts, and conclusions.
17. Decide whether to deploy, iterate, or abandon the fine-tune.

## How This Project Applied The Practices

This project applied the general process to a protein sequence classification task.

- Task fit: protein solubility classification from amino-acid sequences.
- Model fit: selected `facebook/esm2_t30_150M_UR50D` because ESM-2 is pretrained on protein sequences.
- Hardware fit: selected the `150M` checkpoint and LoRA because the work ran locally on Apple Silicon MPS.
- Dataset fit: selected `dmedinaortiz92/protein_solubility_class` because it is binary, real protein data, directly loadable, and large enough for held-out slices.
- Training method: used Hugging Face `transformers`, `datasets`, `peft`, PyTorch, LoRA adapters, and `Trainer`.
- Evaluation: used held-out slices, balanced accuracy, class-1 F1/recall, confusion matrices, and multi-slice threshold validation.

The project ended with two practical operating thresholds:

- `0.50` when balanced accuracy is the priority.
- `0.42` when class-1 F1/recall is the priority.

For full experiment details, see [`experiment-history.md`](experiment-history.md).


Frameworks used:

- Hugging Face `transformers` for model/tokenizer loading and `Trainer`.
- Hugging Face `datasets` for loading and slicing the dataset.
- Hugging Face `peft` for LoRA configuration and adapter injection.
- PyTorch on Apple Silicon MPS for local training.
- Custom metric code for balanced accuracy, precision, recall, F1, and confusion matrices.

Measured improvements from this repository:

- In Experiment #3, default-threshold benchmark balanced accuracy improved from `0.5000` to `0.6151`, and class-1 F1 improved from `0.0000` to `0.6244`.
- In Experiment #4, multi-slice validation showed that threshold `0.42` achieved mean class-1 F1 `0.7179` across unseen slices.
- In Experiment #5, scaling to `5000` examples improved the threshold `0.50` mean balanced accuracy to `0.6717`; threshold `0.42` still gave stronger class-1 F1 at `0.6987`.

How this maps to Mistral or LLaMA:

- Replace the protein model with `AutoModelForCausalLM`.
- Use an instruction, chat, extraction, or domain-specific supervised dataset.
- Use LoRA or QLoRA depending on available GPU memory.
- Target modules such as `q_proj` and `v_proj` for a low-memory baseline, or broaden to more linear layers when quality matters and hardware allows.
- Evaluate against a fixed task benchmark, not just training loss.

The important transferable skill is not the specific model name. It is the discipline of selecting the right base model and dataset, running a baseline, using PEFT to keep training efficient, monitoring the right metrics, and validating improvements on data the adapter did not see.

## Final Checklist

Before starting a PEFT project, confirm:

- The task and metric are explicit.
- Fine-tuning is actually needed.
- The model family matches the modality and domain.
- The model license allows the intended use.
- The model fits available hardware.
- The dataset is clean, representative, legal to use, and aligned with the target behavior.
- Splits prevent leakage.
- A baseline exists.
- LoRA/QLoRA settings start conservatively.
- Evaluation includes task-specific metrics and failure analysis.
- Thresholds are selected based on the operating goal.
- Commands, seeds, splits, artifacts, and conclusions are documented.

## References And Further Reading

- LoRA paper: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Hugging Face PEFT documentation: [PEFT LoRA developer guide](https://huggingface.co/docs/peft/developer_guides/lora)
- Hugging Face PEFT quicktour: [PEFT quicktour](https://huggingface.co/docs/peft/main/quicktour)
- Amazon Science discussion of LoRA target module selection: [Optimizing LoRA target module selection for efficient fine tuning](https://www.amazon.science/blog/optimizing-lora-target-module-selection-for-efficient-fine-tuning)

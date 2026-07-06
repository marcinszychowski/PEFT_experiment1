#!/usr/bin/env python3
"""
Fine-tune ESM-2 for binary protein sequence classification with PEFT/LoRA.

This script is intentionally small and heavily commented so it can be used as
an executable starting point on constrained local hardware, including older
Macs. It trains only a tiny LoRA adapter instead of updating all 150M base-model
parameters.
"""

# This environment variable must be set before importing torch. On Apple
# Silicon, some PyTorch ops are not implemented for MPS; this lets those ops
# fall back to CPU instead of crashing the run.
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import inspect
import random
from typing import Any, Dict

import numpy as np
import torch
from datasets import Dataset, DatasetDict, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


# ---------------------------------------------------------------------------
# Small, easy-to-edit configuration block
# ---------------------------------------------------------------------------

# ESM-2 150M is a biological/protein language model trained by Meta/Facebook.
# It is large enough to be useful, but still much more realistic for local
# experimentation than the larger ESM-2 checkpoints.
MODEL_NAME = "facebook/esm2_t30_150M_UR50D"

# A real, directly loadable Hugging Face Hub dataset for binary protein
# sequence classification. It has:
#   - "sequence": amino-acid sequence string
#   - "solubility": integer label, 0 or 1
DATASET_NAME = "dmedinaortiz92/protein_solubility_class"

# Binary classification: insoluble/soluble (dataset label semantics).
NUM_LABELS = 2

# Use a small-but-real subset for local experimentation. Experiments #1 and #2
# used 200 and 1000 examples respectively; Experiment #3 doubles this again to
# improve class-1 sensitivity while staying practical on an older Mac.
TOY_SUBSET_SIZE = 2000

# Truncate long proteins to keep memory use bounded. ESM-2 can handle longer
# sequences, but sequence length is one of the biggest memory drivers.
MAX_SEQ_LENGTH = 256

# LoRA rank controls adapter capacity. r=8 is still tiny relative to the base
# model and is a reasonable first value for a toy binary classifier.
LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.1

# ESM-2 uses BERT-style attention module names. Targeting query/value is the
# classic low-memory LoRA recipe: train a small number of attention projection
# matrices while leaving the base model frozen.
TARGET_MODULES = ["query", "value"]

# Small per-device batches are important on older Macs. Gradient accumulation
# lets us simulate a larger effective batch without storing it all at once.
PER_DEVICE_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
NUM_EPOCHS = 3
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1

# Balanced class weights compensate for class-count differences. This multiplier
# intentionally pushes the model to penalize missed class-1 examples a little
# more strongly, because Experiment #2 had low class-1 recall.
CLASS_1_WEIGHT_MULTIPLIER = 1.25

OUTPUT_DIR = "./esm2-lora-training-output"
ADAPTER_SAVE_DIR = "./lora-esm2-adapter"
SEED = 42


def parse_args() -> argparse.Namespace:
    """Parse experiment settings that should vary between local runs."""
    parser = argparse.ArgumentParser(
        description="Fine-tune ESM-2 with LoRA for binary protein classification.",
    )
    parser.add_argument(
        "--subset-size",
        type=int,
        default=TOY_SUBSET_SIZE,
        help="Number of shuffled dataset rows to use before the 80/20 split.",
    )
    parser.add_argument(
        "--class-1-weight",
        type=float,
        default=CLASS_1_WEIGHT_MULTIPLIER,
        help="Extra multiplier applied to the balanced class-1 loss weight.",
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help="Trainer output/checkpoint directory.",
    )
    parser.add_argument(
        "--adapter-save-dir",
        default=ADAPTER_SAVE_DIR,
        help="Directory where final LoRA adapter weights and tokenizer are saved.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Fail early for invalid local experiment settings."""
    if args.subset_size <= 0:
        raise ValueError("--subset-size must be > 0")
    if args.class_1_weight <= 0:
        raise ValueError("--class-1-weight must be > 0")


def get_device_name() -> str:
    """Return the best available local device name for informational logging."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def set_seed(seed: int) -> None:
    """Make this toy run mostly reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def clear_mps_cache() -> None:
    """Release cached MPS memory at safe boundaries on Apple Silicon."""
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def build_dummy_dataset(num_examples: int = 100) -> DatasetDict:
    """
    Build a tiny offline fallback dataset.

    This is not scientifically meaningful; it exists only to prove that the
    tokenizer/model/Trainer/LoRA save path works when the Hub is unreachable.
    Labels are balanced deterministically so train/eval splits contain both
    classes more reliably than fully random labels.
    """
    amino_acids = "ACDEFGHIKLMNPQRSTVWY"
    sequences = []
    labels = []

    for i in range(num_examples):
        sequence_length = random.randint(8, 64)
        sequence = "".join(random.choice(amino_acids) for _ in range(sequence_length))
        sequences.append(sequence)
        labels.append(i % NUM_LABELS)

    dataset = Dataset.from_dict({"text": sequences, "labels": labels})
    return dataset.train_test_split(test_size=0.2, seed=SEED)


def load_toy_dataset(subset_size: int) -> DatasetDict:
    """
    Load a small, real protein dataset from the Hub, with an offline fallback.

    The source dataset appears ordered/grouped by label, so we shuffle before
    selecting a small subset. Without the shuffle, the first N rows may contain
    only one class, which would make binary classification training invalid.
    """
    try:
        print(f"Loading real dataset from Hugging Face Hub: {DATASET_NAME}")
        raw_dataset = load_dataset(DATASET_NAME, split="train")

        effective_subset_size = min(subset_size, len(raw_dataset))
        dataset = (
            raw_dataset.shuffle(seed=SEED)
            .select(range(effective_subset_size))
            .rename_column("sequence", "text")
            .rename_column("solubility", "labels")
        )

        # Keep only the columns this script needs. This prevents accidental
        # extra dataset fields from being passed through to the model later.
        keep_columns = {"text", "labels"}
        drop_columns = [col for col in dataset.column_names if col not in keep_columns]
        if drop_columns:
            dataset = dataset.remove_columns(drop_columns)

        return dataset.train_test_split(test_size=0.2, seed=SEED)
    except Exception as exc:
        print("Could not load the Hub dataset; falling back to dummy data.")
        print(f"Dataset loading error was: {exc}")
        return build_dummy_dataset()


def print_label_balance(dataset: DatasetDict) -> None:
    """Print class counts for train/eval splits before tokenization."""

    def summarize(labels: list[int]) -> str:
        labels_array = np.array(labels)
        class_0 = int((labels_array == 0).sum())
        class_1 = int((labels_array == 1).sum())
        total = len(labels_array)
        return f"total={total}, class_0={class_0}, class_1={class_1}"

    train_labels = list(dataset["train"]["labels"])
    eval_labels = list(dataset["test"]["labels"])
    all_labels = train_labels + eval_labels

    print("Label balance:")
    print(f"  selected subset: {summarize(all_labels)}")
    print(f"  train split:     {summarize(train_labels)}")
    print(f"  eval split:      {summarize(eval_labels)}")


def compute_class_weights(
    train_labels: list[int],
    class_1_weight_multiplier: float,
) -> torch.Tensor:
    """
    Compute weighted CrossEntropyLoss weights from the train split.

    This mirrors sklearn's balanced class-weight formula:
        total_examples / (num_classes * class_count)

    A small class-1 multiplier is applied because the previous experiment was
    too conservative about predicting class 1.
    """
    labels = np.array(train_labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=NUM_LABELS)

    if (counts == 0).any():
        raise ValueError(f"Cannot compute class weights with empty class: {counts}")

    total_examples = int(counts.sum())
    weights = total_examples / (NUM_LABELS * counts.astype(np.float32))
    weights[1] *= class_1_weight_multiplier

    print("Class weights for weighted CrossEntropyLoss:")
    print(f"  counts: class_0={int(counts[0])}, class_1={int(counts[1])}")
    print(f"  weights: class_0={weights[0]:.4f}, class_1={weights[1]:.4f}")
    print(f"  class_1_weight_multiplier={class_1_weight_multiplier}")

    return torch.tensor(weights, dtype=torch.float32)


def tokenize_dataset(dataset: DatasetDict, tokenizer: AutoTokenizer) -> DatasetDict:
    """Tokenize protein sequences into input IDs and attention masks."""

    def tokenize_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        )

    # Remove the raw text after tokenization. The label column remains because
    # it is not listed in remove_columns.
    return dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
        desc="Tokenizing protein sequences",
    )


def build_model() -> torch.nn.Module:
    """
    Load the ESM-2 sequence classifier and inject LoRA adapters.

    get_peft_model freezes the base model parameters and makes only the LoRA
    adapter weights (and sequence-classification head for this task type)
    trainable.
    """
    base_model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    return model


def safe_divide(numerator: float, denominator: float) -> float:
    """Avoid division-by-zero for small eval slices."""
    if denominator == 0:
        return 0.0
    return numerator / denominator


def compute_metrics(eval_pred: Any) -> Dict[str, float]:
    """Compute balanced metrics without adding scikit-learn/evaluate deps."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    true_negative = int(((labels == 0) & (predictions == 0)).sum())
    false_positive = int(((labels == 0) & (predictions == 1)).sum())
    false_negative = int(((labels == 1) & (predictions == 0)).sum())
    true_positive = int(((labels == 1) & (predictions == 1)).sum())

    accuracy = float((predictions == labels).mean().item())
    recall_label_0 = safe_divide(true_negative, true_negative + false_positive)
    recall_label_1 = safe_divide(true_positive, true_positive + false_negative)
    balanced_accuracy = (recall_label_0 + recall_label_1) / 2.0
    precision_label_1 = safe_divide(true_positive, true_positive + false_positive)
    f1_label_1 = safe_divide(
        2 * precision_label_1 * recall_label_1,
        precision_label_1 + recall_label_1,
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision_label_1": precision_label_1,
        "recall_label_1": recall_label_1,
        "f1_label_1": f1_label_1,
        "true_negative": float(true_negative),
        "false_positive": float(false_positive),
        "false_negative": float(false_negative),
        "true_positive": float(true_positive),
    }


def make_training_args(output_dir: str) -> TrainingArguments:
    """
    Construct TrainingArguments with compatibility across transformers versions.

    Newer transformers versions use `eval_strategy`; older versions used
    `evaluation_strategy`. Inspecting the constructor keeps the script friendly
    to whichever recent version pip installs.
    """
    signature = inspect.signature(TrainingArguments.__init__)
    strategy_arg = (
        "eval_strategy"
        if "eval_strategy" in signature.parameters
        else "evaluation_strategy"
    )

    args = {
        "output_dir": output_dir,
        strategy_arg: "epoch",
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": 5,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "warmup_ratio": WARMUP_RATIO,
        "per_device_train_batch_size": PER_DEVICE_BATCH_SIZE,
        "per_device_eval_batch_size": PER_DEVICE_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "num_train_epochs": NUM_EPOCHS,
        "load_best_model_at_end": True,
        "metric_for_best_model": "balanced_accuracy",
        "greater_is_better": True,
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "report_to": "none",
        "seed": SEED,
    }
    return TrainingArguments(**args)


def make_trainer_tokenizer_kwargs(tokenizer: AutoTokenizer) -> Dict[str, Any]:
    """
    Pass the tokenizer to Trainer using the name supported by this install.

    Transformers 5 uses `processing_class`; older Transformers versions used
    `tokenizer`. Keeping this compatibility helper avoids pinning the script to
    one exact Transformers release.
    """
    signature = inspect.signature(Trainer.__init__)
    if "processing_class" in signature.parameters:
        return {"processing_class": tokenizer}
    return {"tokenizer": tokenizer}


class WeightedLossTrainer(Trainer):
    """Trainer that injects class-weighted cross-entropy for classification."""

    def __init__(self, *args: Any, class_weights: torch.Tensor, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_function = torch.nn.CrossEntropyLoss(
            weight=self.class_weights.to(logits.device)
        )
        loss = loss_function(
            logits.view(-1, NUM_LABELS),
            labels.view(-1).to(logits.device),
        )

        if return_outputs:
            return loss, outputs
        return loss


def main() -> None:
    """Run the complete LoRA fine-tuning workflow."""
    args = parse_args()
    validate_args(args)
    set_seed(SEED)
    print(f"Using device: {get_device_name()}")
    print("Run configuration:")
    print(f"  subset_size={args.subset_size}")
    print(f"  class_1_weight={args.class_1_weight}")
    print(f"  output_dir={args.output_dir}")
    print(f"  adapter_save_dir={args.adapter_save_dir}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    dataset = load_toy_dataset(args.subset_size)
    print_label_balance(dataset)
    tokenized_dataset = tokenize_dataset(dataset, tokenizer)
    class_weights = compute_class_weights(
        list(tokenized_dataset["train"]["labels"]),
        args.class_1_weight,
    )
    clear_mps_cache()

    model = build_model()
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    training_args = make_training_args(args.output_dir)

    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        class_weights=class_weights,
        **make_trainer_tokenizer_kwargs(tokenizer),
    )

    print("Starting training...")
    trainer.train()
    clear_mps_cache()

    print("Running final evaluation...")
    metrics = trainer.evaluate()
    print(metrics)
    clear_mps_cache()

    print(f"Saving LoRA adapter to: {args.adapter_save_dir}")
    model.save_pretrained(args.adapter_save_dir)
    tokenizer.save_pretrained(args.adapter_save_dir)
    print("Done.")


if __name__ == "__main__":
    main()

---
name: PEFT LoRA ESM2 Script
overview: Create a single, heavily-commented Python script that LoRA-fine-tunes facebook/esm2_t30_150M_UR50D for binary protein sequence classification, tuned to run on limited RAM/VRAM (Apple Silicon MPS with CPU fallback), plus a requirements.txt.
todos:
  - id: requirements
    content: Create requirements.txt with torch, transformers, peft, datasets, accelerate, numpy
    status: completed
  - id: script
    content: "Write peft_esm2_lora_finetune.py: device setup, config, dummy dataset, tokenization, LoRA model, Trainer, save adapter"
    status: completed
  - id: explain
    content: Explain install/run steps and dependencies to the user in chat
    status: completed
isProject: false
---

## Goal

Produce a self-contained script, `peft_esm2_lora_finetune.py`, in the workspace root that:
- Loads `facebook/esm2_t30_150M_UR50D` for sequence classification (2 labels).
- Wraps it with a LoRA adapter via `peft`, freezing the base weights.
- Trains on a tiny toy dataset using `transformers.Trainer`.
- Saves only the LoRA adapter weights locally.
- Is safe to run on an older Mac (CPU or Apple Silicon MPS), with very small batch sizes + gradient accumulation.

## MCP authentication — done

The `huggingface-skills` MCP server has been authenticated during planning (`mcp_auth` call succeeded), so its tools are now available for use if needed later.

## Dataset decision — resolved with a real Hub dataset

`AmelieSchreiber/subcellular_localization` does not exist (confirmed via Hub search — Amelie Schreiber's public datasets are binding-site/other tasks, not this one). Instead of falling back straight to synthetic data, I searched the Hub and datasets-server API and found a real, directly-loadable dataset that fits the "binary protein sequence classification" task exactly:

- **`dmedinaortiz92/protein_solubility_class`** — 153,545 rows, single `train` split, two columns: `sequence` (string, amino acids) and `solubility` (int64, 0/1 binary label). Verified schema and sample rows via the datasets-server API.
- Note: the raw file appears grouped by label (first rows sampled were all label `1`), so the script **must `.shuffle(seed=...)` before `.select(range(N))`** when carving out a small subset, otherwise a naive toy subset could end up single-class.

Final data strategy for the script:
1. **Primary path**: `load_dataset("dmedinaortiz92/protein_solubility_class", split="train")`, `.shuffle(seed=42)`, `.select(range(N))` (e.g. `N=200`) to keep it fast/light on an older Mac, then `.rename_column("solubility", "labels")` and `.train_test_split(test_size=0.2)`.
2. **Fallback path**: if the Hub download fails (no network, dataset unavailable, etc.), the script catches the exception and falls back to the **in-memory dummy dataset**: 100 synthetic amino-acid sequences (random draws from the 20 standard residues, variable short lengths) with random binary labels, built with `datasets.Dataset.from_dict(...)`, split 80/20. This guarantees the script "just works" even fully offline.

This gives the user real biological data by default while preserving the guaranteed-to-run offline fallback originally requested.

## Script structure (`peft_esm2_lora_finetune.py`)

1. **Imports & device setup**
   - `os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"` set before importing torch-heavy libs, so unsupported MPS ops silently fall back to CPU.
   - Detect device: `"mps"` if `torch.backends.mps.is_available()` else `"cpu"` (purely informational print; `Trainer` auto-selects the accelerator).

2. **Config block** (constants at top, all commented): `MODEL_NAME = "facebook/esm2_t30_150M_UR50D"`, `DATASET_NAME = "dmedinaortiz92/protein_solubility_class"`, `NUM_LABELS = 2`, `LORA_R = 8`, `LORA_ALPHA = 16`, `LORA_DROPOUT = 0.05`, `TARGET_MODULES = ["query", "value"]` (verified as the correct attention submodule names for ESM2's BERT-style `EsmSelfAttention`), `OUTPUT_DIR`, `MAX_SEQ_LENGTH`, `TOY_SUBSET_SIZE = 200`, `PER_DEVICE_BATCH_SIZE = 2`, `GRADIENT_ACCUMULATION_STEPS = 4`, `NUM_EPOCHS`.

3. **Dataset loader** `load_toy_dataset()`:
   - Tries `load_dataset(DATASET_NAME, split="train")`, `.shuffle(seed=42)`, `.select(range(TOY_SUBSET_SIZE))`, then renames `solubility` → `labels` and `sequence` → `text` for a uniform interface.
   - Wrapped in `try/except` — on any failure (offline, Hub issue, schema change) falls back to `build_dummy_dataset()`: 100 synthetic amino-acid strings (8-64 residues, random draws from the 20-letter alphabet) with random binary labels, built via `datasets.Dataset.from_dict(...)`.
   - Either path ends with `.train_test_split(test_size=0.2, seed=42)` for train/eval splits.

4. **Tokenization**: `AutoTokenizer.from_pretrained(MODEL_NAME)`, a `tokenize_fn` operating on the `text` column using truncation/padding to `MAX_SEQ_LENGTH`, applied via `dataset.map(..., batched=True)`; use `DataCollatorWithPadding` for dynamic padding at batch time.

5. **Model + LoRA injection**:
   - `AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)`.
   - `LoraConfig(task_type=TaskType.SEQ_CLS, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, target_modules=TARGET_MODULES, bias="none")`.
   - `get_peft_model(base_model, lora_config)` — this freezes all base weights automatically and leaves only LoRA matrices + classification head trainable; call `model.print_trainable_parameters()` so the user can see the frozen/trainable split.

6. **Metrics**: small `compute_metrics(eval_pred)` using simple accuracy (numpy argmax + mean), avoiding extra dependency on `evaluate`/`scikit-learn`.

7. **TrainingArguments**: tuned for constrained hardware — `per_device_train_batch_size=2`, `per_device_eval_batch_size=2`, `gradient_accumulation_steps=4`, `num_train_epochs=3`, `eval_strategy="epoch"`, `save_strategy="epoch"`, `logging_steps=5`, `fp16=False`/`bf16=False` (unsupported/unstable on MPS + old CPUs), `load_best_model_at_end=True`, `output_dir=OUTPUT_DIR`.

8. **Trainer**: assemble with model, args, tokenized train/eval splits, data collator, `compute_metrics`; call `trainer.train()`.

9. **Save adapter**: `model.save_pretrained("./lora-esm2-adapter")` (saves only adapter weights + config, not the full base model) and save the tokenizer alongside for convenience.

10. `if __name__ == "__main__":` entry point tying the steps together, with print statements marking progress (device used, trainable param counts, final eval metrics, save location).

Every section gets explanatory comments (why LoRA, why these target modules, why these batch/accum settings for RAM-constrained Macs, why MPS fallback env var, etc.) per the user's "heavily commented" requirement.

## Supporting file

- `requirements.txt` with pinned-but-reasonable versions: `torch`, `transformers`, `peft`, `datasets`, `accelerate` (required by `Trainer`), `numpy`.

## Follow-up explanation (in chat, not a file)

After writing the code, I'll give a short summary covering:
- `pip install -r requirements.txt` (and a note that Mac users should get the default `torch` wheel, which already includes MPS support).
- `python peft_esm2_lora_finetune.py` to run.
- What to expect (small toy run, saved adapter in `./lora-esm2-adapter`).
- How to swap in a real Hub dataset later.

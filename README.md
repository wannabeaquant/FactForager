# SHROOM Hallucination Detector — README

## What I will provide

This README documents what we've implemented so far in the repository: the DeBERTa-based feature extractor and two custom heads for (1) probability/regression of hallucination and (2) binary hallucination classification; the preprocessing dataset class and a starter training script; plus small smoke tests and a sample JSON.

---

## Project summary

We built a classifier for the SHROOM hallucination detection task that simultaneously predicts:

- A calibrated probability that the model output is a hallucination (continuous value 0.0–1.0), and
- A binary label prediction (Not Hallucination vs Hallucination).

Key files implemented:

- `roberta.py` — DeBERTa feature extractor and custom heads plus a small smoke test.
- `data_preprocessing.py` — `SHROOMDataset` (PyTorch `Dataset`) to load SHROOM JSONs and tokenize inputs.
- `train.py` — simple training loop using a combined loss (MSE for probability + CrossEntropy for binary head).
- `sample_shroom_small.json` — tiny example JSON used for local preprocessing tests.
- `test_preprocess.py` — small script to verify the dataset + tokenizer produce tensors with expected shapes.

---

## Model architecture (implemented in `roberta.py`)

### Base encoder

- Pretrained DeBERTa v3 base as the feature extractor: `microsoft/deberta-v3-base` (via `DebertaV2Model`).
- Tokenizer: `DebertaV2Tokenizer.from_pretrained('microsoft/deberta-v3-base')` (module-level `tokenizer`).

### Custom heads

- `HallucinationDetectionHead` (PyTorch `nn.Module`):
  - `probability_head`: Linear(hidden -> 256) → ReLU → Dropout(0.1) → Linear(256 -> 1) → Sigmoid. Returns float in [0,1].
  - `binary_head`: Linear(hidden -> 256) → ReLU → Dropout(0.1) → Linear(256 -> 2). Returns logits for [Not Hallucination, Hallucination].

### Overall `SHROOMDetector`

- Loads DeBERTa, extracts the [CLS] representation (first token of `last_hidden_state`), passes that to the two heads, and returns `(prob_score, binary_logits)`.

---

## Input preprocessing approach (implemented in `data_preprocessing.py`)

SHROOM datapoints include `src`, `tgt`, `hyp`, and `ref` which indicates which fields should be used as the semantic reference. The implemented `SHROOMDataset` follows this scheme:

- If `ref == 'tgt'` → input: `tgt [SEP] hyp`
- If `ref == 'src'` → input: `src [SEP] hyp`
- If `ref == 'either'` (or otherwise) → input: `src [SEP] tgt [SEP] hyp`

Tokenization settings:

- Uses `DebertaV2Tokenizer`.
- `truncation=True`, `padding='max_length'`, and `max_length` is an argument to `SHROOMDataset` (default 512 in code; examples use 256 or 64 for quick tests).
- Returned tensors per item: `input_ids`, `attention_mask`, `prob_target` (float), `binary_target` (0/1 long).

Notes on the targets:

- `prob_target` is read from the JSON field `p(Hallucination)` (float in [0,1]).
- `binary_target` is derived from `label` being `Hallucination` (1) or `Not Hallucination` (0).

---

## Training (what `train.py` implements)

- Losses:
  - Probability head: MSELoss between predicted probability and `p(Hallucination)`.
  - Binary head: CrossEntropyLoss on the two-class logits.
  - Combined loss: `prob_loss + binary_loss` (equal weighting by default).
- Optimizer: AdamW with lr=2e-5 (example).
- Checkpointing: saves `model_epoch_{n}.pt` after each epoch.
- Example hyperparameters in the file: batch_size=8, 3 epochs, max_length=256.

Engineering notes and assumptions:

- The model returns `prob_score` as a 1-D tensor shape `[batch]` (after squeeze) and `binary_logits` shape `[batch, 2]`.
- To get binary probabilities from logits, apply softmax: `torch.softmax(logits, dim=-1)`.
- We use `MSELoss` for probability calibration; alternative choices include `BCEWithLogits` (if predicting logits) or a proper calibration loss (e.g., Brier score — which is equivalent to MSE for probabilistic labels).

---

## Quick usage and local tests

Prereqs (install in your venv or globally):

```cmd
pip install torch transformers tqdm
```

(Use the appropriate `torch` wheel for CUDA if needed).

Run the DeBERTa + heads smoke test (this may download weights):

```cmd
python "c:\CS\Hackathons\Hack LLM\roberta.py"
```

Expected output (example):

- A printed line that model weights loaded.
- `prob:` tensor([...]) and `logits:` tensor([...]).

Run the preprocessing smoke test:

```cmd
python "c:\CS\Hackathons\Hack LLM\test_preprocess.py"
```

Expected output (example):

- `Keys: ['input_ids', 'attention_mask', 'prob_target', 'binary_target']`
- Shapes printed for each tensor, e.g. `torch.Size([1, 64])` for `input_ids` when batch_size=1 and max_length=64.

Run the training example (small run):

```cmd
python "c:\CS\Hackathons\Hack LLM\train.py"
```

- Ensure you have a real `train.model-agnostic.json` with labels in the working directory or change the path in `train.py` to `sample_shroom_small.json` for a toy run.

---

## Files and purpose (short)

- `roberta.py` — model, heads, tokenizer, and smoke test.
- `data_preprocessing.py` — `SHROOMDataset` and tokenizer import.
- `train.py` — training loop, optimizer, loss functions.
- `sample_shroom_small.json` — tiny example dataset for quick functional tests.
- `test_preprocess.py` — verifies dataset + tokenization.

---

## Edge cases and notes

- Some SHROOM instances may omit `tgt` for certain tasks (e.g., PG). `SHROOMDataset.prepare_input` uses `.get()` and falls back to available fields.
- Long inputs: the tokenizer truncates to `max_length`. You should choose `max_length` based on the longest meaningful combination of fields (recommended: 256–512 depending on GPU memory).
- Tokenizer special tokens: We include explicit `[SEP]` tokens in constructed text because the dataset examples used separators; the tokenizer will map them appropriately. If you prefer token-type-aware pairing, consider using the tokenizer's `encode_plus` with `text` vs `text_pair` instead of manual `[SEP]` insertion.

---

## Next steps and recommendations

1. Add a proper training/validation split and evaluation metrics:
   - Accuracy (binary), AUROC, F1, and Pearson/Spearman correlation between predicted prob and `p(Hallucination)`.
2. Implement weighted loss or hyperparameter for combining the two losses.
3. Add calibration-specific loss or post-hoc calibration (Platt scaling / isotonic) to improve probability quality.
4. Add CLI args to `train.py` (argparse) and checkpoint management (resume, best-by-metric).
5. Add a unit test or CI job to run the small `sample_shroom_small.json` training for a smoke check.

---

## Requirements coverage (mapping)

- "Custom heads" — Done (`roberta.py`: `HallucinationDetectionHead`).
- "prepare_input" logic — Done (`roberta.py` and `data_preprocessing.py`).
- "SHROOMDetector using DeBERTa" — Done (`roberta.py`).
- "Dataset and DataLoader" — Done (`data_preprocessing.py` and sample/test file).
- "Training script with combined loss" — Done (`train.py`, example loop).

---

## Troubleshooting

- If the tokenizer or model download stalls, ensure network connectivity and that `transformers` can write to the cache directory (usually `~/.cache/huggingface`).
- If GPU memory errors occur, lower `batch_size` or `max_length`, or use gradient accumulation.

---

## Contact and next action

If you want I will:

- Add evaluation metrics and save the best checkpoint by validation metric, or
- Implement a small CLI for `train.py` and add a `requirements.txt` with pinned versions.

Pick one next step and I will implement it.

---

## Stream B (Data, Evaluation & CI) — Quick instructions

What I added in Stream B:

- Robust `data_preprocessing.py` with deterministic augmentations (swap_src_tgt, synonym_replace, back_translation placeholder) and `get_tokenizer()` lazy loader.
- `evaluation/metrics.py` and `evaluation/eval_runner.py` to compute Pearson/Spearman, Brier, AUROC, Accuracy, and F1 and to produce predictions.
- `calibration/temperature_scaling.py` with a TemperatureScaler (fit/predict) and defensive checks.
- `models/base_model.py` containing `SHROOMDetector` and heads (keeps the forward signature compatible).
- `load_model.py` evaluation runner that accepts an optional checkpoint path and writes `predictions.json`.
- `scripts/nltk_setup.py` helper to download WordNet for synonym replacement.

Running evaluation locally (CPU-friendly):

1. (Optional) Prepare WordNet for synonym augmentation:

```powershell
& .\.venv\Scripts\python.exe scripts\nltk_setup.py
```

2. Run the evaluation runner (no checkpoint uses a DummyDetector):

```powershell
python load_model.py [optional_checkpoint_path]
```

This will write `predictions.json` with entries like:

```json
[
  {
    "id": "example_id",
    "p(Hallucination)": 0.1234,
    "label": "Not Hallucination"
  }
]
```

Local usage notes

- `pytest -q` runs the lightweight tests in `tests/`. The tests use a fallback tokenizer and avoid heavy model downloads.
- If you want synonym replacement to use WordNet locally, run:

  ```powershell
  python scripts/nltk_setup.py
  ```

Integration with Stream A

- `models/base_model.py` exposes `SHROOMDetector` with forward(input_ids, attention_mask) -> (prob_score, binary_logits) which the evaluation runner expects.
- Stream A should call `get_tokenizer()` from `data_preprocessing.py` to ensure tokenization is consistent with Stream B.

Local quick runner

- A convenience script `scripts/run_all_local.py` runs (optionally) the nltk setup, then `load_model.py`, then `pytest -q`.

  ```powershell
  # run everything, including nltk setup
  python scripts/run_all_local.py --nltk
  # run everything except nltk setup
  python scripts/run_all_local.py
  ```

# QLoRA Contract Review

![Python](https://img.shields.io/badge/Python-3.x-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow) ![PEFT](https://img.shields.io/badge/PEFT-QLoRA-green)

QLoRA fine-tuning of **Qwen/Qwen3-4B-Instruct-2507** for evidence-grounded contract clause review: given a contract excerpt and a review question, the model returns strict JSON containing either the exact supporting text spans or `not_found` — no paraphrasing, no inference beyond the excerpt, and no legal advice.

## Overview

Contract review often requires locating specific clauses (for example, renewal or change-of-control provisions) inside long documents and citing the exact wording. General-purpose LLMs can paraphrase, hallucinate clauses that are not present, or return free-form text that is hard to consume programmatically.

This project fine-tunes a 4B instruction model to behave like a strict evidence extractor:

- Input: a review question plus a contract excerpt.
- Output: exactly one JSON object with `status` and `matches`.
- `matches` must be exact spans copied from the excerpt.
- If no labelled evidence is present, the model must return `not_found` with an empty list.

## Approach

The base model is loaded in 4-bit and adapted with LoRA (QLoRA), so training fits on a single Google Colab Tesla T4 GPU. Training uses completion-only loss, so the model is only penalised for the JSON answer, not for the prompt.

| Component | Setting |
|---|---|
| Base model | `Qwen/Qwen3-4B-Instruct-2507` |
| Quantisation | 4-bit NF4 with double quantisation (bitsandbytes) |
| Compute dtype | bf16 where supported, otherwise fp16 (fp16 on Tesla T4) |
| LoRA rank (r) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Gradient checkpointing | Enabled |
| Loss | Completion-only (prompt masked) |

## Dataset

Data is built from the [CUAD](https://huggingface.co/datasets/theatticusproject/cuad) contract dataset (`theatticusproject/cuad`, `CUAD_v1/CUAD_v1.json`).

- Four clause categories: **Renewal Term**, **Notice Period To Terminate Renewal**, **Termination For Convenience**, and **Change Of Control**.
- Contracts are windowed into 240-word excerpts (stride 120). For each gold answer span, a window containing the whole span is chosen as a `found` example; an excerpt without a gold span is used as a `not_found` example.
- Examples whose answers cannot be aligned to the excerpt, or that exceed the token limits (max length 1,024; max answer 210 tokens), are skipped rather than silently trained on.
- Contracts are split **before** balancing (80/10/10 by contract), so no contract can leak across train/validation/test. This produced 2,740 windowed examples before balancing.
- Each split is then balanced by capping every (category, status) bin: 75 per bin for train and 12 per bin for validation/test.

| Split | Contracts | Examples |
|---|---:|---:|
| Train | 408 | 600 |
| Validation | 51 | 91 |
| Test (held out) | 51 | 92 |

The training split is evenly balanced: 75 `found` and 75 `not_found` examples for each of the four categories.

## Training configuration

| Hyperparameter | Value |
|---|---|
| Framework | TRL `SFTTrainer` + PEFT |
| Epochs | 1 (75 optimiser steps) |
| Per-device batch size | 1 |
| Gradient accumulation | 8 (effective batch size 8) |
| Learning rate | 1e-4, cosine schedule |
| Warmup ratio | 0.03 |
| Weight decay | 0.01 |
| Max grad norm | 0.3 |
| Optimiser | `paged_adamw_8bit` |
| Max sequence length | 1,024 |
| Evaluation / checkpointing | Every 50 steps; best model selected by validation loss |
| Seed | 42 |
| Hardware | Google Colab, Tesla T4 |

Recorded training progress from the notebook:

| Step | Training loss | Validation loss | Mean token accuracy |
|---:|---:|---:|---:|
| 50 | 0.0369 | 0.0689 | 0.979 |
| 75 | 0.0291 | 0.0577 | 0.983 |

The trained adapter and tokenizer are saved to Google Drive (`ContractReviewQLoRA/adapter`). Adapter weights and checkpoints are **not** included in this repository.

## Output format

Evidence present:

```json
{"status": "found", "matches": ["<exact span copied from the excerpt>"]}
```

No evidence present:

```json
{"status": "not_found", "matches": []}
```

Generation is deterministic (greedy decoding, `do_sample=False`, up to 210 new tokens).

## Evaluation

`evaluate_saved_adapter.ipynb` evaluates the already-trained adapter without retraining: it loads the quantised base model once, generates predictions on the 92-example held-out test split, attaches the saved adapter, and generates again, so base and QLoRA outputs are directly comparable.

Metrics computed for both models:

- Strict/parseable JSON rate and schema-valid rate
- Status accuracy, precision/recall/F1 for `found`, and macro F1 across categories
- Evidence exact-match rate and evidence token F1
- Grounded-span rate (predicted spans verified as substrings of the source excerpt)
- False-found rate on gold-empty examples
- Per-category precision/recall/F1, plus manual success/failure inspection

> **Status:** final base-vs-QLoRA scoring is still in progress, so no headline evaluation metrics are claimed yet. The training/validation losses above are taken directly from the notebook outputs.

## How to run

1. Open `qlora_contract_review.ipynb` in Google Colab.
2. Select a GPU runtime (the notebook was run on a Tesla T4): **Runtime → Change runtime type → T4 GPU**.
3. Run the cells in order. The notebook installs its dependencies (`transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `datasets`), mounts Google Drive, downloads CUAD from Hugging Face, builds the splits, and trains the adapter.
4. To evaluate without retraining, open `evaluate_saved_adapter.ipynb` and run it against the saved adapter and test split in Drive.

Note: the notebook contains some exploratory/duplicate cells from the original working session (marked as placeholders); the corrected data-building and training cells are the ones that produced the final splits and adapter.

## Tech stack

- Python, PyTorch
- Hugging Face Transformers, PEFT, TRL, Datasets, bitsandbytes
- Qwen3-4B-Instruct-2507, CUAD dataset
- scikit-learn, pandas (evaluation)
- Google Colab (Tesla T4)

## Project structure

```text
.
├── qlora_contract_review.ipynb    # Data building, QLoRA training, evaluation design
├── evaluate_saved_adapter.ipynb   # Base vs saved-adapter evaluation (no retraining)
└── README.md
```

Data splits, checkpoints and the trained adapter are stored in Google Drive and are intentionally not committed here.

## Limitations and future work

- Only four CUAD clause categories and 600 training examples; broader category coverage and more data would likely improve robustness.
- Excerpts are 240-word windows, so clauses spanning longer contexts may be missed.
- Final held-out base-vs-adapter metrics are pending; completing and publishing them is the next step.
- Possible extensions: larger LoRA rank, more epochs with early stopping, additional clause categories, and a small inference API/demo.
- This is an evidence-extraction aid, not legal advice; outputs should be reviewed by a qualified professional.

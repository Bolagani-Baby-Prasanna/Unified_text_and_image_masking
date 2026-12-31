# LayoutLMv3 Studio — Offline Document Intelligence

A modular, **100% offline-capable** document intelligence application that processes **single or multiple document images and PDFs** using **Microsoft LayoutLMv3** internally for layout-aware document understanding, performs **text summarization** and **question answering with bounding-box citations**, stores extracted content in **structured formats** (`SQLite`, `JSON`, `CSV`, `Markdown`, and `.npz` embeddings), and lets you **swap any model** live or via config.

---

## Key Features

- **Genuine Internal LayoutLMv3 Processing** — Feeds the actual document page image + OCR word tokens + normalized `0..1000` 2D bounding boxes directly into `microsoft/layoutlmv3-base` (or any LayoutLMv3 fine-tuned checkpoint). Extracts multimodal block embeddings (768-dim), refines block importance scores, and optionally extracts entity labels when a token-classification checkpoint is selected.
- **Single or Multi-Document Upload** — Drag & drop one or multiple images (`PNG, JPG, JPEG, WEBP, BMP, TIFF`) and/or multi-page `PDF` files in a single batch.
- **Layout-Aware Text Summarization** — Built-in zero-download offline layout-weighted extractive summarizer (uses LayoutLMv3 importance scores, titles/headers, TF-IDF, and MMR diversity) **plus** pluggable Hugging Face seq2seq models (`Falconsai/text_summarization`, `sshleifer/distilbart-cnn-6-6`, `facebook/bart-large-cnn`, or any custom local/HF model).
- **Grounded Question Answering (Single or Multi-Document)** — Built-in offline LayoutLMv3 Hybrid QA (fuses structured Key-Value matching, BM25, LayoutLMv3 multimodal embedding coherence, and intent rules) **plus** pluggable Hugging Face extractive QA (`deepset/roberta-base-squad2`, `distilbert-base-cased-distilled-squad`) or Document VQA (`impira/layoutlm-document-qa`). Clicking any citation jumps to the page and pulse-highlights the exact evidence box!
- **100% Offline Ready** — Zero external CDNs in the UI, `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` / `local_files_only=True` toggle, local EasyOCR weights (`~/.EasyOCR/model`), and locally cached `microsoft/layoutlmv3-base`.
- **Structured Storage & Exports** — Persists every document, layout block, key-value pair, and QA history in local SQLite (`data/documents.db`), LayoutLMv3 block embeddings in `data/embeddings/*.npz`, and automatically writes:
  - `*_structured.json` (complete document tree, tokens, bboxes, layout blocks, K/V, tables, summary)
  - `*_blocks.csv` (reading-order layout blocks with pixel & 0–1000 bboxes)
  - `*_key_values.csv` (extracted form fields)
  - `*_structured.md` (clean layout-preserving Markdown)
- **Easy Code & Model Flexibility** — Clean modular Python architecture + editable `config/models.json` + live **Model Settings** UI panel supporting custom local folder paths or Hugging Face repo IDs.

---

## Quick Start

### Option 1: One-Click Windows Launcher

Double-click `run.bat` (or run `.\start.ps1` in PowerShell).

### Option 2: Command Line (using the `layoutlm` conda environment)

```powershell
conda activate layoutlm
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Then open **http://127.0.0.1:8000** in your browser.

---

## Project Structure

```text
config/
  models.json                     # Central model catalog, active selection, offline toggle
backend/
  main.py                         # FastAPI REST API + static UI hosting
  core/
    config.py                     # Config loader/saver + HF offline env management
    schemas.py                    # Pydantic schemas for structured output
    model_registry.py             # Dynamic lazy model loader, switcher & cache checker
  pipeline/
    ingestion.py                  # Multi-image & multi-page PDF ingestion (PyMuPDF)
    ocr_engine.py                 # Pluggable OCR: PyMuPDF native, EasyOCR, Tesseract
    structure_extractor.py        # Column detection, reading order, block typing, K/V, tables
    layoutlmv3_processor.py       # Real LayoutLMv3 multimodal encoder & salience scorer
    summarizer.py                 # Offline layout-extractive + pluggable HF seq2seq
    qa_engine.py                  # Offline LayoutLMv3 hybrid QA + pluggable HF QA / DocVQA
    document_pipeline.py          # End-to-end pipeline orchestrator
  storage/
    store.py                      # SQLite DB + JSON/CSV/Markdown exporters + .npz embeddings
frontend/
  index.html                      # Self-contained offline UI (no external CDNs)
  styles.css                      # Responsive modern styling
  app.js                          # Upload, interactive bbox viewer, summary, QA, data, settings
scripts/
  download_models.py              # CLI to pre-cache HF models for air-gapped offline use
  create_sample_docs.py           # Generates sample invoice & technical report images
data/                             # Created automatically: uploads, exports, documents.db, embeddings
```

---

## Switching or Customizing Models

You can swap models **without editing code** in two ways:

1. **UI:** Open the **Model Settings** tab, choose any preset or enter a custom Hugging Face model ID / local folder path, and click **Save & Apply Settings**.
2. **Config file:** Edit `config/models.json` directly.

### Pre-downloading Additional Models for Offline Use

While connected to the internet, run:

```powershell
python scripts/download_models.py --list
python scripts/download_models.py falconsai-summarizer distilbert-squad
python scripts/download_models.py --custom nielsr/layoutlmv3-finetuned-funsd
```

Downloaded models are saved inside `models/` and automatically detected as **Offline Ready** in the UI.

---

## Generating Sample Test Documents

```powershell
python scripts/create_sample_docs.py
```

This writes `samples/sample_invoice.png` and `samples/sample_report.png` so you can immediately test multi-document upload, layout visualization, summarization, and cross-document Q&A.

# Step 1 — Baseline: LayoutLMv3-base fine-tuned on FUNSD

This is the first milestone of the project. Goal: get a working baseline
number before touching the unified-masking pretraining objective ourselves.

## What this does

- Downloads the FUNSD dataset (forms with words, bounding boxes, and entity
  labels already extracted — no OCR step needed for this stage).
- Loads the **off-the-shelf** `microsoft/layoutlmv3-base` checkpoint
  (already pretrained with unified text-image masking by its original
  authors).
- Fine-tunes it for token classification (entity extraction: header,
  question, answer, other).
- Reports precision/recall/F1 — this is our **baseline row** for the
  final results table.

## Setup (on your GPU machine)

```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

If you have a CUDA GPU, install the matching PyTorch build first from
https://pytorch.org/get-started/locally/ before `pip install -r requirements.txt`,
so `torch` picks up CUDA support instead of the CPU-only wheel.

## Run

```bash
python train_baseline.py
```

You should see:

```
CUDA available: True
GPU: <your GPU name>
Loading FUNSD dataset...
...

eval_f1: 0.XX
eval_precision: 0.XX
eval_recall: 0.XX
```

Write these numbers down — they go in your report as "Baseline (no
additional pretraining)".

## Notes / things to expect

- First run downloads the FUNSD dataset (~50MB) and the LayoutLMv3-base
  weights (~500MB) from Hugging Face — needs internet access once.
- Default `max_steps=1000` is a quick run (~15-30 min on a single consumer
  GPU). For a stronger baseline to compare against later, raise
  `max_steps` to ~2000-3000 in `train_baseline.py`.
- If you hit a CUDA out-of-memory error, lower
  `per_device_train_batch_size` from 2 to 1.

## What comes after this (Step 2, not in this script yet)

Once this baseline number is recorded, the next milestone is:

1. Collect an unlabeled in-domain document corpus (or use a subset of
   IIT-CDIP).
2. Implement the continued-pretraining loop with the three losses (MLM +
   MIM + word-patch alignment) on top of this same checkpoint.
3. Re-run this exact fine-tuning script on the continued-pretrained
   checkpoint instead of the vanilla one, and compare F1 against this
   baseline.

Let me know once Step 1 gives you numbers and we'll move to Step 2.

# Unified_text_and_image_masking

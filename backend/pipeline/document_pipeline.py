"""End-to-end document processing orchestrator.

Flow:
  1. Ingestion (multi-image / multi-page PDF -> normalized PNG page images)
  2. OCR Extraction (PyMuPDF native / EasyOCR / Tesseract) -> words + bounding boxes
  3. Layout Structure Extraction (columns, reading order, typed blocks, K/V, tables)
  4. LayoutLMv3 Multimodal Processing (image + words + 0..1000 bboxes -> hidden embeddings & salience)
  5. Text Summarization (offline layout-extractive OR pluggable HF seq2seq)
  6. Persistence (SQLite + LayoutLMv3 .npz embeddings + JSON/CSV/Markdown exports)
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np

from backend.core.config import get_effective_model_id, load_config, resolve_path
from backend.core.schemas import KeyValuePair, PageData, StructuredDocument
from backend.pipeline.ingestion import ingest_files
from backend.pipeline.layoutlmv3_processor import process_page_with_layoutlmv3
from backend.pipeline.ocr_engine import extract_words
from backend.pipeline.structure_extractor import extract_page_structure
from backend.pipeline.summarizer import summarize_document
from backend.storage.store import save_block_embeddings, save_document

logger = logging.getLogger(__name__)


def process_documents(
    file_paths: List[Tuple[str, Path]],
    title: str = "",
    run_layoutlmv3: bool = True,
) -> StructuredDocument:
    """Process one or multiple document images/PDFs into a unified StructuredDocument."""
    t0 = time.perf_counter()
    cfg = load_config()
    offline_mode = bool(cfg.get("offline_mode", True))
    ocr_choice = cfg.get("active", {}).get("ocr_engine", "auto")
    layout_entry = get_effective_model_id("layout")

    doc_id = f"doc_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    doc_dir = resolve_path("upload_dir") / doc_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ingest pages
    ingested_pages = ingest_files(file_paths, output_dir=doc_dir)
    if not ingested_pages:
        raise ValueError("No readable pages were extracted from the uploaded files.")

    pages: List[PageData] = []
    all_kvs: List[KeyValuePair] = []
    ocr_engines_used = set()
    all_emb_ids: List[str] = []
    all_emb_vecs: List[np.ndarray] = []
    actual_layout_model = layout_entry["model_id"]

    # 2–4. Process each page with OCR + Layout Structure + LayoutLMv3
    for ip in ingested_pages:
        raw_tokens, engine_used = extract_words(
            ip.image,
            engine=ocr_choice,
            native_words=ip.native_words,
            offline_mode=offline_mode,
        )
        ocr_engines_used.add(engine_used)

        raw_text = " ".join(t.text for t in raw_tokens)
        ordered_tokens, blocks, kvs, tables, ordered_text = extract_page_structure(
            raw_tokens, ip.width, ip.height, ip.page_number
        )

        lm_stats = {"processed": False}
        if run_layoutlmv3 and ordered_tokens and blocks:
            try:
                lm_stats, blk_embs = process_page_with_layoutlmv3(ip.image, ordered_tokens, blocks)
                actual_layout_model = lm_stats.get("model_id", actual_layout_model)
                for bid, vec in blk_embs.items():
                    all_emb_ids.append(bid)
                    all_emb_vecs.append(vec)
            except Exception as exc:
                logger.warning("LayoutLMv3 processing error on page %d: %s", ip.page_number, exc)
                lm_stats = {"processed": False, "error": str(exc)}

        page_data = PageData(
            page_number=ip.page_number,
            source_filename=ip.source_filename,
            image_filename=ip.image_filename,
            width=ip.width,
            height=ip.height,
            ocr_engine_used=engine_used,
            raw_text=raw_text,
            ordered_text=ordered_text,
            word_count=len(ordered_tokens),
            layoutlmv3_processed=bool(lm_stats.get("processed", False)),
            layoutlmv3_model=lm_stats.get("model_id") if lm_stats.get("processed") else None,
            layoutlmv3_stats=lm_stats,
            tokens=ordered_tokens,
            blocks=blocks,
            key_values=kvs,
            tables=tables,
        )
        pages.append(page_data)
        all_kvs.extend(kvs)

    # Determine document title from user input, detected title block, or filename
    doc_title = title.strip()
    if not doc_title:
        for p in pages:
            for b in p.blocks:
                if b.block_type == "title" and 2 <= len(b.text) <= 90:
                    doc_title = b.text
                    break
            if doc_title:
                break
    if not doc_title:
        doc_title = Path(file_paths[0][0]).stem if len(file_paths) == 1 else f"Collection ({len(file_paths)} files)"

    combined_text = "\n\n---\n\n".join(
        f"[Page {p.page_number} - {p.source_filename}]\n{p.ordered_text}" for p in pages
    )
    total_words = sum(p.word_count for p in pages)

    # 5. Generate layout-aware summary
    summary = summarize_document(pages, all_kvs, max_sentences=5, style="balanced")

    elapsed = round(time.perf_counter() - t0, 2)
    doc = StructuredDocument(
        doc_id=doc_id,
        title=doc_title,
        created_at=datetime.now(timezone.utc).isoformat(),
        source_files=[name for name, _ in file_paths],
        page_count=len(pages),
        total_words=total_words,
        layout_model_used=actual_layout_model,
        ocr_engines_used=sorted(ocr_engines_used),
        offline_mode=offline_mode,
        processing_time_sec=elapsed,
        pages=pages,
        key_values=all_kvs,
        combined_text=combined_text,
        summary=summary,
    )

    # 6. Persist SQLite + exports + LayoutLMv3 embeddings
    doc = save_document(doc)
    if all_emb_ids and all_emb_vecs:
        save_block_embeddings(doc.doc_id, all_emb_ids, np.stack(all_emb_vecs, axis=0))

    return doc

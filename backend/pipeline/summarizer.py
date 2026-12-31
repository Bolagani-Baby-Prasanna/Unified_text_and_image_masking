"""Layout-aware document summarization (offline built-in + pluggable HF seq2seq)."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

from backend.core.config import get_effective_model_id
from backend.core.model_registry import registry
from backend.core.schemas import DocumentSummary, KeyValuePair, LayoutBlock, PageData

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "or", "but", "not", "can", "may",
    "shall", "also", "such", "been", "being", "which", "who", "when", "where",
    "their", "there", "they", "our", "your", "we", "you", "all", "any", "into",
    "more", "most", "other", "than", "then", "them", "only", "over", "after",
    "before", "about", "between", "under", "during", "through", "should", "would",
}

_SENT_SPLIT_RE = re.compile(
    r"(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bProf)(?<!\bSr)(?<!\bJr)"
    r"(?<!\bSt)(?<!\bInc)(?<!\bLtd)(?<!\bPvt)(?<!\bCo)(?<!\bNo)(?<!\bvs)"
    r"(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+(?=[A-Z0-9])"
)


def _tokenize(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(w) > 2 and w not in _STOPWORDS]


def _split_sentences(text: str) -> List[str]:
    # Normalize OCR underscore artifacts into clean sentence breaks
    clean = re.sub(r"\s*_\s*", ". ", text)
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return []
    parts = _SENT_SPLIT_RE.split(clean)
    return [p.strip().rstrip("_") for p in parts if len(p.strip().split()) >= 4]


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _build_section_groups(pages: List[PageData]) -> List[Tuple[str, int, List[LayoutBlock]]]:
    """Group reading-order blocks under their nearest preceding title/header."""
    sections: List[Tuple[str, int, List[LayoutBlock]]] = []
    current_title = "Document Overview"
    current_page = 1
    current_blocks: List[LayoutBlock] = []

    for page in pages:
        for blk in page.blocks:
            if blk.block_type == "footer":
                continue
            if blk.block_type in ("title", "header") and len(blk.text.split()) <= 14:
                if current_blocks:
                    sections.append((current_title, current_page, current_blocks))
                    current_blocks = []
                current_title = blk.text.strip()
                current_page = page.page_number
            else:
                current_blocks.append(blk)

    if current_blocks:
        sections.append((current_title, current_page, current_blocks))
    return sections


def _extractive_layout_summarize(
    pages: List[PageData],
    key_values: List[KeyValuePair],
    max_sentences: int = 5,
    style: str = "balanced",
) -> DocumentSummary:
    """Zero-download offline summarizer driven by LayoutLMv3 block importance & TF-IDF."""
    if style == "concise":
        target_sents = max(2, min(4, max_sentences))
    elif style == "detailed":
        target_sents = max(6, min(12, max_sentences + 3))
    else:
        target_sents = max(3, min(8, max_sentences))

    # Collect candidate sentences with layout metadata from LayoutLMv3-scored blocks
    candidates: List[Dict[str, Any]] = []
    all_doc_tokens: List[List[str]] = []

    for page in pages:
        for blk in page.blocks:
            if blk.block_type in ("footer", "title"):
                continue
            if blk.block_type == "header" and len(blk.text.split()) <= 10:
                continue
            sents = _split_sentences(blk.text)
            if not sents and blk.block_type in ("paragraph", "list_item", "key_value") and len(blk.text.split()) >= 5:
                sents = [blk.text.strip()]
            for s_idx, sent in enumerate(sents):
                toks = _tokenize(sent)
                if not toks:
                    continue
                all_doc_tokens.append(toks)
                candidates.append({
                    "sentence": sent,
                    "tokens": toks,
                    "token_set": set(toks),
                    "page": page.page_number,
                    "block_id": blk.id,
                    "block_type": blk.block_type,
                    "layout_importance": float(blk.importance_score),
                    "reading_order": blk.reading_order,
                    "is_lead": (s_idx == 0),
                })

    if not candidates:
        fallback = " ".join(p.ordered_text for p in pages).strip()[:500]
        return DocumentSummary(
            model_used="builtin:layout-extractive (LayoutLMv3-weighted)",
            method="layout-extractive",
            overview=fallback or "No readable text found to summarize.",
            key_points=[],
            section_summaries=[],
            metadata_highlights=[{"key": kv.key, "value": kv.value} for kv in key_values[:8]],
            stats={"candidate_sentences": 0, "selected_sentences": 0},
        )

    # Compute TF-IDF importance across sentences
    tf = Counter(t for row in all_doc_tokens for t in row)
    n_sents = len(all_doc_tokens)
    df = Counter()
    for row in all_doc_tokens:
        for t in set(row):
            df[t] += 1
    max_tf = max(tf.values()) if tf else 1

    # Boost words appearing in titles & headers (strong layout prior!)
    header_terms = set()
    for p in pages:
        for b in p.blocks:
            if b.block_type in ("title", "header"):
                header_terms.update(_tokenize(b.text))

    for idx, c in enumerate(candidates):
        tfidf_score = 0.0
        for t in c["token_set"]:
            idf = math.log((n_sents + 1.0) / (df[t] + 1.0)) + 1.0
            tfidf_score += (tf[t] / max_tf) * idf
        # Normalize mildly for sentence length so very short/huge fragments don't dominate
        norm_len = max(3.0, math.sqrt(len(c["tokens"])))
        lexical = tfidf_score / norm_len

        header_overlap = len(c["token_set"] & header_terms) / max(1.0, len(c["token_set"]))
        position_bonus = 0.25 if idx == 0 else (0.12 if c["is_lead"] else 0.0)
        # Favor informative body sentences over raw tiny KV tags inside prose overview
        type_adj = 0.12 if c["block_type"] == "paragraph" else (-0.08 if c["block_type"] == "key_value" else 0.05)

        c["raw_score"] = (
            0.46 * lexical
            + 0.36 * c["layout_importance"]
            + 0.22 * header_overlap
            + position_bonus
            + type_adj
        )

    # MMR diversity selection so sentences cover different ideas across pages
    selected: List[Dict[str, Any]] = []
    remaining = list(candidates)
    while remaining and len(selected) < target_sents:
        best_item = None
        best_mmr = -1e9
        for item in remaining:
            max_sim = max((_jaccard(item["token_set"], s["token_set"]) for s in selected), default=0.0)
            # Slight bonus for covering an unrepresented page
            seen_pages = {s["page"] for s in selected}
            page_bonus = 0.08 if (len(pages) > 1 and item["page"] not in seen_pages) else 0.0
            mmr = item["raw_score"] - 0.55 * max_sim + page_bonus
            if mmr > best_mmr:
                best_mmr = mmr
                best_item = item
        if best_item is None:
            break
        selected.append(best_item)
        remaining.remove(best_item)

    # Reorder selected sentences in true reading order for coherent prose
    selected.sort(key=lambda x: (x["page"], x["reading_order"]))
    overview = " ".join(s["sentence"] for s in selected)

    # Build concise key points (top bullets / facts / high-importance items)
    key_points: List[str] = []
    seen_kp = set()
    for s in sorted(candidates, key=lambda x: x["raw_score"], reverse=True):
        txt = s["sentence"]
        if len(txt) > 220:
            txt = txt[:217].rsplit(" ", 1)[0] + "..."
        norm = txt.lower()[:60]
        if norm not in seen_kp:
            seen_kp.add(norm)
            key_points.append(f"[Page {s['page']}] {txt}")
        if len(key_points) >= min(6, max(4, target_sents)):
            break

    # Build section-by-section summaries using detected layout structure
    sections = _build_section_groups(pages)
    section_summaries: List[Dict[str, Any]] = []
    for title, pg, blks in sections[:10]:
        sec_text = " ".join(b.text for b in blks if b.block_type != "footer")
        sec_sents = _split_sentences(sec_text)
        if not sec_sents:
            snippet = sec_text[:220]
        else:
            snippet = " ".join(sec_sents[:2])
        if snippet.strip():
            section_summaries.append({
                "section": title,
                "page": pg,
                "summary": snippet.strip(),
                "block_count": len(blks),
            })

    metadata_highlights = [
        {"key": kv.key, "value": kv.value, "page": str(kv.page_number)}
        for kv in key_values[:12]
    ]

    return DocumentSummary(
        model_used="builtin:layout-extractive (LayoutLMv3-weighted)",
        method="layout-extractive",
        overview=overview,
        key_points=key_points,
        section_summaries=section_summaries,
        metadata_highlights=metadata_highlights,
        stats={
            "candidate_sentences": len(candidates),
            "selected_sentences": len(selected),
            "sections_found": len(section_summaries),
            "header_terms_used": len(header_terms),
        },
    )


def _hf_seq2seq_summarize(
    pages: List[PageData],
    key_values: List[KeyValuePair],
    max_sentences: int = 5,
    style: str = "balanced",
) -> DocumentSummary:
    """Summarize layout-ordered document text using a pluggable Hugging Face seq2seq model."""
    tokenizer, model, model_id, device = registry.get_summarizer_model()

    import torch

    # Preserve layout structure in prompt text (headers + content, excluding footers)
    parts: List[str] = []
    for p in pages:
        for b in p.blocks:
            if b.block_type == "footer":
                continue
            if b.block_type in ("title", "header"):
                parts.append(f"{b.text}.")
            else:
                parts.append(b.text)
    full_text = "\n".join(parts).strip()
    if not full_text:
        return _extractive_layout_summarize(pages, key_values, max_sentences, style)

    # Chunk by word count (~550 words per chunk for BART/T5)
    words = full_text.split()
    chunk_words = 500
    chunks = [" ".join(words[i : i + chunk_words]) for i in range(0, len(words), chunk_words)]
    if not chunks:
        chunks = [full_text]

    is_t5 = "t5" in model_id.lower() or "flan" in model_id.lower()
    if style == "concise":
        max_new = 95
        min_new = 25
    elif style == "detailed":
        max_new = 220
        min_new = 70
    else:
        max_new = 150
        min_new = 40

    chunk_summaries: List[str] = []
    with torch.no_grad():
        for ch in chunks[:8]:
            prompt = f"summarize: {ch}" if is_t5 else ch
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024 if not is_t5 else 512,
            ).to(device)
            summary_ids = model.generate(
                **inputs,
                max_new_tokens=max_new,
                min_length=min(min_new, max(10, len(ch.split()) // 3)),
                num_beams=3,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
            decoded = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()
            if decoded:
                chunk_summaries.append(decoded)

    if len(chunk_summaries) > 1:
        merged_input = " ".join(chunk_summaries)
        with torch.no_grad():
            prompt = f"summarize: {merged_input}" if is_t5 else merged_input
            inputs = tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=1024 if not is_t5 else 512
            ).to(device)
            summary_ids = model.generate(
                **inputs,
                max_new_tokens=max_new + 30,
                min_length=min_new,
                num_beams=3,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
            overview = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()
    else:
        overview = chunk_summaries[0] if chunk_summaries else ""

    # Combine abstractive overview with layout-structured key points & sections
    extractive_aux = _extractive_layout_summarize(pages, key_values, max_sentences=max_sentences, style=style)

    return DocumentSummary(
        model_used=model_id,
        method="transformers-seq2seq",
        overview=overview or extractive_aux.overview,
        key_points=extractive_aux.key_points,
        section_summaries=extractive_aux.section_summaries,
        metadata_highlights=extractive_aux.metadata_highlights,
        stats={
            "chunks_summarized": len(chunk_summaries),
            "device": device,
            "style": style,
        },
    )


def summarize_document(
    pages: List[PageData],
    key_values: List[KeyValuePair],
    max_sentences: int = 5,
    style: str = "balanced",
) -> DocumentSummary:
    """Summarize using the currently configured model (with safe offline fallback)."""
    entry = get_effective_model_id("summarization")
    model_type = entry.get("type", "builtin")

    if model_type == "builtin" or entry.get("model_id", "").startswith("builtin:"):
        return _extractive_layout_summarize(pages, key_values, max_sentences=max_sentences, style=style)

    try:
        return _hf_seq2seq_summarize(pages, key_values, max_sentences=max_sentences, style=style)
    except Exception as exc:
        logger.warning("Seq2Seq summarization model '%s' failed (%s); falling back to offline layout summarizer.", entry.get("model_id"), exc)
        fallback = _extractive_layout_summarize(pages, key_values, max_sentences=max_sentences, style=style)
        fallback.stats["fallback_reason"] = str(exc)
        return fallback

"""Layout-aware Question Answering (offline LayoutLMv3 Hybrid + pluggable HF QA / DocVQA).

Supports answering questions over a single document OR across multiple uploaded documents,
returning direct answers + confidence + exact page & bounding-box citations for visual highlighting.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from backend.core.config import get_effective_model_id, resolve_path
from backend.core.model_registry import registry
from backend.core.schemas import KeyValuePair, LayoutBlock, QACitation, QAResponse, StructuredDocument
from backend.storage.store import load_block_embeddings

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
    "from", "has", "have", "how", "in", "is", "it", "many", "much", "of", "on",
    "or", "tell", "that", "the", "their", "there", "these", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "whose", "why", "will", "with",
    "give", "list", "show", "find", "me", "please", "about", "document", "page",
    "mentioned", "stated", "according", "can", "you", "name",
}

_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{2,4})\b",
    re.IGNORECASE,
)
_MONEY_RE = re.compile(r"(?:[$€£₹]|USD|EUR|INR|GBP)\s?\d[\d,]*(?:\.\d{1,2})?|\b\d[\d,]*\.\d{2}\b")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*%?\b")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_SENT_SPLIT_RE = re.compile(
    r"(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bProf)(?<!\bSr)(?<!\bJr)"
    r"(?<!\bSt)(?<!\bInc)(?<!\bLtd)(?<!\bPvt)(?<!\bCo)(?<!\bNo)(?<!\bvs)"
    r"(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+(?=[A-Z0-9])"
)


def _tokenize(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(w) > 1 and w not in _STOPWORDS]


def _tokenize_raw(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _detect_question_intent(question: str) -> str:
    q = question.lower().strip()
    if any(k in q for k in ("when", "date", "due date", "deadline", "issued", "valid until", "year")):
        return "date"
    if any(k in q for k in ("total", "amount", "cost", "price", "fee", "salary", "revenue", "budget", "how much", "balance", "subtotal", "tax")):
        return "money"
    if any(k in q for k in ("how many", "count", "number of", "quantity", "percent", "percentage", "score")):
        return "number"
    if any(k in q for k in ("email", "e-mail", "contact email")):
        return "email"
    if q.startswith("who ") or "author" in q or "vendor" in q or "prepared by" in q or "customer" in q or "client" in q:
        return "person_org"
    if q.startswith("where ") or "address" in q or "location" in q or "city" in q:
        return "location"
    if any(k in q for k in ("summary", "summarize", "overview", "main topic", "about")):
        return "summary"
    return "general"


def _bm25_scores(query_tokens: List[str], corpus_tokens: List[List[str]]) -> List[float]:
    n = len(corpus_tokens)
    if n == 0 or not query_tokens:
        return [0.0] * n
    df = Counter()
    for doc in corpus_tokens:
        for t in set(doc):
            df[t] += 1
    avgdl = sum(len(d) for d in corpus_tokens) / max(1.0, float(n))
    k1, b = 1.5, 0.75
    scores: List[float] = []
    for doc in corpus_tokens:
        tf = Counter(doc)
        dl = len(doc)
        s = 0.0
        for qt in query_tokens:
            if qt not in tf:
                continue
            idf = math.log((n - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            freq = tf[qt]
            s += idf * (freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scores.append(s)
    return scores


def _score_key_values(question: str, q_tokens: List[str], kvs: List[Tuple[str, KeyValuePair]]) -> List[Tuple[float, str, KeyValuePair]]:
    """Score extracted Key-Value pairs against the user question."""
    q_low = question.lower()
    q_set = set(q_tokens)
    ranked: List[Tuple[float, str, KeyValuePair]] = []
    for doc_id, kv in kvs:
        key_low = kv.key.lower()
        key_tokens = set(_tokenize(kv.key))
        raw_key_tokens = set(_tokenize_raw(kv.key))
        if not raw_key_tokens:
            continue
        score = 0.0
        if key_low in q_low and len(key_low) >= 3:
            score += 4.2
        overlap = len(q_set & (key_tokens | raw_key_tokens))
        if overlap > 0:
            score += 2.4 * (overlap / max(1.0, len(raw_key_tokens)))
            score += 1.0 * (overlap / max(1.0, len(q_set)))
        # Intent alignment bonus
        intent = _detect_question_intent(question)
        if intent == "date" and any(w in key_low for w in ("date", "issued", "due", "deadline", "period")):
            score += 1.8
        elif intent == "money" and any(w in key_low for w in ("total", "amount", "balance", "subtotal", "tax", "price", "cost", "fee")):
            score += 1.8
        elif intent == "person_org" and any(w in key_low for w in ("vendor", "client", "customer", "author", "name", "from", "to", "company", "prepared")):
            score += 1.4
        elif intent == "location" and any(w in key_low for w in ("address", "location", "city", "site", "ship")):
            score += 1.5
        if score > 0.8:
            ranked.append((score, doc_id, kv))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked


def _collect_corpus(docs: List[StructuredDocument]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, KeyValuePair]]]:
    """Flatten blocks & key-value pairs across one or multiple documents."""
    items: List[Dict[str, Any]] = []
    all_kvs: List[Tuple[str, KeyValuePair]] = []
    emb_cache: Dict[str, Optional[Dict[str, np.ndarray]]] = {
        d.doc_id: load_block_embeddings(d.doc_id) for d in docs
    }

    for doc in docs:
        for kv in doc.key_values:
            all_kvs.append((doc.doc_id, kv))
        embs = emb_cache.get(doc.doc_id) or {}
        for page in doc.pages:
            last_header = ""
            for blk in page.blocks:
                if blk.block_type in ("title", "header"):
                    last_header = blk.text
                if blk.block_type == "footer":
                    continue
                items.append({
                    "doc_id": doc.doc_id,
                    "doc_title": doc.title,
                    "page_number": page.page_number,
                    "block": blk,
                    "context_header": last_header,
                    "embedding": embs.get(blk.id),
                })
    return items, all_kvs


def _extract_focused_answer(question: str, intent: str, text: str) -> str:
    """Pull the sharpest relevant sentence or entity span from a winning block."""
    # Direct pattern extraction for structured intents
    if intent == "email":
        m = _EMAIL_RE.search(text)
        if m:
            return m.group(0)
    if intent == "date":
        m = _DATE_RE.search(text)
        if m and len(text.split()) <= 28:
            return m.group(0)
    if intent == "money":
        matches = _MONEY_RE.findall(text)
        if matches and len(text.split()) <= 30:
            return matches[-1] if "total" in question.lower() else matches[0]

    # Otherwise select the best matching sentence inside the block
    normalized = re.sub(r"[_|]+", ". ", text)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(normalized) if s.strip()]
    if len(sents) <= 1:
        # Also try splitting long bullet/header runs cleanly for sharp answers
        if len(normalized.split()) > 35:
            clauses = [c.strip() for c in re.split(r"(?<=\.)\s+|\s+-\s+|\s*;\s*", normalized) if len(c.strip().split()) >= 3]
            if len(clauses) > 1:
                sents = clauses
    if len(sents) <= 1:
        return text.strip()

    q_toks = set(_tokenize(question))
    best_sent = sents[0]
    best_score = -1.0
    for s in sents:
        s_toks = set(_tokenize(s))
        overlap = len(q_toks & s_toks)
        bonus = 0.0
        if intent == "date" and _DATE_RE.search(s):
            bonus += 1.5
        elif intent == "money" and _MONEY_RE.search(s):
            bonus += 1.5
        elif intent == "number" and _NUMBER_RE.search(s):
            bonus += 1.0
        elif _NUMBER_RE.search(s) and any(k in question.lower() for k in ("accuracy", "rate", "percent", "latency", "drop", "reach", "score")):
            bonus += 1.5
        score = overlap + bonus
        if score > best_score:
            best_score = score
            best_sent = s
    # Avoid returning a dangling "Prepared By: Dr." style fragment
    if len(best_sent.split()) <= 3 and len(sents) > 1:
        return text.strip()
    return best_sent.strip()


def _answer_hybrid_offline(docs: List[StructuredDocument], question: str, top_k: int = 4) -> QAResponse:
    """Offline LayoutLMv3-enhanced hybrid QA across one or multiple documents."""
    primary_doc_id = docs[0].doc_id
    intent = _detect_question_intent(question)
    q_tokens = _tokenize(question)
    if not q_tokens:
        q_tokens = _tokenize_raw(question)

    # Shortcut for summary questions
    if intent == "summary" and docs[0].summary:
        return QAResponse(
            doc_id=primary_doc_id,
            question=question,
            answer=docs[0].summary.overview,
            confidence=0.88,
            model_used="builtin:layout-hybrid (LayoutLMv3 embeddings + BM25 + KV)",
            method="layout-summary-bridge",
            citations=[
                QACitation(
                    page_number=s.get("page", 1),
                    block_id=f"p{s.get('page', 1)}_summary",
                    block_type="section",
                    bbox=[0, 0, 100, 100],
                    bbox_norm=[0, 0, 1000, 1000],
                    snippet=s.get("summary", "")[:240],
                    score=0.9,
                )
                for s in (docs[0].summary.section_summaries or [])[:3]
            ],
        )

    items, all_kvs = _collect_corpus(docs)
    if not items and not all_kvs:
        return QAResponse(
            doc_id=primary_doc_id,
            question=question,
            answer="No extracted text or layout blocks are available in the selected document(s).",
            confidence=0.0,
            model_used="builtin:layout-hybrid",
            method="layout-hybrid",
        )

    # 1. Check structured Key-Value matches first (huge advantage of layout-aware extraction!)
    kv_hits = _score_key_values(question, q_tokens, all_kvs)

    # 2. BM25 lexical scoring over blocks enriched with their parent section header
    corpus_tokens = [
        _tokenize(f"{it['context_header']} {it['block'].text}") for it in items
    ]
    bm25 = _bm25_scores(q_tokens, corpus_tokens)

    # 3. LayoutLMv3 multimodal embedding coherence boost:
    #    take top-2 BM25 seed blocks (if they have embeddings) and measure cosine sim
    seed_indices = sorted(range(len(bm25)), key=lambda i: bm25[i], reverse=True)[:2]
    seed_vecs = [items[i]["embedding"] for i in seed_indices if bm25[i] > 0.3 and items[i]["embedding"] is not None]
    seed_centroid = None
    if seed_vecs:
        seed_centroid = np.mean(np.stack(seed_vecs, axis=0), axis=0)
        seed_centroid = seed_centroid / (np.linalg.norm(seed_centroid) + 1e-8)

    scored_blocks: List[Tuple[float, Dict[str, Any]]] = []
    for idx, it in enumerate(items):
        blk: LayoutBlock = it["block"]
        lex = bm25[idx]
        if lex <= 0 and seed_centroid is None:
            continue

        # LayoutLMv3 multimodal semantic similarity
        emb_sim = 0.0
        if seed_centroid is not None and it["embedding"] is not None:
            emb_sim = max(0.0, float(np.dot(it["embedding"], seed_centroid)))

        # Intent pattern boost
        intent_bonus = 0.0
        if intent == "date" and _DATE_RE.search(blk.text):
            intent_bonus = 1.2
        elif intent == "money" and _MONEY_RE.search(blk.text):
            intent_bonus = 1.2
        elif intent == "email" and _EMAIL_RE.search(blk.text):
            intent_bonus = 1.5
        elif intent == "number" and _NUMBER_RE.search(blk.text):
            intent_bonus = 0.7

        # Layout block prior
        layout_prior = 0.35 * float(blk.importance_score)
        if blk.block_type == "key_value":
            layout_prior += 0.25

        # Multi-word phrase boost
        phrase_bonus = 0.0
        blk_low = blk.text.lower()
        for t in q_tokens:
            if t in blk_low:
                phrase_bonus += 0.12

        total_score = lex + 1.35 * emb_sim + intent_bonus + layout_prior + min(0.8, phrase_bonus)
        if total_score > 0.4:
            scored_blocks.append((total_score, it))

    scored_blocks.sort(key=lambda x: x[0], reverse=True)

    citations: List[QACitation] = []
    alt_answers: List[Dict[str, Any]] = []
    used_block_ids = set()

    # Build final answer combining KV precision + LayoutLMv3 block evidence
    top_kv = kv_hits[0] if kv_hits else None
    top_blk_score, top_it = scored_blocks[0] if scored_blocks else (0.0, None)

    if top_kv and top_kv[0] >= 3.2:
        kv_score, kv_doc_id, kv = top_kv
        answer = f"{kv.value}"
        confidence = min(0.96, round(0.55 + 0.09 * kv_score, 3))
        citations.append(
            QACitation(
                page_number=kv.page_number,
                block_id=kv.block_id,
                block_type="key_value",
                bbox=kv.bbox,
                bbox_norm=kv.bbox_norm,
                snippet=f"{kv.key}: {kv.value}",
                score=round(kv_score, 3),
            )
        )
        used_block_ids.add((kv.page_number, kv.block_id))
        method = "layout-kv-match"
    elif top_it is not None:
        blk: LayoutBlock = top_it["block"]
        answer = _extract_focused_answer(question, intent, blk.text)
        confidence = min(0.92, round(1.0 - math.exp(-0.28 * max(0.2, top_blk_score)), 3))
        method = "layoutlmv3-hybrid-qa"
    else:
        return QAResponse(
            doc_id=primary_doc_id,
            question=question,
            answer="I couldn't find a confident answer to that question in the uploaded document(s). Try rephrasing with keywords visible in the layout viewer.",
            confidence=0.0,
            model_used="builtin:layout-hybrid (LayoutLMv3 embeddings + BM25 + KV)",
            method="no-match",
        )

    # Attach top supporting citations with exact bounding boxes for visual overlay
    for sc, it in scored_blocks:
        blk = it["block"]
        key = (it["page_number"], blk.id)
        if key in used_block_ids:
            continue
        used_block_ids.add(key)
        snippet = blk.text if len(blk.text) <= 280 else blk.text[:277] + "..."
        citations.append(
            QACitation(
                page_number=it["page_number"],
                block_id=blk.id,
                block_type=blk.block_type,
                bbox=blk.bbox,
                bbox_norm=blk.bbox_norm,
                snippet=snippet,
                score=round(sc, 3),
            )
        )
        if len(alt_answers) < 3:
            alt_answers.append({
                "answer": _extract_focused_answer(question, intent, blk.text),
                "page_number": it["page_number"],
                "block_id": blk.id,
                "score": round(sc, 3),
            })
        if len(citations) >= max(1, top_k):
            break

    return QAResponse(
        doc_id=primary_doc_id,
        question=question,
        answer=answer,
        confidence=confidence,
        model_used="builtin:layout-hybrid (LayoutLMv3 embeddings + BM25 + KV)",
        method=method,
        citations=citations,
        alternative_answers=alt_answers,
    )


def _answer_transformers_qa(docs: List[StructuredDocument], question: str, top_k: int = 4) -> QAResponse:
    """Use a pluggable Hugging Face extractive QA model over top layout-retrieved blocks."""
    import torch

    tokenizer, model, _mtype, model_id, device = registry.get_qa_model()
    items, _ = _collect_corpus(docs)
    if not items:
        return _answer_hybrid_offline(docs, question, top_k)

    q_tokens = _tokenize(question) or _tokenize_raw(question)
    corpus_tokens = [_tokenize(f"{it['context_header']} {it['block'].text}") for it in items]
    bm25 = _bm25_scores(q_tokens, corpus_tokens)

    top_indices = sorted(range(len(items)), key=lambda i: bm25[i] + 0.3 * items[i]["block"].importance_score, reverse=True)[: max(4, top_k + 2)]

    candidates: List[Dict[str, Any]] = []
    with torch.no_grad():
        for idx in top_indices:
            it = items[idx]
            blk: LayoutBlock = it["block"]
            context = f"{it['context_header']}: {blk.text}" if it["context_header"] and it["context_header"] not in blk.text else blk.text
            inputs = tokenizer(
                question,
                context,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            ).to(device)
            outputs = model(**inputs)
            start_logits = outputs.start_logits[0]
            end_logits = outputs.end_logits[0]

            # Valid span search
            start_probs = torch.softmax(start_logits, dim=-1)
            end_probs = torch.softmax(end_logits, dim=-1)
            start_idx = int(torch.argmax(start_probs).item())
            end_idx = int(torch.argmax(end_probs[start_idx : start_idx + 40]).item()) + start_idx
            ans_ids = inputs["input_ids"][0][start_idx : end_idx + 1]
            ans_text = tokenizer.decode(ans_ids, skip_special_tokens=True).strip()
            score = float((start_probs[start_idx] * end_probs[end_idx]).item())
            if ans_text and ans_text.lower() not in ("", "[cls]", "<s>"):
                candidates.append({
                    "answer": ans_text,
                    "score": score,
                    "item": it,
                })

    if not candidates:
        return _answer_hybrid_offline(docs, question, top_k)

    candidates.sort(key=lambda x: x["score"], reverse=True)
    best = candidates[0]
    citations = [
        QACitation(
            page_number=c["item"]["page_number"],
            block_id=c["item"]["block"].id,
            block_type=c["item"]["block"].block_type,
            bbox=c["item"]["block"].bbox,
            bbox_norm=c["item"]["block"].bbox_norm,
            snippet=c["item"]["block"].text[:260],
            score=round(c["score"], 4),
        )
        for c in candidates[:top_k]
    ]
    return QAResponse(
        doc_id=docs[0].doc_id,
        question=question,
        answer=best["answer"],
        confidence=round(min(0.99, best["score"]), 4),
        model_used=model_id,
        method="transformers-extractive-qa",
        citations=citations,
        alternative_answers=[
            {"answer": c["answer"], "page_number": c["item"]["page_number"], "block_id": c["item"]["block"].id, "score": round(c["score"], 4)}
            for c in candidates[1:4]
        ],
    )


def _answer_docqa(docs: List[StructuredDocument], question: str, top_k: int = 4) -> QAResponse:
    """Use a multimodal Document VQA pipeline directly over page images."""
    _, docqa_pipe, _mtype, model_id, _device = registry.get_qa_model()

    upload_dir = resolve_path("upload_dir")
    best_results = []
    for doc in docs:
        for page in doc.pages[:5]:
            img_path = upload_dir / doc.doc_id / "pages" / page.image_filename
            if not img_path.exists():
                continue
            with Image.open(str(img_path)) as im:
                rgb = im.convert("RGB")
            res = docqa_pipe(image=rgb, question=question, top_k=1)
            if isinstance(res, list) and res:
                top = res[0]
                best_results.append({
                    "answer": str(top.get("answer", "")).strip(),
                    "score": float(top.get("score", 0.0)),
                    "page_number": page.page_number,
                    "doc_id": doc.doc_id,
                })

    if not best_results:
        return _answer_hybrid_offline(docs, question, top_k)

    best_results.sort(key=lambda x: x["score"], reverse=True)
    best = best_results[0]
    return QAResponse(
        doc_id=best["doc_id"],
        question=question,
        answer=best["answer"],
        confidence=round(min(0.99, best["score"]), 4),
        model_used=model_id,
        method="transformers-docvqa",
        citations=[
            QACitation(
                page_number=r["page_number"],
                block_id=f"p{r['page_number']}_docqa",
                block_type="page",
                bbox=[0, 0, 100, 100],
                bbox_norm=[0, 0, 1000, 1000],
                snippet=r["answer"],
                score=round(r["score"], 4),
            )
            for r in best_results[:top_k]
        ],
    )


def answer_question(docs: List[StructuredDocument], question: str, top_k: int = 4) -> QAResponse:
    """Route question to active QA engine with safe offline fallback."""
    if not docs:
        raise ValueError("At least one document must be provided.")
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    entry = get_effective_model_id("qa")
    model_type = entry.get("type", "builtin")

    if model_type == "builtin" or entry.get("model_id", "").startswith("builtin:"):
        return _answer_hybrid_offline(docs, question, top_k=top_k)

    try:
        if model_type == "transformers-docqa":
            return _answer_docqa(docs, question, top_k=top_k)
        return _answer_transformers_qa(docs, question, top_k=top_k)
    except Exception as exc:
        logger.warning("QA model '%s' failed (%s); falling back to offline LayoutLMv3 hybrid QA.", entry.get("model_id"), exc)
        resp = _answer_hybrid_offline(docs, question, top_k=top_k)
        resp.method = f"{resp.method} (fallback: {type(exc).__name__})"
        return resp

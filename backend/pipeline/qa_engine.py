"""Layout-aware, human-friendly Question Answering engine.

Combines:
  1. True 2D spatial layout lookup (columns below headers, row-aligned totals,
     stacked vertical labels like 'Invoice date / 30/06/2017' using bounding boxes).
  2. Structured Key-Value matching & smart document-overview synthesis.
  3. Offline OCR display normalization (e.g. '{1,57,500.00' -> '₹1,57,500.00').
  4. BM25 + LayoutLMv3 multimodal embedding coherence + intent-aware scoring.
  5. Optional pluggable Hugging Face QA / Document VQA models.

All answers are returned as clean, readable natural language (supporting simple
`**bold**` and `- bullet` formatting for the UI) with optional bounding-box
citations kept cleanly separate so the answer itself stays effortless to read.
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
from backend.core.schemas import (
    KeyValuePair,
    LayoutBlock,
    PageData,
    QACitation,
    QAResponse,
    StructuredDocument,
    WordToken,
)
from backend.storage.store import load_block_embeddings

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does", "for",
    "from", "has", "have", "how", "in", "is", "it", "many", "much", "of", "on",
    "or", "tell", "that", "the", "their", "there", "these", "this", "to", "was",
    "were", "what", "when", "where", "which", "who", "whose", "why", "will", "with",
    "give", "list", "show", "find", "me", "please", "about", "document", "doc",
    "page", "pages", "file", "uploaded", "present", "mentioned", "stated",
    "according", "can", "you", "name", "inside", "there", "here", "does", "are",
    "items", "details", "value", "values", "field",
}

_GENERIC_DOC_WORDS = {"invoice", "report", "receipt", "bill", "statement", "document", "page", "file", "pdf"}

_DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}|"
    r"\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{2,4})\b",
    re.IGNORECASE,
)
# Matches $, €, £, ₹, OCR-misread '{' / '€' before Indian/standard formatted decimals
_MONEY_RE = re.compile(
    r"(?:[$€£₹{]|USD|EUR|INR|GBP)\s?\d[\d,]*(?:\.\d{1,2})?|\b\d{1,3}(?:,\d{2,3})+\.\d{2}\b|\b\d+\.\d{2}\b"
)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*%?\b")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_SENT_SPLIT_RE = re.compile(
    r"(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bProf)(?<!\bSr)(?<!\bJr)"
    r"(?<!\bSt)(?<!\bInc)(?<!\bLtd)(?<!\bPvt)(?<!\bCo)(?<!\bNo)(?<!\bvs)"
    r"(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+(?=[A-Z0-9])"
)


# ---------------------------------------------------------------------------
# Text & OCR Normalization
# ---------------------------------------------------------------------------

def _doc_uses_inr(doc: StructuredDocument) -> bool:
    txt = (doc.combined_text or "").lower()
    if "$" in txt and not any(w in txt for w in ("rupee", "rupees", "cgst", "sgst", "gstin", "₹", "lakh", "crore")):
        return False
    return any(w in txt for w in ("rupee", "rupees", "inr", "cgst", "sgst", "gstin", "₹", "lakh", "crore"))


def _clean_ocr_text(text: str, use_inr: bool = False) -> str:
    """Fix common EasyOCR noise for readable human display."""
    if not text:
        return ""
    s = text.replace("_", " ").replace("~parment", "Apartment")
    s = re.sub(r"\s+,", ",", s)
    s = re.sub(r"\s+\.", ".", s)
    s = re.sub(r"\s*;\s*", ", ", s)
    # EasyOCR frequently turns ₹ into '{' right before an amount (e.g. '{1,57,500.00')
    s = re.sub(r"\{\s*(?=\d)", "₹" if use_inr else "", s)
    # Fix leading '5' misread for '$' or '₹' ONLY at a standalone token start (e.g. '53,400.00' -> '$3,400.00')
    if use_inr:
        s = re.sub(r"(?<![\d,.])5(?=\d,\d{3}\.\d{2}\b)", "₹", s)
    else:
        s = re.sub(r"(?<![\d,.])5(?=\d,\d{3}\.\d{2}\b)", "$", s)
    s = re.sub(r"\bSub-tota\b", "Sub-total", s, flags=re.IGNORECASE)
    s = re.sub(r"\b3GST\b", "SGST", s)
    s = re.sub(r"\bFilly\b", "Fifty", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+)\.0U\b", r"\1.00", s)
    s = re.sub(r"CGST\s+(\d+)\"", r"CGST \1%", s)
    s = re.sub(r"SGST\s+(\d+)9\b", r"SGST \1%", s)
    s = re.sub(r"CGST\s+(\d+)9\b", r"CGST \1%", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _clean_money(raw: str, use_inr: bool = False) -> str:
    s = raw.strip()
    if s.startswith("{"):
        s = ("₹" if use_inr else "") + s[1:].strip()
    elif use_inr and not any(sym in s for sym in ("₹", "$", "€", "£", "INR", "USD")):
        if re.match(r"^\d{1,3}(?:,\d{2,3})+\.\d{2}$", s):
            s = f"₹{s}"
    elif not use_inr and not any(sym in s for sym in ("₹", "$", "€", "£", "INR", "USD")):
        if re.match(r"^\d{1,3}(?:,\d{2,3})+\.\d{2}$", s):
            s = f"${s}"
    return s


def _tokenize(text: str, drop_generic: bool = False) -> List[str]:
    toks = [w for w in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(w) > 1 and w not in _STOPWORDS]
    if drop_generic:
        filtered = [t for t in toks if t not in _GENERIC_DOC_WORDS]
        if filtered:
            return filtered
    return toks


def _tokenize_raw(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _union_bbox(boxes: List[List[int]]) -> List[int]:
    if not boxes:
        return [0, 0, 100, 100]
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def _human_join(items: List[str]) -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


# ---------------------------------------------------------------------------
# Intent Detection
# ---------------------------------------------------------------------------

def _detect_question_intent(question: str) -> str:
    q = re.sub(r"[^\w\s?]", " ", question.lower()).strip()
    q = re.sub(r"\s+", " ", q)

    # Document identity / overview ("what is this document", "what is the uploaded document", etc.)
    if re.search(
        r"\b(what is (this|the|that)( uploaded)? (document|doc|file|pdf|page|image)|"
        r"what (document|file|pdf|image) is this|"
        r"describe (this|the)( uploaded)? (document|file|pdf)|"
        r"tell me about (this|the)( uploaded)? (document|file|pdf)|"
        r"main topic|summarize|summary|overview|what is it about|what is this about)\b",
        q,
    ):
        return "overview"

    # Line items / products / table column lookup
    if re.search(
        r"\b(product|products|item|items|description|goods|services|line item|line items|"
        r"what was bought|what is sold|what are listed|hsn|quantity|qty|unit price)\b",
        q,
    ):
        return "items_table"

    if any(k in q for k in ("in words", "amount in words", "total in words")):
        return "total_words"

    if any(k in q for k in ("sub total", "subtotal")):
        return "subtotal"

    if any(k in q for k in ("cgst", "sgst", "gst", "tax")):
        return "tax"

    if any(k in q for k in ("total", "amount", "cost", "price", "fee", "salary", "revenue", "budget", "how much", "balance", "grand total", "pay", "payable")):
        return "money"

    if any(k in q for k in ("due date", "deadline", "valid until")):
        return "due_date"

    if any(k in q for k in ("invoice date", "bill date", "release date", "when", "date", "issued")):
        return "date"

    if any(k in q for k in ("invoice number", "invoice no", "bill number", "order number", "customer id", "gstin")):
        return "id_field"

    if any(k in q for k in ("email", "e-mail", "contact email")):
        return "email"

    if q.startswith("who ") or any(k in q for k in ("author", "vendor", "seller", "from", "prepared by", "customer", "buyer", "client", "bill to", "company", "companies", "parties", "involved")):
        return "person_org"

    if q.startswith("where ") or any(k in q for k in ("address", "location", "city", "place")):
        return "location"

    if any(k in q for k in ("how many", "count", "number of", "percent", "percentage", "accuracy", "score")):
        return "number"

    return "general"


# ---------------------------------------------------------------------------
# True 2D Spatial Token & Row Helpers
# ---------------------------------------------------------------------------

def _group_page_tokens_into_rows(tokens: List[WordToken], y_tol_norm: int = 18) -> List[List[WordToken]]:
    """Group page tokens by horizontal baseline in LayoutLMv3 0..1000 space."""
    if not tokens:
        return []
    sorted_t = sorted(tokens, key=lambda t: (0.5 * (t.bbox_norm[1] + t.bbox_norm[3]), t.bbox_norm[0]))
    rows: List[List[WordToken]] = []
    centers: List[float] = []
    for tok in sorted_t:
        cy = 0.5 * (tok.bbox_norm[1] + tok.bbox_norm[3])
        placed = False
        for i in range(len(rows) - 1, -1, -1):
            if abs(cy - centers[i]) <= y_tol_norm:
                rows[i].append(tok)
                centers[i] = sum(0.5 * (x.bbox_norm[1] + x.bbox_norm[3]) for x in rows[i]) / len(rows[i])
                placed = True
                break
            if centers[i] < cy - y_tol_norm * 2:
                break
        if not placed:
            rows.append([tok])
            centers.append(cy)
    for r in rows:
        r.sort(key=lambda t: t.bbox_norm[0])
    return rows


def _extract_invoice_financials(doc: StructuredDocument) -> Dict[str, Any]:
    """Use 2D horizontal band alignment to extract Sub-total, CGST, SGST, Total, Total in words."""
    use_inr = _doc_uses_inr(doc)
    result: Dict[str, Any] = {"items": {}, "total_words": None, "citations": {}}

    for page in doc.pages:
        rows = _group_page_tokens_into_rows(page.tokens, y_tol_norm=20)
        for r_idx, row in enumerate(rows):
            row_text = _clean_ocr_text(" ".join(t.text for t in row), use_inr=use_inr)
            row_low = row_text.lower()

            # Check "Total in words"
            if "total in words" in row_low:
                after = re.split(r"total in words[:\s]*", row_text, flags=re.IGNORECASE)[-1].strip()
                if len(after.split()) >= 2:
                    result["total_words"] = after
                elif r_idx + 1 < len(rows):
                    next_txt = _clean_ocr_text(" ".join(t.text for t in rows[r_idx + 1]), use_inr=use_inr)
                    if len(next_txt.split()) >= 2:
                        result["total_words"] = next_txt
                continue

            # Extract row-aligned amount values
            money_hits = _MONEY_RE.findall(row_text)
            if not money_hits:
                continue
            val = _clean_money(money_hits[-1], use_inr=use_inr)
            cite = QACitation(
                page_number=page.page_number,
                block_id=row[0].block_id or f"p{page.page_number}_row{r_idx}",
                block_type="table_row",
                bbox=_union_bbox([t.bbox for t in row]),
                bbox_norm=_union_bbox([t.bbox_norm for t in row]),
                snippet=row_text[:200],
                score=0.95,
            )

            # Skip line items containing both CGST & SGST percentage tags on product lines
            is_tax_breakdown = ("cgst" in row_low or "sgst" in row_low) and "%" not in row_low and "14" not in row_low and "99" not in row_low and "9%" not in row_low and "14\"" not in row_low

            if re.search(r"\bsub[-\s]?total?\b", row_low):
                result["items"]["Sub-total"] = val
                result["citations"]["Sub-total"] = cite
            elif re.search(r"\bcgst\b", row_low) and is_tax_breakdown:
                result["items"]["CGST"] = val
                result["citations"]["CGST"] = cite
            elif re.search(r"\b[s3]gst\b", row_low) and is_tax_breakdown:
                result["items"]["SGST"] = val
                result["citations"]["SGST"] = cite
            elif re.search(r"\btax\b", row_low) and "sub" not in row_low and "%" not in row_low and "hsn" not in row_low:
                if "Tax" not in result["items"]:
                    result["items"]["Tax"] = val
                    result["citations"]["Tax"] = cite
            elif re.search(r"\b(grand\s+)?total(\s+amount)?\b", row_low) and "in words" not in row_low and "sub" not in row_low:
                result["items"]["Total"] = val
                result["citations"]["Total"] = cite

    return result


def _extract_table_items(doc: StructuredDocument) -> Tuple[List[Dict[str, str]], List[str], List[QACitation]]:
    """Use 2D spatial column alignment beneath headers (Description / HSN / Qty / Price / Tax / Amount)."""
    use_inr = _doc_uses_inr(doc)
    header_keywords = {
        "description": "description",
        "item": "description",
        "items": "description",
        "product": "description",
        "particulars": "description",
        "hsn": "hsn",
        "qty": "qty",
        "quantity": "qty",
        "unit": "unit_price",
        "price": "unit_price",
        "rate": "unit_price",
        "tax": "tax",
        "amount": "amount",
    }

    parsed_rows: List[Dict[str, str]] = []
    columns_found: List[str] = []
    citations: List[QACitation] = []

    for page in doc.pages:
        rows = _group_page_tokens_into_rows(page.tokens, y_tol_norm=20)
        header_idx = -1
        col_anchors: List[Tuple[str, int, int]] = []  # (col_name, x1, x2)

        for r_idx, row in enumerate(rows):
            hits = []
            for tok in row:
                w = re.sub(r"[^a-z]", "", tok.text.lower())
                if w in header_keywords:
                    hits.append((header_keywords[w], tok))
            distinct = {name for name, _ in hits}
            if len(distinct) >= 3 and ("description" in distinct or "amount" in distinct or "qty" in distinct):
                header_idx = r_idx
                # Build merged anchors (e.g. "Unit price" -> single column)
                seen_cols = set()
                for name, tok in hits:
                    if name in seen_cols:
                        continue
                    seen_cols.add(name)
                    col_anchors.append((name, tok.bbox_norm[0], tok.bbox_norm[2]))
                col_anchors.sort(key=lambda c: c[1])
                break

        if header_idx < 0 or not col_anchors:
            continue

        columns_found = [c[0] for c in col_anchors]
        # Compute horizontal bucket boundaries between neighboring header centers
        centers = [0.5 * (c[1] + c[2]) for c in col_anchors]
        bounds: List[Tuple[str, float, float]] = []
        for i, (name, x1, x2) in enumerate(col_anchors):
            left = 0.0 if i == 0 else 0.5 * (centers[i - 1] + centers[i])
            right = 1000.0 if i == len(col_anchors) - 1 else 0.5 * (centers[i] + centers[i + 1])
            bounds.append((name, left, right))

        # Walk rows directly beneath the header until totals/footer section
        for r_idx in range(header_idx + 1, len(rows)):
            row = rows[r_idx]
            raw_line = _clean_ocr_text(" ".join(t.text for t in row), use_inr=use_inr)
            low_line = raw_line.lower()
            if any(stop in low_line for stop in ("sub-total", "subtotal", "total in words", "payment terms", "notes", "thank you")):
                break
            if re.search(r"^\s*(cgst|sgst|total|tax)\b", low_line) and not re.search(r"%", low_line):
                break

            cell_map: Dict[str, List[str]] = {name: [] for name, _, _ in bounds}
            for tok in row:
                cx = 0.5 * (tok.bbox_norm[0] + tok.bbox_norm[2])
                for name, left, right in bounds:
                    if left <= cx < right:
                        cell_map[name].append(tok.text)
                        break

            item_dict: Dict[str, str] = {}
            for name, toks in cell_map.items():
                val = _clean_ocr_text(" ".join(toks), use_inr=use_inr).strip()
                if val:
                    item_dict[name] = val

            # Must have a description or at least 2 meaningful columns (e.g. skip total-only row)
            if item_dict.get("description") or len(item_dict) >= 3:
                desc_low = item_dict.get("description", "").lower()
                if desc_low in ("", "sub-total", "subtotal", "total", "cgst", "sgst"):
                    continue
                # If OCR missed the 'Qty' header, separate e.g. "10,000 10.00" -> Qty: 10,000, Unit price: 10.00
                if "qty" not in item_dict and "unit_price" in item_dict:
                    parts = item_dict["unit_price"].split()
                    if len(parts) == 2 and re.match(r"^[\d,]+$", parts[0]):
                        item_dict["qty"] = parts[0]
                        item_dict["unit_price"] = parts[1]
                parsed_rows.append(item_dict)
                citations.append(
                    QACitation(
                        page_number=page.page_number,
                        block_id=row[0].block_id or f"p{page.page_number}_item{r_idx}",
                        block_type="table_row",
                        bbox=_union_bbox([t.bbox for t in row]),
                        bbox_norm=_union_bbox([t.bbox_norm for t in row]),
                        snippet=raw_line[:220],
                        score=0.94,
                    )
                )

    return parsed_rows, columns_found, citations


def _extract_stacked_dates_and_ids(doc: StructuredDocument) -> Dict[str, Tuple[str, QACitation]]:
    """Catch vertical stacked label/value pairs common in invoices (e.g. 'Invoice date' above '30/06/2017').

    Inline extracted Key-Value pairs (like 'Invoice Number: INV-2026-0482') always take priority.
    """
    use_inr = _doc_uses_inr(doc)
    found: Dict[str, Tuple[str, QACitation]] = {}

    # Seed from clean inline Key-Value pairs first
    for kv in doc.key_values:
        kl = kv.key.lower()
        cite = QACitation(
            page_number=kv.page_number,
            block_id=kv.block_id,
            block_type="key_value",
            bbox=kv.bbox,
            bbox_norm=kv.bbox_norm,
            snippet=f"{_clean_ocr_text(kv.key, use_inr)}: {_clean_ocr_text(kv.value, use_inr)}",
            score=0.96,
        )
        if "invoice date" in kl and "Invoice Date" not in found:
            found["Invoice Date"] = (_clean_ocr_text(kv.value, use_inr), cite)
        elif "due date" in kl and "Due Date" not in found:
            found["Due Date"] = (_clean_ocr_text(kv.value, use_inr), cite)
        elif ("invoice number" in kl or "invoice no" in kl) and "Invoice Number" not in found:
            found["Invoice Number"] = (_clean_ocr_text(kv.value, use_inr), cite)

    label_patterns = {
        "Invoice Date": re.compile(r"\binvoice\s+date\b", re.IGNORECASE),
        "Due Date": re.compile(r"\bdue\s+date\b", re.IGNORECASE),
        "Invoice Number": re.compile(r"\binvoice\s+(number|no\.?)\b", re.IGNORECASE),
    }

    for page in doc.pages:
        rows = _group_page_tokens_into_rows(page.tokens, y_tol_norm=16)
        for r_idx, row in enumerate(rows):
            for label, pat in label_patterns.items():
                if label in found:
                    continue
                row_txt = " ".join(t.text for t in row)
                if not pat.search(row_txt):
                    continue
                lbl_toks = [t for t in row if t.text.lower().rstrip(":") in ("invoice", "date", "due", "number", "no", "no.")]
                if not lbl_toks:
                    continue
                lb = _union_bbox([t.bbox_norm for t in lbl_toks])
                lcx = 0.5 * (lb[0] + lb[2])
                for nxt_idx in range(r_idx + 1, min(len(rows), r_idx + 3)):
                    cand_toks = [
                        t for t in rows[nxt_idx]
                        if abs(0.5 * (t.bbox_norm[0] + t.bbox_norm[2]) - lcx) < 140
                        and (t.bbox_norm[1] - lb[3]) < 95
                    ]
                    if cand_toks:
                        val = " ".join(t.text for t in cand_toks).strip()
                        if "Date" in label:
                            m_date = _DATE_RE.search(val)
                            if m_date:
                                val = m_date.group(0)
                            else:
                                continue
                        elif label == "Invoice Number":
                            # Avoid grabbing another label like "Invoice Date: ..."
                            if any(bad in val.lower() for bad in ("date", "vendor", "bill")):
                                continue
                        if val and val.lower() not in ("due", "date", "invoice", "number"):
                            found[label] = (
                                val,
                                QACitation(
                                    page_number=page.page_number,
                                    block_id=cand_toks[0].block_id or f"p{page.page_number}_lbl",
                                    block_type="key_value",
                                    bbox=_union_bbox([t.bbox for t in lbl_toks + cand_toks]),
                                    bbox_norm=_union_bbox([t.bbox_norm for t in lbl_toks + cand_toks]),
                                    snippet=f"{label}: {val}",
                                    score=0.95,
                                ),
                            )
                            break
    return found


def _extract_parties(doc: StructuredDocument) -> List[Tuple[str, QACitation]]:
    """Find unique company/organization names cleanly (deduplicating substrings)."""
    org_re = re.compile(
        r"\b([A-Z][A-Za-z0-9&\s]{2,40}(?:Private Limited|Pvt\.?\s*Ltd\.?|Limited|Ltd\.?|Corp\.?|Corporation|Inc\.?|LLC|Solutions|Technologies|Enterprises|Traders))\b"
    )
    use_inr = _doc_uses_inr(doc)
    raw_parties: List[Tuple[str, QACitation]] = []
    for page in doc.pages:
        for blk in page.blocks:
            clean = _clean_ocr_text(blk.text, use_inr=use_inr)
            for m in org_re.finditer(clean):
                name = re.sub(r"^(Invoice date|Due date|Vendor|Bill To|From)\s+", "", m.group(1).strip(), flags=re.IGNORECASE).strip()
                if len(name) >= 5:
                    raw_parties.append(
                        (
                            name,
                            QACitation(
                                page_number=page.page_number,
                                block_id=blk.id,
                                block_type=blk.block_type,
                                bbox=blk.bbox,
                                bbox_norm=blk.bbox_norm,
                                snippet=clean[:200],
                                score=0.9,
                            ),
                        )
                    )
    # Keep longest distinct versions so "Vertex Industrial Solutions" doesn't duplicate "... Pvt Ltd"
    raw_parties.sort(key=lambda x: len(x[0]), reverse=True)
    parties: List[Tuple[str, QACitation]] = []
    for name, cite in raw_parties:
        nl = name.lower()
        if any(nl in existing.lower() or existing.lower() in nl for existing, _ in parties):
            continue
        parties.append((name, cite))
    return parties


# ---------------------------------------------------------------------------
# Natural-Language Overview & Specialized Handlers
# ---------------------------------------------------------------------------

def _build_document_overview(docs: List[StructuredDocument], question: str) -> QAResponse:
    doc = docs[0]
    use_inr = _doc_uses_inr(doc)
    doc_type = doc.title.strip() if doc.title else "document"
    low_all = (doc.combined_text or "").lower()
    is_invoice = "invoice" in doc_type.lower() or ("invoice" in low_all and ("total" in low_all or "subtotal" in low_all or "sub-total" in low_all))

    if len(docs) > 1:
        names = ", ".join(f"**{d.title}**" for d in docs[:4])
        total_pages = sum(d.page_count for d in docs)
        answer = f"You have **{len(docs)} documents** loaded ({total_pages} pages total): {names}."
        return QAResponse(
            doc_id=doc.doc_id,
            question=question,
            answer=answer,
            confidence=0.92,
            model_used="LayoutLMv3 Studio Offline QA",
            method="document-overview",
        )

    citations: List[QACitation] = []
    if is_invoice:
        fin = _extract_invoice_financials(doc)
        stacked = _extract_stacked_dates_and_ids(doc)
        parties = _extract_parties(doc)
        items, _, item_cites = _extract_table_items(doc)

        lines = [f"This is an **Invoice** ({doc.page_count} page{'s' if doc.page_count != 1 else ''}, {doc.total_words} words)."]
        facts: List[str] = []
        if parties:
            party_names = _human_join([f"**{p[0]}**" for p in parties[:2]])
            facts.append(f"- **Parties:** {party_names}")
            citations.append(parties[0][1])
        inv_date = stacked.get("Invoice Date")
        due_date = stacked.get("Due Date")
        inv_no = stacked.get("Invoice Number")
        if not inv_date:
            for kv in doc.key_values:
                if "invoice date" in kv.key.lower():
                    inv_date = (kv.value, None)
                elif "due date" in kv.key.lower():
                    due_date = (kv.value, None)
                elif "invoice number" in kv.key.lower():
                    inv_no = (kv.value, None)
        if inv_no:
            facts.append(f"- **Invoice Number:** {inv_no[0]}")
        if inv_date:
            facts.append(f"- **Invoice Date:** {inv_date[0]}")
            if inv_date[1]:
                citations.append(inv_date[1])
        if due_date:
            facts.append(f"- **Due Date:** {due_date[0]}")
        if items:
            names = _human_join([f"**{it['description']}**" for it in items if it.get("description")])
            if names:
                facts.append(f"- **Items Listed:** {names}")
                citations.extend(item_cites[:1])
        if fin["items"].get("Total"):
            total_line = f"- **Total Amount:** **{fin['items']['Total']}**"
            if fin["total_words"]:
                total_line += f" ({fin['total_words']})"
            facts.append(total_line)
            if "Total" in fin["citations"]:
                citations.append(fin["citations"]["Total"])

        answer = "\n".join(lines + facts) if facts else lines[0]
        return QAResponse(
            doc_id=doc.doc_id,
            question=question,
            answer=answer,
            confidence=0.93,
            model_used="LayoutLMv3 Studio Offline QA",
            method="layout-document-overview",
            citations=citations[:3],
        )

    # General document overview (reports, papers, letters, multi-page PDFs)
    overview = ""
    if doc.summary and doc.summary.overview:
        clean_ov = _clean_ocr_text(doc.summary.overview, use_inr=use_inr)
        sents = _SENT_SPLIT_RE.split(clean_ov)
        overview = " ".join(sents[:3]).strip()
    lines = [f"This document is **{doc_type}** ({doc.page_count} page{'s' if doc.page_count != 1 else ''}, {doc.total_words} words)."]
    if overview:
        lines.append("")
        lines.append(overview)
    kv_highlights = []
    for kv in doc.key_values[:4]:
        k_clean = _clean_ocr_text(kv.key, use_inr=use_inr)
        v_clean = _clean_ocr_text(kv.value, use_inr=use_inr)
        kv_highlights.append(f"- **{k_clean}:** {v_clean}")
    if kv_highlights:
        lines.append("")
        lines.extend(kv_highlights)

    cites = [
        QACitation(
            page_number=s.get("page", 1),
            block_id=f"p{s.get('page', 1)}_b000",
            block_type="section",
            bbox=[0, 0, 100, 100],
            bbox_norm=[0, 0, 1000, 1000],
            snippet=_clean_ocr_text(s.get("summary", ""), use_inr=use_inr)[:220],
            score=0.9,
        )
        for s in (doc.summary.section_summaries if doc.summary else [])[:2]
    ]
    return QAResponse(
        doc_id=doc.doc_id,
        question=question,
        answer="\n".join(lines),
        confidence=0.90,
        model_used="LayoutLMv3 Studio Offline QA",
        method="layout-document-overview",
        citations=cites,
    )


def _try_specialized_layout_qa(docs: List[StructuredDocument], question: str, intent: str) -> Optional[QAResponse]:
    """Answer structured layout queries directly using 2D bounding boxes and tables."""
    doc = docs[0]
    use_inr = _doc_uses_inr(doc)

    # 1. Overview / "What is this document?"
    if intent == "overview":
        return _build_document_overview(docs, question)

    # 2. Items / Products / Description column lookup
    if intent == "items_table":
        for d in docs:
            items, cols, item_cites = _extract_table_items(d)
            if items:
                lines = ["Here are the items listed in the document:"]
                for it in items:
                    name = it.get("description") or "Item"
                    extras = []
                    if it.get("qty"):
                        extras.append(f"Qty: {it['qty']}")
                    if it.get("unit_price"):
                        extras.append(f"Unit price: {it['unit_price']}")
                    if it.get("hsn"):
                        extras.append(f"HSN: {it['hsn']}")
                    if it.get("tax"):
                        extras.append(f"Tax: {it['tax']}")
                    if it.get("amount"):
                        extras.append(f"Amount: {it['amount']}")
                    if extras:
                        lines.append(f"- **{name}** — " + ", ".join(extras))
                    else:
                        lines.append(f"- **{name}**")
                return QAResponse(
                    doc_id=d.doc_id,
                    question=question,
                    answer="\n".join(lines),
                    confidence=0.94,
                    model_used="LayoutLMv3 Studio Offline QA",
                    method="layout-table-column",
                    citations=item_cites[:4],
                )

    # 3. Total in words
    if intent == "total_words":
        for d in docs:
            fin = _extract_invoice_financials(d)
            if fin["total_words"]:
                return QAResponse(
                    doc_id=d.doc_id,
                    question=question,
                    answer=f"The total in words is **{fin['total_words']}**.",
                    confidence=0.94,
                    model_used="LayoutLMv3 Studio Offline QA",
                    method="layout-financial-match",
                    citations=[fin["citations"]["Total"]] if "Total" in fin["citations"] else [],
                )

    # 4. Money / Total / Sub-total / Tax lookup (2D row-aligned!)
    if intent in ("money", "subtotal", "tax"):
        for d in docs:
            fin = _extract_invoice_financials(d)
            fin_items = fin["items"]
            if not fin_items:
                continue

            if intent == "subtotal" and "Sub-total" in fin_items:
                return QAResponse(
                    doc_id=d.doc_id,
                    question=question,
                    answer=f"The sub-total is **{fin_items['Sub-total']}**.",
                    confidence=0.95,
                    model_used="LayoutLMv3 Studio Offline QA",
                    method="layout-financial-match",
                    citations=[fin["citations"]["Sub-total"]],
                )

            if intent == "tax":
                q_low = question.lower()
                if "cgst" in q_low and "CGST" in fin_items:
                    ans = f"The **CGST** amount is **{fin_items['CGST']}**."
                    cites = [fin["citations"]["CGST"]]
                elif "sgst" in q_low and "SGST" in fin_items:
                    ans = f"The **SGST** amount is **{fin_items['SGST']}**."
                    cites = [fin["citations"]["SGST"]]
                else:
                    parts = [f"- **{k}:** {fin_items[k]}" for k in ("CGST", "SGST", "Tax") if k in fin_items]
                    if not parts:
                        continue
                    ans = "Here is the tax breakdown:\n" + "\n".join(parts)
                    cites = [fin["citations"][k] for k in ("CGST", "SGST", "Tax") if k in fin["citations"]]
                return QAResponse(
                    doc_id=d.doc_id,
                    question=question,
                    answer=ans,
                    confidence=0.94,
                    model_used="LayoutLMv3 Studio Offline QA",
                    method="layout-financial-match",
                    citations=cites[:3],
                )

            if intent == "money" and "Total" in fin_items:
                lines = [f"The total amount is **{fin_items['Total']}**."]
                if fin["total_words"]:
                    lines.append(f"In words: *{fin['total_words']}*.")
                breakdown = [f"{k}: {fin_items[k]}" for k in ("Sub-total", "CGST", "SGST", "Tax") if k in fin_items]
                if breakdown:
                    lines.append("Breakdown: " + " · ".join(breakdown))
                return QAResponse(
                    doc_id=d.doc_id,
                    question=question,
                    answer="\n".join(lines),
                    confidence=0.96,
                    model_used="LayoutLMv3 Studio Offline QA",
                    method="layout-financial-match",
                    citations=[fin["citations"]["Total"]],
                )

    # 5. Stacked Invoice Date / Due Date / Invoice Number
    if intent in ("date", "due_date", "id_field"):
        q_low = question.lower()
        for d in docs:
            stacked = _extract_stacked_dates_and_ids(d)
            if intent == "due_date" and "Due Date" in stacked:
                val, cite = stacked["Due Date"]
                return QAResponse(
                    doc_id=d.doc_id,
                    question=question,
                    answer=f"The due date is **{val}**.",
                    confidence=0.95,
                    model_used="LayoutLMv3 Studio Offline QA",
                    method="layout-stacked-kv",
                    citations=[cite],
                )
            if intent == "date":
                if "due" in q_low and "Due Date" in stacked:
                    val, cite = stacked["Due Date"]
                    return QAResponse(
                        doc_id=d.doc_id,
                        question=question,
                        answer=f"The due date is **{val}**.",
                        confidence=0.95,
                        model_used="LayoutLMv3 Studio Offline QA",
                        method="layout-stacked-kv",
                        citations=[cite],
                    )
                if "Invoice Date" in stacked:
                    val, cite = stacked["Invoice Date"]
                    extra = f" The due date is **{stacked['Due Date'][0]}**." if "Due Date" in stacked else ""
                    return QAResponse(
                        doc_id=d.doc_id,
                        question=question,
                        answer=f"The invoice date is **{val}**.{extra}",
                        confidence=0.95,
                        model_used="LayoutLMv3 Studio Offline QA",
                        method="layout-stacked-kv",
                        citations=[cite],
                    )
            if intent == "id_field" and "invoice" in q_low and "Invoice Number" in stacked:
                val, cite = stacked["Invoice Number"]
                return QAResponse(
                    doc_id=d.doc_id,
                    question=question,
                    answer=f"The invoice number is **{val}**.",
                    confidence=0.95,
                    model_used="LayoutLMv3 Studio Offline QA",
                    method="layout-stacked-kv",
                    citations=[cite],
                )

    # 6. Parties / Companies / Who is involved
    if intent == "person_org":
        q_low = question.lower()
        if any(k in q_low for k in ("who is listed", "involved", "parties", "companies", "from and to", "vendor and")):
            parties = _extract_parties(doc)
            if parties:
                names = [f"- **{p[0]}**" for p in parties[:4]]
                return QAResponse(
                    doc_id=doc.doc_id,
                    question=question,
                    answer="The organizations/parties listed in the document are:\n" + "\n".join(names),
                    confidence=0.92,
                    model_used="LayoutLMv3 Studio Offline QA",
                    method="layout-entity-match",
                    citations=[p[1] for p in parties[:2]],
                )

    return None


# ---------------------------------------------------------------------------
# BM25 + LayoutLMv3 Hybrid Fallback
# ---------------------------------------------------------------------------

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
    q_low = question.lower()
    q_set = set(q_tokens)
    intent = _detect_question_intent(question)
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
        if intent in ("date", "due_date") and any(w in key_low for w in ("date", "issued", "due", "deadline", "period")):
            score += 1.8
        elif intent in ("money", "subtotal", "tax") and any(w in key_low for w in ("total", "amount", "balance", "subtotal", "tax", "price", "cost", "fee")):
            score += 1.8
        elif intent == "person_org" and any(w in key_low for w in ("vendor", "client", "customer", "author", "name", "from", "to", "company", "prepared")):
            score += 1.6
        elif intent == "location" and any(w in key_low for w in ("address", "location", "city", "site", "ship")):
            score += 1.5
        if score > 0.9:
            ranked.append((score, doc_id, kv))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked


def _collect_corpus(docs: List[StructuredDocument]) -> Tuple[List[Dict[str, Any]], List[Tuple[str, KeyValuePair]]]:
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
                    "use_inr": _doc_uses_inr(doc),
                    "page_number": page.page_number,
                    "block": blk,
                    "context_header": last_header,
                    "embedding": embs.get(blk.id),
                })
    return items, all_kvs


def _extract_focused_answer(question: str, intent: str, text: str, use_inr: bool = False) -> str:
    clean = _clean_ocr_text(text, use_inr=use_inr)
    if intent == "email":
        m = _EMAIL_RE.search(clean)
        if m:
            return f"The email address found is **{m.group(0)}**."
    if intent in ("date", "due_date"):
        m = _DATE_RE.search(clean)
        if m and len(clean.split()) <= 28:
            return f"The date mentioned is **{m.group(0)}**."
    if intent in ("money", "subtotal", "tax"):
        matches = _MONEY_RE.findall(clean)
        if matches and len(clean.split()) <= 30:
            val = _clean_money(matches[-1] if "total" in question.lower() else matches[0], use_inr=use_inr)
            return f"The amount found is **{val}**."

    sents = [s.strip() for s in _SENT_SPLIT_RE.split(clean) if s.strip()]
    if len(sents) <= 1 and len(clean.split()) > 35:
        clauses = [c.strip() for c in re.split(r"(?<=\.)\s+|\s+-\s+|\s*;\s*", clean) if len(c.strip().split()) >= 3]
        if len(clauses) > 1:
            sents = clauses
    if len(sents) <= 1:
        return clean

    q_toks = set(_tokenize(question, drop_generic=True))
    best_sent = sents[0]
    best_score = -1.0
    for s in sents:
        s_toks = set(_tokenize(s))
        overlap = len(q_toks & s_toks)
        bonus = 0.0
        if intent in ("date", "due_date") and _DATE_RE.search(s):
            bonus += 1.5
        elif intent in ("money", "subtotal", "tax") and _MONEY_RE.search(s):
            bonus += 1.5
        elif intent == "number" and _NUMBER_RE.search(s):
            bonus += 1.0
        elif _NUMBER_RE.search(s) and any(k in question.lower() for k in ("accuracy", "rate", "percent", "latency", "drop", "reach", "score")):
            bonus += 1.5
        score = overlap + bonus
        if score > best_score:
            best_score = score
            best_sent = s
    if len(best_sent.split()) <= 3 and len(sents) > 1:
        return clean
    return best_sent.strip()


def _format_kv_answer(key: str, val: str, use_inr: bool = False) -> str:
    k_clean = _clean_ocr_text(key, use_inr=use_inr).rstrip(":")
    v_clean = _clean_ocr_text(val, use_inr=use_inr)
    if k_clean.lower() == "prepared by":
        return f"This was prepared by **{v_clean}**."
    if k_clean.lower() in ("vendor", "seller", "from"):
        return f"The vendor is **{v_clean}**."
    if k_clean.lower() in ("bill to", "customer", "client"):
        return f"It is billed to **{v_clean}**."
    return f"The **{k_clean}** is **{v_clean}**."


def _answer_hybrid_offline(docs: List[StructuredDocument], question: str, top_k: int = 3) -> QAResponse:
    primary_doc_id = docs[0].doc_id
    intent = _detect_question_intent(question)

    # 1. Try specialized 2D layout & table handlers first (huge accuracy + readability jump!)
    specialized = _try_specialized_layout_qa(docs, question, intent)
    if specialized is not None:
        return specialized

    q_tokens = _tokenize(question, drop_generic=(intent != "general"))
    if not q_tokens:
        q_tokens = _tokenize_raw(question)

    items, all_kvs = _collect_corpus(docs)
    if not items and not all_kvs:
        return QAResponse(
            doc_id=primary_doc_id,
            question=question,
            answer="I couldn't find any readable text in this document yet. Try re-uploading a clearer scan or checking the Layout Viewer.",
            confidence=0.0,
            model_used="LayoutLMv3 Studio Offline QA",
            method="no-content",
        )

    # 2. Structured Key-Value matching
    kv_hits = _score_key_values(question, q_tokens, all_kvs)
    top_kv = kv_hits[0] if kv_hits else None

    if top_kv and top_kv[0] >= 3.2:
        kv_score, kv_doc_id, kv = top_kv
        doc_obj = next((d for d in docs if d.doc_id == kv_doc_id), docs[0])
        use_inr = _doc_uses_inr(doc_obj)
        answer = _format_kv_answer(kv.key, kv.value, use_inr=use_inr)
        confidence = min(0.96, round(0.55 + 0.09 * kv_score, 3))
        citations = [
            QACitation(
                page_number=kv.page_number,
                block_id=kv.block_id,
                block_type="key_value",
                bbox=kv.bbox,
                bbox_norm=kv.bbox_norm,
                snippet=f"{_clean_ocr_text(kv.key, use_inr)}: {_clean_ocr_text(kv.value, use_inr)}",
                score=round(kv_score, 3),
            )
        ]
        return QAResponse(
            doc_id=kv_doc_id,
            question=question,
            answer=answer,
            confidence=confidence,
            model_used="LayoutLMv3 Studio Offline QA",
            method="layout-kv-match",
            citations=citations,
        )

    # 3. BM25 + LayoutLMv3 multimodal embedding coherence
    corpus_tokens = [_tokenize(f"{it['context_header']} {it['block'].text}") for it in items]
    bm25 = _bm25_scores(q_tokens, corpus_tokens)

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
        words_in_blk = blk.text.strip().split()

        # Strongly avoid returning a lone 1-word title like "Invoice" or "Description"
        is_lone_label = len(words_in_blk) <= 1 and blk.block_type in ("title", "header")
        if is_lone_label and intent in ("money", "subtotal", "tax", "date", "due_date", "number", "email", "person_org", "items_table"):
            continue
        if lex <= 0.05:
            continue

        emb_sim = 0.0
        if seed_centroid is not None and it["embedding"] is not None:
            emb_sim = max(0.0, float(np.dot(it["embedding"], seed_centroid)))

        intent_bonus = 0.0
        if intent in ("date", "due_date") and _DATE_RE.search(blk.text):
            intent_bonus = 1.4
        elif intent in ("money", "subtotal", "tax") and _MONEY_RE.search(blk.text):
            intent_bonus = 1.6
        elif intent == "email" and _EMAIL_RE.search(blk.text):
            intent_bonus = 1.8
        elif intent == "number" and _NUMBER_RE.search(blk.text):
            intent_bonus = 0.9

        layout_prior = 0.25 * float(blk.importance_score)
        if blk.block_type == "key_value":
            layout_prior += 0.35
        if is_lone_label:
            layout_prior -= 0.8

        blk_low = blk.text.lower()
        phrase_bonus = min(0.8, sum(0.15 for t in q_tokens if t in blk_low))

        total_score = lex + 1.15 * emb_sim + intent_bonus + layout_prior + phrase_bonus
        if total_score > 0.55:
            scored_blocks.append((total_score, it))

    scored_blocks.sort(key=lambda x: x[0], reverse=True)

    if not scored_blocks:
        return QAResponse(
            doc_id=primary_doc_id,
            question=question,
            answer=(
                "I couldn't find a direct match for that question in the document.\n"
                "Try asking something like *\"What is this document?\"*, *\"What is the total amount?\"*, "
                "or mention a keyword visible in the Layout Viewer."
            ),
            confidence=0.0,
            model_used="LayoutLMv3 Studio Offline QA",
            method="no-match",
        )

    top_score, top_it = scored_blocks[0]
    blk = top_it["block"]
    answer = _extract_focused_answer(question, intent, blk.text, use_inr=top_it["use_inr"])
    confidence = min(0.92, round(1.0 - math.exp(-0.28 * max(0.2, top_score)), 3))

    citations: List[QACitation] = []
    seen = set()
    for sc, it in scored_blocks:
        b = it["block"]
        key = (it["page_number"], b.id)
        if key in seen:
            continue
        seen.add(key)
        snippet = _clean_ocr_text(b.text, use_inr=it["use_inr"])
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        citations.append(
            QACitation(
                page_number=it["page_number"],
                block_id=b.id,
                block_type=b.block_type,
                bbox=b.bbox,
                bbox_norm=b.bbox_norm,
                snippet=snippet,
                score=round(sc, 3),
            )
        )
        if len(citations) >= max(1, top_k):
            break

    return QAResponse(
        doc_id=top_it["doc_id"],
        question=question,
        answer=answer,
        confidence=confidence,
        model_used="LayoutLMv3 Studio Offline QA",
        method="layoutlmv3-hybrid-qa",
        citations=citations,
    )


def _answer_transformers_qa(docs: List[StructuredDocument], question: str, top_k: int = 3) -> QAResponse:
    import torch

    tokenizer, model, _mtype, model_id, device = registry.get_qa_model()
    items, _ = _collect_corpus(docs)
    if not items:
        return _answer_hybrid_offline(docs, question, top_k)

    q_tokens = _tokenize(question, drop_generic=True) or _tokenize_raw(question)
    corpus_tokens = [_tokenize(f"{it['context_header']} {it['block'].text}") for it in items]
    bm25 = _bm25_scores(q_tokens, corpus_tokens)

    top_indices = sorted(range(len(items)), key=lambda i: bm25[i] + 0.3 * items[i]["block"].importance_score, reverse=True)[: max(4, top_k + 2)]

    candidates: List[Dict[str, Any]] = []
    with torch.no_grad():
        for idx in top_indices:
            it = items[idx]
            blk: LayoutBlock = it["block"]
            clean_ctx = _clean_ocr_text(blk.text, use_inr=it["use_inr"])
            context = f"{it['context_header']}: {clean_ctx}" if it["context_header"] and it["context_header"] not in clean_ctx else clean_ctx
            inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512).to(device)
            outputs = model(**inputs)
            start_probs = torch.softmax(outputs.start_logits[0], dim=-1)
            end_probs = torch.softmax(outputs.end_logits[0], dim=-1)
            start_idx = int(torch.argmax(start_probs).item())
            end_idx = int(torch.argmax(end_probs[start_idx : start_idx + 40]).item()) + start_idx
            ans_text = tokenizer.decode(inputs["input_ids"][0][start_idx : end_idx + 1], skip_special_tokens=True).strip()
            score = float((start_probs[start_idx] * end_probs[end_idx]).item())
            if ans_text and ans_text.lower() not in ("", "[cls]", "<s>"):
                candidates.append({"answer": ans_text, "score": score, "item": it})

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
            snippet=_clean_ocr_text(c["item"]["block"].text, use_inr=c["item"]["use_inr"])[:220],
            score=round(c["score"], 4),
        )
        for c in candidates[:top_k]
    ]
    return QAResponse(
        doc_id=best["item"]["doc_id"],
        question=question,
        answer=best["answer"],
        confidence=round(min(0.99, best["score"]), 4),
        model_used=model_id,
        method="transformers-extractive-qa",
        citations=citations,
    )


def _answer_docqa(docs: List[StructuredDocument], question: str, top_k: int = 3) -> QAResponse:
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


def answer_question(docs: List[StructuredDocument], question: str, top_k: int = 3) -> QAResponse:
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

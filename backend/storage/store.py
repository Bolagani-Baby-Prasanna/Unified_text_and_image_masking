"""SQLite persistence + structured JSON / CSV / Markdown exporters."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from backend.core.config import resolve_path
from backend.core.schemas import DocumentSummary, StructuredDocument

_LOCK = threading.Lock()


def _get_conn() -> sqlite3.Connection:
    db_path = resolve_path("db_path")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create SQLite schema for documents, blocks, key-values, and QA history."""
    with _LOCK:
        conn = _get_conn()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    source_files TEXT NOT NULL,
                    page_count INTEGER NOT NULL,
                    total_words INTEGER NOT NULL,
                    layout_model_used TEXT NOT NULL,
                    ocr_engines_used TEXT NOT NULL,
                    offline_mode INTEGER NOT NULL,
                    processing_time_sec REAL NOT NULL,
                    combined_text TEXT NOT NULL,
                    summary_json TEXT,
                    document_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS layout_blocks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    block_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    reading_order INTEGER NOT NULL,
                    block_type TEXT NOT NULL,
                    text TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    bbox_norm_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    importance_score REAL NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS key_values (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    block_id TEXT NOT NULL,
                    field_key TEXT NOT NULL,
                    field_value TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS qa_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    model_used TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.commit()
        finally:
            conn.close()


def _embeddings_dir() -> Path:
    d = resolve_path("data_dir") / "embeddings"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_block_embeddings(doc_id: str, block_ids: List[str], embeddings: np.ndarray) -> None:
    """Persist LayoutLMv3 block embeddings locally as compact float32 .npz."""
    if embeddings is None or len(block_ids) == 0:
        return
    out_path = _embeddings_dir() / f"{doc_id}.npz"
    np.savez_compressed(
        str(out_path),
        block_ids=np.array(block_ids, dtype=object),
        embeddings=embeddings.astype(np.float32),
    )


def load_block_embeddings(doc_id: str) -> Optional[Dict[str, np.ndarray]]:
    """Load persisted LayoutLMv3 block embeddings keyed by block_id."""
    emb_path = _embeddings_dir() / f"{doc_id}.npz"
    if not emb_path.exists():
        return None
    try:
        data = np.load(str(emb_path), allow_pickle=True)
        block_ids = data["block_ids"].tolist()
        embeddings = data["embeddings"]
        return {str(bid): embeddings[i] for i, bid in enumerate(block_ids)}
    except Exception:
        return None


def export_document_files(doc: StructuredDocument) -> Dict[str, str]:
    """Write structured JSON, CSV, and Markdown representations to data/exports/."""
    export_dir = resolve_path("export_dir") / doc.doc_id
    export_dir.mkdir(parents=True, exist_ok=True)

    json_path = export_dir / f"{doc.doc_id}_structured.json"
    csv_path = export_dir / f"{doc.doc_id}_blocks.csv"
    kv_csv_path = export_dir / f"{doc.doc_id}_key_values.csv"
    md_path = export_dir / f"{doc.doc_id}_structured.md"

    # 1. Structured JSON
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(doc.model_dump(), f, indent=2, ensure_ascii=False)

    # 2. Blocks CSV
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "page_number", "reading_order", "block_id", "block_type",
            "column_index", "text", "x1", "y1", "x2", "y2",
            "norm_x1", "norm_y1", "norm_x2", "norm_y2",
            "confidence", "importance_score", "entity_label",
        ])
        for page in doc.pages:
            for blk in page.blocks:
                writer.writerow([
                    blk.page_number, blk.reading_order, blk.id, blk.block_type,
                    blk.column_index, blk.text,
                    *blk.bbox, *blk.bbox_norm,
                    round(blk.confidence, 4), round(blk.importance_score, 4),
                    blk.entity_label or "",
                ])

    # 3. Key-Values CSV
    with kv_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["page_number", "block_id", "key", "value", "confidence", "bbox"])
        for kv in doc.key_values:
            writer.writerow([
                kv.page_number, kv.block_id, kv.key, kv.value,
                round(kv.confidence, 4), json.dumps(kv.bbox),
            ])

    # 4. Layout-Structured Markdown
    md_lines: List[str] = [
        f"# {doc.title}",
        "",
        f"- **Document ID:** `{doc.doc_id}`",
        f"- **Pages:** {doc.page_count}",
        f"- **Total Words:** {doc.total_words}",
        f"- **Layout Model:** `{doc.layout_model_used}`",
        f"- **OCR Engines:** {', '.join(doc.ocr_engines_used)}",
        f"- **Offline Mode:** {doc.offline_mode}",
        f"- **Processed At:** {doc.created_at}",
        "",
    ]
    if doc.summary:
        md_lines.extend([
            "## Summary",
            "",
            doc.summary.overview,
            "",
        ])
        if doc.summary.key_points:
            md_lines.append("### Key Points")
            md_lines.append("")
            for kp in doc.summary.key_points:
                md_lines.append(f"- {kp}")
            md_lines.append("")

    if doc.key_values:
        md_lines.extend([
            "## Extracted Key-Value Fields",
            "",
            "| Page | Field | Value |",
            "|------|-------|-------|",
        ])
        for kv in doc.key_values:
            k_safe = kv.key.replace("|", "\\|")
            v_safe = kv.value.replace("|", "\\|")
            md_lines.append(f"| {kv.page_number} | **{k_safe}** | {v_safe} |")
        md_lines.append("")

    for page in doc.pages:
        md_lines.extend([
            f"## Page {page.page_number} (`{page.source_filename}`)",
            "",
        ])
        for blk in page.blocks:
            if blk.block_type == "title":
                md_lines.append(f"### {blk.text}")
            elif blk.block_type == "header":
                md_lines.append(f"#### {blk.text}")
            elif blk.block_type == "list_item":
                md_lines.append(f"- {blk.text}")
            elif blk.block_type == "key_value" and blk.key:
                md_lines.append(f"- **{blk.key}:** {blk.value or ''}")
            elif blk.block_type == "footer":
                md_lines.append(f"> *Footer:* {blk.text}")
            else:
                md_lines.append(blk.text)
            md_lines.append("")

    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    return {
        "json": str(json_path),
        "csv_blocks": str(csv_path),
        "csv_key_values": str(kv_csv_path),
        "markdown": str(md_path),
    }


def save_document(doc: StructuredDocument) -> StructuredDocument:
    """Persist structured document in SQLite and regenerate export files."""
    init_db()
    export_paths = export_document_files(doc)
    doc.export_paths = export_paths

    with _LOCK:
        conn = _get_conn()
        try:
            conn.execute("DELETE FROM layout_blocks WHERE doc_id = ?", (doc.doc_id,))
            conn.execute("DELETE FROM key_values WHERE doc_id = ?", (doc.doc_id,))

            conn.execute(
                """
                INSERT OR REPLACE INTO documents (
                    doc_id, title, created_at, source_files, page_count, total_words,
                    layout_model_used, ocr_engines_used, offline_mode, processing_time_sec,
                    combined_text, summary_json, document_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.doc_id,
                    doc.title,
                    doc.created_at,
                    json.dumps(doc.source_files),
                    doc.page_count,
                    doc.total_words,
                    doc.layout_model_used,
                    json.dumps(doc.ocr_engines_used),
                    1 if doc.offline_mode else 0,
                    doc.processing_time_sec,
                    doc.combined_text,
                    json.dumps(doc.summary.model_dump()) if doc.summary else None,
                    json.dumps(doc.model_dump()),
                ),
            )

            block_rows = []
            for page in doc.pages:
                for blk in page.blocks:
                    block_rows.append((
                        doc.doc_id, blk.id, blk.page_number, blk.reading_order,
                        blk.block_type, blk.text,
                        json.dumps(blk.bbox), json.dumps(blk.bbox_norm),
                        blk.confidence, blk.importance_score,
                    ))
            if block_rows:
                conn.executemany(
                    """
                    INSERT INTO layout_blocks (
                        doc_id, block_id, page_number, reading_order, block_type, text,
                        bbox_json, bbox_norm_json, confidence, importance_score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    block_rows,
                )

            kv_rows = [
                (doc.doc_id, kv.page_number, kv.block_id, kv.key, kv.value, json.dumps(kv.bbox), kv.confidence)
                for kv in doc.key_values
            ]
            if kv_rows:
                conn.executemany(
                    """
                    INSERT INTO key_values (
                        doc_id, page_number, block_id, field_key, field_value, bbox_json, confidence
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    kv_rows,
                )

            conn.commit()
        finally:
            conn.close()
    return doc


def update_document_summary(doc_id: str, summary: DocumentSummary) -> Optional[StructuredDocument]:
    doc = get_document(doc_id)
    if not doc:
        return None
    doc.summary = summary
    return save_document(doc)


def list_documents(search: str = "") -> List[Dict[str, Any]]:
    init_db()
    with _LOCK:
        conn = _get_conn()
        try:
            if search.strip():
                pattern = f"%{search.strip()}%"
                rows = conn.execute(
                    """
                    SELECT doc_id, title, created_at, source_files, page_count, total_words,
                           layout_model_used, ocr_engines_used, offline_mode, processing_time_sec,
                           summary_json
                    FROM documents
                    WHERE title LIKE ? OR combined_text LIKE ?
                    ORDER BY created_at DESC
                    """,
                    (pattern, pattern),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT doc_id, title, created_at, source_files, page_count, total_words,
                           layout_model_used, ocr_engines_used, offline_mode, processing_time_sec,
                           summary_json
                    FROM documents
                    ORDER BY created_at DESC
                    """
                ).fetchall()
        finally:
            conn.close()

    results = []
    for r in rows:
        summary_preview = ""
        if r["summary_json"]:
            try:
                summary_preview = json.loads(r["summary_json"]).get("overview", "")[:220]
            except Exception:
                pass
        results.append({
            "doc_id": r["doc_id"],
            "title": r["title"],
            "created_at": r["created_at"],
            "source_files": json.loads(r["source_files"]),
            "page_count": r["page_count"],
            "total_words": r["total_words"],
            "layout_model_used": r["layout_model_used"],
            "ocr_engines_used": json.loads(r["ocr_engines_used"]),
            "offline_mode": bool(r["offline_mode"]),
            "processing_time_sec": r["processing_time_sec"],
            "summary_preview": summary_preview,
        })
    return results


def get_document(doc_id: str) -> Optional[StructuredDocument]:
    init_db()
    with _LOCK:
        conn = _get_conn()
        try:
            row = conn.execute(
                "SELECT document_json FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        finally:
            conn.close()
    if not row:
        return None
    return StructuredDocument(**json.loads(row["document_json"]))


def delete_document(doc_id: str) -> bool:
    import shutil

    init_db()
    with _LOCK:
        conn = _get_conn()
        try:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM layout_blocks WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM key_values WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM qa_history WHERE doc_id = ?", (doc_id,))
            conn.commit()
            deleted = cur.rowcount > 0
        finally:
            conn.close()

    # Clean up stored files
    for path in (
        resolve_path("upload_dir") / doc_id,
        resolve_path("export_dir") / doc_id,
    ):
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)
    emb = _embeddings_dir() / f"{doc_id}.npz"
    if emb.exists():
        emb.unlink(missing_ok=True)
    return deleted


def log_qa(doc_id: str, question: str, answer: str, confidence: float, model_used: str, citations: List[Dict[str, Any]]) -> None:
    init_db()
    with _LOCK:
        conn = _get_conn()
        try:
            conn.execute(
                """
                INSERT INTO qa_history (doc_id, question, answer, confidence, model_used, citations_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_id, question, answer, confidence, model_used, json.dumps(citations)),
            )
            conn.commit()
        finally:
            conn.close()


def get_qa_history(doc_id: Optional[str] = None, limit: int = 30) -> List[Dict[str, Any]]:
    init_db()
    with _LOCK:
        conn = _get_conn()
        try:
            if doc_id:
                rows = conn.execute(
                    """
                    SELECT doc_id, question, answer, confidence, model_used, citations_json, created_at
                    FROM qa_history WHERE doc_id = ? ORDER BY id DESC LIMIT ?
                    """,
                    (doc_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT doc_id, question, answer, confidence, model_used, citations_json, created_at
                    FROM qa_history ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        finally:
            conn.close()
    return [
        {
            "doc_id": r["doc_id"],
            "question": r["question"],
            "answer": r["answer"],
            "confidence": r["confidence"],
            "model_used": r["model_used"],
            "citations": json.loads(r["citations_json"]),
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def build_blocks_csv_bytes(doc: StructuredDocument) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["page", "reading_order", "block_id", "type", "text", "bbox", "bbox_norm", "confidence", "importance"])
    for p in doc.pages:
        for b in p.blocks:
            writer.writerow([p.page_number, b.reading_order, b.id, b.block_type, b.text, b.bbox, b.bbox_norm, round(b.confidence, 4), round(b.importance_score, 4)])
    return buf.getvalue().encode("utf-8")

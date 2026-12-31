"""FastAPI application for LayoutLMv3 Offline Document Intelligence."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.core.config import PROJECT_ROOT, load_config, resolve_path, save_config
from backend.core.model_registry import registry
from backend.core.schemas import ModelSettingsUpdate, QARequest, SummarizeRequest
from backend.pipeline.document_pipeline import process_documents
from backend.pipeline.ingestion import SUPPORTED_EXTENSIONS
from backend.pipeline.qa_engine import answer_question
from backend.pipeline.summarizer import summarize_document
from backend.storage.store import (
    build_blocks_csv_bytes,
    delete_document,
    get_document,
    get_qa_history,
    init_db,
    list_documents,
    log_qa,
    update_document_summary,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(
    title="LayoutLMv3 Offline Document Intelligence",
    description="Layout-aware document processing, summarization, QA, and structured storage powered by LayoutLMv3.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _on_startup() -> None:
    load_config()
    init_db()
    logger.info("Server ready. Data dir: %s", resolve_path("data_dir"))


# ---------------------------------------------------------------------------
# Health & Model Configuration
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health() -> dict:
    status = registry.get_status()
    return {
        "status": "ok",
        "offline_mode": status["offline_mode"],
        "device": status["device"],
        "active": status["active"],
        "ocr_status": status["ocr_status"],
    }


@app.get("/api/settings/models")
def get_model_settings() -> dict:
    return registry.get_status()


@app.post("/api/settings/models")
def update_model_settings(payload: ModelSettingsUpdate) -> dict:
    cfg = load_config()

    if payload.offline_mode is not None:
        cfg["offline_mode"] = bool(payload.offline_mode)
    if payload.device is not None and payload.device in ("auto", "cpu", "cuda"):
        cfg["device"] = payload.device

    active = cfg.setdefault("active", {})
    if payload.layout_model is not None and payload.layout_model in cfg.get("layout_models", {}):
        active["layout_model"] = payload.layout_model
    if payload.ocr_engine is not None and payload.ocr_engine in cfg.get("ocr_engines", {}):
        active["ocr_engine"] = payload.ocr_engine
    if payload.summarization_model is not None and payload.summarization_model in cfg.get("summarization_models", {}):
        active["summarization_model"] = payload.summarization_model
    if payload.qa_model is not None and payload.qa_model in cfg.get("qa_models", {}):
        active["qa_model"] = payload.qa_model

    custom = cfg.setdefault("custom_models", {})
    if payload.custom_layout_model_id is not None:
        custom["layout_model_id"] = payload.custom_layout_model_id.strip()
    if payload.custom_summarization_model_id is not None:
        custom["summarization_model_id"] = payload.custom_summarization_model_id.strip()
    if payload.custom_qa_model_id is not None:
        custom["qa_model_id"] = payload.custom_qa_model_id.strip()

    save_config(cfg)
    registry.clear_cache()
    return registry.get_status()


@app.post("/api/settings/models/clear-cache")
def clear_model_cache() -> dict:
    registry.clear_cache()
    return {"cleared": True, "status": registry.get_status()}


# ---------------------------------------------------------------------------
# Document Processing & Retrieval
# ---------------------------------------------------------------------------

@app.post("/api/documents/process")
async def upload_and_process(
    files: List[UploadFile] = File(...),
    title: str = Form(""),
    run_layoutlmv3: bool = Form(True),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one document image or PDF.")

    tmp_dir = Path(tempfile.mkdtemp(prefix="lmv3_upload_"))
    saved_inputs: List[Tuple[str, Path]] = []
    try:
        for idx, upload in enumerate(files):
            orig_name = upload.filename or f"upload_{idx + 1}.png"
            ext = Path(orig_name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file format '{ext}' ({orig_name}). Supported: {sorted(SUPPORTED_EXTENSIONS)}",
                )
            dest = tmp_dir / f"{idx:03d}_{Path(orig_name).name}"
            with dest.open("wb") as out:
                shutil.copyfileobj(upload.file, out)
            saved_inputs.append((orig_name, dest))

        doc = process_documents(
            saved_inputs,
            title=title,
            run_layoutlmv3=run_layoutlmv3,
        )
        return doc.model_dump()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Document processing failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.get("/api/documents")
def api_list_documents(q: str = Query("", description="Optional keyword search")) -> dict:
    return {"documents": list_documents(search=q)}


@app.get("/api/documents/{doc_id}")
def api_get_document(doc_id: str) -> dict:
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc.model_dump()


@app.delete("/api/documents/{doc_id}")
def api_delete_document(doc_id: str) -> dict:
    ok = delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "doc_id": doc_id}


@app.get("/api/documents/{doc_id}/pages/{page_number}/image")
def api_get_page_image(doc_id: str, page_number: int) -> FileResponse:
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    page = next((p for p in doc.pages if p.page_number == page_number), None)
    if not page:
        raise HTTPException(status_code=404, detail="Page not found.")
    img_path = resolve_path("upload_dir") / doc_id / "pages" / page.image_filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Rendered page image missing.")
    return FileResponse(str(img_path), media_type="image/png")


@app.get("/api/documents/{doc_id}/export/{fmt}")
def api_export_document(doc_id: str, fmt: str):
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    fmt = fmt.lower()
    export_dir = resolve_path("export_dir") / doc_id

    if fmt == "json":
        p = export_dir / f"{doc_id}_structured.json"
        if p.exists():
            return FileResponse(str(p), media_type="application/json", filename=f"{doc_id}_structured.json")
        return JSONResponse(doc.model_dump())

    if fmt == "csv":
        p = export_dir / f"{doc_id}_blocks.csv"
        if p.exists():
            return FileResponse(str(p), media_type="text/csv", filename=f"{doc_id}_blocks.csv")
        return Response(
            content=build_blocks_csv_bytes(doc),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{doc_id}_blocks.csv"'},
        )

    if fmt == "kv_csv":
        p = export_dir / f"{doc_id}_key_values.csv"
        if p.exists():
            return FileResponse(str(p), media_type="text/csv", filename=f"{doc_id}_key_values.csv")
        raise HTTPException(status_code=404, detail="Key-value CSV export not found.")

    if fmt == "markdown" or fmt == "md":
        p = export_dir / f"{doc_id}_structured.md"
        if p.exists():
            return FileResponse(str(p), media_type="text/markdown", filename=f"{doc_id}_structured.md")
        return PlainTextResponse(doc.combined_text)

    raise HTTPException(status_code=400, detail="Unsupported format. Use: json, csv, kv_csv, markdown.")


# ---------------------------------------------------------------------------
# Summarization & Question Answering
# ---------------------------------------------------------------------------

@app.post("/api/documents/{doc_id}/summarize")
def api_resummarize(doc_id: str, payload: SummarizeRequest) -> dict:
    doc = get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    summary = summarize_document(
        doc.pages,
        doc.key_values,
        max_sentences=payload.max_sentences,
        style=payload.style,
    )
    updated = update_document_summary(doc_id, summary)
    return updated.summary.model_dump() if updated and updated.summary else summary.model_dump()


@app.post("/api/qa")
def api_ask_question(payload: QARequest) -> dict:
    ids: List[str] = []
    if payload.doc_ids:
        ids.extend([i for i in payload.doc_ids if i])
    if payload.doc_id and payload.doc_id not in ids:
        ids.insert(0, payload.doc_id)
    if not ids:
        raise HTTPException(status_code=400, detail="Provide `doc_id` or `doc_ids`.")

    docs = []
    for did in ids:
        d = get_document(did)
        if d:
            docs.append(d)
    if not docs:
        raise HTTPException(status_code=404, detail="No matching documents found.")

    try:
        resp = answer_question(docs, payload.question, top_k=payload.top_k)
        log_qa(
            doc_id=resp.doc_id,
            question=resp.question,
            answer=resp.answer,
            confidence=resp.confidence,
            model_used=resp.model_used,
            citations=[c.model_dump() for c in resp.citations],
        )
        return resp.model_dump()
    except Exception as exc:
        logger.exception("QA failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/qa/history")
def api_qa_history(doc_id: Optional[str] = Query(None), limit: int = Query(30, ge=1, le=200)) -> dict:
    return {"history": get_qa_history(doc_id=doc_id, limit=limit)}


# ---------------------------------------------------------------------------
# Offline Static Frontend
# ---------------------------------------------------------------------------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend UI missing.")
    return FileResponse(str(index_path))

"""Dynamic model loader, cache checker, and switcher for offline/online use.

Supports swapping:
  - LayoutLMv3 backbone (or any LayoutLMv3 fine-tuned checkpoint / local path)
  - Summarization model (built-in offline layout-extractive OR HF seq2seq model)
  - Question Answering model (built-in offline LayoutLMv3 hybrid QA OR HF QA / DocVQA)
  - OCR engine (auto / easyocr / tesseract / pymupdf)
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

from backend.core.config import get_effective_model_id, load_config, resolve_path

logger = logging.getLogger(__name__)


def _hf_cache_dirs() -> list[Path]:
    dirs = []
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        dirs.append(Path(hf_home) / "hub")
    hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        dirs.append(Path(hub_cache))
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")
    try:
        dirs.append(resolve_path("models_dir"))
    except Exception:
        pass
    seen = set()
    unique = []
    for d in dirs:
        s = str(d)
        if s not in seen:
            seen.add(s)
            unique.append(d)
    return unique


def is_model_cached_locally(model_id: str) -> bool:
    """Return True if a built-in model, local directory, or HF cached repo exists."""
    if not model_id:
        return False
    if model_id.startswith("builtin:"):
        return True

    local_path = Path(model_id)
    if local_path.exists() and local_path.is_dir():
        return (local_path / "config.json").exists()

    # Check project models/ folder (e.g. models/microsoft--layoutlmv3-base)
    safe_name = model_id.replace("/", "--")
    repo_dir_name = f"models--{safe_name}"
    for base in _hf_cache_dirs():
        direct = base / safe_name
        if direct.exists() and (direct / "config.json").exists():
            return True
        repo_dir = base / repo_dir_name
        snapshots = repo_dir / "snapshots"
        if snapshots.exists():
            for snap in snapshots.iterdir():
                if snap.is_dir() and (snap / "config.json").exists():
                    # Make sure weights exist
                    has_weights = any(
                        snap.glob(pat) for pat in ("*.safetensors", "*.bin", "pytorch_model*.bin")
                    )
                    if has_weights:
                        return True
    return False


def resolve_local_model_path(model_id: str) -> str:
    """If model exists in project `models/`, return its path; else return model_id."""
    local_path = Path(model_id)
    if local_path.exists():
        return str(local_path)
    safe_name = model_id.replace("/", "--")
    try:
        project_model = resolve_path("models_dir") / safe_name
        if project_model.exists() and (project_model / "config.json").exists():
            return str(project_model)
    except Exception:
        pass
    return model_id


def detect_device(requested: str = "auto") -> str:
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class ModelRegistry:
    """Thread-safe lazy loader & cache for multimodal, summarization, and QA models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._layout_bundle: Optional[Tuple[str, Any, Any, str]] = None  # (key, processor, model, task)
        self._sum_bundle: Optional[Tuple[str, Any, Any]] = None  # (key, tokenizer, model)
        self._qa_bundle: Optional[Tuple[str, Any, Any, str]] = None  # (key, tokenizer/proc, model, type)
        self._load_errors: Dict[str, str] = {}

    def clear_cache(self, category: Optional[str] = None) -> None:
        """Unload cached models so switching models frees RAM immediately."""
        with self._lock:
            if category in (None, "layout"):
                self._layout_bundle = None
                self._load_errors.pop("layout", None)
            if category in (None, "summarization"):
                self._sum_bundle = None
                self._load_errors.pop("summarization", None)
            if category in (None, "qa"):
                self._qa_bundle = None
                self._load_errors.pop("qa", None)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_layout_model(self) -> Tuple[Any, Any, str, str, str]:
        """Return (processor, model, task, model_id, device)."""
        cfg = load_config()
        offline = bool(cfg.get("offline_mode", True))
        device = detect_device(cfg.get("device", "auto"))
        entry = get_effective_model_id("layout")
        model_id = resolve_local_model_path(entry["model_id"])
        task = entry.get("task", "feature-extraction")
        cache_key = f"{model_id}|{task}|{device}|{offline}"

        with self._lock:
            if self._layout_bundle and self._layout_bundle[0] == cache_key:
                _, proc, model, loaded_task = self._layout_bundle
                return proc, model, loaded_task, entry["model_id"], device

            logger.info("Loading LayoutLMv3 model: %s (task=%s, offline=%s, device=%s)", model_id, task, offline, device)
            try:
                from transformers import (
                    AutoModel,
                    AutoModelForTokenClassification,
                    AutoProcessor,
                )

                processor = AutoProcessor.from_pretrained(
                    model_id,
                    apply_ocr=False,
                    local_files_only=offline,
                )

                # Detect if the model checkpoint is actually token-classification
                if task == "token-classification":
                    model = AutoModelForTokenClassification.from_pretrained(
                        model_id, local_files_only=offline
                    )
                else:
                    model = AutoModel.from_pretrained(
                        model_id, local_files_only=offline
                    )

                model.to(device)
                model.eval()
                self._layout_bundle = (cache_key, processor, model, task)
                self._load_errors.pop("layout", None)
                return processor, model, task, entry["model_id"], device
            except Exception as exc:
                self._load_errors["layout"] = str(exc)
                raise RuntimeError(
                    f"Failed to load Layout model '{entry['model_id']}' "
                    f"(offline_mode={offline}). Download it via `python scripts/download_models.py` "
                    f"or switch model in Model Settings. Details: {exc}"
                ) from exc

    def get_summarizer_model(self) -> Tuple[Any, Any, str, str]:
        """Return (tokenizer, model, model_id, device) for HF seq2seq summarizer."""
        cfg = load_config()
        offline = bool(cfg.get("offline_mode", True))
        device = detect_device(cfg.get("device", "auto"))
        entry = get_effective_model_id("summarization")
        model_id = resolve_local_model_path(entry["model_id"])
        cache_key = f"{model_id}|{device}|{offline}"

        with self._lock:
            if self._sum_bundle and self._sum_bundle[0] == cache_key:
                _, tokenizer, model = self._sum_bundle
                return tokenizer, model, entry["model_id"], device

            logger.info("Loading summarization model: %s (offline=%s, device=%s)", model_id, offline, device)
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
                model = AutoModelForSeq2SeqLM.from_pretrained(model_id, local_files_only=offline)
                model.to(device)
                model.eval()
                self._sum_bundle = (cache_key, tokenizer, model)
                self._load_errors.pop("summarization", None)
                return tokenizer, model, entry["model_id"], device
            except Exception as exc:
                self._load_errors["summarization"] = str(exc)
                raise

    def get_qa_model(self) -> Tuple[Any, Any, str, str, str]:
        """Return (tokenizer_or_processor, model, model_type, model_id, device)."""
        cfg = load_config()
        offline = bool(cfg.get("offline_mode", True))
        device = detect_device(cfg.get("device", "auto"))
        entry = get_effective_model_id("qa")
        model_id = resolve_local_model_path(entry["model_id"])
        model_type = entry.get("type", "transformers-qa")
        cache_key = f"{model_id}|{model_type}|{device}|{offline}"

        with self._lock:
            if self._qa_bundle and self._qa_bundle[0] == cache_key:
                _, tok, model, mtype = self._qa_bundle
                return tok, model, mtype, entry["model_id"], device

            logger.info("Loading QA model: %s (type=%s, offline=%s)", model_id, model_type, offline)
            try:
                if model_type == "transformers-docqa":
                    from transformers import pipeline as hf_pipeline

                    docqa = hf_pipeline(
                        "document-question-answering",
                        model=model_id,
                        device=0 if device == "cuda" else -1,
                        model_kwargs={"local_files_only": offline},
                    )
                    self._qa_bundle = (cache_key, None, docqa, model_type)
                    self._load_errors.pop("qa", None)
                    return None, docqa, model_type, entry["model_id"], device

                from transformers import AutoModelForQuestionAnswering, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=offline)
                model = AutoModelForQuestionAnswering.from_pretrained(model_id, local_files_only=offline)
                model.to(device)
                model.eval()
                self._qa_bundle = (cache_key, tokenizer, model, model_type)
                self._load_errors.pop("qa", None)
                return tokenizer, model, model_type, entry["model_id"], device
            except Exception as exc:
                self._load_errors["qa"] = str(exc)
                raise

    def get_status(self) -> Dict[str, Any]:
        """Return full model catalog with offline cache status & active selection."""
        cfg = load_config()
        status = {
            "offline_mode": bool(cfg.get("offline_mode", True)),
            "device": detect_device(cfg.get("device", "auto")),
            "requested_device": cfg.get("device", "auto"),
            "cuda_available": torch.cuda.is_available(),
            "active": cfg.get("active", {}),
            "custom_models": cfg.get("custom_models", {}),
            "loaded": {
                "layout": self._layout_bundle[0].split("|")[0] if self._layout_bundle else None,
                "summarization": self._sum_bundle[0].split("|")[0] if self._sum_bundle else None,
                "qa": self._qa_bundle[0].split("|")[0] if self._qa_bundle else None,
            },
            "errors": dict(self._load_errors),
            "catalog": {},
            "ocr_engines": cfg.get("ocr_engines", {}),
        }

        for cat in ("layout_models", "summarization_models", "qa_models"):
            entries = {}
            for key, item in cfg.get(cat, {}).items():
                enriched = dict(item)
                enriched["cached_offline"] = is_model_cached_locally(item.get("model_id", ""))
                entries[key] = enriched
            status["catalog"][cat] = entries

        # Check EasyOCR & Tesseract availability
        status["ocr_status"] = check_ocr_availability()
        return status


def check_ocr_availability() -> Dict[str, bool]:
    """Probe which local OCR backends are available offline."""
    import shutil

    easyocr_ok = False
    try:
        import easyocr  # noqa: F401
        easyocr_dir = Path.home() / ".EasyOCR" / "model"
        easyocr_ok = easyocr_dir.exists() and any(easyocr_dir.glob("*.pth"))
    except Exception:
        easyocr_ok = False

    tesseract_ok = False
    try:
        import pytesseract
        cmd = pytesseract.pytesseract.tesseract_cmd
        tesseract_ok = bool(shutil.which(cmd) or (Path(cmd).exists() if cmd else False))
    except Exception:
        tesseract_ok = False

    pymupdf_ok = False
    try:
        import fitz  # noqa: F401
        pymupdf_ok = True
    except Exception:
        pymupdf_ok = False

    return {
        "easyocr": easyocr_ok,
        "tesseract": tesseract_ok,
        "pymupdf": pymupdf_ok,
    }


registry = ModelRegistry()

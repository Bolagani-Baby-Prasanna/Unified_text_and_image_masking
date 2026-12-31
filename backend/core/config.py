"""Configuration manager for models, offline mode, and project paths.

Users can edit `config/models.json` directly OR update settings live via the
Web UI / REST API (`POST /api/settings/models`).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "models.json"

_LOCK = threading.Lock()
_CACHE: Dict[str, Any] | None = None


def apply_offline_env(offline_mode: bool) -> None:
    """Apply or clear Hugging Face offline environment variables."""
    if offline_mode:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        os.environ.pop("HF_DATASETS_OFFLINE", None)


def _ensure_directories(cfg: Dict[str, Any]) -> None:
    paths = cfg.get("paths", {})
    for key in ("data_dir", "upload_dir", "export_dir", "models_dir"):
        rel = paths.get(key)
        if rel:
            (PROJECT_ROOT / rel).mkdir(parents=True, exist_ok=True)
    db_rel = paths.get("db_path")
    if db_rel:
        (PROJECT_ROOT / db_rel).parent.mkdir(parents=True, exist_ok=True)


def load_config(force_reload: bool = False) -> Dict[str, Any]:
    """Load configuration from `config/models.json`."""
    global _CACHE
    with _LOCK:
        if _CACHE is not None and not force_reload:
            return json.loads(json.dumps(_CACHE))
        if not CONFIG_PATH.exists():
            raise FileNotFoundError(f"Configuration file missing: {CONFIG_PATH}")
        with CONFIG_PATH.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
        _ensure_directories(cfg)
        apply_offline_env(bool(cfg.get("offline_mode", True)))
        _CACHE = cfg
        return json.loads(json.dumps(cfg))


def save_config(new_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Persist updated configuration to `config/models.json`."""
    global _CACHE
    with _LOCK:
        _ensure_directories(new_cfg)
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CONFIG_PATH.open("w", encoding="utf-8") as f:
            json.dump(new_cfg, f, indent=2)
        apply_offline_env(bool(new_cfg.get("offline_mode", True)))
        _CACHE = json.loads(json.dumps(new_cfg))
        return json.loads(json.dumps(new_cfg))


def resolve_path(key: str) -> Path:
    """Resolve a configured relative path against the project root."""
    cfg = load_config()
    rel = cfg.get("paths", {}).get(key)
    if not rel:
        raise KeyError(f"Unknown configured path key: {key}")
    p = Path(rel)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def get_effective_model_id(category: str) -> Dict[str, Any]:
    """Resolve the active model entry, respecting any user custom override.

    category: 'layout' | 'summarization' | 'qa'
    """
    cfg = load_config()
    active = cfg.get("active", {})
    custom = cfg.get("custom_models", {})

    mapping = {
        "layout": ("layout_model", "layout_models", "layout_model_id", "feature-extraction"),
        "summarization": ("summarization_model", "summarization_models", "summarization_model_id", "transformers-seq2seq"),
        "qa": ("qa_model", "qa_models", "qa_model_id", "transformers-qa"),
    }
    if category not in mapping:
        raise ValueError(f"Unsupported model category: {category}")

    active_key, catalog_key, custom_key, default_type = mapping[category]
    custom_id = (custom.get(custom_key) or "").strip()
    if custom_id:
        # Allow local directories OR Hugging Face model IDs
        return {
            "key": "custom",
            "label": f"Custom ({custom_id})",
            "model_id": custom_id,
            "type": default_type,
            "task": default_type,
            "max_length": 512,
            "is_custom": True,
        }

    selected_key = active.get(active_key)
    catalog = cfg.get(catalog_key, {})
    if selected_key not in catalog:
        selected_key = next(iter(catalog.keys()))
    entry = dict(catalog[selected_key])
    entry["key"] = selected_key
    entry["is_custom"] = False
    return entry

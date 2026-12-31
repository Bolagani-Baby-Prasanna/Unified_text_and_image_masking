"""Pre-download Hugging Face models locally for 100% offline execution.

Usage:
  python scripts/download_models.py --list
  python scripts/download_models.py layoutlmv3-base falconsai-summarizer distilbert-squad
  python scripts/download_models.py --custom deepset/roberta-base-squad2
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Ensure downloading can reach Hugging Face Hub
for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.pop(var, None)

from huggingface_hub import snapshot_download  # noqa: E402

from backend.core.config import load_config, resolve_path  # noqa: E402
from backend.core.model_registry import is_model_cached_locally  # noqa: E402


def list_catalog() -> dict[str, dict]:
    cfg = load_config(force_reload=True)
    # Undo offline env vars applied by load_config for downloading
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ.pop(var, None)
    all_models = {}
    for cat in ("layout_models", "summarization_models", "qa_models"):
        for key, item in cfg.get(cat, {}).items():
            all_models[key] = {"category": cat, **item}
    return all_models


def download_repo(model_id: str, dest_root: Path) -> None:
    if model_id.startswith("builtin:"):
        print(f"[SKIP] {model_id} is built-in (no download required).")
        return
    safe_name = model_id.replace("/", "--")
    target = dest_root / safe_name
    print(f"[DOWNLOADING] {model_id} -> {target}")
    snapshot_download(
        repo_id=model_id,
        local_dir=str(target),
        ignore_patterns=["*.h5", "*.msgpack", "*.ot", "flax_model*", "tf_model*"],
    )
    print(f"[OK] Saved offline copy to {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download open-source models for offline use.")
    parser.add_argument("keys", nargs="*", help="Model keys from config/models.json")
    parser.add_argument("--list", action="store_true", help="List all configured models and offline cache status")
    parser.add_argument("--custom", type=str, default="", help="Download any custom Hugging Face repo ID")
    args = parser.parse_args()

    catalog = list_catalog()
    models_dir = resolve_path("models_dir")
    models_dir.mkdir(parents=True, exist_ok=True)

    if args.list or (not args.keys and not args.custom):
        print("\nConfigured Models (config/models.json):\n")
        for key, info in catalog.items():
            cached = is_model_cached_locally(info["model_id"])
            status = "OFFLINE READY" if cached else "NOT CACHED"
            print(f"  {key:<28} [{status:<13}] {info['model_id']}")
        print("\nExample:")
        print("  python scripts/download_models.py falconsai-summarizer distilbert-squad\n")
        return

    if args.custom:
        download_repo(args.custom.strip(), models_dir)

    for key in args.keys:
        if key not in catalog:
            print(f"[ERROR] Unknown model key '{key}'. Use --list to see valid keys.")
            sys.exit(1)
        download_repo(catalog[key]["model_id"], models_dir)


if __name__ == "__main__":
    main()

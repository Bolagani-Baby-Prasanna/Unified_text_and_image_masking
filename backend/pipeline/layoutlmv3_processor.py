"""Internal LayoutLMv3 Multimodal Document Processor.

Runs Microsoft's LayoutLMv3 (or any swapped LayoutLMv3 fine-tuned checkpoint)
on the ACTUAL document page image + OCR words + normalized 0..1000 2D bounding boxes.

Produces:
  1. Per-block multimodal embeddings (text + 2D spatial layout + visual patches)
     used downstream by the offline LayoutLMv3 Hybrid QA & layout ranking engine.
  2. Refined layout block importance scores driven by LayoutLMv3 embedding salience.
  3. Optional entity labels (HEADER / QUESTION / ANSWER / etc.) when a fine-tuned
     token-classification checkpoint (e.g. `nielsr/layoutlmv3-finetuned-funsd`) is active.
  4. Detailed processing telemetry confirming genuine LayoutLMv3 inference.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from PIL import Image

from backend.core.model_registry import registry
from backend.core.schemas import LayoutBlock, WordToken

logger = logging.getLogger(__name__)


def _chunk_words(
    words: List[str],
    boxes: List[List[int]],
    chunk_size: int = 340,
    stride: int = 48,
) -> List[Tuple[int, List[str], List[List[int]]]]:
    """Split long pages into overlapping word chunks so subword tokens stay <= 512."""
    if not words:
        return []
    chunks = []
    start = 0
    n = len(words)
    while start < n:
        end = min(n, start + chunk_size)
        chunks.append((start, words[start:end], boxes[start:end]))
        if end >= n:
            break
        start = max(start + 1, end - stride)
    return chunks


def _sanitize_box(box: List[int]) -> List[int]:
    """Guarantee valid integer 0..1000 [x1, y1, x2, y2] expected by LayoutLMv3."""
    x1 = max(0, min(1000, int(box[0])))
    y1 = max(0, min(1000, int(box[1])))
    x2 = max(0, min(1000, int(box[2])))
    y2 = max(0, min(1000, int(box[3])))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def process_page_with_layoutlmv3(
    image: Image.Image,
    tokens: List[WordToken],
    blocks: List[LayoutBlock],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run LayoutLMv3 on a page image + reading-order words + 2D bounding boxes.

    Updates `tokens` and `blocks` in place with:
      - `layoutlm_norm` (multimodal representation norm per block)
      - refined `importance_score` fusing geometry + LayoutLMv3 salience
      - `entity_label` (if a token-classification LayoutLMv3 checkpoint is loaded)

    Returns:
        (stats_dict, block_embeddings_dict)
    """
    if not tokens or not blocks:
        return {
            "processed": False,
            "reason": "No OCR tokens found on page.",
        }, {}

    processor, model, task, model_id, device = registry.get_layout_model()

    words = [t.text for t in tokens]
    boxes = [_sanitize_box(t.bbox_norm) for t in tokens]
    chunks = _chunk_words(words, boxes, chunk_size=320, stride=48)

    token_vectors: Dict[int, List[np.ndarray]] = {}
    token_entities: Dict[int, str] = {}
    hidden_dim = 0
    total_visual_patches = 0
    total_subwords = 0

    id2label = getattr(model.config, "id2label", None) or {}

    with torch.no_grad():
        for start_idx, chunk_words, chunk_boxes in chunks:
            encoding = processor(
                image,
                chunk_words,
                boxes=chunk_boxes,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding="max_length",
            )

            # word_ids maps each subword token index back to its chunk word index
            try:
                word_ids = encoding.word_ids(batch_index=0)
            except Exception:
                word_ids = [None] * encoding["input_ids"].shape[1]

            model_inputs = {
                k: v.to(device)
                for k, v in encoding.items()
                if k in ("input_ids", "attention_mask", "bbox", "pixel_values", "token_type_ids")
            }

            outputs = model(**model_inputs, output_hidden_states=(task == "token-classification"))

            if task == "token-classification" and hasattr(outputs, "logits"):
                last_hidden = outputs.hidden_states[-1][0].detach().cpu().numpy()
                preds = outputs.logits[0].argmax(dim=-1).detach().cpu().numpy()
            else:
                last_hidden = outputs.last_hidden_state[0].detach().cpu().numpy()
                preds = None

            seq_len = encoding["input_ids"].shape[1]
            total_subwords += int(encoding["attention_mask"].sum().item())
            # LayoutLMv3 appends visual patch tokens right after text tokens (14x14 + 1 CLS = 197 patches)
            if last_hidden.shape[0] > seq_len:
                total_visual_patches = max(total_visual_patches, int(last_hidden.shape[0] - seq_len))
            hidden_dim = int(last_hidden.shape[1])

            for pos, w_id in enumerate(word_ids):
                if w_id is None or pos >= last_hidden.shape[0]:
                    continue
                global_word_idx = start_idx + int(w_id)
                if global_word_idx >= len(tokens):
                    continue
                vec = last_hidden[pos]
                token_vectors.setdefault(global_word_idx, []).append(vec)
                if preds is not None and global_word_idx not in token_entities:
                    raw_label = str(id2label.get(int(preds[pos]), "O"))
                    if raw_label != "O":
                        clean_lbl = raw_label.replace("B-", "").replace("I-", "")
                        token_entities[global_word_idx] = clean_lbl

    # Aggregate word-level LayoutLMv3 vectors -> per-block multimodal embeddings
    block_to_vecs: Dict[str, List[np.ndarray]] = {}
    block_to_entities: Dict[str, List[str]] = {}
    for w_idx, tok in enumerate(tokens):
        if w_idx in token_entities:
            tok.entity_label = token_entities[w_idx]
            if tok.block_id:
                block_to_entities.setdefault(tok.block_id, []).append(token_entities[w_idx])
        if w_idx in token_vectors and tok.block_id:
            mean_word_vec = np.mean(token_vectors[w_idx], axis=0)
            block_to_vecs.setdefault(tok.block_id, []).append(mean_word_vec)

    # Compute L2-normalized block embeddings & multimodal salience
    raw_block_vecs: Dict[str, np.ndarray] = {}
    for blk in blocks:
        vecs = block_to_vecs.get(blk.id)
        if vecs:
            raw_block_vecs[blk.id] = np.mean(vecs, axis=0).astype(np.float32)

    doc_centroid = None
    if raw_block_vecs:
        stacked = np.stack(list(raw_block_vecs.values()), axis=0)
        doc_centroid = np.mean(stacked, axis=0)
        c_norm = float(np.linalg.norm(doc_centroid)) + 1e-8
        doc_centroid = doc_centroid / c_norm

    block_embeddings: Dict[str, np.ndarray] = {}
    norms: List[float] = []
    for blk in blocks:
        vec = raw_block_vecs.get(blk.id)
        if vec is not None:
            v_norm = float(np.linalg.norm(vec))
            norms.append(v_norm)
            unit_vec = vec / (v_norm + 1e-8)
            block_embeddings[blk.id] = unit_vec
            blk.layoutlm_norm = round(v_norm, 4)

            # Semantic centrality in LayoutLMv3 multimodal embedding space
            centrality = 0.5
            if doc_centroid is not None:
                sim = float(np.dot(unit_vec, doc_centroid))
                centrality = max(0.0, min(1.0, (sim + 1.0) * 0.5))

            # Blend geometry/type prior with genuine LayoutLMv3 representation salience
            blk.importance_score = round(
                max(0.0, min(1.0, 0.62 * blk.importance_score + 0.38 * centrality)),
                4,
            )

        ents = block_to_entities.get(blk.id)
        if ents:
            # Majority predicted entity label from LayoutLMv3 token-classification head
            dominant = max(set(ents), key=ents.count)
            blk.entity_label = dominant

    stats = {
        "processed": True,
        "model_id": model_id,
        "task": task,
        "device": device,
        "chunks_processed": len(chunks),
        "tokens_encoded": len(token_vectors),
        "total_tokens": len(tokens),
        "subword_tokens_encoded": total_subwords,
        "visual_patch_tokens": total_visual_patches,
        "hidden_dim": hidden_dim,
        "blocks_embedded": len(block_embeddings),
        "mean_embedding_norm": round(float(np.mean(norms)), 4) if norms else 0.0,
        "entity_labels_detected": len(token_entities),
    }
    return stats, block_embeddings

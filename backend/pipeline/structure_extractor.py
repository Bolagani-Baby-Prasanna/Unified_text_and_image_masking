"""Layout-aware structure extractor: reading order, columns, blocks, K/V, tables.

Transforms flat OCR word tokens into semantically typed, reading-order-sorted
document blocks before & after LayoutLMv3 multimodal encoding.
"""

from __future__ import annotations

import re
import statistics
from typing import List, Tuple

from backend.core.schemas import KeyValuePair, LayoutBlock, TableCandidate, WordToken
from backend.pipeline.ocr_engine import normalize_bbox

_BULLET_RE = re.compile(r"^(?:[-*•▪●◦‣–—]|\d+[.)]|[a-zA-Z][.)])\s+")
_KV_COLON_RE = re.compile(r"^([A-Za-z][A-Za-z0-9\s/#&()._-]{1,42}):\s+(.+)$")


def _token_height(t: WordToken) -> int:
    return max(1, t.bbox[3] - t.bbox[1])


def _token_cy(t: WordToken) -> float:
    return 0.5 * (t.bbox[1] + t.bbox[3])


def _token_cx(t: WordToken) -> float:
    return 0.5 * (t.bbox[0] + t.bbox[2])


def _union_bbox(items: List[WordToken]) -> List[int]:
    return [
        min(t.bbox[0] for t in items),
        min(t.bbox[1] for t in items),
        max(t.bbox[2] for t in items),
        max(t.bbox[3] for t in items),
    ]


def _group_into_lines(tokens: List[WordToken], width: int, height: int) -> List[List[WordToken]]:
    """Group word tokens into visual horizontal text lines."""
    if not tokens:
        return []
    heights = [_token_height(t) for t in tokens]
    med_h = float(statistics.median(heights)) if heights else 16.0
    y_tol = max(6.0, med_h * 0.55)

    sorted_toks = sorted(tokens, key=lambda t: (_token_cy(t), t.bbox[0]))
    lines: List[List[WordToken]] = []
    line_centers: List[float] = []

    for tok in sorted_toks:
        cy = _token_cy(tok)
        best_idx = -1
        best_dist = y_tol + 1.0
        for i in range(len(lines) - 1, -1, -1):
            dist = abs(cy - line_centers[i])
            if dist <= y_tol and dist < best_dist:
                best_dist = dist
                best_idx = i
            elif line_centers[i] < cy - y_tol * 2.5:
                break
        if best_idx >= 0:
            lines[best_idx].append(tok)
            line_centers[best_idx] = sum(_token_cy(x) for x in lines[best_idx]) / len(lines[best_idx])
        else:
            lines.append([tok])
            line_centers.append(cy)

    # Sort tokens left-to-right within each line and split huge horizontal gaps (multi-column)
    final_lines: List[List[WordToken]] = []
    col_gap_thresh = max(width * 0.08, med_h * 3.8)
    for line in lines:
        line.sort(key=lambda t: t.bbox[0])
        subline: List[WordToken] = [line[0]]
        for prev, curr in zip(line, line[1:]):
            gap = curr.bbox[0] - prev.bbox[2]
            if gap > col_gap_thresh and len(subline) >= 1:
                final_lines.append(subline)
                subline = [curr]
            else:
                subline.append(curr)
        final_lines.append(subline)

    return final_lines


def _detect_columns(lines: List[List[WordToken]], width: int) -> Tuple[List[int], bool]:
    """Assign each line a column index (0 = left/full-width, 1 = right).

    Detects true 2-column layouts without misclassifying normal centered headers or tables.
    """
    if len(lines) < 6:
        return [0] * len(lines), False

    mid = width * 0.50
    left_only = 0
    right_only = 0
    spanning = 0
    boxes = [_union_bbox(ln) for ln in lines]

    for b in boxes:
        if b[2] < mid + width * 0.03:
            left_only += 1
        elif b[0] > mid - width * 0.03:
            right_only += 1
        else:
            spanning += 1

    # Require substantial content cleanly on BOTH sides of midpoint
    is_two_col = (left_only >= 3 and right_only >= 3 and (left_only + right_only) >= spanning * 1.4)
    if not is_two_col:
        return [0] * len(lines), False

    col_ids: List[int] = []
    for b in boxes:
        if b[0] < width * 0.35 and b[2] > width * 0.65:
            # Full-width header/title/footer
            col_ids.append(-1)
        elif 0.5 * (b[0] + b[2]) < mid:
            col_ids.append(0)
        else:
            col_ids.append(1)
    return col_ids, True


def _merge_lines_into_blocks(
    lines: List[List[WordToken]],
    col_ids: List[int],
    med_h: float,
    width: int,
    height: int,
) -> List[Tuple[List[WordToken], int, float]]:
    """Merge vertically adjacent lines in the same column into coherent blocks."""
    indexed = []
    for ln, cid in zip(lines, col_ids):
        b = _union_bbox(ln)
        avg_h = sum(_token_height(t) for t in ln) / max(1, len(ln))
        txt = " ".join(t.text for t in ln).strip()
        indexed.append((ln, b, cid, avg_h, txt))

    # Reading order: full-width top items first, then col 0 top-down, then col 1 top-down, then full-width bottom
    top_band = height * 0.16
    bot_band = height * 0.88

    def sort_key(item):
        _, b, cid, _, _ = item
        if b[1] < top_band and cid in (-1, 0):
            return (0, b[1], b[0])
        if b[3] > bot_band and cid == -1:
            return (4, b[1], b[0])
        if cid == -1:
            return (1, b[1], b[0])
        return (2 + cid, b[1], b[0])

    indexed.sort(key=sort_key)

    blocks: List[Tuple[List[WordToken], int, float]] = []
    for ln, b, cid, avg_h, txt in indexed:
        if not blocks:
            blocks.append((list(ln), max(0, cid), avg_h))
            continue

        prev_toks, prev_cid, prev_h = blocks[-1]
        prev_b = _union_bbox(prev_toks)
        prev_txt = " ".join(t.text for t in prev_toks).strip()

        v_gap = b[1] - prev_b[3]
        same_col = (max(0, cid) == prev_cid)
        h_ratio = max(avg_h, prev_h) / max(1.0, min(avg_h, prev_h))
        x_overlap = min(b[2], prev_b[2]) - max(b[0], prev_b[0])
        min_w = max(1, min(b[2] - b[0], prev_b[2] - prev_b[0]))
        aligned = (x_overlap / float(min_w) > 0.25) or abs(b[0] - prev_b[0]) < width * 0.05

        is_bullet_curr = bool(_BULLET_RE.match(txt))
        is_kv_curr = bool(_KV_COLON_RE.match(txt))
        is_kv_prev = bool(_KV_COLON_RE.match(prev_txt))
        looks_short_header = (len(prev_txt.split()) <= 7 and not prev_txt.endswith((".", ",", ";"))) and prev_h > med_h * 1.15

        can_merge = (
            same_col
            and 0 <= v_gap <= med_h * 1.45
            and h_ratio <= 1.28
            and aligned
            and not is_bullet_curr
            and not is_kv_curr
            and not is_kv_prev
            and not looks_short_header
        )
        if can_merge:
            prev_toks.extend(ln)
            blocks[-1] = (prev_toks, prev_cid, 0.5 * (prev_h + avg_h))
        else:
            blocks.append((list(ln), max(0, cid), avg_h))

    return blocks


def _classify_block(
    text: str,
    bbox: List[int],
    avg_h: float,
    med_h: float,
    width: int,
    height: int,
    reading_idx: int,
) -> Tuple[str, str | None, str | None]:
    """Classify block into title / header / footer / list_item / key_value / table_row / paragraph."""
    y1_frac = bbox[1] / float(max(1, height))
    y2_frac = bbox[3] / float(max(1, height))
    words = text.split()
    n_words = len(words)

    # Footer detection
    if y1_frac > 0.90 and n_words <= 18:
        return "footer", None, None

    # List item
    if _BULLET_RE.match(text):
        return "list_item", None, None

    # Inline key-value pair
    m_kv = _KV_COLON_RE.match(text)
    if m_kv and len(m_kv.group(1).split()) <= 6:
        k = m_kv.group(1).strip()
        v = m_kv.group(2).strip()
        return "key_value", k, v

    # Title (largest/prominent text near top)
    if y1_frac < 0.25 and avg_h >= med_h * 1.32 and n_words <= 16:
        return "title", None, None
    if reading_idx == 0 and y1_frac < 0.16 and n_words <= 12 and not text.endswith("."):
        return "title", None, None

    # Section Header
    is_upper = sum(1 for c in text if c.isupper()) >= max(3, int(0.65 * sum(1 for c in text if c.isalpha())))
    if (
        (avg_h >= med_h * 1.15 and n_words <= 12 and not text.endswith("."))
        or (is_upper and 1 <= n_words <= 9 and not text.endswith("."))
        or (re.match(r"^\d+(\.\d+)*\s+[A-Z]", text) and n_words <= 10 and not text.endswith("."))
    ):
        return "header", None, None

    return "paragraph", None, None


def _detect_tables_and_adjacent_kv(
    lines: List[List[WordToken]],
    width: int,
    height: int,
    page_number: int,
) -> Tuple[List[TableCandidate], List[KeyValuePair]]:
    """Detect row-aligned table structures and horizontal adjacent key-value pairs."""
    tables: List[TableCandidate] = []
    extra_kvs: List[KeyValuePair] = []
    if not lines:
        return tables, extra_kvs

    # Group line segments that share nearly identical y-center
    items = []
    for ln in lines:
        b = _union_bbox(ln)
        cy = 0.5 * (b[1] + b[3])
        h = max(1, b[3] - b[1])
        txt = " ".join(t.text for t in ln).strip()
        conf = sum(t.confidence for t in ln) / max(1, len(ln))
        items.append((cy, h, b, txt, conf))
    items.sort(key=lambda x: (x[0], x[2][0]))

    # Build horizontal bands
    bands: List[List[tuple]] = []
    for it in items:
        if bands and abs(it[0] - bands[-1][0][0]) <= max(8.0, 0.55 * max(it[1], bands[-1][0][1])):
            bands[-1].append(it)
            bands[-1].sort(key=lambda x: x[2][0])
        else:
            bands.append([it])

    # Horizontal 2-column bands where left looks like a label -> Key-Value pair
    for b_idx, band in enumerate(bands):
        if len(band) == 2:
            left, right = band[0], band[1]
            left_raw = left[3].strip()
            right_raw = right[3].strip()
            # Skip bands where left already contains an inline key: value pair or looks like a table header
            if ":" in left_raw and not left_raw.endswith(":"):
                continue
            if ":" in right_raw and not re.match(r"^\d{1,2}:\d{2}", right_raw):
                continue
            left_txt = left_raw.rstrip(":").strip()
            right_txt = right_raw
            if left_txt.lower() in ("item description", "description", "item", "qty", "quantity", "unit price"):
                continue
            if (
                1 <= len(left_txt.split()) <= 4
                and len(right_txt) >= 1
                and (left_raw.endswith(":") or left[2][2] < width * 0.45)
                and (right[2][0] - left[2][2]) > width * 0.03
                and len(right_txt.split()) <= 12
            ):
                comb_bbox = [
                    min(left[2][0], right[2][0]),
                    min(left[2][1], right[2][1]),
                    max(left[2][2], right[2][2]),
                    max(left[2][3], right[2][3]),
                ]
                extra_kvs.append(
                    KeyValuePair(
                        key=left_txt,
                        value=right_txt,
                        page_number=page_number,
                        block_id=f"p{page_number}_kv_adj_{b_idx}",
                        bbox=comb_bbox,
                        bbox_norm=normalize_bbox(comb_bbox, width, height),
                        confidence=round(0.5 * (left[4] + right[4]), 4),
                    )
                )

    # Multi-row bands with >= 3 columns -> Table candidate
    curr_table_bands: List[List[tuple]] = []
    for band in bands:
        if len(band) >= 3:
            curr_table_bands.append(band)
        else:
            if len(curr_table_bands) >= 2:
                rows = [[seg[3] for seg in b] for b in curr_table_bands]
                all_boxes = [seg[2] for b in curr_table_bands for seg in b]
                tb = [
                    min(x[0] for x in all_boxes),
                    min(x[1] for x in all_boxes),
                    max(x[2] for x in all_boxes),
                    max(x[3] for x in all_boxes),
                ]
                tables.append(
                    TableCandidate(
                        table_id=f"p{page_number}_tbl_{len(tables) + 1}",
                        page_number=page_number,
                        rows=rows,
                        bbox=tb,
                        bbox_norm=normalize_bbox(tb, width, height),
                    )
                )
            curr_table_bands = []
    if len(curr_table_bands) >= 2:
        rows = [[seg[3] for seg in b] for b in curr_table_bands]
        all_boxes = [seg[2] for b in curr_table_bands for seg in b]
        tb = [
            min(x[0] for x in all_boxes),
            min(x[1] for x in all_boxes),
            max(x[2] for x in all_boxes),
            max(x[3] for x in all_boxes),
        ]
        tables.append(
            TableCandidate(
                table_id=f"p{page_number}_tbl_{len(tables) + 1}",
                page_number=page_number,
                rows=rows,
                bbox=tb,
                bbox_norm=normalize_bbox(tb, width, height),
            )
        )

    return tables, extra_kvs


def extract_page_structure(
    tokens: List[WordToken],
    width: int,
    height: int,
    page_number: int,
) -> Tuple[List[WordToken], List[LayoutBlock], List[KeyValuePair], List[TableCandidate], str]:
    """Build reading-order tokens, typed layout blocks, K/V pairs, tables, and ordered text."""
    if not tokens:
        return [], [], [], [], ""

    heights = [_token_height(t) for t in tokens]
    med_h = float(statistics.median(heights)) if heights else 16.0

    lines = _group_into_lines(tokens, width, height)
    col_ids, _is_two_col = _detect_columns(lines, width)
    merged_blocks = _merge_lines_into_blocks(lines, col_ids, med_h, width, height)
    tables, adj_kvs = _detect_tables_and_adjacent_kv(lines, width, height, page_number)

    ordered_tokens: List[WordToken] = []
    layout_blocks: List[LayoutBlock] = []
    key_values: List[KeyValuePair] = []
    seen_kv_keys = set()

    for idx, (blk_tokens, col_idx, avg_h) in enumerate(merged_blocks):
        blk_id = f"p{page_number}_b{idx:03d}"
        blk_text = " ".join(t.text for t in blk_tokens).strip()
        if not blk_text:
            continue
        blk_bbox = _union_bbox(blk_tokens)
        blk_bbox_norm = normalize_bbox(blk_bbox, width, height)
        avg_conf = sum(t.confidence for t in blk_tokens) / max(1, len(blk_tokens))

        block_type, kv_key, kv_val = _classify_block(
            blk_text, blk_bbox, avg_h, med_h, width, height, idx
        )

        # Heuristic importance (refined later using LayoutLMv3 hidden representations)
        type_weights = {
            "title": 0.98,
            "header": 0.85,
            "key_value": 0.78,
            "table_row": 0.70,
            "paragraph": 0.65,
            "list_item": 0.62,
            "footer": 0.15,
        }
        pos_bonus = 0.08 * max(0.0, 1.0 - (blk_bbox_norm[1] / 1000.0))
        len_bonus = min(0.12, len(blk_tokens) / 180.0)
        importance = round(min(1.0, type_weights.get(block_type, 0.5) + pos_bonus + len_bonus), 4)

        for t in blk_tokens:
            t.line_id = idx
            t.block_id = blk_id
            ordered_tokens.append(t)

        block = LayoutBlock(
            id=blk_id,
            page_number=page_number,
            reading_order=idx,
            block_type=block_type,
            text=blk_text,
            bbox=blk_bbox,
            bbox_norm=blk_bbox_norm,
            confidence=round(avg_conf, 4),
            word_count=len(blk_tokens),
            column_index=col_idx,
            importance_score=importance,
            key=kv_key,
            value=kv_val,
        )
        layout_blocks.append(block)

        if kv_key and kv_val is not None:
            norm_k = kv_key.lower()
            seen_kv_keys.add(norm_k)
            key_values.append(
                KeyValuePair(
                    key=kv_key,
                    value=kv_val,
                    page_number=page_number,
                    block_id=blk_id,
                    bbox=blk_bbox,
                    bbox_norm=blk_bbox_norm,
                    confidence=round(avg_conf, 4),
                )
            )

    # Add adjacent horizontal K/V pairs not already captured inline
    for akv in adj_kvs:
        nk = akv.key.lower()
        if nk not in seen_kv_keys and len(akv.key) >= 2:
            seen_kv_keys.add(nk)
            key_values.append(akv)

    ordered_text = "\n\n".join(b.text for b in layout_blocks if b.block_type != "footer")
    if not ordered_text:
        ordered_text = "\n\n".join(b.text for b in layout_blocks)

    return ordered_tokens, layout_blocks, key_values, tables, ordered_text

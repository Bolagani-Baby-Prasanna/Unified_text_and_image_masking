"""Multi-document & multi-page ingestion (images + PDFs)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = IMAGE_EXTENSIONS | PDF_EXTENSIONS


@dataclass
class IngestedPage:
    page_number: int
    source_filename: str
    image_filename: str
    image_path: Path
    image: Image.Image
    width: int
    height: int
    native_words: Optional[List[Tuple[str, List[int], float]]] = field(default=None)
    # native_words items: (word_text, [x1, y1, x2, y2], confidence)


def _normalize_image(img: Image.Image, max_side: int = 2000) -> Image.Image:
    """Apply EXIF rotation, convert to RGB, and bound max side for fast CPU OCR/LayoutLMv3."""
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / float(longest)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    return img


def ingest_files(file_paths: List[Tuple[str, Path]], output_dir: Path, pdf_dpi: int = 180) -> List[IngestedPage]:
    """Ingest one or more images and/or multi-page PDFs into normalized page images.

    Args:
        file_paths: list of (original_filename, saved_temp_path)
        output_dir: directory to store rendered page PNGs (`data/uploads/<doc_id>/pages`)
        pdf_dpi: rasterization DPI for PDF pages
    """
    pages_dir = output_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    ingested: List[IngestedPage] = []
    page_num = 1

    for orig_name, src_path in file_paths:
        ext = Path(orig_name).suffix.lower()
        if ext in PDF_EXTENSIONS:
            import fitz  # PyMuPDF

            doc = fitz.open(str(src_path))
            try:
                zoom = pdf_dpi / 72.0
                mat = fitz.Matrix(zoom, zoom)
                for p_idx in range(len(doc)):
                    page = doc[p_idx]
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

                    # Extract embedded PDF words with exact bounding boxes scaled to rendered image
                    native_words: List[Tuple[str, List[int], float]] = []
                    sx = pix.width / float(page.rect.width or 1.0)
                    sy = pix.height / float(page.rect.height or 1.0)
                    raw_words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
                    for rw in raw_words:
                        text = str(rw[4]).strip()
                        if not text:
                            continue
                        x1 = max(0, min(pix.width - 1, int(round(rw[0] * sx))))
                        y1 = max(0, min(pix.height - 1, int(round(rw[1] * sy))))
                        x2 = max(x1 + 1, min(pix.width, int(round(rw[2] * sx))))
                        y2 = max(y1 + 1, min(pix.height, int(round(rw[3] * sy))))
                        native_words.append((text, [x1, y1, x2, y2], 0.99))

                    img_norm = _normalize_image(img)
                    if img_norm.size != img.size and native_words:
                        rx = img_norm.width / float(img.width)
                        ry = img_norm.height / float(img.height)
                        native_words = [
                            (
                                t,
                                [
                                    max(0, int(b[0] * rx)),
                                    max(0, int(b[1] * ry)),
                                    max(1, min(img_norm.width, int(b[2] * rx))),
                                    max(1, min(img_norm.height, int(b[3] * ry))),
                                ],
                                c,
                            )
                            for t, b, c in native_words
                        ]

                    image_filename = f"page_{page_num:03d}.png"
                    image_path = pages_dir / image_filename
                    img_norm.save(str(image_path), format="PNG")

                    ingested.append(
                        IngestedPage(
                            page_number=page_num,
                            source_filename=orig_name,
                            image_filename=image_filename,
                            image_path=image_path,
                            image=img_norm,
                            width=img_norm.width,
                            height=img_norm.height,
                            native_words=native_words if len(native_words) >= 5 else None,
                        )
                    )
                    page_num += 1
            finally:
                doc.close()

        elif ext in IMAGE_EXTENSIONS:
            with Image.open(str(src_path)) as raw_img:
                img_norm = _normalize_image(raw_img)
            image_filename = f"page_{page_num:03d}.png"
            image_path = pages_dir / image_filename
            img_norm.save(str(image_path), format="PNG")

            ingested.append(
                IngestedPage(
                    page_number=page_num,
                    source_filename=orig_name,
                    image_filename=image_filename,
                    image_path=image_path,
                    image=img_norm,
                    width=img_norm.width,
                    height=img_norm.height,
                    native_words=None,
                )
            )
            page_num += 1
        else:
            raise ValueError(f"Unsupported file type '{ext}' for file '{orig_name}'.")

    return ingested

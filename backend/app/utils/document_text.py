import asyncio
from dataclasses import dataclass
from pathlib import Path

import fitz
import pytesseract
from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    page_number: int
    chunk_index: int
    text: str
    character_start: int
    character_end: int


class DocumentTextExtractionError(RuntimeError):
    pass


def _ocr_image(image: Image.Image) -> str:
    try:
        return pytesseract.image_to_string(image).strip()
    except pytesseract.TesseractNotFoundError as exc:
        raise DocumentTextExtractionError(
            "OCR is unavailable because Tesseract is not installed on this host."
        ) from exc
    except (OSError, RuntimeError) as exc:
        raise DocumentTextExtractionError("The document image could not be OCR processed.") from exc


def _ocr_pdf_page(document: fitz.Document, page_number: int) -> str:
    page = document.load_page(page_number - 1)
    pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
    try:
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        return _ocr_image(image)
    finally:
        pixmap = None


def extract_document_text(path: Path, extension: str) -> list[ExtractedPage]:
    if extension == ".pdf":
        try:
            pages: list[ExtractedPage] = []
            with fitz.open(path) as document:
                for page_number in range(1, document.page_count + 1):
                    page = document.load_page(page_number - 1)
                    native_text = (page.get_text("text") or "").strip()
                    text = native_text if len(native_text) >= 10 else _ocr_pdf_page(document, page_number)
                    if text:
                        pages.append(ExtractedPage(page_number=page_number, text=text))
            return pages
        except fitz.FileDataError as exc:
            raise DocumentTextExtractionError("The stored PDF could not be opened.") from exc

    try:
        with Image.open(path) as image:
            text = _ocr_image(image.copy())
    except (UnidentifiedImageError, OSError) as exc:
        raise DocumentTextExtractionError("The stored image could not be opened.") from exc

    return [ExtractedPage(page_number=1, text=text)] if text else []


async def extract_document_text_async(path: Path, extension: str) -> list[ExtractedPage]:
    return await asyncio.to_thread(extract_document_text, path, extension)


def chunk_pages(pages: list[ExtractedPage], chunk_size: int = 1800, overlap: int = 200) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    chunks: list[dict] = []
    for page in pages:
        text = " ".join(page.text.split())
        if not text:
            continue

        chunk_index = 0
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunks.append(
                {
                    "page_number": page.page_number,
                    "chunk_index": chunk_index,
                    "text": text[start:end],
                    "character_start": start,
                    "character_end": end,
                }
            )
            if end == len(text):
                break
            start = end - overlap
            chunk_index += 1
    return chunks

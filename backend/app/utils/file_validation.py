from pathlib import Path
from typing import NamedTuple

import fitz
from PIL import Image, UnidentifiedImageError


class InspectedFile(NamedTuple):
    pages: int
    width: int | None = None
    height: int | None = None


class InvalidDocumentError(ValueError):
    pass


MIME_TYPES = {
    ".pdf": ("application/pdf",),
    ".png": ("image/png",),
    ".jpg": ("image/jpeg", "image/jpg"),
    ".jpeg": ("image/jpeg", "image/jpg"),
}
OCTET_STREAM = "application/octet-stream"


def inspect_document(path: Path, extension: str) -> InspectedFile:
    if extension == ".pdf":
        try:
            with fitz.open(stream=path.read_bytes(), filetype="pdf") as document:
                if document.needs_pass:
                    raise InvalidDocumentError("Password-protected PDFs are not supported.")
                if document.page_count < 1:
                    raise InvalidDocumentError("The PDF contains no pages.")
                return InspectedFile(pages=document.page_count)
        except (fitz.FileDataError, fitz.EmptyFileError) as exc:
            raise InvalidDocumentError("The file is not a valid PDF.") from exc

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.format not in {"PNG", "JPEG"}:
                raise InvalidDocumentError("Only PNG and JPEG images are supported.")
            return InspectedFile(pages=1, width=image.width, height=image.height)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidDocumentError("The file is not a valid PNG or JPEG image.") from exc

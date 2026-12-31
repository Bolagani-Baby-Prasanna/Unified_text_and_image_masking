import asyncio
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiofiles
from fastapi import HTTPException, UploadFile, status
from pymongo import DESCENDING
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import PyMongoError

from app.config import get_settings
from app.models.documents import (
    ANALYSIS_RESULTS_COLLECTION,
    CONVERSATIONS_COLLECTION,
    DOCUMENT_TEXT_CHUNKS_COLLECTION,
    DOCUMENTS_COLLECTION,
    METADATA_COLLECTION,
    PROCESSING_STATUS_COLLECTION,
    SUMMARIES_COLLECTION,
    DocumentKind,
    DocumentStatus,
)
from app.schemas.documents import DocumentMetadataResponse, DocumentResponse, ProcessingStatusResponse
from app.utils.file_validation import InvalidDocumentError, MIME_TYPES, OCTET_STREAM, inspect_document

logger = logging.getLogger(__name__)
DOCUMENT_ID_PATTERN = re.compile(r"^DOC-[0-9a-f]{32}$")
READ_CHUNK_SIZE = 64 * 1024


class DocumentNotFoundError(LookupError):
    pass


class DocumentStorageError(RuntimeError):
    pass


def _safe_filename(filename: str | None) -> str:
    normalized = (filename or "").replace("\\", "/")
    name = Path(normalized).name.strip()
    if not name or name in {".", ".."} or len(name) > 255:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="A valid filename is required.")
    if any(ord(character) < 32 for character in name):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="The filename contains invalid characters.")
    return name


def _validate_upload(filename: str, content_type: str | None) -> tuple[str, str]:
    extension = Path(filename).suffix.lower()
    accepted_types = MIME_TYPES.get(extension)
    if accepted_types is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF, PNG, JPG and JPEG files are supported.",
        )
    if content_type and content_type not in (*accepted_types, OCTET_STREAM):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="The declared content type does not match the filename extension.",
        )
    return extension, accepted_types[0]


def _document_response(record: dict[str, Any]) -> DocumentResponse:
    return DocumentResponse(
        id=record["_id"],
        name=record["name"],
        type=record["type"],
        mimeType=record["mime_type"],
        size=record["size"],
        uploadedAt=record["uploaded_at"],
        status=record["status"],
        pages=record["pages"],
    )


async def _write_upload(upload: UploadFile, temporary_path: Path, maximum_size: int) -> int:
    size = 0
    async with aiofiles.open(temporary_path, "wb") as destination:
        while chunk := await upload.read(READ_CHUNK_SIZE):
            size += len(chunk)
            if size > maximum_size:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File size must be {maximum_size // (1024 * 1024)} MB or less.",
                )
            await destination.write(chunk)
    if size == 0:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="The uploaded file is empty.")
    return size


async def upload_document(
    database: AsyncDatabase,
    upload: UploadFile,
    document_type: DocumentKind,
    title: str | None,
) -> DocumentResponse:
    settings = get_settings()
    original_filename = _safe_filename(upload.filename)
    extension, mime_type = _validate_upload(original_filename, upload.content_type)
    upload_directory = settings.resolved_upload_dir
    upload_directory.mkdir(parents=True, exist_ok=True)

    document_id = f"DOC-{uuid.uuid4().hex}"
    storage_name = f"{document_id}{extension}"
    temporary_path = upload_directory / f".{document_id}.part"
    stored_path = upload_directory / storage_name

    try:
        file_size = await _write_upload(upload, temporary_path, settings.max_upload_bytes)
        try:
            inspected = await asyncio.to_thread(inspect_document, temporary_path, extension)
        except InvalidDocumentError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc
        os.replace(temporary_path, stored_path)

        now = datetime.now(timezone.utc)
        record = {
            "_id": document_id,
            "name": (
                f"{title.strip()}{extension}"
                if title and title.strip() and Path(title.strip()).suffix.lower() != extension
                else (title or "").strip() or original_filename
            ),
            "type": document_type.value,
            "mime_type": mime_type,
            "size": file_size,
            "uploaded_at": now,
            "status": DocumentStatus.UPLOADED.value,
            "pages": inspected.pages,
            "storage_name": storage_name,
        }
        metadata = {
            "_id": document_id,
            "document_id": document_id,
            "original_filename": original_filename,
            "extension": extension,
            "mime_type": mime_type,
            "width": inspected.width,
            "height": inspected.height,
            "pages": inspected.pages,
        }
        status_record = {
            "_id": uuid.uuid4().hex,
            "document_id": document_id,
            "status": DocumentStatus.UPLOADED.value,
            "updated_at": now,
        }
        inserted_document = False
        inserted_metadata = False
        try:
            await database[DOCUMENTS_COLLECTION].insert_one(record)
            inserted_document = True
            await database[METADATA_COLLECTION].insert_one(metadata)
            inserted_metadata = True
            await database[PROCESSING_STATUS_COLLECTION].insert_one(status_record)
        except PyMongoError as exc:
            if inserted_metadata:
                await database[METADATA_COLLECTION].delete_one({"_id": document_id})
            if inserted_document:
                await database[DOCUMENTS_COLLECTION].delete_one({"_id": document_id})
            raise DocumentStorageError("The document metadata could not be saved.") from exc
        return _document_response(record)
    except (HTTPException, DocumentStorageError):
        temporary_path.unlink(missing_ok=True)
        stored_path.unlink(missing_ok=True)
        raise
    except OSError as exc:
        temporary_path.unlink(missing_ok=True)
        stored_path.unlink(missing_ok=True)
        logger.exception("Could not save uploaded document %s", document_id)
        raise DocumentStorageError("The uploaded file could not be stored.") from exc


async def list_documents(database: AsyncDatabase, skip: int, limit: int) -> list[DocumentResponse]:
    cursor = (
        database[DOCUMENTS_COLLECTION]
        .find({})
        .sort("uploaded_at", DESCENDING)
        .skip(skip)
        .limit(limit)
    )
    records = await cursor.to_list(length=limit)
    return [_document_response(record) for record in records]


async def get_document_record(database: AsyncDatabase, document_id: str) -> dict[str, Any]:
    if not DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Invalid document ID.")
    record = await database[DOCUMENTS_COLLECTION].find_one({"_id": document_id})
    if record is None:
        raise DocumentNotFoundError(document_id)
    return record


async def get_document(database: AsyncDatabase, document_id: str) -> DocumentResponse:
    return _document_response(await get_document_record(database, document_id))


async def get_document_metadata(database: AsyncDatabase, document_id: str) -> DocumentMetadataResponse:
    await get_document_record(database, document_id)
    record = await database[METADATA_COLLECTION].find_one({"document_id": document_id})
    if record is None:
        logger.error("Metadata missing for existing document %s", document_id)
        raise DocumentStorageError("Document metadata is unavailable.")
    return DocumentMetadataResponse(
        documentId=document_id,
        originalFilename=record["original_filename"],
        extension=record["extension"],
        mimeType=record["mime_type"],
        width=record.get("width"),
        height=record.get("height"),
        pages=record["pages"],
    )


async def get_processing_status(database: AsyncDatabase, document_id: str) -> ProcessingStatusResponse:
    record = await get_document_record(database, document_id)
    return ProcessingStatusResponse(
        documentId=document_id,
        status=record["status"],
        updatedAt=record["uploaded_at"],
    )


def get_stored_path(record: dict[str, Any]) -> Path:
    storage_name = record["storage_name"]
    if Path(storage_name).name != storage_name:
        raise DocumentStorageError("Stored document path is invalid.")
    return get_settings().resolved_upload_dir / storage_name


async def delete_document(database: AsyncDatabase, document_id: str) -> None:
    record = await get_document_record(database, document_id)
    path = get_stored_path(record)
    try:
        await database[DOCUMENTS_COLLECTION].delete_one({"_id": document_id})
        await database[METADATA_COLLECTION].delete_one({"document_id": document_id})
        await database[PROCESSING_STATUS_COLLECTION].delete_many({"document_id": document_id})
        await database[ANALYSIS_RESULTS_COLLECTION].delete_many({"document_id": document_id})
        await database[SUMMARIES_COLLECTION].delete_many({"document_id": document_id})
        await database[CONVERSATIONS_COLLECTION].delete_many({"document_id": document_id})
        await database[DOCUMENT_TEXT_CHUNKS_COLLECTION].delete_many({"document_id": document_id})
        path.unlink(missing_ok=True)
    except (OSError, PyMongoError) as exc:
        logger.exception("Could not delete document %s", document_id)
        raise DocumentStorageError("The document could not be completely deleted.") from exc

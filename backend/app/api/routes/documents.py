import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Path, Query, UploadFile, status
from fastapi.responses import FileResponse
from pymongo.asynchronous.database import AsyncDatabase

from app.api.dependencies import get_database
from app.models.documents import DocumentKind
from app.schemas.documents import DocumentMetadataResponse, DocumentResponse, ProcessingStatusResponse
from app.services import document_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])
DocumentId = Annotated[str, Path(min_length=36, max_length=36, pattern=r"^DOC-[0-9a-f]{32}$")]


def _not_found(document_id: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Document {document_id} was not found.")


@router.post("/upload", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: Annotated[UploadFile, File()],
    document_type: Annotated[DocumentKind, Form(alias="type")] = DocumentKind.OTHER,
    title: Annotated[str | None, Form(max_length=200)] = None,
    database: AsyncDatabase = Depends(get_database),
) -> DocumentResponse:
    try:
        return await document_service.upload_document(database, file, document_type, title)
    except document_service.DocumentStorageError as exc:
        logger.exception("Document upload failed")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    skip: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    database: AsyncDatabase = Depends(get_database),
) -> list[DocumentResponse]:
    return await document_service.list_documents(database, skip, limit)


@router.get("/{document_id}", response_model=DocumentResponse)
async def retrieve_document(
    document_id: DocumentId,
    database: AsyncDatabase = Depends(get_database),
) -> DocumentResponse:
    try:
        return await document_service.get_document(database, document_id)
    except document_service.DocumentNotFoundError as exc:
        raise _not_found(document_id) from exc


@router.get("/{document_id}/metadata", response_model=DocumentMetadataResponse)
async def retrieve_document_metadata(
    document_id: DocumentId,
    database: AsyncDatabase = Depends(get_database),
) -> DocumentMetadataResponse:
    try:
        return await document_service.get_document_metadata(database, document_id)
    except document_service.DocumentNotFoundError as exc:
        raise _not_found(document_id) from exc
    except document_service.DocumentStorageError as exc:
        logger.exception("Could not retrieve metadata for %s", document_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.get("/{document_id}/status", response_model=ProcessingStatusResponse)
async def retrieve_processing_status(
    document_id: DocumentId,
    database: AsyncDatabase = Depends(get_database),
) -> ProcessingStatusResponse:
    try:
        return await document_service.get_processing_status(database, document_id)
    except document_service.DocumentNotFoundError as exc:
        raise _not_found(document_id) from exc


@router.get("/{document_id}/file")
async def download_document(
    document_id: DocumentId,
    database: AsyncDatabase = Depends(get_database),
) -> FileResponse:
    try:
        record = await document_service.get_document_record(database, document_id)
        path = document_service.get_stored_path(record)
        if not path.is_file():
            raise document_service.DocumentStorageError("The stored file is missing.")
        return FileResponse(
            path,
            media_type=record["mime_type"],
            filename=record["name"],
        )
    except document_service.DocumentNotFoundError as exc:
        raise _not_found(document_id) from exc
    except document_service.DocumentStorageError as exc:
        logger.exception("Could not retrieve file for %s", document_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_document(
    document_id: DocumentId,
    database: AsyncDatabase = Depends(get_database),
) -> None:
    try:
        await document_service.delete_document(database, document_id)
    except document_service.DocumentNotFoundError as exc:
        raise _not_found(document_id) from exc
    except document_service.DocumentStorageError as exc:
        logger.exception("Could not delete document %s", document_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.documents import DocumentKind, DocumentStatus


class DocumentResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    name: str
    type: DocumentKind
    mime_type: str = Field(alias="mimeType")
    size: int
    uploaded_at: datetime = Field(alias="uploadedAt")
    status: DocumentStatus
    pages: int


class DocumentMetadataResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    document_id: str = Field(alias="documentId")
    original_filename: str = Field(alias="originalFilename")
    extension: str
    mime_type: str = Field(alias="mimeType")
    width: int | None = None
    height: int | None = None
    pages: int


class ProcessingStatusResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    document_id: str = Field(alias="documentId")
    status: DocumentStatus
    updated_at: datetime = Field(alias="updatedAt")


class HealthResponse(BaseModel):
    status: str
    database: str

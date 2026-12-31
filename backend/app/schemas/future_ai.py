from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AnalysisResult(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    document_id: str = Field(alias="documentId")
    status: Literal["queued", "running", "completed", "failed"]
    model_name: str | None = Field(default=None, alias="modelName")
    model_version: str | None = Field(default=None, alias="modelVersion")
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime = Field(alias="createdAt")
    updated_at: datetime = Field(alias="updatedAt")


class SummaryRecord(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    document_id: str = Field(alias="documentId")
    status: Literal["queued", "running", "completed", "failed"]
    text: str | None = None
    model_name: str | None = Field(default=None, alias="modelName")
    error: str | None = None
    created_at: datetime = Field(alias="createdAt")
    updated_at: datetime = Field(alias="updatedAt")


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime = Field(alias="createdAt")
    citations: list[dict[str, Any]] = Field(default_factory=list)


class ConversationRecord(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str
    document_id: str = Field(alias="documentId")
    messages: list[ConversationMessage] = Field(default_factory=list)
    created_at: datetime = Field(alias="createdAt")
    updated_at: datetime = Field(alias="updatedAt")


class QuestionResponse(BaseModel):
    answer: str
    source_text: str | None = Field(default=None, alias="sourceText")
    citations: list[dict[str, Any]] = Field(default_factory=list)

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, status
from pymongo.asynchronous.database import AsyncDatabase

from app.api.dependencies import get_database
from app.config import Settings, get_settings
from app.schemas.future_ai import QuestionRequest, QuestionResponse
from app.services.answer_provider import (
    AnswerProvider,
    AnswerProviderError,
    OpenAICompatibleAnswerProvider,
)
from app.services.document_service import DocumentNotFoundError, get_document_record
from app.services.question_service import (
    ConversationStorageError,
    NoDocumentTextError,
    QuestionServiceError,
    answer_document_question,
)

router = APIRouter(prefix="/documents", tags=["questions"])
DocumentId = Annotated[str, Path(min_length=36, max_length=36, pattern=r"^DOC-[0-9a-f]{32}$")]


def get_answer_provider(settings: Settings = Depends(get_settings)) -> AnswerProvider:
    if settings.ai_provider.lower() != "openai":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The configured AI provider is not supported.",
        )
    return OpenAICompatibleAnswerProvider(settings)


@router.post("/{document_id}/questions", response_model=QuestionResponse)
async def ask_document_question(
    document_id: DocumentId,
    request: QuestionRequest,
    database: AsyncDatabase = Depends(get_database),
    provider: AnswerProvider = Depends(get_answer_provider),
) -> QuestionResponse:
    try:
        document = await get_document_record(database, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} was not found.",
        ) from exc

    try:
        result = await answer_document_question(database, document, request.question, provider)
        return QuestionResponse(
            answer=result["answer"],
            sourceText=result["sourceText"],
            citations=result["citations"],
        )
    except NoDocumentTextError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    except ConversationStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The answer was generated but could not be saved to conversation history.",
        ) from exc
    except AnswerProviderError as exc:
        detail = str(exc)
        status_code = (
            status.HTTP_503_SERVICE_UNAVAILABLE
            if detail == "The AI API key is not configured."
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(status_code=status_code, detail=detail) from exc
    except QuestionServiceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

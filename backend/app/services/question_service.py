import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pymongo.errors import PyMongoError

from app.models.documents import (
    CONVERSATIONS_COLLECTION,
    DOCUMENT_TEXT_CHUNKS_COLLECTION,
)
from app.services.answer_provider import AnswerProvider, AnswerProviderError
from app.services.document_service import DocumentNotFoundError
from app.services.retrieval_service import retrieve_relevant_chunks
from app.utils.document_text import DocumentTextExtractionError, chunk_pages, extract_document_text_async


class QuestionServiceError(RuntimeError):
    pass


class NoDocumentTextError(QuestionServiceError):
    pass


class ConversationStorageError(QuestionServiceError):
    pass


async def get_or_extract_chunks(database: Any, document: dict[str, Any]) -> list[dict[str, Any]]:
    document_id = document["_id"]
    collection = database[DOCUMENT_TEXT_CHUNKS_COLLECTION]

    existing = collection.find({"document_id": document_id})
    if hasattr(existing, "sort"):
        existing = existing.sort([("page_number", 1), ("chunk_index", 1)])
    records = await existing.to_list(length=1000)
    if records:
        return records

    storage_name = document.get("storage_name")
    if not storage_name:
        raise QuestionServiceError("The document storage location is unavailable.")

    from app.services.document_service import get_stored_path

    path = get_stored_path(document)
    if not path.is_file():
        raise QuestionServiceError("The stored document file is missing.")

    try:
        pages = await extract_document_text_async(path, Path(storage_name).suffix.lower())
        chunks = chunk_pages(pages)
    except (DocumentTextExtractionError, OSError, ValueError) as exc:
        raise QuestionServiceError("The document text could not be extracted.") from exc
    if not chunks:
        raise NoDocumentTextError("No readable text could be extracted from this document.")

    now = datetime.now(timezone.utc)
    records = []
    for chunk in chunks:
        record = {
            "_id": uuid.uuid4().hex,
            "document_id": document_id,
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
            "text": chunk["text"],
            "character_start": chunk["character_start"],
            "character_end": chunk["character_end"],
            "extracted_at": now,
        }
        records.append(record)

    try:
        await collection.insert_many(records)
    except PyMongoError as exc:
        raise QuestionServiceError("The extracted document text could not be stored.") from exc
    return records


async def save_conversation_message(
    database: Any,
    document_id: str,
    question: str,
    answer: str,
    citations: list[dict[str, Any]],
) -> None:
    now = datetime.now(timezone.utc)
    conversation_collection = database[CONVERSATIONS_COLLECTION]
    existing = await conversation_collection.find_one({"document_id": document_id})
    created_at = existing["created_at"] if existing else now
    messages = existing["messages"] if existing else []

    messages = list(messages)
    messages.append(
        {
            "role": "user",
            "content": question,
            "created_at": now,
            "citations": [],
        }
    )
    messages.append(
        {
            "role": "assistant",
            "content": answer,
            "created_at": now,
            "citations": citations,
        }
    )
    record = {
        "_id": document_id,
        "document_id": document_id,
        "messages": messages,
        "created_at": created_at,
        "updated_at": now,
    }
    try:
        await conversation_collection.replace_one(
            {"document_id": document_id},
            record,
            upsert=True,
        )
    except PyMongoError as exc:
        raise ConversationStorageError("The conversation could not be saved.") from exc


async def answer_document_question(
    database: Any,
    document: dict[str, Any],
    question: str,
    provider: AnswerProvider,
) -> dict[str, Any]:
    chunks = await get_or_extract_chunks(database, document)
    passages = retrieve_relevant_chunks(question, chunks)
    if not passages:
        raise NoDocumentTextError(
            "No relevant text could be found in this document to answer the question."
        )

    try:
        answer, citations = await provider.answer(question, passages)
    except AnswerProviderError:
        raise

    await save_conversation_message(
        database,
        document["_id"],
        question,
        answer,
        citations,
    )
    return {
        "answer": answer,
        "sourceText": "\n\n".join(
            f"[Page {passage['page_number']}]\n{passage['text']}"
            for passage in passages
        ),
        "citations": citations,
    }

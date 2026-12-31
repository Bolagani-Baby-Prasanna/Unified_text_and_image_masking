import logging

from pymongo import ASCENDING, DESCENDING, AsyncMongoClient
from pymongo.asynchronous.database import AsyncDatabase
from pymongo.errors import PyMongoError

from app.models.documents import (
    ANALYSIS_RESULTS_COLLECTION,
    CONVERSATIONS_COLLECTION,
    DOCUMENT_TEXT_CHUNKS_COLLECTION,
    DOCUMENTS_COLLECTION,
    METADATA_COLLECTION,
    PROCESSING_STATUS_COLLECTION,
    SUMMARIES_COLLECTION,
)

logger = logging.getLogger(__name__)


async def connect_database(uri: str, database_name: str) -> tuple[AsyncMongoClient, AsyncDatabase]:
    client = AsyncMongoClient(uri, serverSelectionTimeoutMS=3000)
    try:
        await client.admin.command("ping")
        database = client[database_name]
        await ensure_indexes(database)
        return client, database
    except (PyMongoError, ValueError):
        await client.close()
        raise


async def ensure_indexes(database: AsyncDatabase) -> None:
    await database[DOCUMENTS_COLLECTION].create_index([("uploaded_at", DESCENDING)])
    await database[DOCUMENTS_COLLECTION].create_index([("status", ASCENDING)])
    await database[METADATA_COLLECTION].create_index("document_id", unique=True)
    await database[PROCESSING_STATUS_COLLECTION].create_index(
        [("document_id", ASCENDING), ("updated_at", DESCENDING)]
    )
    await database[ANALYSIS_RESULTS_COLLECTION].create_index("document_id")
    await database[SUMMARIES_COLLECTION].create_index("document_id")
    await database[CONVERSATIONS_COLLECTION].create_index("document_id")
    await database[CONVERSATIONS_COLLECTION].create_index(
        [("document_id", ASCENDING), ("updated_at", DESCENDING)],
        unique=True,
    )
    await database[DOCUMENT_TEXT_CHUNKS_COLLECTION].create_index(
        [("document_id", ASCENDING), ("page_number", ASCENDING), ("chunk_index", ASCENDING)]
    )

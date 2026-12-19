import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pymongo.errors import PyMongoError

from app.api.routes import documents, health, questions
from app.config import get_settings
from app.database import connect_database

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    application.state.mongo_client = None
    application.state.database = None
    if not settings.mongodb_uri:
        logger.error("MONGODB_URI is not configured; database-backed requests will return HTTP 503.")
    else:
        client = None
        try:
            client, database = await connect_database(settings.mongodb_uri, settings.mongodb_database)
            application.state.mongo_client = client
            application.state.database = database
            logger.info("Connected to MongoDB database %s", settings.mongodb_database)
        except (PyMongoError, ValueError):
            logger.exception("Could not connect to MongoDB; database-backed requests will return HTTP 503.")
            if client is not None:
                await client.close()
    try:
        yield
    finally:
        client = application.state.mongo_client
        if client is not None:
            await client.close()


settings = get_settings()
app = FastAPI(title="DocInsight AI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
app.include_router(health.router, prefix="/api/v1", tags=["health"])
app.include_router(documents.router, prefix="/api/v1")
app.include_router(questions.router, prefix="/api/v1")

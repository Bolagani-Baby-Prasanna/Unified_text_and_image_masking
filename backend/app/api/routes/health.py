import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pymongo.errors import PyMongoError
from pymongo.asynchronous.database import AsyncDatabase

from app.api.dependencies import get_database
from app.schemas.documents import HealthResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health/live", response_model=HealthResponse)
async def liveness() -> HealthResponse:
    return HealthResponse(status="ok", database="not_checked")


@router.get("/health", response_model=HealthResponse)
async def readiness(
    request: Request,
    database: AsyncDatabase = Depends(get_database),
) -> HealthResponse:
    try:
        await database.command("ping")
    except PyMongoError as exc:
        logger.exception("MongoDB readiness check failed")
        request.app.state.database = None
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="MongoDB is unavailable.",
        ) from exc
    return HealthResponse(status="ok", database="connected")

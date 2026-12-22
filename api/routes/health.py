"""Health check route for Railway deployment probes and uptime monitoring."""

from fastapi import APIRouter, Depends

from api.dependencies import get_session_repository
from core.config import get_settings
from schemas.api import HealthResponse
from storage.base import SessionRepository

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    description="Returns service liveness metadata for Railway health checks and frontend diagnostics.",
)
def health_check(
    repository: SessionRepository = Depends(get_session_repository),
) -> HealthResponse:
    settings = get_settings()
    return HealthResponse(
        status="ok",
        service="ai-adaptive-interview-backend",
        version=settings.app_version,
        llm_provider="groq",
        storage_backend=repository.backend_name,
    )

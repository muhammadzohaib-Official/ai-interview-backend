"""FastAPI dependency providers for session storage and the interview pipeline."""

from functools import lru_cache

from core.config import get_settings
from pipeline.interview_pipeline import InterviewPipeline
from storage.base import SessionRepository
from storage.memory_repo import InMemorySessionRepository


@lru_cache(maxsize=1)
def get_session_repository() -> SessionRepository:
    """Return the shared session repository instance (replaceable with Redis)."""
    return InMemorySessionRepository()


def get_interview_pipeline() -> InterviewPipeline:
    """Provide an InterviewPipeline wired to the configured session repository."""
    return InterviewPipeline(
        repository=get_session_repository(),
        settings=get_settings(),
    )

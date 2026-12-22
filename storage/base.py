"""Abstract session repository interface so InMemory storage can be replaced with Redis."""

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Optional

from schemas.session import InterviewSession


class SessionRepository(ABC):
    """Repository contract for persisting interview state between HTTP requests."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Identifier of the active storage backend (e.g., 'in_memory', 'redis')."""

    @abstractmethod
    def save(self, session: InterviewSession) -> None:
        """Persist or update an interview session."""

    @abstractmethod
    def get(self, interview_id: str) -> Optional[InterviewSession]:
        """Retrieve an active session, raising SessionExpiredError if expired."""

    @abstractmethod
    def delete(self, interview_id: str) -> None:
        """Delete a session if present."""

    @abstractmethod
    def acquire_lock(self, interview_id: str) -> AbstractContextManager[None]:
        """Serialize concurrent writes to the same interview session."""

    @abstractmethod
    def cleanup_expired(self) -> int:
        """Evict expired sessions and return the count removed."""

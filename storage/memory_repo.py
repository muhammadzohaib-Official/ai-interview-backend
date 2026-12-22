"""Thread-safe in-memory session repository with TTL expiration and per-session locks.

Note: In-memory state is lost on process restarts and is not shared across multiple workers.
Swap this implementation with a RedisSessionRepository implementing SessionRepository for
multi-instance production scaling.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import threading
from typing import Dict, Iterator, Optional

from core.exceptions import SessionExpiredError
from schemas.session import InterviewSession
from storage.base import SessionRepository


class InMemorySessionRepository(SessionRepository):
    """Thread-safe dictionary-backed session store with TTL and lock isolation."""

    def __init__(self) -> None:
        self._store: Dict[str, InterviewSession] = {}
        self._global_lock = threading.RLock()
        self._session_locks: Dict[str, threading.Lock] = {}

    @property
    def backend_name(self) -> str:
        return "in_memory"

    def save(self, session: InterviewSession) -> None:
        with self._global_lock:
            self._store[session.interview_id] = session.model_copy(deep=True)
            if session.interview_id not in self._session_locks:
                self._session_locks[session.interview_id] = threading.Lock()

    def get(self, interview_id: str) -> Optional[InterviewSession]:
        now = datetime.now(timezone.utc)
        with self._global_lock:
            session = self._store.get(interview_id)
            if session is None:
                return None
            if session.is_expired(now):
                del self._store[interview_id]
                self._session_locks.pop(interview_id, None)
                raise SessionExpiredError(
                    f"Interview session '{interview_id}' has expired. Please start a new interview.",
                    details={"interview_id": interview_id},
                )
            return session.model_copy(deep=True)

    def delete(self, interview_id: str) -> None:
        with self._global_lock:
            self._store.pop(interview_id, None)
            self._session_locks.pop(interview_id, None)

    @contextmanager
    def acquire_lock(self, interview_id: str) -> Iterator[None]:
        with self._global_lock:
            lock = self._session_locks.setdefault(interview_id, threading.Lock())
        lock.acquire()
        try:
            yield
        finally:
            lock.release()

    def cleanup_expired(self) -> int:
        now = datetime.now(timezone.utc)
        removed = 0
        with self._global_lock:
            expired_ids = [
                sid for sid, session in self._store.items() if session.is_expired(now)
            ]
            for sid in expired_ids:
                del self._store[sid]
                self._session_locks.pop(sid, None)
                removed += 1
        return removed

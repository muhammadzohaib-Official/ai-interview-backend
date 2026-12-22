"""Domain exceptions with HTTP status code and error-code mappings."""

from typing import Any, Dict, Optional


class InterviewAppError(Exception):
    """Base application exception mapped to a structured JSON error response."""

    status_code: int = 500
    code: str = "INTERNAL_ERROR"

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        code: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        self.details = details or {}


class InvalidPDFError(InterviewAppError):
    status_code = 400
    code = "INVALID_PDF"


class FileTooLargeError(InterviewAppError):
    status_code = 413
    code = "FILE_TOO_LARGE"


class InterviewNotFoundError(InterviewAppError):
    status_code = 404
    code = "INTERVIEW_NOT_FOUND"


class SessionExpiredError(InterviewAppError):
    status_code = 410
    code = "SESSION_EXPIRED"


class InvalidQuestionIDError(InterviewAppError):
    status_code = 422
    code = "INVALID_QUESTION_ID"


class DuplicateAnswerError(InterviewAppError):
    status_code = 409
    code = "DUPLICATE_ANSWER"


class InterviewAlreadyCompletedError(InterviewAppError):
    status_code = 409
    code = "INTERVIEW_ALREADY_COMPLETED"


class ReportNotReadyError(InterviewAppError):
    status_code = 409
    code = "REPORT_NOT_READY"


class ValidationDomainError(InterviewAppError):
    status_code = 422
    code = "VALIDATION_ERROR"


class LLMRateLimitError(InterviewAppError):
    status_code = 429
    code = "LLM_RATE_LIMIT"


class LLMTimeoutError(InterviewAppError):
    status_code = 504
    code = "LLM_TIMEOUT"


class LLMProviderError(InterviewAppError):
    status_code = 502
    code = "LLM_PROVIDER_ERROR"

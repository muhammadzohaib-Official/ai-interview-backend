"""FastAPI request and response contract schemas."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from schemas.common import Difficulty, InputMode, InterviewStatus
from schemas.evaluation import PublicEvaluationSummary
from schemas.question import PublicQuestion


class HealthResponse(BaseModel):
    """Health check response for Railway and uptime monitors."""

    status: str = "ok"
    service: str = "ai-adaptive-interview-backend"
    version: str
    llm_provider: str = "groq"
    storage_backend: str


class StartInterviewResponse(BaseModel):
    """Response returned by POST /api/interview/start."""

    interview_id: str
    status: InterviewStatus = InterviewStatus.IN_PROGRESS
    total_questions: int = Field(ge=1)
    completed_questions: int = Field(default=0, ge=0)
    current_question: PublicQuestion


class SubmitAnswerRequest(BaseModel):
    """Request body for POST /api/interview/answer (supports future voice STT metadata)."""

    interview_id: str = Field(..., min_length=1, description="Active interview session identifier")
    question_id: str = Field(..., min_length=1, description="Identifier of the current question being answered")
    answer: str = Field(..., description="Candidate's text answer or transcribed voice answer")
    input_mode: InputMode = Field(
        default=InputMode.TEXT,
        description="Answer modality ('text' or 'voice' when produced by STT)",
    )
    transcript_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional STT metadata for future voice integrations (e.g., duration_seconds)",
    )


class SubmitAnswerResponse(BaseModel):
    """Response returned by POST /api/interview/answer."""

    interview_id: str
    status: InterviewStatus
    completed_questions: int = Field(ge=0)
    total_questions: int = Field(ge=1)
    evaluation: PublicEvaluationSummary
    next_question: Optional[PublicQuestion] = None
    message: Optional[str] = None
    report_available: bool = False


class InterviewStatusResponse(BaseModel):
    """Response returned by GET /api/interview/{interview_id}/status."""

    interview_id: str
    status: InterviewStatus
    current_question: Optional[PublicQuestion] = None
    completed_questions: int = Field(ge=0)
    total_questions: int = Field(ge=1)
    progress_percentage: float = Field(ge=0.0, le=100.0)
    covered_topics: List[str] = Field(default_factory=list)
    current_difficulty: Difficulty
    report_available: bool = False


class ErrorDetail(BaseModel):
    """Standardized structured error payload."""

    code: str
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Unified error response envelope returned across all error conditions."""

    error: ErrorDetail

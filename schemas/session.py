"""Interview session state schemas persisted between HTTP requests."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from schemas.adaptive import AdaptiveDecision, KnowledgeGapRecord, TopicProficiency
from schemas.common import Difficulty, InputMode, InterviewStatus
from schemas.evaluation import AnswerEvaluation
from schemas.plan import InterviewPlan
from schemas.question import InternalQuestion
from schemas.report import FinalReport
from schemas.resume import ResumeAnalysis


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class InterviewConfig(BaseModel):
    """Immutable configuration chosen when starting an interview."""

    difficulty: Difficulty
    num_questions: int = Field(ge=1)


class DifficultyChangeEvent(BaseModel):
    """Audit record of an adaptive difficulty transition."""

    after_question_number: int
    from_difficulty: Difficulty
    to_difficulty: Difficulty
    reason: str


class TurnRecord(BaseModel):
    """Completed question-answer-evaluation turn stored in interview memory."""

    question: InternalQuestion
    candidate_answer: str
    input_mode: InputMode = InputMode.TEXT
    transcript_metadata: Optional[Dict[str, Any]] = None
    evaluation: AnswerEvaluation
    decision_after: Optional[AdaptiveDecision] = None
    answered_at: datetime = Field(default_factory=utc_now)


class InterviewSession(BaseModel):
    """Complete stateful record of an interview session across HTTP requests."""

    interview_id: str
    status: InterviewStatus = InterviewStatus.IN_PROGRESS
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    expires_at: datetime

    resume_data: ResumeAnalysis
    job_description: str
    config: InterviewConfig
    interview_plan: InterviewPlan

    current_difficulty: Difficulty
    current_question: Optional[InternalQuestion] = None
    history: List[TurnRecord] = Field(default_factory=list)

    topic_proficiency: Dict[str, TopicProficiency] = Field(default_factory=dict)
    knowledge_gaps: Dict[str, KnowledgeGapRecord] = Field(default_factory=dict)
    covered_topics: List[str] = Field(default_factory=list)
    difficulty_changes: List[DifficultyChangeEvent] = Field(default_factory=list)

    final_report: Optional[FinalReport] = None

    @property
    def completed_questions(self) -> int:
        return len(self.history)

    @property
    def remaining_questions(self) -> int:
        return max(0, self.config.num_questions - self.completed_questions)

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        current = now or utc_now()
        return current > self.expires_at

    def has_answered_question(self, question_id: str) -> bool:
        return any(turn.question.question_id == question_id for turn in self.history)

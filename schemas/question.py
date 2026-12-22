"""Single-question adaptive generation schemas (internal + public API views)."""

from typing import List, Optional

from pydantic import BaseModel, Field

from schemas.common import Difficulty, QuestionType


class GeneratedQuestionLLM(BaseModel):
    """Structured output returned by the LLM for a single adaptive question."""

    question: str = Field(
        min_length=10,
        description="Exactly one clear, focused technical interview question to ask the candidate next",
    )
    expected_concepts: List[str] = Field(
        min_length=1,
        description="2-5 core technical concepts a strong answer should cover (internal grading anchor)",
    )
    focus_area: str = Field(
        default="",
        description="Short phrase identifying the specific sub-concept or scenario being tested",
    )


class InternalQuestion(BaseModel):
    """Full question record stored inside session state (includes internal grading concepts)."""

    question_id: str
    question_number: int = Field(ge=1)
    topic: str
    difficulty: Difficulty
    question_type: QuestionType
    question: str
    expected_concepts: List[str] = Field(default_factory=list)
    focus_area: str = ""
    related_project: Optional[str] = None
    target_gap: Optional[str] = None

    def to_public(self) -> "PublicQuestion":
        return PublicQuestion(
            question_id=self.question_id,
            question_number=self.question_number,
            topic=self.topic,
            difficulty=self.difficulty,
            question_type=self.question_type,
            question=self.question,
        )


class PublicQuestion(BaseModel):
    """Candidate-facing question payload returned by the FastAPI endpoints."""

    question_id: str
    question_number: int = Field(ge=1)
    topic: str
    difficulty: Difficulty
    question_type: QuestionType
    question: str

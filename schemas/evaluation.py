"""Answer evaluation schemas (technical mastery + explanation delivery, no confidence scores)."""

from typing import List

from pydantic import BaseModel, Field

from schemas.common import CorrectnessLevel, Difficulty, InputMode, QuestionType


class EvaluationLLMOutput(BaseModel):
    """Structured evaluation returned by the Answer Evaluator LLM."""

    score: int = Field(
        ge=0,
        le=10,
        description="Technical score from 0 to 10 based strictly on correctness, depth, completeness, and relevance",
    )
    delivery_score: int = Field(
        ge=0,
        le=10,
        description=(
            "Explanation quality score from 0 to 10 measuring clarity, structure, and communication precision "
            "from the provided text/transcript only (never infer vocal tone or speech characteristics)"
        ),
    )
    correctness: CorrectnessLevel = Field(
        description="Categorical correctness verdict: Correct, Partially Correct, Incorrect, Irrelevant, or No Answer"
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="Specific concepts or points the candidate explained well",
    )
    weaknesses: List[str] = Field(
        default_factory=list,
        description="Specific errors, omissions, or unclear explanations in the answer",
    )
    demonstrated_concepts: List[str] = Field(
        default_factory=list,
        description="Technical concepts clearly demonstrated in the candidate's answer",
    )
    missing_concepts: List[str] = Field(
        default_factory=list,
        description="Important technical concepts missing or explained inaccurately",
    )
    feedback: str = Field(
        description="Concise, constructive, actionable feedback for the candidate"
    )


class AnswerEvaluation(EvaluationLLMOutput):
    """Complete persisted evaluation for a single answered question."""

    question_id: str
    topic: str
    difficulty: Difficulty
    question_type: QuestionType
    input_mode: InputMode = InputMode.TEXT

    def to_public_summary(self) -> "PublicEvaluationSummary":
        return PublicEvaluationSummary(
            question_id=self.question_id,
            score=self.score,
            correctness=self.correctness,
            strengths=self.strengths,
            weaknesses=self.weaknesses,
            feedback=self.feedback,
        )


class PublicEvaluationSummary(BaseModel):
    """Immediate evaluation feedback returned after each answer submission."""

    question_id: str
    score: int = Field(ge=0, le=10)
    correctness: CorrectnessLevel
    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    feedback: str

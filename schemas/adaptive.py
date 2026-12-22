"""Schemas for topic proficiency tracking, knowledge gap detection, and adaptive control."""

from typing import List, Optional

from pydantic import BaseModel, Field

from schemas.common import (
    AdaptiveAction,
    Difficulty,
    DifficultyAdjustment,
    ProficiencyLevel,
    QuestionType,
)


class TopicProficiency(BaseModel):
    """Accumulated proficiency evidence for a single technical topic."""

    proficiency: ProficiencyLevel = ProficiencyLevel.UNKNOWN
    questions_answered: int = Field(default=0, ge=0)
    average_score: float = Field(default=0.0, ge=0.0, le=10.0)
    scores: List[int] = Field(default_factory=list)
    difficulties_attempted: List[Difficulty] = Field(default_factory=list)
    demonstrated_concepts: List[str] = Field(default_factory=list)

    def to_public(self) -> "PublicTopicProficiency":
        return PublicTopicProficiency(
            proficiency=self.proficiency,
            questions_answered=self.questions_answered,
            average_score=round(self.average_score, 2),
        )


class PublicTopicProficiency(BaseModel):
    """Clean API/report representation of topic-wise proficiency."""

    proficiency: ProficiencyLevel
    questions_answered: int = Field(ge=0)
    average_score: float = Field(ge=0.0, le=10.0)


class KnowledgeGapRecord(BaseModel):
    """Tracked technical knowledge gaps for a single topic."""

    topic: str
    knowledge_gaps: List[str] = Field(default_factory=list)
    investigated_gaps: List[str] = Field(default_factory=list)
    resolved_gaps: List[str] = Field(default_factory=list)

    def to_public(self) -> "PublicKnowledgeGap":
        return PublicKnowledgeGap(
            topic=self.topic,
            knowledge_gaps=list(self.knowledge_gaps),
        )


class PublicKnowledgeGap(BaseModel):
    """Clean API/report representation of open knowledge gaps for a topic."""

    topic: str
    knowledge_gaps: List[str] = Field(default_factory=list)


class AdaptiveDecision(BaseModel):
    """Structured directive emitted by the Adaptive Interview Controller."""

    action: AdaptiveAction
    next_topic: str = Field(default="")
    next_difficulty: Difficulty
    difficulty_adjustment: DifficultyAdjustment = DifficultyAdjustment.MAINTAIN
    question_type: QuestionType = QuestionType.CONCEPTUAL
    target_gap: Optional[str] = None
    target_project: Optional[str] = None
    reasoning: str = ""

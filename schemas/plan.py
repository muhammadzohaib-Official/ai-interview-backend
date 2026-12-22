"""Interview strategy and topic planning schemas."""

from typing import List, Literal

from pydantic import BaseModel, Field


class TopicPlan(BaseModel):
    """A planned technical assessment topic (without pre-generated questions)."""

    topic: str = Field(description="Canonical technical topic name (e.g., Python, Machine Learning, SQL)")
    priority: Literal["High", "Medium", "Low"] = Field(
        description="Relative assessment priority based on job description and CV"
    )
    is_job_critical: bool = Field(
        description="True if this topic is explicitly required or critical for the target job description"
    )
    key_concepts: List[str] = Field(
        default_factory=list,
        description="3-5 concrete technical concepts worth probing under this topic",
    )
    rationale: str = Field(
        description="Brief explanation of why this topic should be assessed for this candidate and role"
    )


class InterviewPlan(BaseModel):
    """Flexible interview blueprint created before Q1; questions are still generated one at a time."""

    role_summary: str = Field(
        description="Concise summary of the target job role and expectations"
    )
    target_topics: List[TopicPlan] = Field(
        description="Ordered list of topics to assess during the interview"
    )
    job_critical_skills: List[str] = Field(
        default_factory=list,
        description="Skills explicitly critical to the job description"
    )
    candidate_project_areas: List[str] = Field(
        default_factory=list,
        description="Candidate CV projects or applied areas worth probing in depth"
    )
    important_concepts: List[str] = Field(
        default_factory=list,
        description="High-value concepts across topics to verify beyond surface familiarity"
    )
    strategy_notes: str = Field(
        default="",
        description="Brief interviewing strategy tailored to the candidate's experience and selected difficulty"
    )

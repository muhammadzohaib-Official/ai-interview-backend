"""Interview Planner: designs a flexible adaptive assessment strategy without pre-generating questions."""

import json
from typing import Any, Optional

from langchain_core.prompts import ChatPromptTemplate

from ai.llm import invoke_structured
from core.exceptions import ValidationDomainError
from core.logging import get_logger
from schemas.common import Difficulty
from schemas.plan import InterviewPlan, TopicPlan
from schemas.resume import ResumeAnalysis

logger = get_logger(__name__)

_INTERVIEW_PLANNER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a Senior Technical Interview Architect.

Your job is to create a flexible, adaptive interview strategy based on the candidate's resume,
the target job description, the selected starting difficulty, and the total question budget.

STRICT RULES:
1. DO NOT write or pre-generate interview questions. Only define topics, priorities, concepts, and strategy.
2. Treat resume skills as CLAIMED skills that must be verified through questioning.
3. Prioritize topics that sit at the intersection of job-critical requirements and candidate claims,
   plus critical job requirements that appear weak or missing on the resume.
4. Select an appropriate number of `target_topics` for the question budget:
   - 5 questions: 3-5 high-impact topics
   - 10 questions: 4-6 balanced topics
   - 15 questions: 5-8 comprehensive topics
5. Order `target_topics` from highest priority to lowest priority.
6. Include concrete `candidate_project_areas` directly grounded in the candidate's CV projects
   (empty list if no projects exist in the CV).
7. For each topic, provide 3-5 specific `key_concepts` worth evaluating at or around the selected difficulty.""",
        ),
        (
            "human",
            """Create an adaptive interview plan for the following inputs:

JOB DESCRIPTION:
{job_description}

CANDIDATE RESUME PROFILE (CLAIMED):
{resume_json}

STARTING DIFFICULTY: {difficulty}
TOTAL QUESTION BUDGET: {num_questions}""",
        ),
    ]
)


def _normalize_plan(plan: InterviewPlan, resume_data: ResumeAnalysis) -> InterviewPlan:
    """Ensure topic uniqueness and guaranteed non-empty target topics."""
    seen = set()
    unique_topics: list[TopicPlan] = []
    for item in plan.target_topics:
        name = item.topic.strip()
        if not name:
            continue
        key = name.lower()
        if key not in seen:
            seen.add(key)
            item.topic = name
            item.key_concepts = [c.strip() for c in item.key_concepts if c.strip()]
            unique_topics.append(item)

    if not unique_topics:
        fallback_skills = resume_data.technical_skills[:3] or ["Core Technical Fundamentals"]
        unique_topics = [
            TopicPlan(
                topic=skill,
                priority="High",
                is_job_critical=True,
                key_concepts=["Core fundamentals", "Practical application"],
                rationale="Fallback topic derived from candidate profile and role.",
            )
            for skill in fallback_skills
        ]

    # Sort High -> Medium -> Low while preserving relative ordering within same priority
    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    unique_topics.sort(key=lambda t: (priority_rank.get(t.priority, 1), not t.is_job_critical))
    plan.target_topics = unique_topics

    if not plan.job_critical_skills:
        plan.job_critical_skills = [t.topic for t in unique_topics if t.is_job_critical] or [
            unique_topics[0].topic
        ]

    if not plan.candidate_project_areas and resume_data.projects:
        plan.candidate_project_areas = [p.name for p in resume_data.projects[:3]]

    return plan


def create_interview_plan(
    resume_data: ResumeAnalysis,
    job_description: str,
    difficulty: Difficulty,
    num_questions: int,
    *,
    llm: Optional[Any] = None,
) -> InterviewPlan:
    """Build a flexible adaptive interview blueprint without generating questions upfront."""
    if not job_description or not job_description.strip():
        raise ValidationDomainError("Job description cannot be empty.")

    resume_summary_payload = {
        "experience_level": resume_data.experience_level,
        "technical_skills": resume_data.technical_skills,
        "technologies": resume_data.technologies,
        "experience": resume_data.experience,
        "projects": [p.model_dump() for p in resume_data.projects],
        "strengths": resume_data.strengths,
        "weaknesses": resume_data.weaknesses,
    }

    logger.info(
        "Creating interview plan (difficulty=%s, num_questions=%d)",
        difficulty.value,
        num_questions,
    )
    plan = invoke_structured(
        _INTERVIEW_PLANNER_PROMPT,
        InterviewPlan,
        {
            "job_description": job_description.strip(),
            "resume_json": json.dumps(resume_summary_payload, indent=2),
            "difficulty": difficulty.value,
            "num_questions": num_questions,
        },
        operation="interview_planning",
        temperature=0.1,
        llm=llm,
    )

    plan = _normalize_plan(plan, resume_data)
    logger.info(
        "Interview plan created: %d topics (%s)",
        len(plan.target_topics),
        ", ".join(t.topic for t in plan.target_topics),
    )
    return plan

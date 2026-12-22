"""Final Evaluator: computes deterministic 4-score breakdown and grounded narrative report."""

import json
from typing import Any, Optional

from langchain_core.prompts import ChatPromptTemplate

from ai.knowledge_gap_detector import get_all_open_gaps
from ai.llm import invoke_structured
from core.config import Settings, get_settings
from core.logging import get_logger
from schemas.common import Difficulty, InterviewStatus, ProficiencyLevel, QuestionType
from schemas.report import (
    FinalReport,
    FinalReportSynthesisLLM,
    QuestionEvaluationReportItem,
    ScoreBreakdown,
    ScoreWeights,
)
from schemas.session import InterviewSession

logger = get_logger(__name__)

_KNOWLEDGE_DIFF_MULTIPLIER = {
    Difficulty.EASY: 0.90,
    Difficulty.MEDIUM: 1.00,
    Difficulty.HARD: 1.10,
}

_FINAL_REPORT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a Principal Engineering Hiring Manager writing a final technical interview evaluation report.

STRICT RULES:
1. Ground every strength, weakness, assessment point, and learning recommendation STRICTLY in the
   observed interview answers, evaluations, topic proficiency, and knowledge gaps provided below.
2. NEVER fabricate scores, skills, or observations not supported by the interview record.
3. NEVER include or mention confidence scores.
4. NEVER infer vocal tone, speaking pace, or speech characteristics from text answers.
5. Make the `learning_roadmap` genuinely personalized and actionable: prioritize topics where the
   candidate showed open knowledge gaps, weak answers, or Beginner proficiency. If the candidate
   performed very strongly across all topics, recommend targeted next-level architecture/production topics
   aligned with the target role.
6. Keep `overall_assessment` objective, concise (3-5 sentences), and balanced.""",
        ),
        (
            "human",
            """Generate the final interview narrative and personalized learning roadmap from this evidence:

CANDIDATE NAME: {candidate_name}
TARGET ROLE SUMMARY: {role_summary}

COMPUTED SCORES (0-100):
{scores_json}

TOPIC PROFICIENCY:
{proficiency_json}

OPEN KNOWLEDGE GAPS:
{gaps_json}

PER-QUESTION PERFORMANCE SUMMARY:
{questions_json}""",
        ),
    ]
)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def compute_score_breakdown(
    session: InterviewSession,
    *,
    settings: Optional[Settings] = None,
) -> ScoreBreakdown:
    """Deterministically calculate Knowledge, Delivery, Job Readiness, and Overall scores (0-100)."""
    cfg = settings or get_settings()
    weights = ScoreWeights(
        knowledge=cfg.weight_knowledge,
        delivery=cfg.weight_delivery,
        job_readiness=cfg.weight_job_readiness,
    )

    if not session.history:
        return ScoreBreakdown(
            overall_score=0.0,
            knowledge_score=0.0,
            delivery_score=0.0,
            job_readiness_score=0.0,
            weights=weights,
        )

    # 1. Knowledge Score (difficulty-adjusted technical mastery, 0-100)
    weighted_sum = 0.0
    total_mult = 0.0
    for turn in session.history:
        mult = _KNOWLEDGE_DIFF_MULTIPLIER[turn.question.difficulty]
        weighted_sum += (turn.evaluation.score * 10.0) * mult
        total_mult += mult
    knowledge_score = round(_clamp(weighted_sum / total_mult), 1)

    # 2. Delivery Score (clarity, structure & explanation quality from text/transcript, 0-100)
    delivery_avg = sum(turn.evaluation.delivery_score * 10.0 for turn in session.history) / len(session.history)
    delivery_score = round(_clamp(delivery_avg), 1)

    # 3. Job Readiness Score (job-critical topic mastery + practical/project performance + breadth)
    critical_topics_lower = {
        tp.topic.lower() for tp in session.interview_plan.target_topics if tp.is_job_critical
    }
    critical_scores = [
        turn.evaluation.score * 10.0
        for turn in session.history
        if turn.question.topic.lower() in critical_topics_lower
    ]
    raw_tech_avg = sum(turn.evaluation.score * 10.0 for turn in session.history) / len(session.history)
    critical_component = (
        sum(critical_scores) / len(critical_scores) if critical_scores else raw_tech_avg
    )

    applied_types = {
        QuestionType.PRACTICAL,
        QuestionType.PROJECT_BASED,
        QuestionType.SCENARIO_BASED,
        QuestionType.PROBLEM_SOLVING,
    }
    applied_scores = [
        turn.evaluation.score * 10.0
        for turn in session.history
        if turn.question.question_type in applied_types
    ]
    applied_component = (
        sum(applied_scores) / len(applied_scores) if applied_scores else raw_tech_avg
    )

    assessed_profs = [
        prof for prof in session.topic_proficiency.values() if prof.questions_answered > 0
    ]
    if assessed_profs:
        competent_count = sum(
            1
            for prof in assessed_profs
            if prof.proficiency in (ProficiencyLevel.INTERMEDIATE, ProficiencyLevel.ADVANCED)
        )
        breadth_component = (competent_count / len(assessed_profs)) * 100.0
    else:
        breadth_component = 0.0

    job_readiness_raw = (
        0.60 * critical_component
        + 0.25 * applied_component
        + 0.15 * breadth_component
    )
    job_readiness_score = round(_clamp(job_readiness_raw), 1)

    # 4. Overall Score (configurable weighted formula)
    overall_raw = (
        weights.knowledge * knowledge_score
        + weights.delivery * delivery_score
        + weights.job_readiness * job_readiness_score
    )
    overall_score = round(_clamp(overall_raw), 1)

    return ScoreBreakdown(
        overall_score=overall_score,
        knowledge_score=knowledge_score,
        delivery_score=delivery_score,
        job_readiness_score=job_readiness_score,
        weights=weights,
    )


def generate_final_report(
    session: InterviewSession,
    *,
    settings: Optional[Settings] = None,
    llm: Optional[Any] = None,
) -> FinalReport:
    """Compute final scores and generate the structured FinalReport for a completed interview."""
    scores = compute_score_breakdown(session, settings=settings)

    public_proficiency = {
        topic: prof.to_public()
        for topic, prof in session.topic_proficiency.items()
        if prof.questions_answered > 0
    }
    open_gaps = get_all_open_gaps(session.knowledge_gaps)

    question_items = [
        QuestionEvaluationReportItem(
            question_id=turn.question.question_id,
            question_number=turn.question.question_number,
            topic=turn.question.topic,
            difficulty=turn.question.difficulty,
            question_type=turn.question.question_type,
            question=turn.question.question,
            candidate_answer=turn.candidate_answer,
            score=turn.evaluation.score,
            delivery_score=turn.evaluation.delivery_score,
            correctness=turn.evaluation.correctness,
            strengths=turn.evaluation.strengths,
            weaknesses=turn.evaluation.weaknesses,
            demonstrated_concepts=turn.evaluation.demonstrated_concepts,
            missing_concepts=turn.evaluation.missing_concepts,
            feedback=turn.evaluation.feedback,
        )
        for turn in session.history
    ]

    compact_questions = [
        {
            "q": item.question_number,
            "topic": item.topic,
            "difficulty": item.difficulty.value,
            "type": item.question_type.value,
            "score": item.score,
            "delivery_score": item.delivery_score,
            "correctness": item.correctness.value,
            "strengths": item.strengths,
            "weaknesses": item.weaknesses,
            "missing_concepts": item.missing_concepts,
        }
        for item in question_items
    ]

    logger.info(
        "Generating final report for interview '%s' (overall=%.1f, K=%.1f, D=%.1f, JR=%.1f)",
        session.interview_id,
        scores.overall_score,
        scores.knowledge_score,
        scores.delivery_score,
        scores.job_readiness_score,
    )

    synthesis = invoke_structured(
        _FINAL_REPORT_PROMPT,
        FinalReportSynthesisLLM,
        {
            "candidate_name": session.resume_data.candidate_name,
            "role_summary": session.interview_plan.role_summary,
            "scores_json": scores.model_dump_json(indent=2),
            "proficiency_json": json.dumps(
                {k: v.model_dump() for k, v in public_proficiency.items()},
                indent=2,
            ),
            "gaps_json": json.dumps([g.model_dump() for g in open_gaps], indent=2),
            "questions_json": json.dumps(compact_questions, indent=2),
        },
        operation="final_report_generation",
        temperature=0.2,
        llm=llm,
    )

    return FinalReport(
        interview_id=session.interview_id,
        status=InterviewStatus.COMPLETED,
        candidate_name=session.resume_data.candidate_name,
        scores=scores,
        topic_proficiency=public_proficiency,
        strengths=synthesis.strengths,
        weaknesses=synthesis.weaknesses,
        knowledge_gaps=open_gaps,
        question_evaluations=question_items,
        learning_roadmap=synthesis.learning_roadmap,
        overall_assessment=synthesis.overall_assessment.strip(),
    )

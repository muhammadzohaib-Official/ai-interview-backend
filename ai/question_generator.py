"""Adaptive Question Generator: produces exactly ONE contextual question per turn."""

import json
import re
from typing import Any, Dict, List, Optional

from langchain_core.prompts import ChatPromptTemplate

from ai.llm import invoke_structured
from core.logging import get_logger
from schemas.adaptive import AdaptiveDecision, KnowledgeGapRecord, TopicProficiency
from schemas.common import Difficulty, QuestionType
from schemas.plan import InterviewPlan
from schemas.question import GeneratedQuestionLLM, InternalQuestion
from schemas.resume import ResumeAnalysis
from schemas.session import TurnRecord

logger = get_logger(__name__)

_DIFFICULTY_GUIDANCE = {
    Difficulty.EASY: (
        "EASY: Focus on clear, fundamental concepts and straightforward explanations. "
        "Avoid trick questions or deeply specialized edge cases."
    ),
    Difficulty.MEDIUM: (
        "MEDIUM: Focus on practical technical understanding, clear reasoning, trade-offs, "
        "and applying concepts to realistic tasks or projects."
    ),
    Difficulty.HARD: (
        "HARD: Focus on advanced technical depth, edge cases, architecture/design trade-offs, "
        "debugging, optimization, or complex real-world scenarios."
    ),
}

_QUESTION_TYPE_GUIDANCE = {
    QuestionType.CONCEPTUAL: "Ask a focused conceptual question testing genuine understanding rather than rote memorization.",
    QuestionType.PRACTICAL: "Ask a hands-on practical question requiring the candidate to explain how they would implement, configure, or debug a concrete technical task.",
    QuestionType.PROJECT_BASED: "Ask a specific question grounded strictly in the candidate's referenced CV project (architecture decisions, implementation challenges, or trade-offs). Never invent details not in the CV.",
    QuestionType.SCENARIO_BASED: "Present a realistic real-world engineering scenario and ask how the candidate would approach, design, or solve it.",
    QuestionType.PROBLEM_SOLVING: "Present a concrete technical problem, failure mode, or performance bottleneck and ask the candidate to diagnose and resolve it.",
    QuestionType.FOLLOW_UP: "Ask a natural, context-aware follow-up building directly on the candidate's previous answer to probe the identified missing concept or gap.",
}

_QUESTION_GENERATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an experienced Senior Technical Interviewer conducting a live, adaptive one-on-one interview.

Your task is to generate EXACTLY ONE high-quality technical interview question tailored to the controller's directive.

DIFFICULTY GUIDANCE:
{difficulty_guidance}

QUESTION TYPE GUIDANCE:
{question_type_guidance}

STRICT RULES:
1. Generate EXACTLY ONE focused question (do not bundle 3 unrelated questions together).
2. Stay strictly aligned with the target topic, target difficulty, and question type.
3. Never repeat, paraphrase, or overlap with any previously asked question.
4. Never invent skills, experience, or projects not present in the candidate's resume.
5. Keep the question clear, concise, and natural so it works cleanly in both text and voice (TTS) interviews.
6. Provide 2-5 concise `expected_concepts` that a strong answer should demonstrate (used internally for grading).
{extra_constraint}""",
        ),
        (
            "human",
            """DIRECTIVE FOR QUESTION #{question_number} (Remaining after this: {remaining_after}):
- Target Topic: {target_topic}
- Target Difficulty: {target_difficulty}
- Question Type: {question_type}
- Target Knowledge Gap to Probe: {target_gap}
- Target Candidate Project: {target_project}
- Controller Reasoning: {controller_reasoning}

TOPIC PLAN KEY CONCEPTS:
{topic_concepts}

JOB DESCRIPTION SUMMARY:
{job_summary}

RELEVANT CANDIDATE PROFILE:
{candidate_context}

CURRENT PROFICIENCY SNAPSHOT:
{proficiency_snapshot}

OPEN KNOWLEDGE GAPS:
{gaps_snapshot}

RECENT INTERVIEW TURNS:
{recent_history}

ALL PREVIOUSLY ASKED QUESTIONS (DO NOT REPEAT):
{previous_questions}""",
        ),
    ]
)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _is_near_duplicate(candidate_q: str, prior_questions: List[str], threshold: float = 0.72) -> bool:
    cand_tokens = _tokenize(candidate_q)
    if not cand_tokens:
        return False
    for prev in prior_questions:
        prev_tokens = _tokenize(prev)
        if not prev_tokens:
            continue
        union = cand_tokens | prev_tokens
        if not union:
            continue
        similarity = len(cand_tokens & prev_tokens) / len(union)
        if similarity >= threshold:
            return True
    return False


def _find_project_details(resume_data: ResumeAnalysis, target_project: Optional[str]) -> Optional[dict]:
    if not target_project:
        return None
    target_lower = target_project.lower()
    for project in resume_data.projects:
        if target_lower in project.name.lower() or project.name.lower() in target_lower:
            return project.model_dump()
    return None


def _build_recent_history_summary(history: List[TurnRecord], max_recent: int = 3) -> str:
    if not history:
        return "None (this is the opening question)."
    recent = history[-max_recent:]
    lines = []
    for turn in recent:
        lines.append(
            f"- Q{turn.question.question_number} [{turn.question.topic} | {turn.question.difficulty.value} | "
            f"{turn.question.question_type.value}]: {turn.question.question}\n"
            f"  Answer excerpt: {turn.candidate_answer[:220]!r}\n"
            f"  Score: {turn.evaluation.score}/10 ({turn.evaluation.correctness.value}) | "
            f"Missing: {', '.join(turn.evaluation.missing_concepts) or 'None'}"
        )
    return "\n".join(lines)


def generate_next_question(
    *,
    question_number: int,
    decision: AdaptiveDecision,
    resume_data: ResumeAnalysis,
    job_description: str,
    interview_plan: InterviewPlan,
    topic_proficiency: Dict[str, TopicProficiency],
    knowledge_gaps: Dict[str, KnowledgeGapRecord],
    history: List[TurnRecord],
    remaining_questions: int,
    llm: Optional[Any] = None,
) -> InternalQuestion:
    """Generate one adaptive interview question aligned with the controller's decision."""
    prior_questions = [turn.question.question for turn in history]

    topic_concepts: List[str] = []
    for plan_topic in interview_plan.target_topics:
        if plan_topic.topic.lower() == decision.next_topic.lower():
            topic_concepts = plan_topic.key_concepts
            break

    project_detail = _find_project_details(resume_data, decision.target_project)
    candidate_context = {
        "experience_level": resume_data.experience_level,
        "technical_skills": resume_data.technical_skills,
        "technologies": resume_data.technologies,
        "focused_project": project_detail,
        "all_project_names": [p.name for p in resume_data.projects],
    }

    proficiency_snapshot = {
        topic: {
            "proficiency": prof.proficiency.value,
            "questions_answered": prof.questions_answered,
            "average_score": round(prof.average_score, 2),
        }
        for topic, prof in topic_proficiency.items()
    }

    gaps_snapshot = {
        topic: record.knowledge_gaps
        for topic, record in knowledge_gaps.items()
        if record.knowledge_gaps
    }

    base_variables = {
        "difficulty_guidance": _DIFFICULTY_GUIDANCE[decision.next_difficulty],
        "question_type_guidance": _QUESTION_TYPE_GUIDANCE[decision.question_type],
        "question_number": question_number,
        "remaining_after": max(0, remaining_questions - 1),
        "target_topic": decision.next_topic,
        "target_difficulty": decision.next_difficulty.value,
        "question_type": decision.question_type.value,
        "target_gap": decision.target_gap or "None",
        "target_project": decision.target_project or "None",
        "controller_reasoning": decision.reasoning or "Assess candidate depth on this topic.",
        "topic_concepts": ", ".join(topic_concepts) if topic_concepts else "Core principles and practical application",
        "job_summary": f"{interview_plan.role_summary}\nJob Requirements Excerpt: {job_description[:600]}",
        "candidate_context": json.dumps(candidate_context, indent=2),
        "proficiency_snapshot": json.dumps(proficiency_snapshot, indent=2) if proficiency_snapshot else "Initial turn",
        "gaps_snapshot": json.dumps(gaps_snapshot, indent=2) if gaps_snapshot else "None detected yet",
        "recent_history": _build_recent_history_summary(history),
        "previous_questions": "\n".join(f"- {q}" for q in prior_questions) if prior_questions else "None",
        "extra_constraint": "",
    }

    logger.info(
        "Generating Q%d (topic='%s', difficulty=%s, type=%s, gap=%s, project=%s)",
        question_number,
        decision.next_topic,
        decision.next_difficulty.value,
        decision.question_type.value,
        decision.target_gap,
        decision.target_project,
    )

    generated = invoke_structured(
        _QUESTION_GENERATOR_PROMPT,
        GeneratedQuestionLLM,
        base_variables,
        operation="question_generation",
        temperature=0.35,
        llm=llm,
    )

    # Deduplication retry guard if LLM produced a near-duplicate of a prior question
    if prior_questions and _is_near_duplicate(generated.question, prior_questions):
        logger.warning("Near-duplicate question detected on Q%d; retrying with stronger uniqueness constraint", question_number)
        retry_vars = dict(base_variables)
        retry_vars["extra_constraint"] = (
            "CRITICAL: Your previous draft was too similar to an earlier question. "
            "Ask about a genuinely distinct angle, concept, or scenario."
        )
        generated = invoke_structured(
            _QUESTION_GENERATOR_PROMPT,
            GeneratedQuestionLLM,
            retry_vars,
            operation="question_generation_dedup_retry",
            temperature=0.5,
            llm=llm,
        )

    return InternalQuestion(
        question_id=f"q{question_number}",
        question_number=question_number,
        topic=decision.next_topic,
        difficulty=decision.next_difficulty,
        question_type=decision.question_type,
        question=generated.question.strip(),
        expected_concepts=[c.strip() for c in generated.expected_concepts if c.strip()],
        focus_area=generated.focus_area.strip(),
        related_project=decision.target_project,
        target_gap=decision.target_gap,
    )

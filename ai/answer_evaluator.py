"""Answer Evaluator: grades a single candidate answer on 0-10 technical & delivery rubrics."""

import re
from typing import Any, Optional

from langchain_core.prompts import ChatPromptTemplate

from ai.llm import invoke_structured
from core.logging import get_logger
from schemas.common import CorrectnessLevel, InputMode
from schemas.evaluation import AnswerEvaluation, EvaluationLLMOutput
from schemas.question import InternalQuestion

logger = get_logger(__name__)

_NON_ANSWER_PATTERNS = {
    "i dont know",
    "i don't know",
    "dont know",
    "don't know",
    "idk",
    "no idea",
    "not sure",
    "skip",
    "pass",
    "none",
    "n/a",
    "na",
    "nothing",
}

_EVALUATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an objective, fair Senior Technical Interviewer evaluating a single candidate answer.

EVALUATION CRITERIA FOR TECHNICAL `score` (0-10):
1. Technical correctness
2. Conceptual understanding
3. Completeness relative to the question and expected concepts
4. Technical depth appropriate to the question difficulty
5. Relevance to the question actually asked
6. Practical knowledge when the question asks for applied or scenario-based reasoning

TECHNICAL SCORING SCALE:
- 0-2: Incorrect, off-topic/irrelevant, or demonstrates no technical understanding.
- 3-4: Major misconceptions or very limited partial understanding.
- 5-6: Basic understanding with noticeable omissions or incomplete reasoning.
- 7-8: Solid technical understanding with only minor gaps.
- 9-10: Strong, accurate, well-reasoned technical mastery for this difficulty level.

EVALUATION CRITERIA FOR `delivery_score` (0-10):
- Assess ONLY the clarity, logical structure, coherence, and precision of the provided text explanation.
- Input modality for this answer is: {input_mode_note}
- NEVER infer vocal tone, speaking pace, accent, or speech confidence from text or transcripts.

STRICT FAIRNESS RULES:
1. Do NOT reward lengthy, repetitive, or buzzword-heavy answers automatically. A concise, accurate answer can earn 9-10; a long irrelevant answer must score 0-2.
2. Accept technically valid explanations even when phrased differently from the expected concepts.
3. Do NOT penalize minor spelling or grammar errors.
4. Do NOT invent errors that are not in the candidate's answer.
5. Clearly list `demonstrated_concepts` (concepts actually shown) and `missing_concepts` (key concepts omitted or misunderstood).
6. Choose `correctness` accurately from: "Correct", "Partially Correct", "Incorrect", "Irrelevant", "No Answer".""",
        ),
        (
            "human",
            """QUESTION ({question_type} | Topic: {topic} | Difficulty: {difficulty}):
{question}

EXPECTED CORE CONCEPTS (grading reference, not a rigid checklist):
{expected_concepts}

ROLE CONTEXT (brief):
{job_context}

CANDIDATE ANSWER:
{candidate_answer}""",
        ),
    ]
)


def _normalize_phrase(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        val = item.strip()
        if not val:
            continue
        key = val.lower()
        if key not in seen:
            seen.add(key)
            out.append(val)
    return out


def evaluate_answer(
    question: InternalQuestion,
    candidate_answer: str,
    *,
    job_description: str = "",
    input_mode: InputMode = InputMode.TEXT,
    llm: Optional[Any] = None,
) -> AnswerEvaluation:
    """Evaluate a candidate's answer and return a rich structured AnswerEvaluation."""
    raw_answer = (candidate_answer or "").strip()

    # Fast path 1: empty answer (no LLM tokens wasted)
    if not raw_answer:
        logger.info("Short-circuiting empty answer for %s", question.question_id)
        return AnswerEvaluation(
            question_id=question.question_id,
            topic=question.topic,
            difficulty=question.difficulty,
            question_type=question.question_type,
            input_mode=input_mode,
            score=0,
            delivery_score=0,
            correctness=CorrectnessLevel.NO_ANSWER,
            strengths=[],
            weaknesses=["No answer was provided."],
            demonstrated_concepts=[],
            missing_concepts=list(question.expected_concepts),
            feedback="Please attempt the question by sharing what you know or how you would reason through it.",
        )

    # Fast path 2: explicit "I don't know" / "skip" non-answer (no LLM tokens wasted)
    normalized = _normalize_phrase(raw_answer)
    if normalized in _NON_ANSWER_PATTERNS:
        logger.info("Short-circuiting explicit non-answer for %s", question.question_id)
        return AnswerEvaluation(
            question_id=question.question_id,
            topic=question.topic,
            difficulty=question.difficulty,
            question_type=question.question_type,
            input_mode=input_mode,
            score=0,
            delivery_score=1,
            correctness=CorrectnessLevel.NO_ANSWER,
            strengths=["Honest acknowledgment of unfamiliarity rather than guessing."],
            weaknesses=[f"Did not demonstrate knowledge of {question.topic} concepts asked."],
            demonstrated_concepts=[],
            missing_concepts=list(question.expected_concepts),
            feedback=(
                f"Review the core concepts for {question.topic}: "
                f"{', '.join(question.expected_concepts) if question.expected_concepts else question.focus_area}."
            ),
        )

    input_mode_note = (
        "Written text response — evaluate written clarity, structure, and technical precision only."
        if input_mode == InputMode.TEXT
        else "Speech-to-text transcript — evaluate clarity and structure from transcript text only; ignore minor transcription punctuation artifacts and never infer vocal delivery traits."
    )

    logger.info(
        "Evaluating answer for %s (topic='%s', difficulty=%s, chars=%d)",
        question.question_id,
        question.topic,
        question.difficulty.value,
        len(raw_answer),
    )

    llm_result = invoke_structured(
        _EVALUATOR_PROMPT,
        EvaluationLLMOutput,
        {
            "input_mode_note": input_mode_note,
            "question_type": question.question_type.value,
            "topic": question.topic,
            "difficulty": question.difficulty.value,
            "question": question.question,
            "expected_concepts": (
                ", ".join(question.expected_concepts)
                if question.expected_concepts
                else "General technical accuracy and depth for this topic"
            ),
            "job_context": job_description[:400] if job_description else "Technical engineering role",
            "candidate_answer": raw_answer,
        },
        operation="answer_evaluation",
        temperature=0.1,
        llm=llm,
    )

    # Guardrail: if marked Irrelevant, cap technical score at 2
    score = llm_result.score
    if llm_result.correctness == CorrectnessLevel.IRRELEVANT and score > 2:
        score = 2

    return AnswerEvaluation(
        question_id=question.question_id,
        topic=question.topic,
        difficulty=question.difficulty,
        question_type=question.question_type,
        input_mode=input_mode,
        score=score,
        delivery_score=llm_result.delivery_score,
        correctness=llm_result.correctness,
        strengths=_dedupe(llm_result.strengths),
        weaknesses=_dedupe(llm_result.weaknesses),
        demonstrated_concepts=_dedupe(llm_result.demonstrated_concepts),
        missing_concepts=_dedupe(llm_result.missing_concepts),
        feedback=llm_result.feedback.strip(),
    )

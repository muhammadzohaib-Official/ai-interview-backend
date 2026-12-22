"""Unit tests for deterministic 4-score Final Evaluator and configurable score weights."""

from datetime import datetime, timedelta, timezone

from ai.final_evaluator import compute_score_breakdown, generate_final_report
from core.config import Settings
from schemas.adaptive import TopicProficiency
from schemas.common import (
    CorrectnessLevel,
    Difficulty,
    InterviewStatus,
    ProficiencyLevel,
    QuestionType,
)
from schemas.evaluation import AnswerEvaluation
from schemas.question import InternalQuestion
from schemas.session import InterviewConfig, InterviewSession, TurnRecord
from tests.conftest import (
    SAMPLE_JD,
    FakeStructuredLLM,
    default_interview_plan,
    default_resume_analysis,
)


def _build_completed_session() -> InterviewSession:
    now = datetime.now(timezone.utc)
    q1 = InternalQuestion(
        question_id="q1",
        question_number=1,
        topic="Python",
        difficulty=Difficulty.MEDIUM,
        question_type=QuestionType.CONCEPTUAL,
        question="Explain Python generators.",
        expected_concepts=["Lazy evaluation", "yield"],
    )
    e1 = AnswerEvaluation(
        question_id="q1",
        topic="Python",
        difficulty=Difficulty.MEDIUM,
        question_type=QuestionType.CONCEPTUAL,
        score=8,
        delivery_score=9,
        correctness=CorrectnessLevel.CORRECT,
        strengths=["Clear yield explanation"],
        weaknesses=[],
        demonstrated_concepts=["Lazy evaluation", "yield"],
        missing_concepts=[],
        feedback="Strong explanation.",
    )
    q2 = InternalQuestion(
        question_id="q2",
        question_number=2,
        topic="Machine Learning",
        difficulty=Difficulty.MEDIUM,
        question_type=QuestionType.PRACTICAL,
        question="How would you prevent overfitting in a regression model?",
        expected_concepts=["Regularization", "Cross Validation"],
    )
    e2 = AnswerEvaluation(
        question_id="q2",
        topic="Machine Learning",
        difficulty=Difficulty.MEDIUM,
        question_type=QuestionType.PRACTICAL,
        score=6,
        delivery_score=7,
        correctness=CorrectnessLevel.PARTIALLY_CORRECT,
        strengths=["Mentioned train/test split"],
        weaknesses=["Omitted L1/L2 regularization"],
        demonstrated_concepts=["Train-test split"],
        missing_concepts=["Regularization"],
        feedback="Review L1/L2 regularization.",
    )

    return InterviewSession(
        interview_id="int_scoretest01",
        status=InterviewStatus.COMPLETED,
        created_at=now,
        updated_at=now,
        expires_at=now + timedelta(hours=1),
        resume_data=default_resume_analysis(),
        job_description=SAMPLE_JD,
        config=InterviewConfig(difficulty=Difficulty.MEDIUM, num_questions=2),
        interview_plan=default_interview_plan(),
        current_difficulty=Difficulty.MEDIUM,
        current_question=None,
        history=[
            TurnRecord(question=q1, candidate_answer="Generators yield lazily.", evaluation=e1),
            TurnRecord(question=q2, candidate_answer="Use train test split.", evaluation=e2),
        ],
        topic_proficiency={
            "Python": TopicProficiency(
                proficiency=ProficiencyLevel.INTERMEDIATE,
                questions_answered=1,
                average_score=8.0,
                scores=[8],
                difficulties_attempted=[Difficulty.MEDIUM],
            ),
            "Machine Learning": TopicProficiency(
                proficiency=ProficiencyLevel.INTERMEDIATE,
                questions_answered=1,
                average_score=6.0,
                scores=[6],
                difficulties_attempted=[Difficulty.MEDIUM],
            ),
        },
        knowledge_gaps={},
        covered_topics=["Python", "Machine Learning"],
    )


def test_default_weighted_formula_exactness():
    session = _build_completed_session()
    settings = Settings(
        GROQ_API_KEY="test-key",
        WEIGHT_KNOWLEDGE=0.40,
        WEIGHT_DELIVERY=0.25,
        WEIGHT_JOB_READINESS=0.35,
    )
    scores = compute_score_breakdown(session, settings=settings)

    # Knowledge = avg(80, 60) = 70.0; Delivery = avg(90, 70) = 80.0
    assert scores.knowledge_score == 70.0
    assert scores.delivery_score == 80.0
    expected_overall = round(
        0.40 * scores.knowledge_score
        + 0.25 * scores.delivery_score
        + 0.35 * scores.job_readiness_score,
        1,
    )
    assert scores.overall_score == expected_overall


def test_custom_configurable_weights():
    session = _build_completed_session()
    custom_settings = Settings(
        GROQ_API_KEY="test-key",
        WEIGHT_KNOWLEDGE=0.50,
        WEIGHT_DELIVERY=0.20,
        WEIGHT_JOB_READINESS=0.30,
    )
    scores = compute_score_breakdown(session, settings=custom_settings)
    assert scores.weights.knowledge == 0.50
    assert scores.weights.delivery == 0.20
    assert scores.weights.job_readiness == 0.30
    expected_overall = round(
        0.50 * scores.knowledge_score
        + 0.20 * scores.delivery_score
        + 0.30 * scores.job_readiness_score,
        1,
    )
    assert scores.overall_score == expected_overall


def test_final_report_contains_no_confidence_scores():
    session = _build_completed_session()
    report = generate_final_report(session, llm=FakeStructuredLLM())
    serialized = report.model_dump_json().lower()
    assert "confidence" not in serialized
    assert report.scores.overall_score > 0
    assert len(report.question_evaluations) == 2
    assert len(report.learning_roadmap) >= 1

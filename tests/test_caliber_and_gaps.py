"""Unit tests for Caliber Analyzer (anti-inflation) and Knowledge Gap Detector."""

from ai.caliber_analyzer import initialize_proficiency, update_proficiency
from ai.knowledge_gap_detector import (
    get_all_open_gaps,
    get_next_uninvestigated_gap,
    update_knowledge_gaps,
)
from schemas.common import CorrectnessLevel, Difficulty, ProficiencyLevel, QuestionType
from schemas.evaluation import AnswerEvaluation
from schemas.question import InternalQuestion
from tests.conftest import default_interview_plan


def _make_eval(
    *,
    qid: str = "q1",
    topic: str = "Python",
    difficulty: Difficulty = Difficulty.MEDIUM,
    score: int = 9,
    correctness: CorrectnessLevel = CorrectnessLevel.CORRECT,
    demonstrated: list[str] | None = None,
    missing: list[str] | None = None,
) -> AnswerEvaluation:
    return AnswerEvaluation(
        question_id=qid,
        topic=topic,
        difficulty=difficulty,
        question_type=QuestionType.CONCEPTUAL,
        score=score,
        delivery_score=8,
        correctness=correctness,
        strengths=[],
        weaknesses=[],
        demonstrated_concepts=demonstrated or [],
        missing_concepts=missing or [],
        feedback="Test feedback",
    )


def _make_q(
    *,
    qid: str = "q1",
    num: int = 1,
    topic: str = "Machine Learning",
    difficulty: Difficulty = Difficulty.MEDIUM,
    target_gap: str | None = None,
) -> InternalQuestion:
    return InternalQuestion(
        question_id=qid,
        question_number=num,
        topic=topic,
        difficulty=difficulty,
        question_type=QuestionType.CONCEPTUAL,
        question="Sample question?",
        expected_concepts=["Overfitting", "Regularization"],
        focus_area="Overfitting",
        target_gap=target_gap,
    )


def test_proficiency_starts_unknown_even_for_cv_claimed_skills():
    plan = default_interview_plan()
    prof = initialize_proficiency(plan)
    assert all(p.proficiency == ProficiencyLevel.UNKNOWN for p in prof.values())
    assert all(p.questions_answered == 0 for p in prof.values())


def test_cannot_reach_advanced_from_single_good_answer():
    plan = default_interview_plan()
    prof = initialize_proficiency(plan)
    update_proficiency(prof, _make_eval(topic="Python", difficulty=Difficulty.HARD, score=10))
    assert prof["Python"].questions_answered == 1
    assert prof["Python"].proficiency == ProficiencyLevel.INTERMEDIATE
    assert prof["Python"].proficiency != ProficiencyLevel.ADVANCED


def test_cannot_reach_advanced_from_easy_only_answers():
    plan = default_interview_plan()
    prof = initialize_proficiency(plan)
    update_proficiency(prof, _make_eval(qid="q1", topic="Python", difficulty=Difficulty.EASY, score=10))
    update_proficiency(prof, _make_eval(qid="q2", topic="Python", difficulty=Difficulty.EASY, score=9))
    assert prof["Python"].questions_answered == 2
    assert prof["Python"].proficiency == ProficiencyLevel.INTERMEDIATE


def test_reaches_advanced_with_multiple_strong_medium_hard_answers():
    plan = default_interview_plan()
    prof = initialize_proficiency(plan)
    update_proficiency(prof, _make_eval(qid="q1", topic="Python", difficulty=Difficulty.MEDIUM, score=9))
    update_proficiency(prof, _make_eval(qid="q2", topic="Python", difficulty=Difficulty.HARD, score=9))
    assert prof["Python"].proficiency == ProficiencyLevel.ADVANCED
    assert prof["Python"].average_score == 9.0


def test_weak_score_classifies_as_beginner():
    plan = default_interview_plan()
    prof = initialize_proficiency(plan)
    update_proficiency(prof, _make_eval(topic="Machine Learning", difficulty=Difficulty.MEDIUM, score=3))
    assert prof["Machine Learning"].proficiency == ProficiencyLevel.BEGINNER


def test_knowledge_gaps_detected_investigated_and_resolved():
    gaps = {}
    q1 = _make_q(qid="q1", num=1, topic="Machine Learning")
    ev1 = _make_eval(
        qid="q1",
        topic="Machine Learning",
        score=5,
        correctness=CorrectnessLevel.PARTIALLY_CORRECT,
        demonstrated=["Supervised Learning"],
        missing=["Overfitting", "Regularization"],
    )
    update_knowledge_gaps(gaps, ev1, q1)

    assert get_next_uninvestigated_gap(gaps, "Machine Learning") == "Overfitting"
    assert len(get_all_open_gaps(gaps)) == 1

    # Follow-up question investigating "Overfitting" answered well -> gap resolved
    q2 = _make_q(qid="q2", num=2, topic="Machine Learning", target_gap="Overfitting")
    ev2 = _make_eval(
        qid="q2",
        topic="Machine Learning",
        score=9,
        correctness=CorrectnessLevel.CORRECT,
        demonstrated=["Overfitting", "Cross Validation"],
        missing=[],
    )
    update_knowledge_gaps(gaps, ev2, q2)

    assert "Overfitting" not in gaps["Machine Learning"].knowledge_gaps
    assert "Overfitting" in gaps["Machine Learning"].resolved_gaps
    assert get_next_uninvestigated_gap(gaps, "Machine Learning") == "Regularization"

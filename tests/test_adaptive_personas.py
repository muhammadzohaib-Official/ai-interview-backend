"""Tests simulating all 7 required adaptive candidate personas end-to-end through InterviewPipeline."""

import re
from typing import Callable, List

from pipeline.interview_pipeline import InterviewPipeline
from schemas.common import (
    CorrectnessLevel,
    Difficulty,
    InterviewStatus,
    ProficiencyLevel,
    QuestionType,
)
from schemas.evaluation import EvaluationLLMOutput
from schemas.question import GeneratedQuestionLLM
from storage.memory_repo import InMemorySessionRepository
from tests.conftest import (
    SAMPLE_JD,
    FakeStructuredLLM,
    default_resume_analysis,
    make_sample_pdf_bytes,
)


def _extract_field(prompt_text: str, prefix: str) -> str:
    match = re.search(rf"{re.escape(prefix)}\s*([^\n]+)", prompt_text)
    return match.group(1).strip() if match else ""


def _run_persona_interview(
    *,
    difficulty: str,
    num_questions: int,
    eval_handler: Callable[[str], EvaluationLLMOutput],
    answers: List[str],
    with_projects: bool = True,
):
    def _q_handler(prompt_text: str, idx: int) -> GeneratedQuestionLLM:
        topic = _extract_field(prompt_text, "- Target Topic:")
        qtype = _extract_field(prompt_text, "- Question Type:")
        gap = _extract_field(prompt_text, "- Target Knowledge Gap to Probe:")
        project = _extract_field(prompt_text, "- Target Candidate Project:")
        return GeneratedQuestionLLM(
            question=(
                f"Q{idx} [{topic} | {qtype} | gap={gap} | proj={project}]: "
                f"Explain and apply key concepts for {topic}?"
            ),
            expected_concepts=[f"{topic} Fundamentals", f"{topic} Practical Design"],
            focus_area=gap if gap and gap != "None" else f"{topic} Core",
        )

    fake_llm = FakeStructuredLLM(
        resume_data=default_resume_analysis(with_projects=with_projects),
        eval_handler=eval_handler,
        question_handler=_q_handler,
    )
    repo = InMemorySessionRepository()
    pipeline = InterviewPipeline(repository=repo, llm=fake_llm)

    session = pipeline.start_interview_from_bytes(
        pdf_bytes=make_sample_pdf_bytes(),
        filename="candidate.pdf",
        job_description=SAMPLE_JD,
        difficulty=difficulty,
        num_questions=num_questions,
    )

    for idx in range(num_questions):
        assert session.current_question is not None
        qid = session.current_question.question_id
        ans = answers[idx] if idx < len(answers) else "Detailed technical answer."
        session, _ = pipeline.process_answer(
            interview_id=session.interview_id,
            question_id=qid,
            answer=ans,
        )

    assert session.status == InterviewStatus.COMPLETED
    assert session.final_report is not None
    return session, fake_llm


def test_persona_1_all_correct_escalates_difficulty_and_rotates_topics():
    """Persona 1: Candidate answers every question correctly -> difficulty steps up to Hard & topics rotate."""
    def eval_fn(_: str) -> EvaluationLLMOutput:
        return EvaluationLLMOutput(
            score=9,
            delivery_score=9,
            correctness=CorrectnessLevel.CORRECT,
            strengths=["Accurate and thorough"],
            weaknesses=[],
            demonstrated_concepts=["Core Mastery", "Applied Reasoning"],
            missing_concepts=[],
            feedback="Excellent answer.",
        )

    session, _ = _run_persona_interview(
        difficulty="Easy",
        num_questions=5,
        eval_handler=eval_fn,
        answers=["Strong complete technical explanation."] * 5,
    )

    difficulties = [t.question.difficulty for t in session.history]
    assert difficulties[0] == Difficulty.EASY
    assert Difficulty.MEDIUM in difficulties
    assert Difficulty.HARD in difficulties
    assert len(session.covered_topics) >= 3
    assert session.final_report.scores.overall_score >= 85.0


def test_persona_2_struggling_candidate_drops_difficulty_and_records_gaps():
    """Persona 2: Candidate struggles with most questions -> difficulty drops to Easy & Beginner proficiency."""
    def eval_fn(prompt_text: str) -> EvaluationLLMOutput:
        topic = _extract_field(prompt_text, "Topic:").split("|")[0].strip() or "Core"
        return EvaluationLLMOutput(
            score=3,
            delivery_score=4,
            correctness=CorrectnessLevel.INCORRECT,
            strengths=[],
            weaknesses=["Major conceptual gaps"],
            demonstrated_concepts=[],
            missing_concepts=[f"{topic} Basics", f"{topic} Foundations"],
            feedback="Review foundational concepts.",
        )

    session, _ = _run_persona_interview(
        difficulty="Hard",
        num_questions=5,
        eval_handler=eval_fn,
        answers=["I think it maybe does something with loops?"] * 5,
    )

    difficulties = [t.question.difficulty for t in session.history]
    assert difficulties[0] == Difficulty.HARD
    assert difficulties[1] == Difficulty.MEDIUM
    assert Difficulty.EASY in difficulties
    assert any(
        p.proficiency == ProficiencyLevel.BEGINNER for p in session.topic_proficiency.values()
    )
    assert len(session.final_report.knowledge_gaps) >= 1
    assert session.final_report.scores.overall_score < 50.0


def test_persona_3_strong_python_weak_ml_adapts_per_topic():
    """Persona 3: Strong Python (9/10) but weak Machine Learning (3/10)."""
    def eval_fn(prompt_text: str) -> EvaluationLLMOutput:
        if "Topic: Python" in prompt_text:
            return EvaluationLLMOutput(
                score=9,
                delivery_score=9,
                correctness=CorrectnessLevel.CORRECT,
                strengths=["Strong Python fundamentals"],
                weaknesses=[],
                demonstrated_concepts=["Data Structures", "Generators"],
                missing_concepts=[],
                feedback="Strong Python mastery.",
            )
        if "Topic: Machine Learning" in prompt_text:
            return EvaluationLLMOutput(
                score=3,
                delivery_score=4,
                correctness=CorrectnessLevel.INCORRECT,
                strengths=[],
                weaknesses=["Confused training vs inference and missed regularization"],
                demonstrated_concepts=[],
                missing_concepts=["Overfitting", "Regularization"],
                feedback="Revisit supervised training and regularization.",
            )
        return EvaluationLLMOutput(
            score=7,
            delivery_score=7,
            correctness=CorrectnessLevel.PARTIALLY_CORRECT,
            strengths=["Reasonable overview"],
            weaknesses=["Minor depth gaps"],
            demonstrated_concepts=["General Understanding"],
            missing_concepts=[],
            feedback="Good baseline.",
        )

    session, _ = _run_persona_interview(
        difficulty="Medium",
        num_questions=5,
        eval_handler=eval_fn,
        answers=["Detailed answer."] * 5,
    )

    assert session.topic_proficiency["Python"].average_score >= 9.0
    assert session.topic_proficiency["Machine Learning"].proficiency == ProficiencyLevel.BEGINNER
    # After weak ML answer, difficulty must drop
    ml_turns = [t for t in session.history if t.question.topic == "Machine Learning"]
    assert len(ml_turns) >= 1
    assert ml_turns[0].decision_after is not None
    assert ml_turns[0].decision_after.next_difficulty != Difficulty.HARD


def test_persona_4_incomplete_answers_trigger_targeted_follow_ups():
    """Persona 4: Incomplete answers (5-6/10) trigger context-aware follow-up probing the exact missing concept."""
    call_idx = {"n": 0}

    def eval_fn(_: str) -> EvaluationLLMOutput:
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return EvaluationLLMOutput(
                score=6,
                delivery_score=7,
                correctness=CorrectnessLevel.PARTIALLY_CORRECT,
                strengths=["Correct high-level idea"],
                weaknesses=["Missed memory mutability details"],
                demonstrated_concepts=["Basic syntax"],
                missing_concepts=["Hashability and Memory Layout"],
                feedback="Good start; expand on hashability.",
            )
        return EvaluationLLMOutput(
            score=8,
            delivery_score=8,
            correctness=CorrectnessLevel.CORRECT,
            strengths=["Addressed the follow-up clearly"],
            weaknesses=[],
            demonstrated_concepts=["Hashability and Memory Layout"],
            missing_concepts=[],
            feedback="Great recovery on the follow-up.",
        )

    session, _ = _run_persona_interview(
        difficulty="Medium",
        num_questions=5,
        eval_handler=eval_fn,
        answers=["Partial explanation."] * 5,
    )

    # Question 2 should directly probe the missing concept from Question 1 on the same topic
    q1 = session.history[0].question
    q2 = session.history[1].question
    assert q2.topic == q1.topic
    assert q2.target_gap == "Hashability and Memory Layout"
    assert q2.question_type in (QuestionType.FOLLOW_UP, QuestionType.PRACTICAL)
    # And once answered well on Q2, the gap is resolved!
    assert "Hashability and Memory Layout" in session.knowledge_gaps[q1.topic].resolved_gaps


def test_persona_5_strong_theory_weak_practical_adapts():
    """Persona 5: Understands conceptual theory (9/10) but struggles on practical questions (3/10)."""
    def eval_fn(prompt_text: str) -> EvaluationLLMOutput:
        if "(conceptual |" in prompt_text:
            return EvaluationLLMOutput(
                score=9,
                delivery_score=8,
                correctness=CorrectnessLevel.CORRECT,
                strengths=["Clear theoretical definition"],
                weaknesses=[],
                demonstrated_concepts=["Theory"],
                missing_concepts=[],
                feedback="Strong theory.",
            )
        return EvaluationLLMOutput(
            score=3,
            delivery_score=5,
            correctness=CorrectnessLevel.INCORRECT,
            strengths=["Knows terminology"],
            weaknesses=["Struggled to apply concept to a real implementation"],
            demonstrated_concepts=[],
            missing_concepts=["Applied Implementation"],
            feedback="Practice implementing these concepts in real scenarios.",
        )

    session, _ = _run_persona_interview(
        difficulty="Medium",
        num_questions=5,
        eval_handler=eval_fn,
        answers=["Textbook explanation."] * 5,
    )

    q_types = [t.question.question_type for t in session.history]
    # After strong conceptual Q1, the controller MUST test practical/scenario application
    assert any(
        qt in (QuestionType.PRACTICAL, QuestionType.SCENARIO_BASED, QuestionType.PROBLEM_SOLVING)
        for qt in q_types
    )
    # Job readiness should be pulled down by weak practical performance despite strong theory
    assert session.final_report.scores.job_readiness_score < 80.0


def test_persona_6_strong_project_experience_triggers_project_question():
    """Persona 6: Candidate has concrete CV projects -> controller schedules a CV project-based question."""
    def eval_fn(_: str) -> EvaluationLLMOutput:
        return EvaluationLLMOutput(
            score=8,
            delivery_score=8,
            correctness=CorrectnessLevel.CORRECT,
            strengths=["Solid engineering explanation"],
            weaknesses=[],
            demonstrated_concepts=["Architecture", "Trade-offs"],
            missing_concepts=[],
            feedback="Well-reasoned answer.",
        )

    session, _ = _run_persona_interview(
        difficulty="Medium",
        num_questions=5,
        eval_handler=eval_fn,
        answers=["In my RAG Document Assistant project, I used FAISS indexing with chunk overlap."] * 5,
        with_projects=True,
    )

    project_turns = [t for t in session.history if t.question.question_type == QuestionType.PROJECT_BASED]
    assert len(project_turns) >= 1
    assert project_turns[0].question.related_project in ("RAG Document Assistant", "House Price Predictor")


def test_persona_7_irrelevant_answers_capped_low_and_rotates_to_check_baseline():
    """Persona 7: Irrelevant answers get capped <= 2, drop difficulty, and do not trap the interview."""
    def eval_fn(_: str) -> EvaluationLLMOutput:
        return EvaluationLLMOutput(
            score=5,  # Deliberately inflated by mock LLM to verify guardrail caps Irrelevant to <= 2
            delivery_score=2,
            correctness=CorrectnessLevel.IRRELEVANT,
            strengths=[],
            weaknesses=["Answer completely unrelated to the technical question"],
            demonstrated_concepts=[],
            missing_concepts=["Relevant Technical Answer"],
            feedback="Please answer the technical question directly.",
        )

    session, _ = _run_persona_interview(
        difficulty="Medium",
        num_questions=5,
        eval_handler=eval_fn,
        answers=["I really enjoy hiking and cooking pasta on weekends."] * 5,
    )

    # Guardrail ensures irrelevant scores are capped at <= 2
    assert all(t.evaluation.score <= 2 for t in session.history)
    # Difficulty drops to Easy after irrelevant answer
    assert session.history[1].question.difficulty == Difficulty.EASY
    # Still rotates across multiple topics instead of looping endlessly on 1 topic
    assert len(session.covered_topics) >= 2
    assert session.final_report.scores.overall_score <= 25.0

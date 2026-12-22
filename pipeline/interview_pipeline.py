"""Centralized stateful Python InterviewPipeline coordinating all adaptive AI components.

Pure Python orchestration using LangChain + Groq only (no LangGraph).
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import uuid

from ai.adaptive_controller import decide_initial_question, decide_next_step
from ai.answer_evaluator import evaluate_answer
from ai.caliber_analyzer import initialize_proficiency, update_proficiency
from ai.final_evaluator import generate_final_report
from ai.interview_planner import create_interview_plan
from ai.knowledge_gap_detector import update_knowledge_gaps
from ai.question_generator import generate_next_question
from ai.resume_analyzer import analyze_resume
from core.config import Settings, get_settings
from core.exceptions import (
    DuplicateAnswerError,
    InterviewAlreadyCompletedError,
    InterviewNotFoundError,
    InvalidQuestionIDError,
    ReportNotReadyError,
    ValidationDomainError,
)
from core.logging import get_logger
from schemas.common import (
    ALLOWED_QUESTION_COUNTS,
    AdaptiveAction,
    Difficulty,
    InputMode,
    InterviewStatus,
)
from schemas.evaluation import AnswerEvaluation
from schemas.report import FinalReport
from schemas.session import (
    DifficultyChangeEvent,
    InterviewConfig,
    InterviewSession,
    TurnRecord,
)
from storage.base import SessionRepository
from utils.pdfreader import extract_text, extract_text_from_bytes

logger = get_logger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _generate_interview_id() -> str:
    return f"int_{uuid.uuid4().hex[:12]}"


class InterviewPipeline:
    """Coordinates start_interview, process_answer, status inspection, and final reporting."""

    def __init__(
        self,
        repository: SessionRepository,
        *,
        settings: Optional[Settings] = None,
        llm: Optional[Any] = None,
    ) -> None:
        self.repository = repository
        self.settings = settings or get_settings()
        self.llm = llm

    def _validate_start_inputs(
        self,
        job_description: str,
        difficulty: Union[str, Difficulty],
        num_questions: int,
    ) -> Tuple[str, Difficulty, int]:
        cleaned_jd = (job_description or "").strip()
        if len(cleaned_jd) < 20:
            raise ValidationDomainError(
                "Job description must be at least 20 characters long.",
                details={"field": "job_description"},
            )

        try:
            normalized_diff = Difficulty.normalize(difficulty)
        except ValueError as exc:
            raise ValidationDomainError(str(exc), details={"field": "difficulty"}) from exc

        if num_questions not in ALLOWED_QUESTION_COUNTS:
            raise ValidationDomainError(
                f"num_questions must be one of {list(ALLOWED_QUESTION_COUNTS)} (received {num_questions}).",
                details={"field": "num_questions", "allowed": list(ALLOWED_QUESTION_COUNTS)},
            )

        return cleaned_jd, normalized_diff, num_questions

    def start_interview_from_bytes(
        self,
        *,
        pdf_bytes: bytes,
        filename: str,
        job_description: str,
        difficulty: Union[str, Difficulty],
        num_questions: int,
    ) -> InterviewSession:
        """Start an adaptive interview from uploaded PDF bytes (FastAPI entry point)."""
        cleaned_jd, norm_diff, count = self._validate_start_inputs(
            job_description, difficulty, num_questions
        )
        resume_text = extract_text_from_bytes(pdf_bytes, filename=filename)
        return self._start_interview_with_text(
            resume_text=resume_text,
            job_description=cleaned_jd,
            difficulty=norm_diff,
            num_questions=count,
        )

    def start_interview_from_path(
        self,
        *,
        pdf_path: Union[str, Path],
        job_description: str,
        difficulty: Union[str, Difficulty],
        num_questions: int,
    ) -> InterviewSession:
        """Start an adaptive interview from a local PDF path (CLI and test entry point)."""
        cleaned_jd, norm_diff, count = self._validate_start_inputs(
            job_description, difficulty, num_questions
        )
        resume_text = extract_text(pdf_path)
        return self._start_interview_with_text(
            resume_text=resume_text,
            job_description=cleaned_jd,
            difficulty=norm_diff,
            num_questions=count,
        )

    def _start_interview_with_text(
        self,
        *,
        resume_text: str,
        job_description: str,
        difficulty: Difficulty,
        num_questions: int,
    ) -> InterviewSession:
        """Analyze CV, build strategy, initialize state, generate Q1, and persist session."""
        interview_id = _generate_interview_id()
        logger.info(
            "Starting interview '%s' (difficulty=%s, num_questions=%d)",
            interview_id,
            difficulty.value,
            num_questions,
        )

        # 1. Analyze resume
        resume_data = analyze_resume(resume_text, llm=self.llm)

        # 2. Build flexible interview strategy (no pre-generated questions)
        interview_plan = create_interview_plan(
            resume_data=resume_data,
            job_description=job_description,
            difficulty=difficulty,
            num_questions=num_questions,
            llm=self.llm,
        )

        # 3. Initialize topic-wise proficiency (all Unknown)
        topic_proficiency = initialize_proficiency(interview_plan)

        # 4. Decide and generate Question 1
        initial_decision = decide_initial_question(
            interview_plan=interview_plan,
            resume_data=resume_data,
            difficulty=difficulty,
            num_questions=num_questions,
        )
        first_question = generate_next_question(
            question_number=1,
            decision=initial_decision,
            resume_data=resume_data,
            job_description=job_description,
            interview_plan=interview_plan,
            topic_proficiency=topic_proficiency,
            knowledge_gaps={},
            history=[],
            remaining_questions=num_questions,
            llm=self.llm,
        )

        now = _utc_now()
        session = InterviewSession(
            interview_id=interview_id,
            status=InterviewStatus.IN_PROGRESS,
            created_at=now,
            updated_at=now,
            expires_at=now + timedelta(seconds=self.settings.session_ttl_seconds),
            resume_data=resume_data,
            job_description=job_description,
            config=InterviewConfig(difficulty=difficulty, num_questions=num_questions),
            interview_plan=interview_plan,
            current_difficulty=difficulty,
            current_question=first_question,
            history=[],
            topic_proficiency=topic_proficiency,
            knowledge_gaps={},
            covered_topics=[],
            difficulty_changes=[],
            final_report=None,
        )

        self.repository.save(session)
        logger.info(
            "Interview '%s' initialized with Q1 on topic '%s'",
            interview_id,
            first_question.topic,
        )
        return session

    def _require_session(self, interview_id: str) -> InterviewSession:
        session = self.repository.get(interview_id)
        if session is None:
            raise InterviewNotFoundError(
                f"Interview session '{interview_id}' was not found.",
                details={"interview_id": interview_id},
            )
        return session

    def process_answer(
        self,
        *,
        interview_id: str,
        question_id: str,
        answer: str,
        input_mode: InputMode = InputMode.TEXT,
        transcript_metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[InterviewSession, AnswerEvaluation]:
        """Evaluate candidate answer, update adaptive state, and generate next question or final report."""
        with self.repository.acquire_lock(interview_id):
            session = self._require_session(interview_id)

            if session.status == InterviewStatus.COMPLETED:
                raise InterviewAlreadyCompletedError(
                    f"Interview '{interview_id}' is already completed.",
                    details={"interview_id": interview_id},
                )

            if session.has_answered_question(question_id):
                raise DuplicateAnswerError(
                    f"Question '{question_id}' has already been answered.",
                    details={"interview_id": interview_id, "question_id": question_id},
                )

            current_q = session.current_question
            if current_q is None or current_q.question_id != question_id:
                expected_id = current_q.question_id if current_q else None
                raise InvalidQuestionIDError(
                    f"Question ID '{question_id}' does not match the active question '{expected_id}'.",
                    details={
                        "interview_id": interview_id,
                        "provided_question_id": question_id,
                        "expected_question_id": expected_id,
                    },
                )

            # 1. Evaluate candidate answer
            evaluation = evaluate_answer(
                question=current_q,
                candidate_answer=answer,
                job_description=session.job_description,
                input_mode=input_mode,
                llm=self.llm,
            )

            # 2. Update candidate proficiency & knowledge gaps
            update_proficiency(session.topic_proficiency, evaluation)
            update_knowledge_gaps(session.knowledge_gaps, evaluation, current_q)

            # 3. Update covered topics & history
            if current_q.topic.lower() not in {t.lower() for t in session.covered_topics}:
                session.covered_topics.append(current_q.topic)

            turn = TurnRecord(
                question=current_q,
                candidate_answer=answer,
                input_mode=input_mode,
                transcript_metadata=transcript_metadata,
                evaluation=evaluation,
                answered_at=_utc_now(),
            )
            session.history.append(turn)

            # 4. Make adaptive decision for next step
            decision = decide_next_step(session)
            turn.decision_after = decision

            if decision.action == AdaptiveAction.FINISH or session.remaining_questions <= 0:
                session.current_question = None
                session.status = InterviewStatus.COMPLETED
                session.final_report = generate_final_report(
                    session,
                    settings=self.settings,
                    llm=self.llm,
                )
                logger.info("Interview '%s' completed after %d questions", interview_id, session.completed_questions)
            else:
                if decision.next_difficulty != session.current_difficulty:
                    session.difficulty_changes.append(
                        DifficultyChangeEvent(
                            after_question_number=current_q.question_number,
                            from_difficulty=session.current_difficulty,
                            to_difficulty=decision.next_difficulty,
                            reason=decision.reasoning,
                        )
                    )
                    session.current_difficulty = decision.next_difficulty

                next_q_number = session.completed_questions + 1
                next_question = generate_next_question(
                    question_number=next_q_number,
                    decision=decision,
                    resume_data=session.resume_data,
                    job_description=session.job_description,
                    interview_plan=session.interview_plan,
                    topic_proficiency=session.topic_proficiency,
                    knowledge_gaps=session.knowledge_gaps,
                    history=session.history,
                    remaining_questions=session.remaining_questions,
                    llm=self.llm,
                )
                session.current_question = next_question

            session.updated_at = _utc_now()
            self.repository.save(session)
            return session, evaluation

    def get_status(self, interview_id: str) -> InterviewSession:
        """Retrieve current session status and progress."""
        return self._require_session(interview_id)

    def get_report(self, interview_id: str) -> FinalReport:
        """Retrieve the final evaluation report for a completed interview."""
        session = self._require_session(interview_id)
        if session.status != InterviewStatus.COMPLETED or session.final_report is None:
            raise ReportNotReadyError(
                f"Interview '{interview_id}' is still in progress ({session.completed_questions}/{session.config.num_questions} answered).",
                details={
                    "interview_id": interview_id,
                    "completed_questions": session.completed_questions,
                    "total_questions": session.config.num_questions,
                },
            )
        return session.final_report

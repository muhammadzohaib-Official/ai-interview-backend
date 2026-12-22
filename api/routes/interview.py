"""Adaptive Interview REST API endpoints consumed by the external React frontend."""

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from api.dependencies import get_interview_pipeline
from pipeline.interview_pipeline import InterviewPipeline
from schemas.api import (
    ErrorResponse,
    InterviewStatusResponse,
    StartInterviewResponse,
    SubmitAnswerRequest,
    SubmitAnswerResponse,
)
from schemas.common import InterviewStatus
from schemas.report import FinalReport

router = APIRouter(prefix="/api/interview", tags=["Adaptive Interview"])


@router.post(
    "/start",
    response_model=StartInterviewResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start a new adaptive interview",
    description=(
        "Accepts a candidate resume PDF and interview configuration via multipart/form-data, "
        "analyzes the CV, creates an adaptive interview strategy, initializes session state, "
        "and returns the interview_id along with the first question."
    ),
    responses={
        400: {"model": ErrorResponse, "description": "Invalid, corrupted, or unreadable PDF"},
        413: {"model": ErrorResponse, "description": "PDF exceeds size limit"},
        422: {"model": ErrorResponse, "description": "Invalid difficulty, num_questions, or job_description"},
        429: {"model": ErrorResponse, "description": "Groq LLM rate limit exceeded"},
        502: {"model": ErrorResponse, "description": "LLM provider error"},
        504: {"model": ErrorResponse, "description": "LLM request timeout"},
    },
)
async def start_interview(
    resume: UploadFile = File(..., description="Candidate CV as a PDF file (max 5 MB)"),
    job_description: str = Form(..., description="Target role job description (min 20 chars)"),
    difficulty: str = Form(..., description="Starting difficulty: Easy, Medium, or Hard"),
    num_questions: int = Form(..., description="Total number of questions: 5, 10, or 15"),
    pipeline: InterviewPipeline = Depends(get_interview_pipeline),
) -> StartInterviewResponse:
    pdf_bytes = await resume.read()
    filename = resume.filename or "resume.pdf"

    session = await run_in_threadpool(
        pipeline.start_interview_from_bytes,
        pdf_bytes=pdf_bytes,
        filename=filename,
        job_description=job_description,
        difficulty=difficulty,
        num_questions=num_questions,
    )

    assert session.current_question is not None
    return StartInterviewResponse(
        interview_id=session.interview_id,
        status=session.status,
        total_questions=session.config.num_questions,
        completed_questions=session.completed_questions,
        current_question=session.current_question.to_public(),
    )


@router.post(
    "/answer",
    response_model=SubmitAnswerResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit candidate answer and get next adaptive question",
    description=(
        "Evaluates the candidate's answer, updates topic proficiency and knowledge gaps, "
        "runs the adaptive interview controller, and returns either the next dynamically generated "
        "question or completion confirmation with report availability."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "Interview session not found"},
        409: {"model": ErrorResponse, "description": "Duplicate answer or interview already completed"},
        410: {"model": ErrorResponse, "description": "Interview session expired"},
        422: {"model": ErrorResponse, "description": "Invalid question_id or malformed payload"},
        429: {"model": ErrorResponse, "description": "Groq LLM rate limit exceeded"},
        502: {"model": ErrorResponse, "description": "LLM provider error"},
        504: {"model": ErrorResponse, "description": "LLM request timeout"},
    },
)
async def submit_answer(
    payload: SubmitAnswerRequest,
    pipeline: InterviewPipeline = Depends(get_interview_pipeline),
) -> SubmitAnswerResponse:
    session, evaluation = await run_in_threadpool(
        pipeline.process_answer,
        interview_id=payload.interview_id,
        question_id=payload.question_id,
        answer=payload.answer,
        input_mode=payload.input_mode,
        transcript_metadata=payload.transcript_metadata,
    )

    is_completed = session.status == InterviewStatus.COMPLETED
    return SubmitAnswerResponse(
        interview_id=session.interview_id,
        status=session.status,
        completed_questions=session.completed_questions,
        total_questions=session.config.num_questions,
        evaluation=evaluation.to_public_summary(),
        next_question=None if is_completed or session.current_question is None else session.current_question.to_public(),
        message="Interview completed." if is_completed else None,
        report_available=is_completed and session.final_report is not None,
    )


@router.get(
    "/{interview_id}/status",
    response_model=InterviewStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get interview progress and active question",
    responses={
        404: {"model": ErrorResponse, "description": "Interview session not found"},
        410: {"model": ErrorResponse, "description": "Interview session expired"},
    },
)
async def get_interview_status(
    interview_id: str,
    pipeline: InterviewPipeline = Depends(get_interview_pipeline),
) -> InterviewStatusResponse:
    session = await run_in_threadpool(pipeline.get_status, interview_id)
    total = session.config.num_questions
    completed = session.completed_questions
    progress = round((completed / total) * 100.0, 1) if total > 0 else 0.0

    return InterviewStatusResponse(
        interview_id=session.interview_id,
        status=session.status,
        current_question=session.current_question.to_public() if session.current_question else None,
        completed_questions=completed,
        total_questions=total,
        progress_percentage=progress,
        covered_topics=list(session.covered_topics),
        current_difficulty=session.current_difficulty,
        report_available=session.status == InterviewStatus.COMPLETED and session.final_report is not None,
    )


@router.get(
    "/{interview_id}/report",
    response_model=FinalReport,
    status_code=status.HTTP_200_OK,
    summary="Get final interview evaluation report",
    description=(
        "Returns the complete final evaluation report including Overall, Knowledge, Delivery, and "
        "Job Readiness scores, topic proficiency, knowledge gaps, individual question evaluations, "
        "and a personalized learning roadmap."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "Interview session not found"},
        409: {"model": ErrorResponse, "description": "Interview not completed yet; report unavailable"},
        410: {"model": ErrorResponse, "description": "Interview session expired"},
    },
)
async def get_interview_report(
    interview_id: str,
    pipeline: InterviewPipeline = Depends(get_interview_pipeline),
) -> FinalReport:
    return await run_in_threadpool(pipeline.get_report, interview_id)

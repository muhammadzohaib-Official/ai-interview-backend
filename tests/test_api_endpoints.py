"""End-to-end FastAPI endpoint tests: contracts, state persistence, validation, errors, rate limits."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from api.dependencies import get_interview_pipeline, get_session_repository
from api.main import create_app
from core.exceptions import LLMRateLimitError, LLMTimeoutError
from pipeline.interview_pipeline import InterviewPipeline
from schemas.evaluation import EvaluationLLMOutput
from schemas.question import GeneratedQuestionLLM
from storage.memory_repo import InMemorySessionRepository
from tests.conftest import SAMPLE_JD, FakeStructuredLLM, make_sample_pdf_bytes


def _create_test_client(fake_llm: FakeStructuredLLM | None = None):
    repo = InMemorySessionRepository()
    llm = fake_llm or FakeStructuredLLM()
    pipeline = InterviewPipeline(repository=repo, llm=llm)

    app = create_app()
    app.dependency_overrides[get_session_repository] = lambda: repo
    app.dependency_overrides[get_interview_pipeline] = lambda: pipeline
    return TestClient(app), repo, llm


def test_health_endpoint():
    client, _, _ = _create_test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["llm_provider"] == "groq"
    assert body["storage_backend"] == "in_memory"


def test_full_api_interview_lifecycle_and_voice_mode():
    client, _, _ = _create_test_client()

    # 1. Start interview (5 questions)
    start_resp = client.post(
        "/api/interview/start",
        files={"resume": ("resume.pdf", make_sample_pdf_bytes(), "application/pdf")},
        data={
            "job_description": SAMPLE_JD,
            "difficulty": "medium",  # case-insensitive normalization check
            "num_questions": "5",
        },
    )
    assert start_resp.status_code == 201
    start_data = start_resp.json()
    interview_id = start_data["interview_id"]
    assert start_data["status"] == "in_progress"
    assert start_data["total_questions"] == 5
    assert start_data["current_question"]["question_id"] == "q1"
    assert start_data["current_question"]["difficulty"] == "Medium"
    # Internal expected_concepts must NOT leak to candidate
    assert "expected_concepts" not in start_data["current_question"]

    # 2. Report requested early -> 409 REPORT_NOT_READY
    early_report = client.get(f"/api/interview/{interview_id}/report")
    assert early_report.status_code == 409
    assert early_report.json()["error"]["code"] == "REPORT_NOT_READY"

    # 3. Submit Q1 answer (text mode)
    ans1 = client.post(
        "/api/interview/answer",
        json={
            "interview_id": interview_id,
            "question_id": "q1",
            "answer": "Lists are mutable dynamic arrays while tuples are immutable and hashable.",
        },
    )
    assert ans1.status_code == 200
    ans1_data = ans1.json()
    assert ans1_data["status"] == "in_progress"
    assert ans1_data["completed_questions"] == 1
    assert ans1_data["report_available"] is False
    assert ans1_data["next_question"]["question_id"] == "q2"

    # 4. Duplicate Q1 submission -> 409 DUPLICATE_ANSWER
    dup = client.post(
        "/api/interview/answer",
        json={
            "interview_id": interview_id,
            "question_id": "q1",
            "answer": "Duplicate attempt",
        },
    )
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "DUPLICATE_ANSWER"

    # 5. Wrong question ID -> 422 INVALID_QUESTION_ID
    wrong_q = client.post(
        "/api/interview/answer",
        json={
            "interview_id": interview_id,
            "question_id": "q99",
            "answer": "Wrong question ID",
        },
    )
    assert wrong_q.status_code == 422
    assert wrong_q.json()["error"]["code"] == "INVALID_QUESTION_ID"

    # 6. Check status mid-interview
    status_resp = client.get(f"/api/interview/{interview_id}/status")
    assert status_resp.status_code == 200
    status_data = status_resp.json()
    assert status_data["completed_questions"] == 1
    assert status_data["progress_percentage"] == 20.0
    assert status_data["current_question"]["question_id"] == "q2"

    # Submit Q2..Q4 answers (text mode)
    for q_num in (2, 3, 4):
        mid_ans = client.post(
            "/api/interview/answer",
            json={
                "interview_id": interview_id,
                "question_id": f"q{q_num}",
                "answer": f"Detailed technical answer for question {q_num}.",
            },
        )
        assert mid_ans.status_code == 200
        assert mid_ans.json()["status"] == "in_progress"

    # 7. Submit Q5 answer (voice STT mode) -> completes interview
    ans5 = client.post(
        "/api/interview/answer",
        json={
            "interview_id": interview_id,
            "question_id": "q5",
            "answer": "Supervised learning maps labeled inputs to outputs by minimizing a loss function.",
            "input_mode": "voice",
            "transcript_metadata": {"duration_seconds": 14.2},
        },
    )
    assert ans5.status_code == 200
    ans5_data = ans5.json()
    assert ans5_data["status"] == "completed"
    assert ans5_data["next_question"] is None
    assert ans5_data["report_available"] is True
    assert ans5_data["message"] == "Interview completed."

    # 8. Submitting after completion -> 409 INTERVIEW_ALREADY_COMPLETED
    after_done = client.post(
        "/api/interview/answer",
        json={
            "interview_id": interview_id,
            "question_id": "q5",
            "answer": "Too late",
        },
    )
    assert after_done.status_code == 409
    assert after_done.json()["error"]["code"] == "INTERVIEW_ALREADY_COMPLETED"

    # 9. Retrieve final report -> 200 with all 4 scores and zero confidence scores
    report_resp = client.get(f"/api/interview/{interview_id}/report")
    assert report_resp.status_code == 200
    report = report_resp.json()
    assert "overall_score" in report["scores"]
    assert "knowledge_score" in report["scores"]
    assert "delivery_score" in report["scores"]
    assert "job_readiness_score" in report["scores"]
    assert "confidence" not in report_resp.text.lower()
    assert len(report["question_evaluations"]) == 5


def test_empty_answer_short_circuits_without_llm_call():
    client, _, llm = _create_test_client()
    start = client.post(
        "/api/interview/start",
        files={"resume": ("resume.pdf", make_sample_pdf_bytes(), "application/pdf")},
        data={"job_description": SAMPLE_JD, "difficulty": "Easy", "num_questions": "5"},
    ).json()

    resp = client.post(
        "/api/interview/answer",
        json={"interview_id": start["interview_id"], "question_id": "q1", "answer": "   "},
    )
    assert resp.status_code == 200
    assert resp.json()["evaluation"]["score"] == 0
    assert resp.json()["evaluation"]["correctness"] == "No Answer"
    assert llm.call_counts.get("EvaluationLLMOutput", 0) == 0


def test_invalid_pdf_and_validation_errors():
    client, _, _ = _create_test_client()

    # Invalid PDF -> 400
    bad_pdf = client.post(
        "/api/interview/start",
        files={"resume": ("bad.pdf", b"not a pdf", "application/pdf")},
        data={"job_description": SAMPLE_JD, "difficulty": "Medium", "num_questions": "5"},
    )
    assert bad_pdf.status_code == 400
    assert bad_pdf.json()["error"]["code"] == "INVALID_PDF"

    # Unsupported question count -> 422
    bad_count = client.post(
        "/api/interview/start",
        files={"resume": ("resume.pdf", make_sample_pdf_bytes(), "application/pdf")},
        data={"job_description": SAMPLE_JD, "difficulty": "Medium", "num_questions": "7"},
    )
    assert bad_count.status_code == 422
    assert bad_count.json()["error"]["code"] == "VALIDATION_ERROR"

    # Missing interview ID -> 404
    missing = client.get("/api/interview/int_doesnotexist/status")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "INTERVIEW_NOT_FOUND"


def test_expired_session_returns_410():
    client, repo, _ = _create_test_client()
    start = client.post(
        "/api/interview/start",
        files={"resume": ("resume.pdf", make_sample_pdf_bytes(), "application/pdf")},
        data={"job_description": SAMPLE_JD, "difficulty": "Easy", "num_questions": "5"},
    ).json()
    interview_id = start["interview_id"]

    # Force expiration in repository
    session = repo.get(interview_id)
    assert session is not None
    session.expires_at = datetime.now(timezone.utc) - timedelta(seconds=10)
    repo.save(session)

    expired = client.get(f"/api/interview/{interview_id}/status")
    assert expired.status_code == 410
    assert expired.json()["error"]["code"] == "SESSION_EXPIRED"


def test_groq_rate_limit_and_timeout_error_mapping():
    rate_llm = FakeStructuredLLM(
        error_on_schema={GeneratedQuestionLLM: LLMRateLimitError("Rate limit hit")}
    )
    client_rl, _, _ = _create_test_client(rate_llm)
    resp_rl = client_rl.post(
        "/api/interview/start",
        files={"resume": ("resume.pdf", make_sample_pdf_bytes(), "application/pdf")},
        data={"job_description": SAMPLE_JD, "difficulty": "Easy", "num_questions": "5"},
    )
    assert resp_rl.status_code == 429
    assert resp_rl.json()["error"]["code"] == "LLM_RATE_LIMIT"
    assert resp_rl.headers.get("retry-after") == "5"

    timeout_llm = FakeStructuredLLM(
        error_on_schema={EvaluationLLMOutput: LLMTimeoutError("Groq timeout")}
    )
    client_to, _, _ = _create_test_client(timeout_llm)
    start = client_to.post(
        "/api/interview/start",
        files={"resume": ("resume.pdf", make_sample_pdf_bytes(), "application/pdf")},
        data={"job_description": SAMPLE_JD, "difficulty": "Easy", "num_questions": "5"},
    ).json()
    resp_to = client_to.post(
        "/api/interview/answer",
        json={"interview_id": start["interview_id"], "question_id": "q1", "answer": "Valid attempt."},
    )
    assert resp_to.status_code == 504
    assert resp_to.json()["error"]["code"] == "LLM_TIMEOUT"


def test_no_langgraph_imported_anywhere_in_project():
    root = Path(__file__).resolve().parent.parent
    source_dirs = ["ai", "api", "core", "pipeline", "schemas", "storage", "utils"]
    for directory in source_dirs:
        for py_file in (root / directory).rglob("*.py"):
            content = py_file.read_text(encoding="utf-8").lower()
            assert "import langgraph" not in content, f"Forbidden langgraph import in {py_file}"
            assert "from langgraph" not in content, f"Forbidden langgraph import in {py_file}"

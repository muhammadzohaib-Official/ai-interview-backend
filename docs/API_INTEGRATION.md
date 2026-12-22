# AI Adaptive Interview Backend — API Integration & Railway Deployment Guide

This document explains how to deploy the FastAPI AI backend on **Railway** and how the existing **React frontend** consumes every endpoint.

> **Service Scope:** This is an independent stateless-HTTP / stateful-session AI backend service. It does **not** implement user registration, login, JWT authentication, a frontend, or an application database. The frontend handles UI and application database persistence by consuming these JSON endpoints.

---

## 1. Base URL & Interactive Swagger Docs

Configure the deployed Railway URL in your frontend environment variables (never hardcode it in source files):

```env
# React (Vite)
VITE_AI_API_URL=https://<your-railway-service>.up.railway.app

# React (Create React App)
REACT_APP_AI_API_URL=https://<your-railway-service>.up.railway.app
```

Once deployed, interactive OpenAPI/Swagger documentation is available at:
- **Swagger UI:** `${API_BASE_URL}/docs`
- **ReDoc:** `${API_BASE_URL}/redoc`
- **OpenAPI JSON:** `${API_BASE_URL}/openapi.json`

---

## 2. Endpoints Overview

| Method | Path | Content-Type | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | — | Railway health probe & diagnostics |
| `POST` | `/api/interview/start` | `multipart/form-data` | Upload PDF CV + config, get `interview_id` & Question 1 |
| `POST` | `/api/interview/answer` | `application/json` | Submit answer, get evaluation + adaptive next question (or completion) |
| `GET` | `/api/interview/{interview_id}/status` | — | Get active question, progress percentage, and covered topics |
| `GET` | `/api/interview/{interview_id}/report` | — | Get final 4-score evaluation report & personalized learning roadmap |

---

## 3. React Integration Examples

### 3.1 Start Interview (`POST /api/interview/start`)

```javascript
export async function startInterview({ resumeFile, jobDescription, difficulty, numQuestions }) {
  const formData = new FormData();
  formData.append("resume", resumeFile); // File object from <input type="file" accept=".pdf" />
  formData.append("job_description", jobDescription);
  formData.append("difficulty", difficulty); // "Easy" | "Medium" | "Hard"
  formData.append("num_questions", String(numQuestions)); // 5 | 10 | 15

  const res = await fetch(`${API_BASE_URL}/api/interview/start`, {
    method: "POST",
    body: formData, // Do NOT manually set Content-Type; browser sets multipart boundary
  });

  const data = await res.json();
  if (!res.ok) throw data.error;
  return data;
}
```

**Success Response (`201 Created`):**
```json
{
  "interview_id": "int_8f3a9c2d1b4e",
  "status": "in_progress",
  "total_questions": 5,
  "completed_questions": 0,
  "current_question": {
    "question_id": "q1",
    "question_number": 1,
    "topic": "Python",
    "difficulty": "Medium",
    "question_type": "conceptual",
    "question": "Explain the difference between a list and a tuple in Python."
  }
}
```

---

### 3.2 Submit Candidate Answer (`POST /api/interview/answer`)

```javascript
export async function submitAnswer({ interviewId, questionId, answer, inputMode = "text" }) {
  const res = await fetch(`${API_BASE_URL}/api/interview/answer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      interview_id: interviewId,
      question_id: questionId,
      answer,
      input_mode: inputMode, // "text" | "voice"
    }),
  });

  const data = await res.json();
  if (!res.ok) throw data.error;
  return data;
}
```

**Response While Continuing (`200 OK`):**
```json
{
  "interview_id": "int_8f3a9c2d1b4e",
  "status": "in_progress",
  "completed_questions": 1,
  "total_questions": 5,
  "evaluation": {
    "question_id": "q1",
    "score": 9,
    "correctness": "Correct",
    "strengths": ["Accurately distinguished mutability"],
    "weaknesses": [],
    "feedback": "Clear and accurate explanation."
  },
  "next_question": {
    "question_id": "q2",
    "question_number": 2,
    "topic": "Machine Learning",
    "difficulty": "Hard",
    "question_type": "practical",
    "question": "..."
  },
  "message": null,
  "report_available": false
}
```

**Response When Completed (`200 OK`):**
```json
{
  "interview_id": "int_8f3a9c2d1b4e",
  "status": "completed",
  "completed_questions": 5,
  "total_questions": 5,
  "evaluation": {
    "question_id": "q5",
    "score": 7,
    "correctness": "Partially Correct",
    "strengths": ["..."],
    "weaknesses": ["..."],
    "feedback": "..."
  },
  "next_question": null,
  "message": "Interview completed.",
  "report_available": true
}
```

---

### 3.3 Check Interview Status (`GET /api/interview/{interview_id}/status`)

```javascript
export async function getInterviewStatus(interviewId) {
  const res = await fetch(`${API_BASE_URL}/api/interview/${interviewId}/status`);
  const data = await res.json();
  if (!res.ok) throw data.error;
  return data;
}
```

---

### 3.4 Fetch Final Interview Report (`GET /api/interview/{interview_id}/report`)

Call this once `submitAnswer` returns `status === "completed"` and `report_available === true`. You can persist the returned JSON directly into your friend's application database.

```javascript
export async function getFinalReport(interviewId) {
  const res = await fetch(`${API_BASE_URL}/api/interview/${interviewId}/report`);
  const data = await res.json();
  if (!res.ok) throw data.error;
  return data;
}
```

**Report Fields Included:**
- `scores`: `overall_score`, `knowledge_score`, `delivery_score`, `job_readiness_score` (all `0–100`), plus `weights` (`0.40 / 0.25 / 0.35` by default).
- `topic_proficiency`: Per-topic `proficiency` (`Beginner` / `Intermediate` / `Advanced`), `questions_answered`, `average_score`.
- `strengths` & `weaknesses`: Grounded strictly in interview performance.
- `knowledge_gaps`: Open topic-wise missing concepts.
- `question_evaluations`: Full question-by-question breakdown.
- `learning_roadmap`: Prioritized study recommendations targeting observed weaknesses.
- `overall_assessment`: Balanced hiring/readiness summary.

---

## 4. Unified Error Handling

Every error response returns:
```json
{
  "error": {
    "code": "ERROR_CODE",
    "message": "Human-readable description",
    "details": {}
  }
}
```

| HTTP Status | `error.code` | Recommended Frontend Action |
| :---: | :--- | :--- |
| `400` | `INVALID_PDF` | Prompt user to upload a valid text-based PDF resume |
| `404` | `INTERVIEW_NOT_FOUND` | Session missing (or service restarted); start a new interview |
| `409` | `DUPLICATE_ANSWER` | Ignore duplicate click / refresh current question via `/status` |
| `409` | `INTERVIEW_ALREADY_COMPLETED` | Redirect user directly to `/report` |
| `409` | `REPORT_NOT_READY` | Continue answering remaining questions |
| `410` | `SESSION_EXPIRED` | Inform user the session timed out and start a new interview |
| `413` | `FILE_TOO_LARGE` | Prompt user to upload a PDF under 5 MB |
| `422` | `VALIDATION_ERROR` / `INVALID_QUESTION_ID` | Check field values or sync `question_id` with `/status` |
| `429` | `LLM_RATE_LIMIT` | Show "AI busy" banner and retry after `Retry-After` seconds (default 5s) |
| `502` / `504` | `LLM_PROVIDER_ERROR` / `LLM_TIMEOUT` | Offer a one-click "Retry" button (state is preserved until evaluation succeeds) |

---

## 5. Future Voice Integration (TTS + STT)

No API changes are needed to add voice interviews on the frontend:
1. Receive `current_question.question` (or `next_question.question`) and speak it via Browser TTS (Web Speech API / ElevenLabs / etc.).
2. Record the candidate's spoken response and transcribe via STT.
3. POST the transcript to `/api/interview/answer` with `"input_mode": "voice"` and optional `"transcript_metadata": { "duration_seconds": ... }`.

---

## 6. Deploying to Railway

1. Push this repository to GitHub (ensure `.env` is **not** committed).
2. In **Railway**, create a new project -> **Deploy from GitHub repo**.
3. Railway automatically reads `railway.json` (start command: `uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`, health check: `/health`).
4. Set the following **Environment Variables** in Railway:
   - `GROQ_API_KEY` = *(your Groq API key)*
   - `GROQ_MODEL` = `openai/gpt-oss-20b` *(or your preferred Groq model)*
   - `CORS_ORIGINS` = `https://<your-frontend-domain>,http://localhost:5173`
   - `ENVIRONMENT` = `production`
   - `LOG_LEVEL` = `INFO`
   - Optional overrides: `SESSION_TTL_SECONDS`, `WEIGHT_KNOWLEDGE`, `WEIGHT_DELIVERY`, `WEIGHT_JOB_READINESS`
5. Verify deployment by visiting `https://<your-railway-service>.up.railway.app/health` and `/docs`.

### Important Note on Session Persistence (`InMemorySessionRepository` vs Redis)

The initial deployment uses `InMemorySessionRepository` (`storage/memory_repo.py`) with `--workers 1`:
- **Limitation:** Active in-memory interview sessions are cleared when the Railway container restarts or redeploys, and state cannot be shared across multiple horizontal replicas/workers.
- **Upgrade Path:** All session reads/writes go through the abstract `SessionRepository` interface (`storage/base.py`). To scale to multiple workers or persist sessions across restarts, implement `RedisSessionRepository(SessionRepository)` backed by Railway's managed Redis add-on and wire it in `api/dependencies.py` — **zero changes** are needed in `ai/`, `pipeline/`, or `api/routes/`.

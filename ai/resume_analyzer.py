"""Resume Analyzer: extracts structured candidate profile from CV text via LangChain + Groq."""

from typing import Any, Optional

from langchain_core.prompts import ChatPromptTemplate

from ai.llm import invoke_structured
from core.exceptions import ValidationDomainError
from core.logging import get_logger
from schemas.resume import ResumeAnalysis

logger = get_logger(__name__)

_RESUME_ANALYZER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert technical recruiter and engineering interviewer.

Analyze the candidate's resume text carefully and return a structured profile.

STRICT RULES:
1. Extract ONLY facts explicitly supported by the resume text. Never invent experience, projects, or skills.
2. Remember that skills listed on a resume are CLAIMED skills, not verified proficiency.
3. Separate broader technical skills/domains (e.g., Python, Machine Learning, SQL, System Design)
   into `technical_skills`, and concrete frameworks/libraries/tools (e.g., TensorFlow, PyTorch,
   FastAPI, LangChain, Docker) into `technologies`.
4. Extract each concrete project with its `name`, factual `description`, and `technologies` used.
5. If a section (such as work experience or education) is missing, state "Not provided".
6. Estimate `experience_level` strictly from CV evidence (e.g., "Student/Fresher", "Junior", "Mid-level", "Senior").
7. Identify `strengths` and `weaknesses` (gaps or missing evidence) strictly from the resume text.""",
        ),
        (
            "human",
            "Analyze the following candidate resume:\n\n{resume_text}",
        ),
    ]
)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    cleaned = []
    for item in items:
        val = item.strip()
        if not val:
            continue
        key = val.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(val)
    return cleaned


def analyze_resume(resume_text: str, *, llm: Optional[Any] = None) -> ResumeAnalysis:
    """Analyze extracted CV text and return a structured ResumeAnalysis model."""
    if not resume_text or not resume_text.strip():
        raise ValidationDomainError("Resume text cannot be empty.")

    logger.info("Running resume analysis (%d chars)", len(resume_text))
    result = invoke_structured(
        _RESUME_ANALYZER_PROMPT,
        ResumeAnalysis,
        {"resume_text": resume_text.strip()},
        operation="resume_analysis",
        temperature=0.1,
        llm=llm,
    )

    result.technical_skills = _dedupe_preserve_order(result.technical_skills)
    result.technologies = _dedupe_preserve_order(result.technologies)
    result.strengths = _dedupe_preserve_order(result.strengths)
    result.weaknesses = _dedupe_preserve_order(result.weaknesses)

    logger.info(
        "Resume analyzed: candidate='%s', skills=%d, technologies=%d, projects=%d",
        result.candidate_name,
        len(result.technical_skills),
        len(result.technologies),
        len(result.projects),
    )
    return result

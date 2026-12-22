"""Shared pytest fixtures and LangChain-compatible fake structured LLM for deterministic testing."""

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Type

from langchain_core.runnables import RunnableLambda
import pymupdf
from pydantic import BaseModel

from schemas.common import CorrectnessLevel
from schemas.evaluation import EvaluationLLMOutput
from schemas.plan import InterviewPlan, TopicPlan
from schemas.question import GeneratedQuestionLLM
from schemas.report import FinalReportSynthesisLLM, LearningRoadmapItem
from schemas.resume import ProjectItem, ResumeAnalysis

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_PDF = ROOT_DIR / "fresher1.pdf"

SAMPLE_JD = """
We are hiring a Junior AI Engineer.
Required Skills:
- Python
- Machine Learning
- Deep Learning
- SQL
- LangChain / Generative AI
"""


def make_sample_pdf_bytes(text: str = "Jane Doe\nSkills: Python, Machine Learning, Deep Learning, SQL, LangChain") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def default_resume_analysis(with_projects: bool = True) -> ResumeAnalysis:
    projects = (
        [
            ProjectItem(
                name="RAG Document Assistant",
                description="Built a retrieval-augmented QA assistant with LangChain, FastAPI, and vector search.",
                technologies=["Python", "LangChain", "FastAPI", "FAISS"],
            ),
            ProjectItem(
                name="House Price Predictor",
                description="Trained gradient boosted and linear regression models with scikit-learn.",
                technologies=["Python", "Machine Learning", "scikit-learn"],
            ),
        ]
        if with_projects
        else []
    )
    return ResumeAnalysis(
        candidate_name="Alex Candidate",
        summary="AI engineering graduate with Python, ML, and LangChain project work.",
        technical_skills=["Python", "Machine Learning", "Deep Learning", "SQL"],
        technologies=["LangChain", "FastAPI", "TensorFlow", "scikit-learn"],
        experience="6-month AI Engineering Intern",
        experience_level="Junior",
        education="B.S. in Computer Science",
        projects=projects,
        strengths=["Hands-on Python and ML projects"],
        weaknesses=["Limited large-scale production deployment experience"],
    )


def default_interview_plan() -> InterviewPlan:
    return InterviewPlan(
        role_summary="Junior AI Engineer responsible for Python backend and ML/DL systems.",
        target_topics=[
            TopicPlan(
                topic="Python",
                priority="High",
                is_job_critical=True,
                key_concepts=["Data Structures", "Generators", "Error Handling", "Concurrency"],
                rationale="Core implementation language for the role.",
            ),
            TopicPlan(
                topic="Machine Learning",
                priority="High",
                is_job_critical=True,
                key_concepts=["Supervised Learning", "Overfitting", "Regularization", "Cross Validation"],
                rationale="Job-critical ML modeling competency.",
            ),
            TopicPlan(
                topic="Deep Learning",
                priority="High",
                is_job_critical=True,
                key_concepts=["Neural Networks", "Activation Functions", "Backpropagation"],
                rationale="Required for modern AI engineering work.",
            ),
            TopicPlan(
                topic="LangChain",
                priority="Medium",
                is_job_critical=False,
                key_concepts=["Prompt Templates", "Structured Output", "RAG Pipelines"],
                rationale="Claimed on CV and relevant to Generative AI requirement.",
            ),
        ],
        job_critical_skills=["Python", "Machine Learning", "Deep Learning"],
        candidate_project_areas=["RAG Document Assistant", "House Price Predictor"],
        important_concepts=["Overfitting", "Cross Validation", "Backpropagation", "RAG retrieval quality"],
        strategy_notes="Verify Python and ML depth, probe project architecture, and assess DL foundations.",
    )


class FakeStructuredLLM:
    """Drop-in mock for ChatGroq supporting `prompt | llm.with_structured_output(Schema)`."""

    def __init__(
        self,
        *,
        resume_data: Optional[ResumeAnalysis] = None,
        interview_plan: Optional[InterviewPlan] = None,
        eval_handler: Optional[Callable[[str], EvaluationLLMOutput]] = None,
        question_handler: Optional[Callable[[str, int], GeneratedQuestionLLM]] = None,
        report_handler: Optional[Callable[[str], FinalReportSynthesisLLM]] = None,
        error_on_schema: Optional[Dict[Type[BaseModel], Exception]] = None,
    ) -> None:
        self.resume_data = resume_data or default_resume_analysis()
        self.interview_plan = interview_plan or default_interview_plan()
        self.eval_handler = eval_handler
        self.question_handler = question_handler
        self.report_handler = report_handler
        self.error_on_schema = error_on_schema or {}
        self.call_counts: Dict[str, int] = {}
        self._question_counter = 0

    def with_structured_output(self, schema: Type[BaseModel]):
        def _invoke(prompt_value: Any) -> BaseModel:
            name = schema.__name__
            self.call_counts[name] = self.call_counts.get(name, 0) + 1
            prompt_text = prompt_value.to_string() if hasattr(prompt_value, "to_string") else str(prompt_value)

            if schema in self.error_on_schema:
                raise self.error_on_schema[schema]

            if schema is ResumeAnalysis:
                return self.resume_data.model_copy(deep=True)

            if schema is InterviewPlan:
                return self.interview_plan.model_copy(deep=True)

            if schema is GeneratedQuestionLLM:
                self._question_counter += 1
                if self.question_handler:
                    return self.question_handler(prompt_text, self._question_counter)
                return GeneratedQuestionLLM(
                    question=f"Unique adaptive technical question #{self._question_counter} exploring architecture and concepts?",
                    expected_concepts=["Core Concept A", "Trade-offs", "Practical Application"],
                    focus_area=f"Focus Area {self._question_counter}",
                )

            if schema is EvaluationLLMOutput:
                if self.eval_handler:
                    return self.eval_handler(prompt_text)
                return EvaluationLLMOutput(
                    score=8,
                    delivery_score=8,
                    correctness=CorrectnessLevel.CORRECT,
                    strengths=["Accurate explanation"],
                    weaknesses=[],
                    demonstrated_concepts=["Core Concept A"],
                    missing_concepts=[],
                    feedback="Solid technical explanation.",
                )

            if schema is FinalReportSynthesisLLM:
                if self.report_handler:
                    return self.report_handler(prompt_text)
                return FinalReportSynthesisLLM(
                    strengths=["Demonstrated clear foundational reasoning on assessed topics."],
                    weaknesses=["Some deeper concepts require additional hands-on practice."],
                    learning_roadmap=[
                        LearningRoadmapItem(
                            priority="High",
                            topic="Machine Learning",
                            focus_areas=["Regularization", "Cross Validation"],
                            recommended_actions=["Build a cross-validated regression pipeline and inspect bias/variance."],
                        )
                    ],
                    overall_assessment="Balanced technical performance with clear next steps for production readiness.",
                )

            raise AssertionError(f"Unexpected structured schema requested: {schema}")

        return RunnableLambda(_invoke)

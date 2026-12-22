"""Interactive CLI demo runner for testing the adaptive AI interview pipeline locally."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.interview_pipeline import InterviewPipeline
from schemas.common import InterviewStatus
from storage.memory_repo import InMemorySessionRepository


def main() -> None:
    pdf_path = ROOT_DIR / "fresher1.pdf"
    job_description = """
    We are looking for a Junior AI Engineer.

    Required Skills:
    - Python
    - Machine Learning
    - Deep Learning
    - TensorFlow
    - Basic understanding of LLMs and Generative AI.
    """

    print("\n========== ADAPTIVE INTERVIEW CONFIGURATION ==========")
    difficulty_options = {"1": "Easy", "2": "Medium", "3": "Hard"}
    print("\nSelect Interview Difficulty:\n1. Easy\n2. Medium\n3. Hard")
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        if choice in difficulty_options:
            difficulty = difficulty_options[choice]
            break
        print("Invalid choice! Please select 1, 2, or 3.")

    question_options = {"1": 5, "2": 10, "3": 15}
    print("\nSelect Number of Questions:\n1. 5 Questions\n2. 10 Questions\n3. 15 Questions")
    while True:
        choice = input("\nEnter your choice (1-3): ").strip()
        if choice in question_options:
            num_questions = question_options[choice]
            break
        print("Invalid choice! Please select 1, 2, or 3.")

    repo = InMemorySessionRepository()
    pipeline = InterviewPipeline(repository=repo)

    print("\nStarting adaptive interview (analyzing CV & planning strategy)...")
    session = pipeline.start_interview_from_path(
        pdf_path=pdf_path,
        job_description=job_description,
        difficulty=difficulty,
        num_questions=num_questions,
    )

    print(f"\nInterview ID: {session.interview_id}")
    print(f"Candidate: {session.resume_data.candidate_name}")
    print(f"Planned Topics: {[t.topic for t in session.interview_plan.target_topics]}")

    while session.status == InterviewStatus.IN_PROGRESS and session.current_question is not None:
        q = session.current_question
        print(
            f"\n--- Question {q.question_number}/{session.config.num_questions} "
            f"[{q.topic} | {q.difficulty.value} | {q.question_type.value}] ---"
        )
        print(q.question)
        answer = input("\nYour Answer: ")

        session, evaluation = pipeline.process_answer(
            interview_id=session.interview_id,
            question_id=q.question_id,
            answer=answer,
        )
        print(
            f"\nEvaluation: {evaluation.score}/10 ({evaluation.correctness.value}) | "
            f"Feedback: {evaluation.feedback}"
        )

    report = pipeline.get_report(session.interview_id)
    print("\n========== FINAL INTERVIEW REPORT ==========")
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

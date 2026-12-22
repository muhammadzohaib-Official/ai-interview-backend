"""Adaptive Interview Controller: dynamically determines next topic, difficulty, and question type."""

from typing import List, Optional, Tuple

from ai.knowledge_gap_detector import get_next_uninvestigated_gap
from core.logging import get_logger
from schemas.adaptive import AdaptiveDecision
from schemas.common import (
    AdaptiveAction,
    CorrectnessLevel,
    Difficulty,
    DifficultyAdjustment,
    ProficiencyLevel,
    QuestionType,
)
from schemas.plan import InterviewPlan, TopicPlan
from schemas.resume import ProjectItem, ResumeAnalysis
from schemas.session import InterviewSession

logger = get_logger(__name__)


def decide_initial_question(
    interview_plan: InterviewPlan,
    resume_data: ResumeAnalysis,
    difficulty: Difficulty,
    num_questions: int,
) -> AdaptiveDecision:
    """Choose the opening question directive based on the interview plan and configuration."""
    first_topic = (
        interview_plan.target_topics[0].topic
        if interview_plan.target_topics
        else (resume_data.technical_skills[0] if resume_data.technical_skills else "Technical Fundamentals")
    )
    question_type = (
        QuestionType.PRACTICAL if difficulty == Difficulty.HARD and num_questions >= 5 else QuestionType.CONCEPTUAL
    )
    return AdaptiveDecision(
        action=AdaptiveAction.CONTINUE_TOPIC,
        next_topic=first_topic,
        next_difficulty=difficulty,
        difficulty_adjustment=DifficultyAdjustment.MAINTAIN,
        question_type=question_type,
        reasoning=f"Opening interview on highest-priority planned topic '{first_topic}' at {difficulty.value} difficulty.",
    )


def _compute_difficulty_adjustment(
    session: InterviewSession,
) -> Tuple[Difficulty, DifficultyAdjustment, str]:
    """Adjust difficulty deterministically based on recent performance without random oscillation."""
    current = session.current_difficulty
    last_eval = session.history[-1].evaluation
    prev_eval = session.history[-2].evaluation if len(session.history) >= 2 else None

    # Strong performance: step up on clear mastery (9-10) or two consecutive strong answers (>= 8)
    if last_eval.score >= 9 or (last_eval.score >= 8 and prev_eval is not None and prev_eval.score >= 8):
        next_diff = current.step_up()
        if next_diff != current:
            return (
                next_diff,
                DifficultyAdjustment.INCREASE,
                f"Strong performance ({last_eval.score}/10) warrants increasing difficulty to {next_diff.value}.",
            )
        return (
            current,
            DifficultyAdjustment.MAINTAIN,
            f"Strong performance ({last_eval.score}/10) at maximum difficulty ({current.value}).",
        )

    # Weak or irrelevant performance: step down to check fundamentals
    if last_eval.score <= 4 or last_eval.correctness in (
        CorrectnessLevel.INCORRECT,
        CorrectnessLevel.IRRELEVANT,
        CorrectnessLevel.NO_ANSWER,
    ):
        next_diff = current.step_down()
        if next_diff != current:
            return (
                next_diff,
                DifficultyAdjustment.DECREASE,
                f"Weak/irrelevant answer ({last_eval.score}/10, {last_eval.correctness.value}) warrants lowering difficulty to {next_diff.value}.",
            )
        return (
            current,
            DifficultyAdjustment.MAINTAIN,
            f"Weak answer ({last_eval.score}/10); maintaining foundational Easy difficulty.",
        )

    return (
        current,
        DifficultyAdjustment.MAINTAIN,
        f"Moderate performance ({last_eval.score}/10); maintaining {current.value} difficulty.",
    )


def _count_consecutive_on_topic(session: InterviewSession, topic: str) -> int:
    count = 0
    target = topic.lower()
    for turn in reversed(session.history):
        if turn.question.topic.lower() == target:
            count += 1
        else:
            break
    return count


def _select_project_for_interview(
    resume_data: ResumeAnalysis,
    plan_topics: List[TopicPlan],
    covered_topics: List[str],
) -> Optional[Tuple[ProjectItem, str]]:
    """Select the most relevant CV project and associate it with a planned topic."""
    if not resume_data.projects:
        return None

    covered_lower = {t.lower() for t in covered_topics}
    best_pair: Optional[Tuple[int, ProjectItem, str]] = None

    for project in resume_data.projects:
        proj_text = f"{project.name} {project.description} {' '.join(project.technologies)}".lower()
        for tp in plan_topics:
            topic_words = [w for w in tp.topic.lower().split() if len(w) > 1]
            matches = sum(1 for w in topic_words if w in proj_text)
            if matches > 0:
                score = matches * 10
                if tp.topic.lower() not in covered_lower:
                    score += 5
                if tp.is_job_critical:
                    score += 3
                if best_pair is None or score > best_pair[0]:
                    best_pair = (score, project, tp.topic)

    if best_pair is not None:
        return best_pair[1], best_pair[2]

    fallback_topic = plan_topics[0].topic if plan_topics else "Project Experience"
    return resume_data.projects[0], fallback_topic


def _pick_next_topic_to_explore(session: InterviewSession, current_topic: str) -> str:
    """Pick the highest-priority uncovered topic, or the least-assessed/weakest planned topic."""
    covered_lower = {t.lower() for t in session.covered_topics}
    uncovered = [tp for tp in session.interview_plan.target_topics if tp.topic.lower() not in covered_lower]
    if uncovered:
        # Prioritize job-critical uncovered topics first
        uncovered_sorted = sorted(
            uncovered,
            key=lambda tp: (not tp.is_job_critical, {"High": 0, "Medium": 1, "Low": 2}.get(tp.priority, 1)),
        )
        return uncovered_sorted[0].topic

    # All planned topics covered: revisit another topic that has open gaps or fewest questions answered
    candidates = [
        tp.topic
        for tp in session.interview_plan.target_topics
        if tp.topic.lower() != current_topic.lower()
    ]
    if not candidates:
        return current_topic

    def _revisit_priority(topic_name: str) -> Tuple[int, int, float]:
        has_gap = 0 if get_next_uninvestigated_gap(session.knowledge_gaps, topic_name) else 1
        prof = session.topic_proficiency.get(topic_name)
        q_count = prof.questions_answered if prof else 0
        avg = prof.average_score if prof else 0.0
        return (has_gap, q_count, avg)

    candidates.sort(key=_revisit_priority)
    return candidates[0]


def decide_next_step(session: InterviewSession) -> AdaptiveDecision:
    """Determine the optimal next adaptive interviewing move based on full session state."""
    if session.remaining_questions <= 0:
        return AdaptiveDecision(
            action=AdaptiveAction.FINISH,
            next_topic="",
            next_difficulty=session.current_difficulty,
            difficulty_adjustment=DifficultyAdjustment.MAINTAIN,
            question_type=QuestionType.CONCEPTUAL,
            reasoning="Configured question limit reached; proceeding to final evaluation.",
        )

    last_turn = session.history[-1]
    last_q = last_turn.question
    last_eval = last_turn.evaluation
    current_topic = last_q.topic

    next_difficulty, diff_adj, diff_reason = _compute_difficulty_adjustment(session)

    num_q = session.config.num_questions
    max_consecutive = 1 if num_q <= 2 else (2 if num_q <= 5 else 3)
    consecutive_on_topic = _count_consecutive_on_topic(session, current_topic)

    covered_lower = {t.lower() for t in session.covered_topics}
    uncovered_topics = [
        tp for tp in session.interview_plan.target_topics if tp.topic.lower() not in covered_lower
    ]
    uncovered_critical = [tp for tp in uncovered_topics if tp.is_job_critical]
    must_cover_critical_now = (
        len(uncovered_critical) > 0 and session.remaining_questions <= len(uncovered_critical)
    )

    asked_project_q = any(t.question.question_type == QuestionType.PROJECT_BASED for t in session.history)
    asked_practical_q = any(
        t.question.question_type
        in (QuestionType.PRACTICAL, QuestionType.SCENARIO_BASED, QuestionType.PROBLEM_SOLVING)
        for t in session.history
    )
    uninvestigated_gap = get_next_uninvestigated_gap(session.knowledge_gaps, current_topic)

    # Priority 1: Handle incomplete/mid answers (5-7) with a targeted follow-up or practical probe on the missing concept
    if (
        not must_cover_critical_now
        and consecutive_on_topic < max_consecutive
        and 5 <= last_eval.score <= 7
        and uninvestigated_gap is not None
    ):
        q_type = (
            QuestionType.PRACTICAL
            if last_q.question_type == QuestionType.CONCEPTUAL and not asked_practical_q
            else QuestionType.FOLLOW_UP
        )
        return AdaptiveDecision(
            action=AdaptiveAction.FOLLOW_UP if q_type == QuestionType.FOLLOW_UP else AdaptiveAction.PRACTICAL_SCENARIO,
            next_topic=current_topic,
            next_difficulty=next_difficulty,
            difficulty_adjustment=diff_adj,
            question_type=q_type,
            target_gap=uninvestigated_gap,
            reasoning=(
                f"Candidate gave an incomplete answer on '{current_topic}' ({last_eval.score}/10). "
                f"Investigating missing concept '{uninvestigated_gap}' via {q_type.value}. {diff_reason}"
            ),
        )

    # Priority 2: Handle weak/incorrect/irrelevant answer (<= 4) on a topic with an open gap
    # Probe once at lower/foundational difficulty unless consecutive cap reached or critical coverage urgent
    if (
        not must_cover_critical_now
        and consecutive_on_topic < max_consecutive
        and last_eval.score <= 4
        and uninvestigated_gap is not None
        and last_eval.correctness != CorrectnessLevel.IRRELEVANT
    ):
        return AdaptiveDecision(
            action=AdaptiveAction.INVESTIGATE_GAP,
            next_topic=current_topic,
            next_difficulty=next_difficulty,
            difficulty_adjustment=diff_adj,
            question_type=QuestionType.CONCEPTUAL,
            target_gap=uninvestigated_gap,
            reasoning=(
                f"Candidate struggled on '{current_topic}' ({last_eval.score}/10). "
                f"Probing foundational concept '{uninvestigated_gap}' at {next_difficulty.value}. {diff_reason}"
            ),
        )

    # Priority 3: If candidate understood theory well (>= 7) on a conceptual Q, test practical application
    if (
        not must_cover_critical_now
        and not asked_practical_q
        and last_q.question_type == QuestionType.CONCEPTUAL
        and last_eval.score >= 7
        and session.completed_questions >= 1
    ):
        # Either stay on current topic if room, or apply practically on next uncovered topic
        if consecutive_on_topic < max_consecutive and num_q >= 5 and len(uncovered_critical) < session.remaining_questions:
            target_topic = current_topic
            action = AdaptiveAction.PRACTICAL_SCENARIO
        else:
            target_topic = _pick_next_topic_to_explore(session, current_topic)
            action = AdaptiveAction.PRACTICAL_SCENARIO
        return AdaptiveDecision(
            action=action,
            next_topic=target_topic,
            next_difficulty=next_difficulty,
            difficulty_adjustment=diff_adj,
            question_type=QuestionType.SCENARIO_BASED if next_difficulty == Difficulty.HARD else QuestionType.PRACTICAL,
            reasoning=(
                f"Candidate demonstrated theoretical grasp ({last_eval.score}/10); "
                f"verifying applied practical skills on '{target_topic}'. {diff_reason}"
            ),
        )

    # Priority 4: Schedule a CV project-based deep dive when projects exist and none has been asked yet
    should_ask_project = (
        not asked_project_q
        and bool(session.resume_data.projects)
        and (
            (num_q >= 5 and session.completed_questions >= 2 and not must_cover_critical_now)
            or (num_q >= 5 and session.remaining_questions == 1 and not uncovered_critical)
        )
    )
    if should_ask_project:
        selection = _select_project_for_interview(
            session.resume_data,
            session.interview_plan.target_topics,
            session.covered_topics,
        )
        if selection is not None:
            project, proj_topic = selection
            return AdaptiveDecision(
                action=AdaptiveAction.PROJECT_DEEP_DIVE,
                next_topic=proj_topic,
                next_difficulty=next_difficulty,
                difficulty_adjustment=diff_adj,
                question_type=QuestionType.PROJECT_BASED,
                target_project=project.name,
                reasoning=(
                    f"Exploring candidate's real-world experience via CV project '{project.name}' "
                    f"(mapped to topic '{proj_topic}'). {diff_reason}"
                ),
            )

    # Priority 5: Switch to next uncovered / priority topic to guarantee broad job-relevant coverage
    next_topic = _pick_next_topic_to_explore(session, current_topic)
    next_gap = get_next_uninvestigated_gap(session.knowledge_gaps, next_topic)

    if next_topic.lower() != current_topic.lower():
        if next_gap:
            q_type = QuestionType.FOLLOW_UP
            action = AdaptiveAction.INVESTIGATE_GAP
        elif not asked_practical_q and session.remaining_questions <= 2 and last_eval.score >= 5:
            q_type = QuestionType.PRACTICAL
            action = AdaptiveAction.PRACTICAL_SCENARIO
        elif next_difficulty == Difficulty.HARD and last_eval.score >= 8:
            q_type = QuestionType.PROBLEM_SOLVING
            action = AdaptiveAction.SWITCH_TOPIC
        else:
            q_type = QuestionType.CONCEPTUAL
            action = AdaptiveAction.SWITCH_TOPIC

        return AdaptiveDecision(
            action=action,
            next_topic=next_topic,
            next_difficulty=next_difficulty,
            difficulty_adjustment=diff_adj,
            question_type=q_type,
            target_gap=next_gap,
            reasoning=(
                f"Rotating to topic '{next_topic}' to ensure balanced job-relevant coverage. {diff_reason}"
            ),
        )

    # Priority 6: Continue current topic with varied angle (problem solving or practical)
    prof = session.topic_proficiency.get(current_topic)
    q_type = (
        QuestionType.PROBLEM_SOLVING
        if (prof and prof.proficiency in (ProficiencyLevel.INTERMEDIATE, ProficiencyLevel.ADVANCED))
        else QuestionType.PRACTICAL
    )
    return AdaptiveDecision(
        action=AdaptiveAction.CONTINUE_TOPIC,
        next_topic=current_topic,
        next_difficulty=next_difficulty,
        difficulty_adjustment=diff_adj,
        question_type=q_type,
        target_gap=next_gap,
        reasoning=f"Deepening assessment on '{current_topic}' with a {q_type.value} question. {diff_reason}",
    )

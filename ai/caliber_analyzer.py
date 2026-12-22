"""Caliber Analyzer: evidence-based topic proficiency tracking with anti-inflation rules."""

from typing import Dict

from core.logging import get_logger
from schemas.adaptive import TopicProficiency
from schemas.common import Difficulty, ProficiencyLevel
from schemas.evaluation import AnswerEvaluation
from schemas.plan import InterviewPlan

logger = get_logger(__name__)

_DIFFICULTY_WEIGHT = {
    Difficulty.EASY: 0.85,
    Difficulty.MEDIUM: 1.00,
    Difficulty.HARD: 1.15,
}


def initialize_proficiency(interview_plan: InterviewPlan) -> Dict[str, TopicProficiency]:
    """Initialize every planned topic at Unknown (CV claims are never treated as verified)."""
    return {
        topic_plan.topic: TopicProficiency(
            proficiency=ProficiencyLevel.UNKNOWN,
            questions_answered=0,
            average_score=0.0,
        )
        for topic_plan in interview_plan.target_topics
    }


def _classify_proficiency(
    scores: list[int],
    difficulties: list[Difficulty],
) -> ProficiencyLevel:
    """Classify topic proficiency from accumulated score and difficulty evidence.

    Never promotes a candidate to Advanced based on a single good answer or Easy-only questions.
    """
    count = len(scores)
    if count == 0:
        return ProficiencyLevel.UNKNOWN

    avg_score = sum(scores) / count
    weights = [_DIFFICULTY_WEIGHT[d] for d in difficulties]
    weighted_avg = sum(s * w for s, w in zip(scores, weights)) / sum(weights)

    if avg_score < 5.0:
        return ProficiencyLevel.BEGINNER

    has_strong_med_or_hard = any(
        s >= 8 and d in (Difficulty.MEDIUM, Difficulty.HARD)
        for s, d in zip(scores, difficulties)
    )
    only_easy = all(d == Difficulty.EASY for d in difficulties)

    # Require multiple pieces of evidence AND Medium/Hard validation for Advanced
    if count >= 2 and avg_score >= 8.0 and weighted_avg >= 8.0 and has_strong_med_or_hard:
        return ProficiencyLevel.ADVANCED

    # A single borderline Easy answer stays Beginner until stronger evidence arrives
    if count == 1 and only_easy and scores[0] < 7:
        return ProficiencyLevel.BEGINNER

    return ProficiencyLevel.INTERMEDIATE


def _find_topic_key(proficiency_map: Dict[str, TopicProficiency], topic: str) -> str:
    target = topic.strip().lower()
    for existing in proficiency_map:
        if existing.lower() == target:
            return existing
    return topic.strip()


def update_proficiency(
    proficiency_map: Dict[str, TopicProficiency],
    evaluation: AnswerEvaluation,
) -> Dict[str, TopicProficiency]:
    """Update topic-wise proficiency after evaluating a candidate answer."""
    topic_key = _find_topic_key(proficiency_map, evaluation.topic)
    record = proficiency_map.get(topic_key) or TopicProficiency()

    record.scores.append(evaluation.score)
    record.difficulties_attempted.append(evaluation.difficulty)
    record.questions_answered = len(record.scores)
    record.average_score = round(sum(record.scores) / record.questions_answered, 2)

    existing_concepts = {c.lower() for c in record.demonstrated_concepts}
    for concept in evaluation.demonstrated_concepts:
        clean = concept.strip()
        if clean and clean.lower() not in existing_concepts:
            existing_concepts.add(clean.lower())
            record.demonstrated_concepts.append(clean)

    previous_level = record.proficiency
    record.proficiency = _classify_proficiency(record.scores, record.difficulties_attempted)
    proficiency_map[topic_key] = record

    logger.info(
        "Caliber updated for '%s': %s -> %s (n=%d, avg=%.2f)",
        topic_key,
        previous_level.value,
        record.proficiency.value,
        record.questions_answered,
        record.average_score,
    )
    return proficiency_map

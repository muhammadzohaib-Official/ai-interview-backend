"""Knowledge Gap Detector: tracks, investigates, and resolves missing technical concepts."""

import re
from typing import Dict, List, Optional

from core.logging import get_logger
from schemas.adaptive import KnowledgeGapRecord, PublicKnowledgeGap
from schemas.common import CorrectnessLevel
from schemas.evaluation import AnswerEvaluation
from schemas.question import InternalQuestion

logger = get_logger(__name__)


def _canonical(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _concepts_match(a: str, b: str) -> bool:
    ca, cb = _canonical(a), _canonical(b)
    if not ca or not cb:
        return False
    if ca == cb or ca in cb or cb in ca:
        return True
    ta, tb = set(ca.split()), set(cb.split())
    if not ta or not tb:
        return False
    overlap = len(ta & tb) / min(len(ta), len(tb))
    return overlap >= 0.7


def _find_topic_key(gaps_map: Dict[str, KnowledgeGapRecord], topic: str) -> str:
    target = topic.strip().lower()
    for existing in gaps_map:
        if existing.lower() == target:
            return existing
    return topic.strip()


def update_knowledge_gaps(
    gaps_map: Dict[str, KnowledgeGapRecord],
    evaluation: AnswerEvaluation,
    question: InternalQuestion,
) -> Dict[str, KnowledgeGapRecord]:
    """Update open, investigated, and resolved knowledge gaps based on the latest evaluation."""
    topic_key = _find_topic_key(gaps_map, evaluation.topic)
    record = gaps_map.get(topic_key) or KnowledgeGapRecord(topic=topic_key)

    # 1. If this question investigated a specific prior gap, record the investigation outcome
    if question.target_gap:
        if not any(_concepts_match(question.target_gap, g) for g in record.investigated_gaps):
            record.investigated_gaps.append(question.target_gap)

        gap_demonstrated = any(
            _concepts_match(question.target_gap, dc) for dc in evaluation.demonstrated_concepts
        )
        if evaluation.score >= 7 or gap_demonstrated:
            record.knowledge_gaps = [
                g for g in record.knowledge_gaps if not _concepts_match(g, question.target_gap)
            ]
            if not any(_concepts_match(question.target_gap, r) for r in record.resolved_gaps):
                record.resolved_gaps.append(question.target_gap)

    # 2. Resolve any previously open gaps clearly demonstrated in this answer
    if evaluation.score >= 7 and evaluation.demonstrated_concepts:
        remaining = []
        for gap in record.knowledge_gaps:
            if any(_concepts_match(gap, dc) for dc in evaluation.demonstrated_concepts):
                if not any(_concepts_match(gap, r) for r in record.resolved_gaps):
                    record.resolved_gaps.append(gap)
            else:
                remaining.append(gap)
        record.knowledge_gaps = remaining

    # 3. Register newly observed missing concepts (avoid turning 9-10 perfect answers into false gaps)
    new_missing = list(evaluation.missing_concepts)
    if evaluation.score <= 4 and not new_missing:
        if question.focus_area:
            new_missing.append(question.focus_area)
        elif question.expected_concepts:
            new_missing.extend(question.expected_concepts[:2])

    should_record_gaps = (
        evaluation.score <= 8
        or evaluation.correctness != CorrectnessLevel.CORRECT
    )
    if should_record_gaps:
        for concept in new_missing:
            clean = concept.strip()
            if not clean:
                continue
            already_open = any(_concepts_match(clean, g) for g in record.knowledge_gaps)
            already_resolved = any(_concepts_match(clean, r) for r in record.resolved_gaps)
            if not already_open and not already_resolved:
                record.knowledge_gaps.append(clean)

    gaps_map[topic_key] = record
    logger.info(
        "Knowledge gaps for '%s': open=%d, investigated=%d, resolved=%d",
        topic_key,
        len(record.knowledge_gaps),
        len(record.investigated_gaps),
        len(record.resolved_gaps),
    )
    return gaps_map


def get_next_uninvestigated_gap(
    gaps_map: Dict[str, KnowledgeGapRecord],
    topic: str,
) -> Optional[str]:
    """Return the first open gap for a topic that has not yet been directly investigated."""
    topic_key = _find_topic_key(gaps_map, topic)
    record = gaps_map.get(topic_key)
    if not record or not record.knowledge_gaps:
        return None
    for gap in record.knowledge_gaps:
        if not any(_concepts_match(gap, inv) for inv in record.investigated_gaps):
            return gap
    return None


def get_all_open_gaps(gaps_map: Dict[str, KnowledgeGapRecord]) -> List[PublicKnowledgeGap]:
    """Return all topics that still have open knowledge gaps."""
    return [
        record.to_public()
        for record in gaps_map.values()
        if record.knowledge_gaps
    ]

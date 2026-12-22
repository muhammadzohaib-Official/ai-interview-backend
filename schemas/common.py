"""Shared enumerations and constants across AI engine and FastAPI layer."""

from enum import Enum
from typing import Tuple

ALLOWED_QUESTION_COUNTS: Tuple[int, ...] = (5, 10, 15)


class Difficulty(str, Enum):
    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"

    @classmethod
    def normalize(cls, value: str) -> "Difficulty":
        if isinstance(value, cls):
            return value
        cleaned = str(value).strip().lower()
        mapping = {
            "easy": cls.EASY,
            "medium": cls.MEDIUM,
            "hard": cls.HARD,
        }
        if cleaned not in mapping:
            raise ValueError(f"Unsupported difficulty '{value}'. Choose Easy, Medium, or Hard.")
        return mapping[cleaned]

    def step_up(self) -> "Difficulty":
        if self == Difficulty.EASY:
            return Difficulty.MEDIUM
        if self == Difficulty.MEDIUM:
            return Difficulty.HARD
        return Difficulty.HARD

    def step_down(self) -> "Difficulty":
        if self == Difficulty.HARD:
            return Difficulty.MEDIUM
        if self == Difficulty.MEDIUM:
            return Difficulty.EASY
        return Difficulty.EASY


class QuestionType(str, Enum):
    CONCEPTUAL = "conceptual"
    PRACTICAL = "practical"
    PROJECT_BASED = "project_based"
    SCENARIO_BASED = "scenario_based"
    PROBLEM_SOLVING = "problem_solving"
    FOLLOW_UP = "follow_up"


class ProficiencyLevel(str, Enum):
    UNKNOWN = "Unknown"
    BEGINNER = "Beginner"
    INTERMEDIATE = "Intermediate"
    ADVANCED = "Advanced"


class CorrectnessLevel(str, Enum):
    CORRECT = "Correct"
    PARTIALLY_CORRECT = "Partially Correct"
    INCORRECT = "Incorrect"
    IRRELEVANT = "Irrelevant"
    NO_ANSWER = "No Answer"


class InterviewStatus(str, Enum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class InputMode(str, Enum):
    TEXT = "text"
    VOICE = "voice"


class AdaptiveAction(str, Enum):
    CONTINUE_TOPIC = "continue_topic"
    SWITCH_TOPIC = "switch_topic"
    INVESTIGATE_GAP = "investigate_gap"
    FOLLOW_UP = "follow_up"
    PROJECT_DEEP_DIVE = "project_deep_dive"
    PRACTICAL_SCENARIO = "practical_scenario"
    FINISH = "finish"


class DifficultyAdjustment(str, Enum):
    INCREASE = "increase"
    DECREASE = "decrease"
    MAINTAIN = "maintain"

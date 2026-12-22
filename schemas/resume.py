"""Resume analysis schemas (claimed candidate profile, not verified proficiency)."""

from typing import List

from pydantic import BaseModel, Field


class ProjectItem(BaseModel):
    """A concrete project mentioned in the candidate's CV."""

    name: str = Field(description="Project title or concise name")
    description: str = Field(description="Brief factual summary of what the candidate built or did")
    technologies: List[str] = Field(
        default_factory=list,
        description="Technologies, frameworks, or tools explicitly mentioned for this project",
    )


class ResumeAnalysis(BaseModel):
    """Structured extraction of a candidate's CV. Skills listed here are claimed, not verified."""

    candidate_name: str = Field(
        default="Not provided",
        description="Candidate's full name, or 'Not provided' if absent",
    )
    summary: str = Field(
        default="",
        description="Concise 2-3 sentence factual summary of the candidate's background",
    )
    technical_skills: List[str] = Field(
        default_factory=list,
        description="Claimed technical skills and domains (e.g., Python, Machine Learning, SQL)",
    )
    technologies: List[str] = Field(
        default_factory=list,
        description="Specific frameworks, libraries, platforms, and tools (e.g., TensorFlow, FastAPI, Docker)",
    )
    experience: str = Field(
        default="Not provided",
        description="Factual summary of work experience or internships; 'Not provided' if none",
    )
    experience_level: str = Field(
        default="Entry-level",
        description="Estimated seniority strictly from CV evidence (e.g., Student/Fresher, Junior, Mid-level, Senior)",
    )
    education: str = Field(
        default="Not provided",
        description="Candidate's educational background; 'Not provided' if absent",
    )
    projects: List[ProjectItem] = Field(
        default_factory=list,
        description="Structured list of projects explicitly mentioned in the CV",
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="Observable strengths supported by CV evidence (projects, skills, education)",
    )
    weaknesses: List[str] = Field(
        default_factory=list,
        description="Potential gaps or missing evidence in the CV relative to technical roles",
    )

from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field


class AnalyzeResponse(BaseModel):
    score: float
    similarity: float
    matched_skills: List[str]
    missing_skills: List[str]
    jd_top_keywords: List[str]
    keyword_matches: List[str]
    suggestions: List[str]
    summary: str
    improvement_plan: List[str]
    features: Dict[str, float]
    meta: Dict[str, Any]


class TrainRequest(BaseModel):
    resume_text: str | None = Field(default=None, min_length=20)
    jd_text: str | None = Field(default=None, min_length=20)
    features: Dict[str, float] | None = None
    observed_score: float | None = Field(default=None, ge=0, le=100)
    target_score: float = Field(ge=0, le=100)


class TrainResponse(BaseModel):
    ok: bool
    trained_samples: int
    model: Dict[str, Any]
    message: str


class TrainingExportResponse(BaseModel):
    ok: bool
    bundle: Dict[str, Any]
    message: str


class TrainingImportRequest(BaseModel):
    bundle: Dict[str, Any]
    mode: Literal["append", "replace"] = "append"


class TrainingImportResponse(BaseModel):
    ok: bool
    imported_examples: int
    trained_samples: int
    model: Dict[str, Any]
    message: str


from pydantic import BaseModel
from typing import List, Dict, Any

class AnalyzeResponse(BaseModel):
    score: float
    similarity: float
    matched_skills: List[str]
    missing_skills: List[str]
    jd_top_keywords: List[str]
    suggestions: List[str]
    meta: Dict[str, Any]

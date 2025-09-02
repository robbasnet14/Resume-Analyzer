from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from .parsers import extract_text_from_upload
from .nlp import analyze_resume_vs_jd

app = FastAPI(title="AI-Powered Resume Analyzer")

# allow frontend to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AnalyzeResponse(BaseModel):
    score: float
    similarity: float
    matched_skills: list[str]
    missing_skills: list[str]
    jd_top_keywords: list[str]
    suggestions: list[str]
    meta: dict

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(resume: UploadFile, jd_text: str = Form(...)):
    data = await resume.read()
    resume_text, kind = extract_text_from_upload(resume.filename, data)
    result = analyze_resume_vs_jd(resume_text, jd_text)
    result["meta"]["resume_kind"] = kind
    result["meta"]["resume_filename"] = resume.filename
    return result

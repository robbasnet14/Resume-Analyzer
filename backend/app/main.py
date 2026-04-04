from datetime import datetime, timezone

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .model_tuning import (
    append_training_example,
    count_training_examples,
    export_training_bundle,
    import_training_bundle,
    predict_score,
    retrain_score_model,
)
from .nlp import analyze_resume_vs_jd
from .parsers import extract_text_from_upload
from .schemas import (
    AnalyzeResponse,
    TrainingExportResponse,
    TrainingImportRequest,
    TrainingImportResponse,
    TrainRequest,
    TrainResponse,
)

app = FastAPI(title="AI-Powered Resume Analyzer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"ok": True, "samples": count_training_examples()}


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(resume: UploadFile, jd_text: str = Form(...)):
    data = await resume.read()
    resume_text, kind = extract_text_from_upload(resume.filename, data)
    result = analyze_resume_vs_jd(resume_text, jd_text)
    result["meta"]["resume_kind"] = kind
    result["meta"]["resume_filename"] = resume.filename
    return result


@app.post("/train-example", response_model=TrainResponse)
def train_example(payload: TrainRequest):
    if payload.features is not None:
        features = {k: float(v) for k, v in payload.features.items()}
        observed_score = (
            float(payload.observed_score)
            if payload.observed_score is not None
            else float(predict_score(features))
        )
    else:
        if not payload.resume_text or not payload.jd_text:
            raise HTTPException(
                status_code=400,
                detail="Provide either features or both resume_text and jd_text.",
            )
        analysis = analyze_resume_vs_jd(payload.resume_text, payload.jd_text)
        features = analysis["features"]
        observed_score = float(analysis["score"])

    append_training_example(
        {
            "target_score": payload.target_score,
            "features": features,
            "observed_score": observed_score,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    model = retrain_score_model()
    trained_samples = int(model.get("trained_samples", 0))

    return {
        "ok": True,
        "trained_samples": trained_samples,
        "model": model,
        "message": (
            "Training sample saved. "
            f"Model is calibrated with {trained_samples} samples."
        ),
    }


@app.get("/training/export", response_model=TrainingExportResponse)
def training_export():
    bundle = export_training_bundle()
    return {
        "ok": True,
        "bundle": bundle,
        "message": f"Exported {bundle.get('examples_count', 0)} training examples.",
    }


@app.post("/training/import", response_model=TrainingImportResponse)
def training_import(payload: TrainingImportRequest):
    try:
        result = import_training_bundle(payload.bundle, payload.mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    imported_examples = int(result.get("imported_examples", 0))
    trained_samples = int(result.get("trained_samples", 0))

    return {
        "ok": True,
        "imported_examples": imported_examples,
        "trained_samples": trained_samples,
        "model": result.get("model", {}),
        "message": (
            f"Imported {imported_examples} examples using '{payload.mode}' mode. "
            f"Model now has {trained_samples} calibrated samples."
        ),
    }

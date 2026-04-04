# Backend (FastAPI)

## Quickstart
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API base: `http://127.0.0.1:8000`
Docs: `http://127.0.0.1:8000/docs`

## Endpoints
- `GET /health`
- `POST /analyze` multipart (`resume`, `jd_text`)
- `POST /train-example` json (`resume_text`, `jd_text`, `target_score`)
- `GET /training/export`
- `POST /training/import` json (`bundle`, `mode`)

## Evaluate Calibration
From repo root:
```bash
python backend/scripts/evaluate_model.py
```

## Export / Import Bundles
```bash
python backend/scripts/training_bundle.py export --out /tmp/resume-model-bundle.json
python backend/scripts/training_bundle.py import --in /tmp/resume-model-bundle.json --mode append
```

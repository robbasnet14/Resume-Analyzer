# AI-Powered Resume Analyzer

This app now includes a stronger full-stack flow:
- Modernized UI/UX with score storytelling and better previews
- Improved NLP scoring (skills, keyword coverage, readability, experience signals)
- Explainable output (`summary`, `improvement_plan`, detailed suggestions)
- Lightweight model calibration from user-labeled training examples
- Export/import of trained artifacts
- Evaluation script to compare default vs trained score quality

## Run Backend (FastAPI)
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

API docs: `http://127.0.0.1:8000/docs`

## Run Frontend
```bash
cd frontend
python -m http.server 5500
```
Open: `http://127.0.0.1:5500`

## Main Endpoints
- `POST /analyze` (multipart form: `resume`, `jd_text`)
- `POST /train-example` (json: `resume_text`, `jd_text`, `target_score`)
- `GET /training/export` (export bundle)
- `POST /training/import` (import bundle with `mode=append|replace`)
- `GET /health`

## How “Training” Works
The model is not a large neural network; it is a lightweight score calibration model.

1. Analyze resume/JD to generate features.
2. Submit your expected score in the UI (“Teach The Model”).
3. Backend stores the labeled sample and retrains a regularized linear model.
4. Future scoring uses updated weights from saved artifacts.

Artifacts are saved in:
- `backend/app/model_artifacts/training_examples.jsonl`
- `backend/app/model_artifacts/score_model.json`

## Evaluate Model Quality
Run from repo root:
```bash
python backend/scripts/evaluate_model.py
```
Optional flags:
```bash
python backend/scripts/evaluate_model.py --data backend/app/model_artifacts/training_examples.jsonl --threshold 8
```
The script reports MAE, RMSE, and within-threshold accuracy for default vs trained models.

## Export / Import Training Data
Direct file workflow:
```bash
python backend/scripts/training_bundle.py export --out /tmp/resume-model-bundle.json
python backend/scripts/training_bundle.py import --in /tmp/resume-model-bundle.json --mode append
```

API workflow:
```bash
curl -sS http://127.0.0.1:8000/training/export > /tmp/resume-export.json
curl -sS -X POST http://127.0.0.1:8000/training/import \
  -H 'Content-Type: application/json' \
  -d @payload.json
```
Where `payload.json` is:
```json
{
  "bundle": { "version": 1, "examples": [] },
  "mode": "append"
}
```

## Notes
- If you open `index.html` directly, browser CORS behavior may block API calls.
- You can override backend base URL in browser console:
```js
window.API_BASE = "http://127.0.0.1:8000";
```


# AI-Powered Resume Analyzer — Starter Kit

This is a minimal end-to-end starter that:
- Parses a resume (PDF/DOCX/TXT)
- Takes a pasted job description
- Computes TF‑IDF cosine similarity
- Detects matched/missing skills
- Returns suggestions and keywords
- Provides a tiny static frontend

## Run the API
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open docs: http://127.0.0.1:8000/docs

## Run the Frontend
Serve the static files in `frontend/` with any dev server. Examples:
```bash
# Python 3
cd frontend
python -m http.server 5500
# then open http://127.0.0.1:5500
```

You can also open `frontend/index.html` directly, but CORS may block requests.
If needed, set `window.API_BASE` in the browser console:
```js
window.API_BASE = "http://127.0.0.1:8000"
```

## Next Steps
- Add advanced NLP (e.g., spaCy entity recognition, phrase matching).
- Expand the skills list or load from a YAML/CSV per role.
- Add account/auth and store analyses (Postgres + SQLAlchemy / Prisma).
- Add file cache (S3/GCS) and deploy the API with Docker.
- Swap the static frontend for React/Vue or keep it simple.

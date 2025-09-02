
# Backend (FastAPI)

## Quickstart
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Your API is now at: http://127.0.0.1:8000  
Try: http://127.0.0.1:8000/docs

### Endpoint
- `POST /analyze` (multipart form): fields: `resume` (file), `jd_text` (string). Returns JSON with score, similarity, matched/missing skills, top JD keywords, and suggestions.

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_SKILLS = [
    "python","java","c++","javascript","sql",
    "django","flask","react","aws","docker","kubernetes"
]

def analyze_resume_vs_jd(resume_text: str, jd_text: str):
    vectorizer = TfidfVectorizer(stop_words="english")
    X = vectorizer.fit_transform([resume_text, jd_text])
    sim = cosine_similarity(X[0:1], X[1:2])[0,0]

    resume_words = set(resume_text.lower().split())
    jd_words = set(jd_text.lower().split())

    resume_skills = [s for s in DEFAULT_SKILLS if s in resume_words]
    jd_skills = [s for s in DEFAULT_SKILLS if s in jd_words]

    matched = [s for s in jd_skills if s in resume_skills]
    missing = [s for s in jd_skills if s not in resume_skills]

    score = round((0.7*sim + 0.3*(len(matched)/max(1,len(jd_skills))))*100,2)

    return {
        "score": score,
        "similarity": round(float(sim),4),
        "matched_skills": matched,
        "missing_skills": missing,
        "jd_top_keywords": list(jd_words)[:10],
        "suggestions": [
            f"Add these missing skills: {', '.join(missing)}" if missing else "Great skill match!"
        ],
        "meta": {
            "resume_tokens": len(resume_text.split()),
            "jd_tokens": len(jd_text.split()),
        }
    }

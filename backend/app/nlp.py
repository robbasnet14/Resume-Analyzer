import re
from collections import Counter
from typing import Dict, List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .model_tuning import load_score_model, predict_score
from .utils import clean_text, simple_tokenize, unique_preserve_order

SKILL_VARIANTS = {
    "python": ["python"],
    "java": ["java"],
    "javascript": ["javascript", "js", "node.js", "nodejs"],
    "typescript": ["typescript", "ts"],
    "sql": ["sql", "postgres", "postgresql", "mysql", "sqlite"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "tensorflow": ["tensorflow"],
    "pytorch": ["pytorch", "torch"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "django": ["django"],
    "react": ["react", "reactjs"],
    "next.js": ["next.js", "nextjs"],
    "aws": ["aws", "amazon web services"],
    "gcp": ["gcp", "google cloud", "google cloud platform"],
    "azure": ["azure", "microsoft azure"],
    "docker": ["docker", "containerization"],
    "kubernetes": ["kubernetes", "k8s"],
    "git": ["git", "github", "gitlab"],
    "ci/cd": ["ci/cd", "ci cd", "continuous integration", "continuous delivery"],
    "rest api": ["rest", "rest api", "api development"],
    "nlp": ["nlp", "natural language processing"],
    "llm": ["llm", "large language model", "prompt engineering"],
    "machine learning": ["machine learning", "ml"],
    "responsible ai": ["responsible ai", "ai safety", "model governance"],
    "power electronics": ["power electronics", "magnetics", "converter design"],
    "project management": ["project management", "program management"],
    "communication": ["communication", "written communication", "verbal communication"],
}

SECTION_HINTS = [
    "experience",
    "projects",
    "skills",
    "education",
    "certifications",
    "summary",
]

REQUIREMENT_CUES = [
    "must",
    "required",
    "requirement",
    "should",
    "preferred",
    "experience",
    "ability",
    "understanding",
    "knowledge",
]



def _contains_any(text: str, candidates: List[str]) -> bool:
    for candidate in candidates:
        if candidate in text:
            return True
    return False



def _extract_skills(text: str) -> List[str]:
    hits = []
    for canonical, variants in SKILL_VARIANTS.items():
        if _contains_any(text, variants):
            hits.append(canonical)
    return hits



def _extract_keywords(text: str, top_n: int = 15) -> List[str]:
    tokens = simple_tokenize(text)
    filtered = [
        t for t in tokens
        if len(t) > 2
        and t not in ENGLISH_STOP_WORDS
        and not re.match(r"^\d+$", t)
    ]
    ranked = Counter(filtered).most_common(top_n * 2)
    return [k for k, _ in ranked][:top_n]


def _normalize_token(token: str) -> str:
    t = token.lower().strip(".-")
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 3 and t.endswith("ed"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s"):
        return t[:-1]
    return t


def _normalized_token_set(text: str) -> set[str]:
    return {_normalize_token(t) for t in simple_tokenize(text)}


def _extract_requirement_phrases(jd_text: str, top_n: int = 8) -> List[str]:
    parts = re.split(r"[\n\r;]+", jd_text)
    candidates = []
    for raw in parts:
        line = re.sub(r"\s+", " ", raw).strip(" -•\t")
        low = line.lower()
        if not line:
            continue
        if len(line) < 18 or len(line) > 140:
            continue
        if any(cue in low for cue in REQUIREMENT_CUES):
            candidates.append(line)
    return candidates[:top_n]


def _requirement_coverage(requirements: List[str], resume_tokens: set[str]) -> tuple[float, List[str]]:
    if not requirements:
        return 0.55, []

    matched = []
    for req in requirements:
        req_tokens = {_normalize_token(t) for t in simple_tokenize(req) if len(t) > 2}
        req_tokens = {t for t in req_tokens if t not in ENGLISH_STOP_WORDS}
        if not req_tokens:
            continue
        overlap = len(req_tokens & resume_tokens) / max(1, len(req_tokens))
        if overlap >= 0.35:
            matched.append(req)
    return len(matched) / max(1, len(requirements)), matched



def _readability_score(text: str) -> float:
    sentences = re.split(r"[.!?]+", text)
    sentence_lengths = [len(simple_tokenize(s)) for s in sentences if s.strip()]
    if not sentence_lengths:
        return 0.35
    avg_len = sum(sentence_lengths) / len(sentence_lengths)
    # Best score around 10-22 words per sentence.
    if 10 <= avg_len <= 22:
        return 1.0
    if 7 <= avg_len <= 28:
        return 0.72
    return 0.45



def _experience_signal(text: str) -> float:
    year_hits = len(re.findall(r"\b(19\d{2}|20\d{2})\b", text))
    metric_hits = len(re.findall(r"\b\d+\s?(%|percent|x|k|m|million|billion)\b", text))
    section_hits = sum(1 for s in SECTION_HINTS if s in text)

    raw = min(10, year_hits) * 0.05 + min(8, metric_hits) * 0.07 + min(6, section_hits) * 0.08
    return min(1.0, raw)



def _score_band(score: float) -> str:
    if score >= 80:
        return "Strong match"
    if score >= 65:
        return "Competitive"
    if score >= 45:
        return "Borderline"
    return "Needs significant improvement"



def _build_suggestions(
    missing_skills: List[str],
    keyword_coverage: float,
    readability: float,
    experience_signal: float,
    uncovered_requirements: List[str],
) -> List[str]:
    tips: List[str] = []
    if missing_skills:
        tips.append(f"Add evidence for missing core skills: {', '.join(missing_skills[:6])}.")
    if uncovered_requirements:
        tips.append(
            "Address these JD requirements explicitly: "
            + "; ".join(uncovered_requirements[:2])
            + "."
        )
    if keyword_coverage < 0.4:
        tips.append("Mirror important job-description language in your project bullets and summary.")
    if readability < 0.65:
        tips.append("Use shorter, impact-focused bullet points (action verb + metric + result).")
    if experience_signal < 0.4:
        tips.append("Include measurable impact (%, revenue, time saved, scale) for recent roles/projects.")
    if not tips:
        tips.append("Great alignment. Tailor your top 3 bullet points directly to this role before applying.")
    return tips



def analyze_resume_vs_jd(resume_text: str, jd_text: str) -> Dict:
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    X = vectorizer.fit_transform([resume_clean, jd_clean])
    tfidf_sim = float(cosine_similarity(X[0:1], X[1:2])[0, 0])

    resume_norm_tokens = _normalized_token_set(resume_clean)
    jd_norm_tokens = _normalized_token_set(jd_clean)
    overlap = len(resume_norm_tokens & jd_norm_tokens)
    union = max(1, len(resume_norm_tokens | jd_norm_tokens))
    token_jaccard = overlap / union
    sim = 0.72 * tfidf_sim + 0.28 * token_jaccard

    resume_skills = _extract_skills(resume_clean)
    jd_skills = _extract_skills(jd_clean)

    matched = [s for s in jd_skills if s in resume_skills]
    missing = [s for s in jd_skills if s not in resume_skills]
    skill_coverage = (len(matched) / max(1, len(jd_skills))) if jd_skills else 0.55

    jd_keywords = _extract_keywords(jd_clean, top_n=15)
    keyword_matches = [k for k in jd_keywords if _normalize_token(k) in resume_norm_tokens]
    keyword_coverage_raw = len(keyword_matches) / max(1, len(jd_keywords))

    requirement_phrases = _extract_requirement_phrases(jd_text, top_n=8)
    req_coverage, matched_requirements = _requirement_coverage(requirement_phrases, resume_norm_tokens)
    uncovered_requirements = [r for r in requirement_phrases if r not in matched_requirements]
    keyword_coverage = (0.7 * keyword_coverage_raw) + (0.3 * req_coverage)

    readability = _readability_score(resume_clean)
    experience_signal = _experience_signal(resume_clean)

    features = {
        "similarity": sim,
        "skill_coverage": skill_coverage,
        "keyword_coverage": keyword_coverage,
        "readability": readability,
        "experience_signal": experience_signal,
    }

    model = load_score_model()
    score = round(predict_score(features, model), 2)

    suggestions = _build_suggestions(
        missing,
        keyword_coverage,
        readability,
        experience_signal,
        uncovered_requirements,
    )

    summary = (
        f"{_score_band(score)}. Similarity is {sim:.2f} (TF-IDF {tfidf_sim:.2f}), with "
        f"{len(matched)} matched skills out of {len(jd_skills)} required skills and "
        f"{len(matched_requirements)} matched requirement statements."
    )

    improvement_plan = unique_preserve_order([
        "Prioritize missing must-have skills in your top summary and recent role bullets.",
        "Align your wording with top JD keywords and role responsibilities.",
        "Quantify impact in each experience bullet using measurable outcomes.",
    ])

    return {
        "score": score,
        "similarity": round(sim, 4),
        "matched_skills": matched,
        "missing_skills": missing,
        "jd_top_keywords": jd_keywords,
        "keyword_matches": keyword_matches,
        "suggestions": suggestions,
        "summary": summary,
        "improvement_plan": improvement_plan,
        "features": {k: round(v, 4) for k, v in features.items()},
        "meta": {
            "resume_tokens": len(simple_tokenize(resume_clean)),
            "jd_tokens": len(simple_tokenize(jd_clean)),
            "resume_excerpt": resume_text[:1600],
            "trained_samples": int(model.get("trained_samples", 0)),
            "matched_requirements": len(matched_requirements),
            "total_requirements": len(requirement_phrases),
        },
    }

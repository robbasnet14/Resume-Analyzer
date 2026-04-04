import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "model_artifacts"
TRAINING_FILE = ARTIFACT_DIR / "training_examples.jsonl"
MODEL_FILE = ARTIFACT_DIR / "score_model.json"

FEATURE_ORDER = [
    "similarity",
    "skill_coverage",
    "keyword_coverage",
    "readability",
    "experience_signal",
]

DEFAULT_MODEL = {
    "bias": 8.0,
    "weights": {
        "similarity": 55.0,
        "skill_coverage": 25.0,
        "keyword_coverage": 12.0,
        "readability": 5.0,
        "experience_signal": 3.0,
    },
    "trained_samples": 0,
}


def _default_model() -> Dict:
    return {
        "bias": float(DEFAULT_MODEL["bias"]),
        "weights": dict(DEFAULT_MODEL["weights"]),
        "trained_samples": 0,
    }


def ensure_artifact_dir() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


def load_score_model() -> Dict:
    if MODEL_FILE.exists():
        try:
            with MODEL_FILE.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if "weights" in data and "bias" in data:
                return data
        except Exception:
            pass
    return _default_model()


def save_score_model(model: Dict) -> None:
    ensure_artifact_dir()
    with MODEL_FILE.open("w", encoding="utf-8") as f:
        json.dump(model, f, indent=2)


def clamp_score(score: float) -> float:
    return float(max(0.0, min(100.0, score)))


def predict_score(features: Dict[str, float], model: Dict | None = None) -> float:
    model = model or load_score_model()
    weights = model.get("weights", {})
    bias = float(model.get("bias", 0.0))
    score = bias
    for key in FEATURE_ORDER:
        score += float(weights.get(key, 0.0)) * float(features.get(key, 0.0))
    return clamp_score(score)


def _normalize_example(example: Dict) -> Dict | None:
    if not isinstance(example, dict):
        return None

    target = example.get("target_score")
    features = example.get("features")

    if target is None or not isinstance(features, dict):
        return None

    normalized_features = {}
    for key in FEATURE_ORDER:
        normalized_features[key] = float(features.get(key, 0.0))

    normalized = {
        "target_score": float(target),
        "features": normalized_features,
        "observed_score": float(example.get("observed_score", 0.0)),
        "created_at": example.get("created_at") or datetime.now(timezone.utc).isoformat(),
    }
    return normalized


def append_training_example(example: Dict) -> int:
    normalized = _normalize_example(example)
    if normalized is None:
        raise ValueError("Invalid training example format")

    ensure_artifact_dir()
    with TRAINING_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(normalized) + "\n")
    return count_training_examples()


def save_training_examples(examples: List[Dict]) -> int:
    ensure_artifact_dir()
    with TRAINING_FILE.open("w", encoding="utf-8") as f:
        for row in examples:
            normalized = _normalize_example(row)
            if normalized is None:
                continue
            f.write(json.dumps(normalized) + "\n")
    return count_training_examples()


def load_training_examples() -> List[Dict]:
    if not TRAINING_FILE.exists():
        return []
    rows: List[Dict] = []
    with TRAINING_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                normalized = _normalize_example(raw)
                if normalized is not None:
                    rows.append(normalized)
            except json.JSONDecodeError:
                continue
    return rows


def count_training_examples() -> int:
    return len(load_training_examples())


def _fit_linear_model(rows: List[Dict]) -> Tuple[Dict, int]:
    X = []
    y = []
    feature_rows: List[Dict[str, float]] = []
    for row in rows:
        feats = row.get("features", {})
        target = row.get("target_score")
        if target is None:
            continue
        vec = [1.0]
        for key in FEATURE_ORDER:
            vec.append(float(feats.get(key, 0.0)))
        X.append(vec)
        y.append(float(target))
        feature_rows.append({k: float(feats.get(k, 0.0)) for k in FEATURE_ORDER})

    if len(X) == 0:
        model = _default_model()
        model["trained_samples"] = 0
        model["training_mode"] = "none"
        return model, 0

    # Small-data mode: calibrate only bias so "Teach Model" gives immediate value.
    if len(X) < 8:
        base = _default_model()
        residuals = []
        for feats, target in zip(feature_rows, y):
            pred = predict_score(feats, base)
            residuals.append(float(target) - float(pred))
        avg_residual = sum(residuals) / len(residuals)
        bias_shift = max(-22.0, min(22.0, 0.75 * avg_residual))
        calibrated_bias = max(-20.0, min(40.0, float(base["bias"]) + bias_shift))
        model = {
            "bias": round(calibrated_bias, 6),
            "weights": dict(base["weights"]),
            "trained_samples": len(X),
            "training_mode": "bias_only",
        }
        return model, len(X)

    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        # Graceful fallback if numpy is unavailable.
        base = _default_model()
        residuals = []
        for feats, target in zip(feature_rows, y):
            pred = predict_score(feats, base)
            residuals.append(float(target) - float(pred))
        avg_residual = sum(residuals) / len(residuals)
        bias_shift = max(-22.0, min(22.0, 0.75 * avg_residual))
        model = {
            "bias": round(max(-20.0, min(40.0, float(base["bias"]) + bias_shift)), 6),
            "weights": dict(base["weights"]),
            "trained_samples": len(X),
            "training_mode": "bias_only_no_numpy",
        }
        return model, len(X)

    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    reg = 0.12
    ident = np.eye(X_arr.shape[1])
    ident[0, 0] = 0.0
    beta = np.linalg.inv(X_arr.T @ X_arr + reg * ident) @ X_arr.T @ y_arr

    trained = {
        "bias": round(float(beta[0]), 6),
        "weights": {
            key: round(float(val), 6)
            for key, val in zip(FEATURE_ORDER, beta[1:])
        },
        "trained_samples": len(X),
        "training_mode": "full_linear",
    }
    return trained, len(X)


def retrain_score_model() -> Dict:
    rows = load_training_examples()
    trained, _ = _fit_linear_model(rows)
    save_score_model(trained)
    return trained


def export_training_bundle() -> Dict:
    examples = load_training_examples()
    return {
        "version": 1,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "examples_count": len(examples),
        "model": load_score_model(),
        "examples": examples,
    }


def import_training_bundle(bundle: Dict, mode: str = "append") -> Dict:
    if mode not in {"append", "replace"}:
        raise ValueError("mode must be one of: append, replace")

    incoming = bundle.get("examples", [])
    if not isinstance(incoming, list):
        raise ValueError("Bundle must include an 'examples' list")

    normalized_incoming = []
    for row in incoming:
        normalized = _normalize_example(row)
        if normalized is not None:
            normalized_incoming.append(normalized)

    if mode == "replace":
        save_training_examples(normalized_incoming)
    else:
        existing = load_training_examples()
        save_training_examples(existing + normalized_incoming)

    model = retrain_score_model()
    return {
        "imported_examples": len(normalized_incoming),
        "trained_samples": int(model.get("trained_samples", 0)),
        "model": model,
    }

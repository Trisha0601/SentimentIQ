"""Load the trained pipeline artifacts and predict sentiment."""
from pathlib import Path
import joblib
from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"
VECTORIZER_PATH = ROOT / "models" / "tfidf_vectorizer.joblib"

def load_artifacts():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError("Model files not found. Run: python train.py")
    return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)

def predict_review(review, model=None, vectorizer=None):
    if model is None or vectorizer is None:
        model, vectorizer = load_artifacts()
    cleaned = clean_text(review)
    if not cleaned:
        return {"sentiment": "neutral", "confidence": 0.0, "probabilities": {}}
    features = vectorizer.transform([cleaned])
    sentiment = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    probability_map = {
        str(label): round(float(prob), 4)
        for label, prob in zip(model.classes_, probabilities)
    }
    return {
        "sentiment": str(sentiment),
        "confidence": round(float(max(probabilities)), 4),
        "probabilities": probability_map,
    }

"""Train and evaluate a three-class sentiment classifier."""
from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "customer_reviews.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

def main():
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    required = {"review", "sentiment"}
    if not required.issubset(df.columns):
        raise ValueError("Dataset must contain 'review' and 'sentiment' columns.")
    df = df.dropna(subset=["review", "sentiment"]).copy()
    df["cleaned_review"] = df["review"].astype(str).apply(clean_text)
    df = df[df["cleaned_review"].str.strip() != ""]
    X_train, X_test, y_train, y_test = train_test_split(
        df["cleaned_review"], df["sentiment"],
        test_size=0.2, random_state=42, stratify=df["sentiment"]
    )
    vectorizer = TfidfVectorizer(max_features=4000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)
    predictions = model.predict(X_test_vec)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision_weighted": round(float(precision_score(y_test, predictions, average="weighted", zero_division=0)), 4),
        "recall_weighted": round(float(recall_score(y_test, predictions, average="weighted", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 4),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test))
    }
    joblib.dump(model, MODEL_DIR / "sentiment_model.joblib")
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")
    with open(OUTPUT_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax, cmap="Blues")
    ax.set_title("Sentiment Model - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("Training complete.")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Weighted F1: {metrics['f1_weighted']:.4f}")
    print(f"Saved model files in: {MODEL_DIR}")
    print(f"Saved evaluation files in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()

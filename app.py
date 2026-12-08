"""Streamlit dashboard for customer review sentiment analysis."""
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.prediction import load_artifacts, predict_review
from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "customer_reviews.csv"
OUTPUT_DIR = ROOT / "outputs"

st.set_page_config(page_title="ReviewLens | Sentiment Analysis", page_icon="💬", layout="wide")
st.title("💬 SentimentIQ")
st.caption("Customer Review Sentiment Analysis | NLP • NLTK • Machine Learning")

@st.cache_resource
def get_model():
    return load_artifacts()

try:
    model, vectorizer = get_model()
    model_ready = True
except FileNotFoundError:
    model_ready = False
    st.warning("The model has not been trained yet. Run `python train.py` in your terminal, then refresh this page.")

if "history" not in st.session_state:
    st.session_state.history = []

tab1, tab2, tab3 = st.tabs(["🔎 Analyse a review", "📁 Batch CSV", "📊 Model performance"])

with tab1:
    st.subheader("Enter a customer review")
    sample = "The product quality is excellent and delivery was very fast. I am happy with my purchase."
    review = st.text_area("Review text", value=sample, height=130)
    if st.button("Analyse sentiment", type="primary", disabled=not model_ready):
        if not review.strip():
            st.info("Please enter a review first.")
        else:
            result = predict_review(review, model, vectorizer)
            st.session_state.history.append({"Review": review, "Sentiment": result["sentiment"], "Confidence": result["confidence"]})
            col1, col2 = st.columns(2)
            col1.metric("Predicted sentiment", result["sentiment"].upper())
            col2.metric("Model confidence", f"{result['confidence']:.1%}")
            st.write("Class probabilities")
            st.bar_chart(pd.Series(result["probabilities"], name="Probability"))
            with st.expander("See preprocessed text"):
                st.write(clean_text(review))
    if st.session_state.history:
        st.subheader("Recent predictions")
        st.dataframe(pd.DataFrame(st.session_state.history).tail(10), use_container_width=True)

with tab2:
    st.subheader("Analyse multiple reviews")
    st.write("Upload a CSV file containing a column named `review`.")
    uploaded = st.file_uploader("Choose CSV", type=["csv"])
    if uploaded is not None and model_ready:
        batch = pd.read_csv(uploaded)
        if "review" not in batch.columns:
            st.error("The uploaded file must contain a 'review' column.")
        else:
            if st.button("Predict uploaded reviews"):
                results = [predict_review(str(text), model, vectorizer) for text in batch["review"].fillna("")]
                batch["predicted_sentiment"] = [r["sentiment"] for r in results]
                batch["confidence"] = [r["confidence"] for r in results]
                st.dataframe(batch, use_container_width=True)
                st.download_button(
                    "Download predictions",
                    batch.to_csv(index=False).encode("utf-8"),
                    file_name="sentiment_predictions.csv",
                    mime="text/csv"
                )

with tab3:
    st.subheader("Model evaluation")
    metrics_file = OUTPUT_DIR / "model_metrics.json"
    matrix_file = OUTPUT_DIR / "confusion_matrix.png"
    if metrics_file.exists():
        import json
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        a, b, c, d = st.columns(4)
        a.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        b.metric("Precision", f"{metrics['precision_weighted']:.3f}")
        c.metric("Recall", f"{metrics['recall_weighted']:.3f}")
        d.metric("Weighted F1", f"{metrics['f1_weighted']:.3f}")
        st.caption(f"Training rows: {metrics['train_rows']} | Test rows: {metrics['test_rows']}")
        if matrix_file.exists():
            st.image(str(matrix_file), caption="Confusion matrix")
    else:
        st.info("Run `python train.py` to generate evaluation metrics.")
    st.caption("Metrics are calculated on the held-out test split. Do not report a score until training has completed.")

with st.sidebar:
    st.header("About this project")
    st.write("A simple end-to-end NLP workflow for understanding customer feedback.")
    st.markdown("**Pipeline**")
    st.write("Raw review → NLTK cleaning → TF-IDF → Logistic Regression → sentiment")
    st.markdown("**Classes**")
    st.write("Positive · Neutral · Negative")
    st.markdown("---")
    st.caption("Built with Python and Streamlit")
    st.caption("Made with ❤️ by Trisha")

# Customer Review Sentiment Analysis

A beginner-friendly NLP project that classifies customer reviews as **positive, neutral, or negative**, and presents results in a Streamlit dashboard.

## Features
- Text preprocessing with NLTK (lowercase, URL/punctuation cleanup, tokenization, stopword removal and lemmatization).
- TF-IDF feature extraction and Logistic Regression classification.
- Three-class sentiment prediction.
- Single-review and CSV batch prediction.
- Model evaluation: accuracy, precision, recall, F1-score and confusion matrix.

## Dataset
`data/customer_reviews.csv` contains 3,000 customer reviews with `review` and `sentiment` columns. The three classes are balanced in the supplied dataset. The data is included from the reference project supplied for this build.

## 1. Requirements
- Python 3.10 or 3.11 recommended
- Internet connection for first-time NLTK downloads

## 2. Setup

### Windows (PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Train the model
Run from the project root:
```bash
python train.py
```
This saves:
- `models/sentiment_model.joblib`
- `models/tfidf_vectorizer.joblib`
- `outputs/model_metrics.json`
- `outputs/confusion_matrix.png`

## 4. Launch the dashboard
```bash
streamlit run app.py
```
Open the local URL printed by Streamlit (usually http://localhost:8501).

## Project structure
```text
SentimentIQ/
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── data/
│   └── customer_reviews.csv
├── models/
│   └── (created after training)
├── outputs/
│   └── (created after training / app use)
└── src/
    ├── __init__.py
    ├── preprocessing.py
    ├── prediction.py
```


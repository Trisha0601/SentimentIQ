"""Basic NLTK text cleaning for customer reviews."""
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import wordpunct_tokenize

def _download_nltk_data():
    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
        "corpora/omw-1.4": "omw-1.4",
    }
    for path, package in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)

_download_nltk_data()
try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    STOP_WORDS = set()
# Keep negation words because they can change sentiment.
STOP_WORDS -= {"no", "not", "nor", "never"}
LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    """Return a normalized string suitable for TF-IDF."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = wordpunct_tokenize(text)
    cleaned = []
    for token in tokens:
        token = token.strip("'")
        if len(token) > 1 and token not in STOP_WORDS:
            try:
                token = LEMMATIZER.lemmatize(token)
            except LookupError:
                pass
            cleaned.append(token)
    return " ".join(cleaned)

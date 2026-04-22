from transformers import pipeline
from functools import lru_cache
import pandas as pd

@lru_cache(maxsize=1)
def load_model():
    """Load sentiment analysis model (cached)."""
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )

def analyze_text(text: str) -> dict:
    """Analyze sentiment of a single text."""
    if not text or not text.strip():
        return {"text": text, "label": "NEUTRAL", "score": 0.0}

    classifier = load_model()
    result = classifier(text[:512])[0]

    return {
        "text": text,
        "label": result["label"],
        "score": round(result["score"], 4)
    }

def analyze_batch(texts: list[str]) -> pd.DataFrame:
    """Analyze sentiment for multiple texts efficiently."""
    classifier = load_model()
    results = classifier([t[:512] for t in texts])

    data = []
    for text, res in zip(texts, results):
        data.append({
            "text": text,
            "label": res["label"],
            "score": round(res["score"], 4)
        })

    return pd.DataFrame(data)

def get_sentiment_color(label: str) -> str:
    """Return color based on sentiment."""
    return {
        "POSITIVE": "#2ecc71",
        "NEGATIVE": "#e74c3c",
        "NEUTRAL": "#95a5a6"
    }.get(label, "#3498db")
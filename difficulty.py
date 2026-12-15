"""Feature extraction shared by training and Streamlit."""

import re

import numpy as np
from scipy.sparse import hstack


def text_fields(description, inputs="", outputs=""):
    return tuple(" ".join(field.lower().split()) for field in (description, inputs, outputs))


def counts(fields):
    """Measure length, vocabulary, numbers and math notation in each field and overall."""
    result = []
    for text in (*fields, " ".join(fields)):
        words = re.findall(r"\w+", text)
        size = max(1, len(text))
        numbers = re.findall(r"\d+", text)
        values = [
            len(words), len(set(words)), len(numbers), len(set(numbers)),
            len(re.findall(r"\b[a-z]\b", text)), len(re.findall(r"[^\w\s]", text)),
            len(re.findall(r"[^\x00-\x7f]", text)), len(re.findall(r"\\\w+", text)),
            max(map(len, numbers), default=0),
            *(text.count(ch) for ch in "$^=<>≤(),.-:"),
        ]
        result.extend([len(text), *values, *(v/size for v in values)])
    return result


def transform(model, rows, *, fit=False):
    text = [" ".join(fields).strip() for fields in rows]
    stats = np.asarray([counts(fields) for fields in rows])
    vectorizer, scaler = model["text"], model["scaler"]
    if fit:
        words = vectorizer.fit_transform(text)
        scaled = scaler.fit_transform(np.log1p(stats))
    else:
        words = vectorizer.transform(text)
        scaled = scaler.transform(np.log1p(stats))
    # Keep structural features on a comparable scale to normalized TF-IDF.
    return hstack([words, 0.02 * scaled.clip(-4, 4)], format="csr"), stats


def predict(model, rows):
    features, stats = transform(model, rows)
    linear = model["linear"]
    probabilities = (0.7 * linear.predict_proba(features)
                     + 0.15 * model["trees"].predict_proba(stats)
                     + 0.15 * model["boost"].predict_proba(stats))
    labels = linear.classes_[probabilities.argmax(axis=1)]
    return labels, model["score"].predict(features)

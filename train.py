"""Retrain and evaluate AlgoMetric from the repository root."""

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion

from difficulty import predict, text_fields, transform


def split_data():
    df = pd.read_json("data/problems_data.jsonl.txt", lines=True)
    text = df.description.str.cat([df.input_description, df.output_description], sep=" ")
    text = text.str.replace(r"\s+", " ", regex=True).str.strip()
    labels, scores = df.problem_class, df.problem_score
    dev, test = train_test_split(df.index, test_size=.15, stratify=labels, random_state=42)
    train, val = train_test_split(dev, test_size=.176, stratify=labels[dev], random_state=42)
    # Preserve the notebook split and keep the first occurrence across partitions.
    order = np.concatenate([train, val, test])
    unique = ~df.url[order].duplicated() & ~text[order].str.lower().duplicated()
    available = unique & df.description[order].str.strip().ne("")
    parts = [idx[available.loc[idx].values] for idx in (train, val, test)]
    return df, labels, scores, parts


def metrics(y, score, labels, predictions):
    print('accuracy %.4f macro-F1 %.4f MAE %.4f RMSE %.4f' % (
        accuracy_score(y, labels), f1_score(y, labels, average="macro"),
        mean_absolute_error(score, predictions), root_mean_squared_error(score, predictions)))


def features():
    return FeatureUnion([
        ("words", TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True,
                                  token_pattern=r"(?u)\b\w+\b|[^\w\s]")),
        ("chars", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=6,
                                  sublinear_tf=True, max_features=50000)),
    ])


def main():
    df, labels, scores, (train, val, test) = split_data()
    fields = df[["description", "input_description", "output_description"]]
    rows = [text_fields(*row) for row in fields.values]
    dev = np.concatenate([train, val])
    model = {"text": features(), "scaler": StandardScaler()}
    X, stats = transform(model, [rows[i] for i in dev], fit=True)
    model["linear"] = LogisticRegression(
        C=2, solver="liblinear", class_weight="balanced", random_state=42
    ).fit(X, labels[dev])
    model["trees"] = ExtraTreesClassifier(
        n_estimators=300, min_samples_leaf=4, random_state=42, n_jobs=3
    ).fit(stats, labels[dev])
    model["boost"] = HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=10, l2_regularization=3,
        learning_rate=.06, random_state=42
    ).fit(stats, labels[dev])
    model["score"] = Ridge(alpha=2, solver="lsqr").fit(X, scores[dev])
    print(f"Training: {len(dev)}, test: {len(test)}")
    for name, samples in [
        ("All fields", [rows[i] for i in test]),
        ("Statement only", [text_fields(rows[i][0]) for i in test]),
    ]:
        print(name)
        metrics(labels[test], scores[test], *predict(model, samples))
    joblib.dump(model, "models/difficulty.joblib", compress=3)


if __name__ == "__main__":
    main()

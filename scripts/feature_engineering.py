import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT_DIR / "data" / "processed" / "amazon_reviews_preprocessed.csv"
FEATURE_DIR = ROOT_DIR / "data" / "processed" / "features"
REPORT_FILE = ROOT_DIR / "reports" / "feature_engineering_report.md"
CONFIG_FILE = ROOT_DIR / "reports" / "feature_engineering_config.json"

MAX_FEATURES = 20000
MIN_DF = 3
MAX_DF = 0.9
NGRAM_RANGE = (1, 2)


def build_feature_text(df: pd.DataFrame) -> pd.Series:
    """Combine token and bigram columns into a single feature text field."""
    if "reviews.tokens" not in df.columns or "reviews.bigrams" not in df.columns:
        raise ValueError("Missing token or bigram columns. Run Phase 3 first.")

    tokens = df["reviews.tokens"].fillna("")
    bigrams = df["reviews.bigrams"].fillna("")
    return (tokens + " " + bigrams).str.strip()


def build_tfidf_matrix(text: pd.Series) -> Tuple[sparse.csr_matrix, TfidfVectorizer]:
    """Fit a TF-IDF vectorizer and transform the text into a sparse matrix."""
    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        max_df=MAX_DF,
        ngram_range=NGRAM_RANGE,
    )
    matrix = vectorizer.fit_transform(text)
    return matrix, vectorizer


def write_report(matrix: sparse.csr_matrix, vectorizer: TfidfVectorizer) -> None:
    """Persist feature engineering summary and configuration details."""
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    report_lines = [
        "# Feature Engineering Report",
        "",
        "## Summary",
        f"- Rows vectorized: {matrix.shape[0]}",
        f"- Features: {matrix.shape[1]}",
        f"- Sparsity: {1.0 - (matrix.nnz / (matrix.shape[0] * matrix.shape[1])):.4f}",
        "",
        "## Configuration",
        f"- Vectorizer: TF-IDF",
        f"- Max features: {MAX_FEATURES}",
        f"- Min document frequency: {MIN_DF}",
        f"- Max document frequency: {MAX_DF}",
        f"- N-gram range: {NGRAM_RANGE}",
        "",
    ]

    REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")

    config: Dict[str, object] = {
        "vectorizer": "tfidf",
        "max_features": MAX_FEATURES,
        "min_df": MIN_DF,
        "max_df": MAX_DF,
        "ngram_range": list(NGRAM_RANGE),
    }
    CONFIG_FILE.write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> None:
    """Run Phase 4 feature engineering and write outputs to disk."""
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE, low_memory=False)
    text = build_feature_text(df)

    matrix, vectorizer = build_tfidf_matrix(text)

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    sparse.save_npz(FEATURE_DIR / "tfidf_matrix.npz", matrix)
    joblib.dump(vectorizer, FEATURE_DIR / "tfidf_vectorizer.joblib")

    write_report(matrix, vectorizer)

    print("Phase 4 complete")
    print(f"Feature matrix: {FEATURE_DIR / 'tfidf_matrix.npz'}")
    print(f"Vectorizer: {FEATURE_DIR / 'tfidf_vectorizer.joblib'}")
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()

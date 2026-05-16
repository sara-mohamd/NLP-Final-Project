import json
import sys
import traceback
import warnings
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC


warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT_DIR / "data" / "processed" / "amazon_reviews_preprocessed.csv"
FEATURE_FILE = ROOT_DIR / "data" / "processed" / "features" / "tfidf_matrix.npz"
MODEL_DIR = ROOT_DIR / "data" / "processed" / "models"
BENEFIT_DIR = ROOT_DIR / "data" / "processed" / "benefits"
REPORT_FILE = ROOT_DIR / "reports" / "modeling_and_evaluation_report.md"
METRICS_FILE = ROOT_DIR / "reports" / "modeling_metrics.json"
CONFUSION_FILE = ROOT_DIR / "reports" / "confusion_matrix.csv"

LABELS = ["negative", "neutral", "positive"]
MODEL_PRIMARY = "logistic_regression"
MODEL_SECONDARY = "linear_svc"


def build_labels(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Map ratings into sentiment labels and return labels plus validity mask."""
    ratings = pd.to_numeric(df.get("reviews.rating_numeric"), errors="coerce")
    if ratings.isna().all():
        ratings = pd.to_numeric(df.get("reviews.rating"), errors="coerce")

    valid_mask = ratings.notna()

    labels = pd.Series(index=df.index, dtype="object")
    labels[ratings <= 2] = "negative"
    labels[ratings == 3] = "neutral"
    labels[ratings >= 4] = "positive"

    return labels[valid_mask], valid_mask


def train_and_evaluate(
    features: sparse.csr_matrix,
    labels: pd.Series,
    model_name: str,
) -> Tuple[object, Dict[str, float], np.ndarray]:
    """Train a model and return metrics plus confusion matrix."""
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    if model_name == MODEL_PRIMARY:
        model = LogisticRegression(
            max_iter=300,
            solver="saga",
            random_state=42,
        )
    elif model_name == MODEL_SECONDARY:
        model = LinearSVC(
            C=1.0,
            class_weight="balanced",
            random_state=42,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted")),
    }

    confusion = confusion_matrix(y_test, y_pred, labels=LABELS)

    return model, metrics, confusion


def compute_benefit_scores(
    df: pd.DataFrame,
    features: sparse.csr_matrix,
    model: LogisticRegression,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute net sentiment score by brand and ASIN from model probabilities."""
    probabilities = model.predict_proba(features)
    class_index = {label: idx for idx, label in enumerate(model.classes_)}

    pos_idx = class_index.get("positive")
    neg_idx = class_index.get("negative")
    if pos_idx is None or neg_idx is None:
        raise ValueError("Model classes missing positive or negative labels")

    net_sentiment = 100.0 * (probabilities[:, pos_idx] - probabilities[:, neg_idx])

    scored = df.copy()
    scored["net_sentiment_score"] = net_sentiment

    brand_summary = (
        scored.dropna(subset=["brand"])
        .groupby("brand", as_index=False)
        .agg(
            reviews=("net_sentiment_score", "count"),
            net_sentiment_score=("net_sentiment_score", "mean"),
            avg_rating=("reviews.rating_numeric", "mean"),
        )
        .sort_values("net_sentiment_score", ascending=False)
    )

    asin_summary = (
        scored.dropna(subset=["asins"])
        .groupby("asins", as_index=False)
        .agg(
            reviews=("net_sentiment_score", "count"),
            net_sentiment_score=("net_sentiment_score", "mean"),
            avg_rating=("reviews.rating_numeric", "mean"),
        )
        .sort_values("net_sentiment_score", ascending=False)
    )

    return brand_summary, asin_summary


def write_reports(
    metrics_by_model: Dict[str, Dict[str, float]],
    confusion_by_model: Dict[str, np.ndarray],
    label_distribution: Dict[str, int],
) -> None:
    """Persist modeling metrics and human-readable reports."""
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    report_lines = [
        "# Modeling and Evaluation Report",
        "",
        "## Label distribution",
        "| Label | Count |",
        "| --- | --- |",
    ]
    for label in LABELS:
        report_lines.append(f"| {label} | {label_distribution.get(label, 0)} |")

    report_lines.append("")
    report_lines.append("## Model comparison")
    for model_name, metrics in metrics_by_model.items():
        report_lines.extend(
            [
                f"### {model_name}",
                "| Metric | Value |",
                "| --- | --- |",
                f"| Accuracy | {metrics['accuracy']:.4f} |",
                f"| F1 (macro) | {metrics['f1_macro']:.4f} |",
                f"| F1 (weighted) | {metrics['f1_weighted']:.4f} |",
                "",
            ]
        )

    report_lines.extend(
        [
            "## Confusion matrices",
            "Rows = actual, columns = predicted. Order: negative, neutral, positive.",
            f"- {MODEL_PRIMARY}: confusion_matrix.csv",
            f"- {MODEL_SECONDARY}: confusion_matrix_linear_svc.csv",
        ]
    )

    REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")

    metrics_payload = {
        "models": metrics_by_model,
        "metrics": metrics_by_model.get(MODEL_PRIMARY, {}),
        "label_distribution": label_distribution,
        "labels": LABELS,
    }
    METRICS_FILE.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    confusion_primary = pd.DataFrame(
        confusion_by_model[MODEL_PRIMARY],
        index=LABELS,
        columns=LABELS,
    )
    confusion_primary.to_csv(CONFUSION_FILE, index=True)

    confusion_secondary = pd.DataFrame(
        confusion_by_model[MODEL_SECONDARY],
        index=LABELS,
        columns=LABELS,
    )
    confusion_secondary.to_csv(
        ROOT_DIR / "reports" / "confusion_matrix_linear_svc.csv",
        index=True,
    )


def main() -> None:
    """Run Phase 5 and Phase 6: modeling, benefit scores, and evaluation."""
    try:
        if not INPUT_FILE.exists():
            raise FileNotFoundError(f"Missing input file: {INPUT_FILE}")
        if not FEATURE_FILE.exists():
            raise FileNotFoundError(f"Missing feature matrix: {FEATURE_FILE}")

        df = pd.read_csv(INPUT_FILE, low_memory=False)
        matrix = sparse.load_npz(FEATURE_FILE)

        if matrix.shape[0] != len(df):
            raise ValueError("Feature matrix rows do not match dataset size")

        labels, valid_mask = build_labels(df)
        df = df.loc[valid_mask].copy()
        matrix = matrix[valid_mask.values]

        if df.empty:
            raise ValueError("No valid labels available for training")

        label_distribution = labels.value_counts().to_dict()

        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        metrics_by_model: Dict[str, Dict[str, float]] = {}
        confusion_by_model: Dict[str, np.ndarray] = {}

        primary_model, primary_metrics, primary_confusion = train_and_evaluate(
            matrix,
            labels,
            MODEL_PRIMARY,
        )
        joblib.dump(primary_model, MODEL_DIR / "sentiment_logreg.joblib")
        metrics_by_model[MODEL_PRIMARY] = primary_metrics
        confusion_by_model[MODEL_PRIMARY] = primary_confusion

        secondary_model, secondary_metrics, secondary_confusion = train_and_evaluate(
            matrix,
            labels,
            MODEL_SECONDARY,
        )
        joblib.dump(secondary_model, MODEL_DIR / "sentiment_linear_svc.joblib")
        metrics_by_model[MODEL_SECONDARY] = secondary_metrics
        confusion_by_model[MODEL_SECONDARY] = secondary_confusion

        brand_summary, asin_summary = compute_benefit_scores(df, matrix, primary_model)
        BENEFIT_DIR.mkdir(parents=True, exist_ok=True)
        brand_summary.to_csv(BENEFIT_DIR / "benefit_by_brand.csv", index=False)
        asin_summary.to_csv(BENEFIT_DIR / "benefit_by_asin.csv", index=False)

        write_reports(metrics_by_model, confusion_by_model, label_distribution)

        print("Phase 5 and 6 complete")
        print(f"Model: {MODEL_DIR / 'sentiment_logreg.joblib'}")
        print(f"Model: {MODEL_DIR / 'sentiment_linear_svc.joblib'}")
        print(f"Benefit by brand: {BENEFIT_DIR / 'benefit_by_brand.csv'}")
        print(f"Benefit by ASIN: {BENEFIT_DIR / 'benefit_by_asin.csv'}")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()

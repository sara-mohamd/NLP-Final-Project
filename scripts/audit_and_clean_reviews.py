import json
import re
from pathlib import Path
from typing import Tuple

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT_DIR / "data" / "raw" / "amazon_data.csv"
PROCESSED_FILE = ROOT_DIR / "data" / "processed" / "amazon_reviews_clean.csv"
REPORTS_DIR = ROOT_DIR / "reports"


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s\.,!\?\'\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        series = df[col]
        non_null = series.notna().sum()
        nulls = series.isna().sum()
        unique_count = series.nunique(dropna=True)
        sample_values = (
            series.dropna()
            .astype(str)
            .head(3)
            .tolist()
        )
        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null": int(non_null),
                "null": int(nulls),
                "null_pct": round((nulls / len(df)) * 100, 2) if len(df) else 0.0,
                "unique": int(unique_count),
                "sample_values": " | ".join(sample_values),
            }
        )
    return pd.DataFrame(rows)


def audit_data(df: pd.DataFrame) -> dict:
    rating_numeric = pd.to_numeric(df.get("reviews.rating"), errors="coerce")
    review_text = df.get("reviews.text")
    review_len = review_text.dropna().astype(str).str.len()
    token_len = review_text.dropna().astype(str).str.split().str.len()

    report = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_by_column": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_reviews_by_text_asin": int(
            df.duplicated(subset=[c for c in ["reviews.text", "asins"] if c in df.columns]).sum()
        ),
        "rating_invalid_or_missing": int(rating_numeric.isna().sum()),
        "rating_out_of_range": int(((rating_numeric < 1) | (rating_numeric > 5)).sum()),
        "review_length_chars": {
            "min": int(review_len.min()) if not review_len.empty else 0,
            "max": int(review_len.max()) if not review_len.empty else 0,
            "mean": round(float(review_len.mean()), 2) if not review_len.empty else 0.0,
        },
        "review_length_tokens": {
            "min": int(token_len.min()) if not token_len.empty else 0,
            "max": int(token_len.max()) if not token_len.empty else 0,
            "mean": round(float(token_len.mean()), 2) if not token_len.empty else 0.0,
        },
    }
    return report


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    working = df.copy()

    text_col = "reviews.text"
    if text_col not in working.columns:
        raise ValueError("Missing reviews.text column")

    working[text_col] = working[text_col].astype(str)
    working["reviews.text_clean"] = working[text_col].apply(normalize_text)

    before_empty = len(working)
    working = working[working["reviews.text_clean"].str.len() >= 3]
    removed_empty = before_empty - len(working)

    before_rating = len(working)
    rating_numeric = pd.to_numeric(working.get("reviews.rating"), errors="coerce")
    working["reviews.rating_numeric"] = rating_numeric
    rating_mask = rating_numeric.between(1, 5)
    working = working[rating_mask]
    removed_invalid = before_rating - len(working)

    dedupe_subset = ["reviews.text_clean"]
    if "asins" in working.columns:
        dedupe_subset.append("asins")

    before_dedupe = len(working)
    working = working.drop_duplicates(subset=dedupe_subset)
    removed_duplicates = before_dedupe - len(working)

    report = {
        "rows_before": int(len(df)),
        "rows_after": int(len(working)),
        "removed_empty_reviews": int(removed_empty),
        "removed_invalid_ratings": int(removed_invalid),
        "removed_duplicates": int(removed_duplicates),
    }

    return working, report


def write_reports(df: pd.DataFrame, audit_report: dict, clean_report: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    data_dictionary = build_data_dictionary(df)
    data_dictionary.to_csv(REPORTS_DIR / "data_dictionary.csv", index=False)

    with (REPORTS_DIR / "quality_report.json").open("w", encoding="utf-8") as handle:
        json.dump(audit_report, handle, indent=2)

    report_lines = [
        "# Audit and Cleaning Report",
        "",
        "## Audit summary",
        f"- Rows: {audit_report['rows']}",
        f"- Columns: {audit_report['columns']}",
        f"- Duplicate rows: {audit_report['duplicate_rows']}",
        f"- Duplicate reviews (text+asin): {audit_report['duplicate_reviews_by_text_asin']}",
        f"- Invalid or missing ratings: {audit_report['rating_invalid_or_missing']}",
        f"- Out-of-range ratings: {audit_report['rating_out_of_range']}",
        "",
        "## Cleaning summary",
        f"- Rows before: {clean_report['rows_before']}",
        f"- Rows after: {clean_report['rows_after']}",
        f"- Removed empty reviews: {clean_report['removed_empty_reviews']}",
        f"- Removed invalid ratings: {clean_report['removed_invalid_ratings']}",
        f"- Removed duplicates: {clean_report['removed_duplicates']}",
    ]

    with (REPORTS_DIR / "audit_and_cleaning_report.md").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(report_lines))


def main() -> None:
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Missing input file: {RAW_FILE}")

    df = pd.read_csv(RAW_FILE, low_memory=False)

    audit_report = audit_data(df)
    cleaned, clean_report = clean_data(df)

    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(PROCESSED_FILE, index=False)

    write_reports(df, audit_report, clean_report)

    print("Phase 1 and 2 complete")
    print(f"Cleaned data: {PROCESSED_FILE}")
    print(f"Reports: {REPORTS_DIR}")


if __name__ == "__main__":
    main()

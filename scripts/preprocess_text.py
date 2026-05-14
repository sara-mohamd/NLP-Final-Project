import json
import re
from pathlib import Path
from typing import List, Set

import pandas as pd
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk.data import find


ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT_DIR / "data" / "processed" / "amazon_reviews_clean.csv"
OUTPUT_FILE = ROOT_DIR / "data" / "processed" / "amazon_reviews_preprocessed.csv"
REPORT_FILE = ROOT_DIR / "reports" / "text_preprocessing_report.md"
CONFIG_FILE = ROOT_DIR / "reports" / "text_preprocessing_config.json"


STOPWORDS: Set[str] = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "with",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}

NEGATIONS = {"no", "not", "never", "nor"}
USE_LEMMATIZATION = True
USE_STEMMING = True

_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()


def _has_wordnet() -> bool:
    """Return True when WordNet data is available for lemmatization."""
    try:
        find("corpora/wordnet")
        return True
    except LookupError:
        return False


WORDNET_AVAILABLE = _has_wordnet()


def tokenize(text: str) -> List[str]:
    """Split text into filtered tokens, keeping negations and numbers."""
    tokens = re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())
    cleaned = []
    for token in tokens:
        if token in STOPWORDS and token not in NEGATIONS:
            continue
        if len(token) <= 2 and token not in NEGATIONS:
            continue
        cleaned.append(_normalize_token(token))
    return cleaned


def _normalize_token(token: str) -> str:
    """Apply lemmatization when available, otherwise fallback to stemming."""
    normalized = token
    if USE_LEMMATIZATION and WORDNET_AVAILABLE:
        normalized = _lemmatizer.lemmatize(normalized)
    if USE_STEMMING:
        normalized = _stemmer.stem(normalized)
    return normalized


def build_bigrams(tokens: List[str]) -> List[str]:
    """Create adjacent token bigrams with underscore separators."""
    return [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add token, bigram, and preprocessed text columns to the dataset."""
    if "reviews.text_clean" not in df.columns:
        raise ValueError("Missing reviews.text_clean column. Run Phase 1-2 first.")

    tokens = df["reviews.text_clean"].astype(str).apply(tokenize)
    bigrams = tokens.apply(build_bigrams)

    df = df.copy()
    df["reviews.tokens"] = tokens.apply(lambda items: " ".join(items))
    df["reviews.bigrams"] = bigrams.apply(lambda items: " ".join(items))
    df["reviews.text_preprocessed"] = df["reviews.tokens"]

    return df


def write_report(df: pd.DataFrame) -> None:
    """Persist preprocessing metrics and configuration details for Phase 3."""
    token_counts = df["reviews.tokens"].str.split().apply(len)
    bigram_counts = df["reviews.bigrams"].str.split().apply(len)

    report_lines = [
        "# Text Preprocessing Report",
        "",
        "## Summary",
        f"- Rows processed: {len(df)}",
        f"- Avg tokens per review: {token_counts.mean():.2f}",
        f"- Avg bigrams per review: {bigram_counts.mean():.2f}",
        f"- Empty token rows: {int((token_counts == 0).sum())}",
        "",
        "## Configuration",
        f"- Stopwords: {len(STOPWORDS)}",
        f"- Negations kept: {', '.join(sorted(NEGATIONS))}",
        f"- Lemmatization enabled: {USE_LEMMATIZATION}",
        f"- WordNet available: {WORDNET_AVAILABLE}",
        f"- Stemming enabled: {USE_STEMMING}",
        "",
    ]

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(report_lines), encoding="utf-8")

    config = {
        "stopwords_count": len(STOPWORDS),
        "negations": sorted(NEGATIONS),
        "min_token_length": 3,
        "token_pattern": "[a-z0-9]+(?:'[a-z0-9]+)?",
        "lemmatization_enabled": USE_LEMMATIZATION,
        "wordnet_available": WORDNET_AVAILABLE,
        "stemming_enabled": USE_STEMMING,
    }
    CONFIG_FILE.write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> None:
    """Run Phase 3 text preprocessing and write outputs to disk."""
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE, low_memory=False)
    processed = preprocess_dataframe(df)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(OUTPUT_FILE, index=False)

    write_report(processed)

    print("Phase 3 complete")
    print(f"Preprocessed data: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")


if __name__ == "__main__":
    main()

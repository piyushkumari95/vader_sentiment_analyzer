"""Evaluate VADER against a labeled sentiment dataset.

Usage::

    python evaluate.py                          # uses data/sample_labeled.csv
    python evaluate.py path/to/your_dataset.csv # uses your own CSV

The CSV must contain two columns:

    text        - the raw text to classify
    true_label  - the ground-truth label (Positive / Negative / Neutral)

The script runs VADER over every row and reports overall accuracy, macro and
weighted precision, a full per-class classification report, and a confusion
matrix -- all computed with ``sklearn.metrics``. It uses vectorised pandas
operations, so it comfortably handles datasets of 5,000+ rows.
"""

import sys

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
)

from sentiment import analyze_sentiment

DEFAULT_DATASET = "data/sample_labeled.csv"

# The three canonical classes, in a fixed order for tidy reports.
LABELS = ["Positive", "Neutral", "Negative"]


def normalize_label(raw):
    """Map a variety of label spellings onto our three canonical classes.

    Public datasets encode labels in many ways ("pos", "POSITIVE", 1, 4, ...).
    Normalising here lets the same evaluator work across different datasets
    without editing the data first.
    """
    text = str(raw).strip().lower()
    if text in {"positive", "pos", "p", "1", "4", "good"}:
        return "Positive"
    if text in {"negative", "neg", "n", "0", "-1", "bad"}:
        return "Negative"
    if text in {"neutral", "neu", "2", "3"}:
        return "Neutral"
    # Unknown label: title-case it so it still shows up in the report clearly.
    return str(raw).strip().title()


def main():
    dataset_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATASET

    print(f"Loading dataset: {dataset_path}")
    df = pd.read_csv(dataset_path)

    # Validate that the required columns are present.
    for column in ("text", "true_label"):
        if column not in df.columns:
            raise SystemExit(f"Error: the dataset must contain a '{column}' column.")

    # Drop rows without text and reset the index.
    df = df.dropna(subset=["text"]).reset_index(drop=True)
    print(f"Loaded {len(df):,} rows.\n")

    # Ground truth (normalised) and VADER predictions.
    y_true = df["true_label"].apply(normalize_label)
    print("Running VADER predictions...")
    y_pred = df["text"].apply(lambda t: analyze_sentiment(t)["label"])

    # Headline metrics. zero_division=0 avoids warnings if a class is missing.
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    precision_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 60)
    print("VADER EVALUATION REPORT")
    print("=" * 60)
    print(f"Rows evaluated       : {len(df):,}")
    print(f"Accuracy             : {accuracy:.4f}")
    print(f"Precision (macro)    : {precision_macro:.4f}")
    print(f"Precision (weighted) : {precision_weighted:.4f}")

    # Per-class precision / recall / F1.
    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, zero_division=0))

    # Confusion matrix (rows = true label, columns = predicted label).
    print("Confusion matrix (rows = true, cols = predicted):")
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS))


if __name__ == "__main__":
    main()

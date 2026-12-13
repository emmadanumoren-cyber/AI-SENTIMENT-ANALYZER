"""Train a tiny Naive Bayes sentiment classifier using the included dataset."""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "sentiment_data.csv"
MODEL_FILE = BASE_DIR / "sentiment_model.json"


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def train():
    documents = []
    with DATA_FILE.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            documents.append((tokenize(row["text"]), row["sentiment"].strip().lower()))

    classes = Counter(label for _, label in documents)
    word_counts = defaultdict(Counter)
    vocabulary = set()
    for words, label in documents:
        word_counts[label].update(words)
        vocabulary.update(words)

    model = {
        "classes": dict(classes),
        "word_counts": {label: dict(counts) for label, counts in word_counts.items()},
        "vocabulary": sorted(vocabulary),
        "total_documents": len(documents),
        "description": "Multinomial Naive Bayes sentiment classifier",
    }
    MODEL_FILE.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"Training complete: {len(documents)} examples, {len(vocabulary)} unique words.")
    print(f"Model saved to: {MODEL_FILE.name}")


if __name__ == "__main__":
    train()

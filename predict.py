"""Predict whether a sentence is positive, negative, or neutral."""
import json
import math
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "sentiment_model.json"


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError("Model not found. Run 'python train.py' first.")
    return json.loads(MODEL_FILE.read_text(encoding="utf-8"))


def predict(text, model):
    words = tokenize(text)
    vocabulary = model["vocabulary"]
    vocab_size = len(vocabulary)
    total_docs = model["total_documents"]
    scores = {}

    for label, document_count in model["classes"].items():
        counts = model["word_counts"][label]
        total_words = sum(counts.values())
        score = math.log(document_count / total_docs)
        for word, frequency in Counter(words).items():
            # Laplace smoothing prevents unseen words from making a score zero.
            probability = (counts.get(word, 0) + 1) / (total_words + vocab_size)
            score += frequency * math.log(probability)
        scores[label] = score

    predicted = max(scores, key=scores.get)
    # A relative score is shown as a simple confidence indicator, not a calibrated probability.
    max_score = max(scores.values())
    exp_scores = {label: math.exp(value - max_score) for label, value in scores.items()}
    confidence = exp_scores[predicted] / sum(exp_scores.values())
    return predicted, confidence


def main():
    model = load_model()
    print("\nAI SENTIMENT ANALYZER")
    print("Enter a sentence and the model will classify its sentiment.")
    print("Type 'quit' to exit.\n")
    while True:
        text = input("Your text: ").strip()
        if text.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if not text:
            print("Please enter some text.\n")
            continue
        label, confidence = predict(text, model)
        print(f"Prediction: {label.upper()} (relative score: {confidence:.1%})\n")


if __name__ == "__main__":
    main()

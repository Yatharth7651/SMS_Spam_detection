"""Inference script for SMS Spam Detection using the serialized pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib

MODEL_PATH = Path("model.joblib")
LABEL_NAMES = {0: "HAM", 1: "SPAM"}


def validate_sms_input(text: object) -> str:
    """Validate that SMS input is a non-empty string."""
    if not isinstance(text, str):
        raise TypeError(
            f"Invalid input type: expected str, got {type(text).__name__}."
        )
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Invalid input: SMS message cannot be empty or whitespace only.")
    return cleaned


def predict_sms(text: object, model_path: Path = MODEL_PATH) -> dict[str, object]:
    """Load the serialized pipeline and return label and class probabilities."""
    cleaned_text = validate_sms_input(text)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Serialized model not found at '{model_path}'. Run 'python train.py' first."
        )

    pipeline = joblib.load(model_path)
    probabilities = pipeline.predict_proba([cleaned_text])[0]
    predicted_class = int(pipeline.predict([cleaned_text])[0])

    classes = list(pipeline.classes_)
    ham_idx = classes.index(0)
    spam_idx = classes.index(1)

    return {
        "label": LABEL_NAMES[predicted_class],
        "ham_probability": float(probabilities[ham_idx]),
        "spam_probability": float(probabilities[spam_idx]),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point accepting a single plain-text SMS message."""
    args = sys.argv[1:] if argv is None else argv

    if len(args) != 1:
        print(
            'Usage: python predict.py "<SMS message text>"',
            file=sys.stderr,
        )
        return 1

    try:
        result = predict_sms(args[0])
    except (TypeError, ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Prediction      : {result['label']}")
    print(f"SPAM probability: {result['spam_probability']:.4f}")
    print(f"HAM probability : {result['ham_probability']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

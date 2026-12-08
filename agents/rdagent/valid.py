"""Validate prediction CSV pairs against the public sample template."""

import csv
import math
from pathlib import Path


def read_pairs(path: Path) -> tuple[list[tuple[str, str]], list[float]]:
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["search_id", "item_id", "score"]:
            raise ValueError("CSV must have search_id,item_id,score columns")
        pairs: list[tuple[str, str]] = []
        scores: list[float] = []
        for row in reader:
            pairs.append((row["search_id"], row["item_id"]))
            scores.append(float(row["score"]))
    if len(set(pairs)) != len(pairs):
        raise ValueError("CSV contains duplicate pairs")
    if not all(math.isfinite(value) for value in scores):
        raise ValueError("scores must be finite")
    return pairs, scores


def validate(template_path: Path, predictions_path: Path) -> None:
    expected, _ = read_pairs(template_path)
    actual, _ = read_pairs(predictions_path)
    if set(expected) != set(actual) or len(expected) != len(actual):
        raise ValueError("prediction pairs must exactly match template pairs")


if __name__ == "__main__":
    predictions_path = Path("submission.csv")
    template_path = Path("submission_test.csv")
    if not template_path.is_file():
        template_path = Path(__file__).resolve().parents[2] / "avito-ranking" / "sample_submission.csv"
    validate(template_path, predictions_path)
    print("submission.csv matches the public sample keys")

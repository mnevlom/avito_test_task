"""Simple, deterministic ranking controls."""

import math

import pandas as pd


def pctr_baseline(frame: pd.DataFrame) -> pd.DataFrame:
    """Use the provided click-through probability as the ranking score."""
    required = {"search_id", "item_id", "pctr"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"frame is missing required columns: {sorted(missing)}")

    try:
        scores = pd.to_numeric(frame["pctr"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("pctr values must be numeric") from exc
    if not scores.map(math.isfinite).all():
        raise ValueError("pctr values must be finite")

    predictions = frame[["search_id", "item_id"]].copy()
    predictions["score"] = scores.to_numpy()
    return predictions

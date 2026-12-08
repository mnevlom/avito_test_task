"""Submission validation and template ordering."""

import math

import pandas as pd

_KEY_COLUMNS = ["search_id", "item_id"]


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def _ensure_unique_pairs(frame: pd.DataFrame, name: str) -> None:
    duplicate_mask = frame.duplicated(_KEY_COLUMNS, keep=False)
    if duplicate_mask.any():
        pairs = frame.loc[duplicate_mask, _KEY_COLUMNS].head(5).to_dict("records")
        raise ValueError(f"{name} contains duplicate search_id,item_id pairs: {pairs}")


def validate_submission(template: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Validate complete unique item pairs and return scores in template order."""
    _require_columns(template, set(_KEY_COLUMNS), "template")
    _require_columns(predictions, set(_KEY_COLUMNS + ["score"]), "predictions")
    _ensure_unique_pairs(template, "template")
    _ensure_unique_pairs(predictions, "predictions")

    try:
        scores = pd.to_numeric(predictions["score"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("prediction scores must be numeric") from exc
    if not scores.map(math.isfinite).all():
        raise ValueError("prediction scores must be finite")

    template_keys = pd.MultiIndex.from_frame(template[_KEY_COLUMNS])
    prediction_keys = pd.MultiIndex.from_frame(predictions[_KEY_COLUMNS])
    missing = template_keys.difference(prediction_keys)
    unexpected = prediction_keys.difference(template_keys)
    if len(missing) or len(unexpected):
        raise ValueError(
            "prediction pairs must exactly match template pairs "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )

    scored = predictions[_KEY_COLUMNS].copy()
    scored["score"] = scores.to_numpy()
    aligned = template[_KEY_COLUMNS].merge(scored, on=_KEY_COLUMNS, how="left", sort=False, validate="one_to_one")
    return aligned.reset_index(drop=True)

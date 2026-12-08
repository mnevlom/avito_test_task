"""NDCG@10 implementation matching the task evaluation contract."""

import math

import pandas as pd

_REQUIRED_COLUMNS = {"search_id", "item_id", "target", "score"}
_CUTOFF = 10


def _validate_frame(frame: pd.DataFrame) -> None:
    missing = _REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"frame is missing required columns: {sorted(missing)}")
    try:
        scores = pd.to_numeric(frame["score"], errors="raise")
        targets = pd.to_numeric(frame["target"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError("score and target must be numeric") from exc
    if not scores.map(math.isfinite).all():
        raise ValueError("score values must be finite")
    if not targets.map(math.isfinite).all():
        raise ValueError("target values must be finite")


def mean_ndcg_at_10(frame: pd.DataFrame) -> float:
    """Return mean NDCG@10 over query groups containing a positive target.

    Items are ordered by descending score, with ties broken by ascending
    string representation of ``item_id``. DCG uses linear target gain.
    """
    _validate_frame(frame)
    if frame.empty:
        return 0.0

    data = frame[["search_id", "item_id", "target", "score"]].copy()
    data["score"] = pd.to_numeric(data["score"])
    data["target"] = pd.to_numeric(data["target"])
    data["_item_id_string"] = data["item_id"].astype(str)
    values: list[float] = []

    for _, group in data.groupby("search_id", sort=False, dropna=False):
        targets = group["target"].to_numpy(dtype=float)
        if not (targets > 0).any():
            continue

        ranked = group.sort_values(
            ["score", "_item_id_string"], ascending=[False, True], kind="mergesort"
        )["target"].to_numpy(dtype=float)[:_CUTOFF]
        ideal = group["target"].sort_values(ascending=False, kind="mergesort").to_numpy(dtype=float)[:_CUTOFF]
        discounts = [1.0 / math.log2(position + 2) for position in range(_CUTOFF)]
        dcg = sum(gain * discount for gain, discount in zip(ranked, discounts))
        idcg = sum(gain * discount for gain, discount in zip(ideal, discounts))
        if idcg > 0:
            values.append(dcg / idcg)

    return float(sum(values) / len(values)) if values else 0.0

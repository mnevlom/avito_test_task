"""Deterministic day-based train, dev, and holdout allocation."""

import pandas as pd

_REQUIRED_COLUMNS = {"search_id", "day"}
_ALLOWED_DAYS = {0, 1, 2, 3, 4}


def split_train(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split complete search groups into train days 0–2, dev day 3, holdout day 4."""
    missing = _REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"frame is missing required columns: {sorted(missing)}")

    days = pd.to_numeric(frame["day"], errors="raise")
    if days.isna().any() or not set(days.unique()).issubset(_ALLOWED_DAYS):
        raise ValueError("day values must be within 0 through 4")

    day_counts = pd.DataFrame({"search_id": frame["search_id"], "day": days}).groupby(
        "search_id", dropna=False
    )["day"].nunique()
    if (day_counts > 1).any():
        raise ValueError("a search_id appears on multiple days")

    train_mask = days.isin([0, 1, 2])
    dev_mask = days.eq(3)
    holdout_mask = days.eq(4)
    return (
        frame.loc[train_mask].copy(),
        frame.loc[dev_mask].copy(),
        frame.loc[holdout_mask].copy(),
    )

"""Create the public RD-Agent custom-task data bundle."""

from pathlib import Path
from importlib.resources import files

import pandas as pd


def build_agent_bundle(prepared_dir: Path, bundle_dir: Path) -> Path:
    """Materialize train days 0–2 and unlabeled day 3 under ``bundle_dir``."""
    prepared_dir = Path(prepared_dir)
    bundle_dir = Path(bundle_dir)
    if bundle_dir.exists() and any(bundle_dir.iterdir()):
        raise FileExistsError("agent bundle destination must be empty")
    train_path = prepared_dir / "public" / "train.parquet"
    dev_path = prepared_dir / "public" / "dev.parquet"
    if not train_path.is_file() or not dev_path.is_file():
        raise FileNotFoundError("prepared public train and dev Parquet files are required")

    train = pd.read_parquet(train_path)
    dev = pd.read_parquet(dev_path)
    required_keys = {"search_id", "item_id"}
    if not required_keys.issubset(train.columns) or "target" not in train.columns:
        raise ValueError("public train data has an invalid schema")
    if not required_keys.issubset(dev.columns) or "target" in dev.columns:
        raise ValueError("public dev data has an invalid schema")
    if "day" not in train or not set(pd.to_numeric(train["day"], errors="raise").unique()).issubset({0, 1, 2}):
        raise ValueError("public train data must contain only days 0–2")
    if "day" not in dev or not set(pd.to_numeric(dev["day"], errors="raise").unique()).issubset({3}):
        raise ValueError("public dev data must contain only day 3")

    task_dir = bundle_dir / "avito-ranking"
    eval_dir = bundle_dir / "eval" / "avito-ranking"
    (task_dir / "train").mkdir(parents=True, exist_ok=True)
    (task_dir / "test").mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(task_dir / "train" / "train.csv", index=False)
    dev.to_csv(task_dir / "test" / "test.csv", index=False)
    sample = dev[["search_id", "item_id"]].copy()
    sample["score"] = 0.0
    sample.to_csv(task_dir / "sample_submission.csv", index=False)
    (task_dir / "metric.py").write_bytes(files("avito_rank").joinpath("metric.py").read_bytes())
    (task_dir / "description.md").write_text(
        """# Avito ranking task

Rank the items in each search result. `train/train.csv` contains days 0–2 and
the `target` column; the unlabeled rows in `test/test.csv` are all from day 3.
Keep every `search_id,item_id` pair and produce a numeric, finite `score` in
`sample_submission.csv`; larger scores should rank items earlier.

## Validation protocol

Use chronological validation: train and tune on days 0–1, then evaluate on
day 2. Do not use a random row split. Use the task's exact `mean NDCG@10`
metric: average over search queries with at least one positive target, use
linear target gain, rank by descending score, and break score ties by the
ascending string representation of `item_id`. The supplied `valid.py` checks
only output keys and finite scores; it does not measure ranking quality.
Use the supplied `metric.py` function `mean_ndcg_at_10` for local validation.

The target values are 0, 1, and 3; 3 means contact, so contacts have weight 3
under linear target gain. Preserve these values.

Keep target-derived features fold-local: fit them strictly within each
training fold. Generate out-of-fold encodings for training rows so a row's
target cannot encode that same row. Do not fit a target encoder on all labeled
rows before producing out-of-fold or validation features. Fit calibration,
including isotonic calibration, using only training-fold predictions and
labels, then apply it to the held-out fold; never fit it on validation targets.
For inner out-of-fold folds used to build target-derived features, use
group-aware folds: keep all rows for a `search_id` together, never splitting
one query across fold training and held-out rows. After choosing the approach,
refit using days 0–2 only and produce predictions for day 3.

This task has millions of rows. Use vectorized or grouped operations and
bounded model complexity so the complete training and prediction pipeline fits
the available runtime. A debug-only `submission.csv` with placeholder scores
for most rows is not a finished candidate. Produce scores for every day-3 row.
The container exposes an NVIDIA GPU and XGBoost with CUDA support. When trying
XGBoost, use `tree_method="hist", device="cuda"`; compare its exact validation
NDCG and runtime with CPU alternatives such as LightGBM.

## Private evaluation

Only a successful score returned by `eval/avito-ranking/grade.py` through the
private grader counts as a private-grader result. Local metrics and
self-reported scores are not evidence that the private grader ran. Day 3 is a
development set: repeated private-grader feedback is adaptive tuning, not a
final holdout estimate. Do not seek or use hidden labels.
Submit the first complete, validated candidate to the private grader before
spending the remaining runtime on improvements.

The evaluation helper in `eval/avito-ranking/grade.py` sends the CSV bytes to
the private grader configured by `AVITO_GRADER_URL` and returns only the
aggregate NDCG@10 score.
""",
        encoding="utf-8",
    )
    for name, resource in (
        ("grade.py", "_rdagent_grade.py"),
        ("valid.py", "_rdagent_valid.py"),
    ):
        (eval_dir / name).write_bytes(files("avito_rank").joinpath(resource).read_bytes())
    return bundle_dir

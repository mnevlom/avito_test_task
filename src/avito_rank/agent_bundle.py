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
    (task_dir / "description.md").write_text(
        """# Avito ranking task

Rank the items in each search result. Train on `train/train.csv`, which contains
days 0–2 and the `target` column. The unlabeled rows in `test/test.csv` are all
from day 3. Keep every `search_id,item_id` pair and produce a numeric, finite
`score` in `sample_submission.csv`; larger scores should rank items earlier.

The evaluation helper in `eval/avito-ranking/grade.py` sends the CSV bytes to
the private grader configured by `AVITO_GRADER_URL` and returns only the
aggregate NDCG@10 score. `valid.py` checks the output keys and score values.
""",
        encoding="utf-8",
    )
    for name, resource in (
        ("grade.py", "_rdagent_grade.py"),
        ("valid.py", "_rdagent_valid.py"),
    ):
        (eval_dir / name).write_bytes(files("avito_rank").joinpath(resource).read_bytes())
    return bundle_dir

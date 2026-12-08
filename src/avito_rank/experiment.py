"""Trusted evaluation and reproducibility artifacts for experiment runs."""

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import pandas as pd

from avito_rank.metric import mean_ndcg_at_10
from avito_rank.submission import validate_submission

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = Path("configs") / "baseline.yaml"


def _parse_flat_yaml(path: Path) -> dict[str, Any]:
    """Parse the scalar-only project config without a YAML runtime dependency."""
    values: dict[str, Any] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        if value.lower() in {"null", "none"}:
            parsed: Any = None
        elif value.lower() in {"true", "false"}:
            parsed = value.lower() == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                parsed = value.strip("\"'")
        values[key] = parsed
    return values


def _git_revision() -> str | None:
    cwd = Path.cwd().resolve()
    repository = cwd if (cwd / ".git").exists() else _PROJECT_ROOT
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repository,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        # Minimal runtime images may not include Git; retain a stable code ID.
        digest = hashlib.sha256()
        for path in sorted(Path(__file__).parent.glob("*.py")):
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
        return f"sha256:{digest.hexdigest()}"


def evaluate_run(
    predictions: pd.DataFrame, answers: pd.DataFrame, run_dir: Path
) -> float:
    """Validate complete key pairs, score predictions, and save run artifacts."""
    started = time.perf_counter()
    missing = {"search_id", "item_id", "target"}.difference(answers.columns)
    if missing:
        raise ValueError(f"answers is missing required columns: {sorted(missing)}")
    aligned_predictions = validate_submission(
        answers[["search_id", "item_id"]], predictions
    )
    scored = aligned_predictions.merge(
        answers[["search_id", "item_id", "target"]],
        on=["search_id", "item_id"],
        how="left",
        sort=False,
        validate="one_to_one",
    )
    score = mean_ndcg_at_10(scored)

    config_path = Path.cwd() / _DEFAULT_CONFIG
    if not config_path.is_file():
        config_path = _PROJECT_ROOT / _DEFAULT_CONFIG
    config_values = _parse_flat_yaml(config_path)

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_copy = run_dir / "config.yaml"
    config_copy.write_bytes(config_path.read_bytes())
    predictions_path = run_dir / "predictions.parquet"
    answers_path = run_dir / "answers.parquet"
    aligned_predictions.to_parquet(predictions_path, index=False)
    answers.to_parquet(answers_path, index=False)

    elapsed = time.perf_counter() - started
    metadata = {
        "metric": "ndcg@10",
        "score": score,
        "seed": config_values.get("seed"),
        "data_version": config_values.get("data_version"),
        "code_revision": _git_revision(),
        "elapsed_seconds": elapsed,
        "token_cost": config_values.get("token_cost"),
        "config": config_copy.name,
        "config_sha256": hashlib.sha256(config_copy.read_bytes()).hexdigest(),
        "artifacts": {
            "predictions": predictions_path.name,
            "answers": answers_path.name,
        },
    }
    (run_dir / "run.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "run.log").write_text(
        f"metric={metadata['metric']} score={score:.12f} "
        f"elapsed_seconds={elapsed:.6f}\n",
        encoding="utf-8",
    )
    return score

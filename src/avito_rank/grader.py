"""Private HTTP scoring service for agent prediction CSV files."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from avito_rank.experiment import evaluate_run
from avito_rank.submission import validate_submission

_KEY_COLUMNS = ["search_id", "item_id"]
_PREDICTION_COLUMNS = ["search_id", "item_id", "score"]


def create_app(labels_path: Path, run_root: Path) -> FastAPI:
    """Create a grader whose private mount owns labels and answer artifacts."""
    labels_path = Path(labels_path)
    run_root = Path(run_root)
    if not labels_path.is_file():
        raise FileNotFoundError(labels_path)
    labels = pd.read_parquet(labels_path)
    if not {*_KEY_COLUMNS, "target"}.issubset(labels.columns):
        raise ValueError("private labels have an invalid schema")

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/score")
    async def score(request: Request) -> dict[str, float]:
        payload = await request.body()
        try:
            predictions = pd.read_csv(
                BytesIO(payload), dtype={"search_id": "string", "item_id": "string"}
            )
            if list(predictions.columns) != _PREDICTION_COLUMNS:
                raise ValueError("invalid prediction schema")
            validate_submission(labels[_KEY_COLUMNS], predictions)
        except Exception as exc:
            # Never include parser/validator details, which may contain private data.
            raise HTTPException(status_code=422, detail="Invalid prediction CSV") from exc

        try:
            run_dir = run_root / uuid4().hex
            value = evaluate_run(predictions, labels, run_dir)
        except Exception as exc:
            # Evaluation errors are intentionally opaque at the public boundary.
            raise HTTPException(status_code=500, detail="Scoring failed") from exc
        return {"score": float(value)}

    return app

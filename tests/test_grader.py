import math
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from avito_rank.grader import create_app


def _client(tmp_path: Path) -> tuple[TestClient, Path]:
    labels = tmp_path / "dev_labels.parquet"
    pd.DataFrame(
        {
            "search_id": ["s", "s"],
            "item_id": ["a", "b"],
            "target": [1, 2],
        }
    ).to_parquet(labels, index=False)
    run_root = tmp_path / "private-runs"
    return TestClient(create_app(labels, run_root)), run_root


def test_health_is_available_without_exposing_labels(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert "target" not in response.text


def test_score_returns_exact_metric_and_keeps_answer_artifacts_private(tmp_path: Path) -> None:
    client, run_root = _client(tmp_path)
    response = client.post(
        "/score",
        content=b"search_id,item_id,score\ns,a,2\ns,b,1\n",
        headers={"content-type": "text/csv"},
    )
    expected = (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert response.status_code == 200
    assert response.json()["score"] == expected
    assert set(response.json()) == {"score"}
    assert (run_root / "answers.parquet").exists() is False
    answers = list(run_root.glob("*/answers.parquet"))
    assert len(answers) == 1
    assert set(pd.read_parquet(answers[0])["target"]) == {1, 2}


def test_malformed_predictions_are_rejected_without_label_details(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)
    cases = [
        b"not,csv\njust,values\n",
        b"search_id,item_id,score\ns,a,1\ns,a,2\n",
        b"search_id,item_id,score\ns,a,nan\ns,b,1\n",
        b"search_id,item_id,score\ns,a,inf\ns,b,1\n",
        b"search_id,item_id,score\ns,a,1\n",
    ]
    for content in cases:
        response = client.post(
            "/score", content=content, headers={"content-type": "text/csv"}
        )
        assert response.status_code == 422
        assert response.json() == {"detail": "Invalid prediction CSV"}

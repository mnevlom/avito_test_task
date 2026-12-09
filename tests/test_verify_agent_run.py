import hashlib
import json
import math
from pathlib import Path

from avito_rank.verify_agent_run import build_report, main


def _grader_call(root: Path, call_id: str, score: object, predictions: bytes = b"parquet") -> Path:
    call = root / call_id
    call.mkdir(parents=True)
    (call / "predictions.parquet").write_bytes(predictions)
    (call / "run.json").write_text(
        json.dumps(
            {
                "metric": "ndcg@10",
                "score": score,
                "artifacts": {"predictions": "predictions.parquet"},
            }
        ),
        encoding="utf-8",
    )
    return call


def test_report_counts_valid_grader_calls_and_hashes_predictions(tmp_path: Path) -> None:
    grader_runs = tmp_path / "private" / "runs"
    grader_runs.mkdir(parents=True)
    _grader_call(grader_runs, "call-001", 0.62, b"first")
    _grader_call(grader_runs, "call-002", 0.91, b"second")

    report = build_report(grader_runs)

    assert report == {
        "best_grader_call_score": 0.91,
        "successful_calls": 2,
        "grader_calls": [
            {
                "call_id": "call-001",
                "score": 0.62,
                "predictions_sha256": hashlib.sha256(b"first").hexdigest(),
            },
            {
                "call_id": "call-002",
                "score": 0.91,
                "predictions_sha256": hashlib.sha256(b"second").hexdigest(),
            },
        ],
        "selected_pipeline_verified": False,
    }


def test_report_has_explicit_empty_state(tmp_path: Path) -> None:
    report = build_report(tmp_path)

    assert report["best_grader_call_score"] is None
    assert report["successful_calls"] == 0
    assert report["grader_calls"] == []
    assert report["selected_pipeline_verified"] is False


def test_report_ignores_malformed_out_of_range_and_missing_artifacts(tmp_path: Path) -> None:
    grader_runs = tmp_path / "runs"
    grader_runs.mkdir()
    _grader_call(grader_runs, "valid", 0.5)
    malformed = grader_runs / "malformed"
    malformed.mkdir()
    (malformed / "run.json").write_text("{nope", encoding="utf-8")
    (malformed / "predictions.parquet").write_bytes(b"not-used")
    missing = grader_runs / "missing"
    missing.mkdir()
    (missing / "run.json").write_text(json.dumps({"score": 0.8}), encoding="utf-8")
    for call_id, score in (
        ("nan", math.nan),
        ("negative", -0.01),
        ("too-high", 1.01),
        ("huge", 10**1000),
        ("boolean", True),
    ):
        _grader_call(grader_runs, call_id, score)

    report = build_report(grader_runs)

    assert report["successful_calls"] == 1
    assert [call["call_id"] for call in report["grader_calls"]] == ["valid"]
    assert report["best_grader_call_score"] == 0.5


def test_cli_writes_public_report_without_private_answer_fields(tmp_path: Path) -> None:
    agent_run = tmp_path / "public"
    agent_run.mkdir()
    grader_runs = tmp_path / "private"
    grader_runs.mkdir()
    _grader_call(grader_runs, "call-1", 0.75)

    assert main(["--agent-run-dir", str(agent_run), "--grader-run-dir", str(grader_runs)]) == 0

    report_text = (agent_run / "grader_verification.json").read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report["best_grader_call_score"] == 0.75
    assert "answers" not in report_text
    assert "labels" not in report_text


def test_symlinked_call_or_artifact_is_ignored(tmp_path: Path) -> None:
    grader_runs = tmp_path / "runs"
    grader_runs.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "predictions.parquet").write_bytes(b"outside")
    (outside / "run.json").write_text(
        json.dumps({"metric": "ndcg@10", "score": 1.0}), encoding="utf-8"
    )
    try:
        (grader_runs / "linked-call").symlink_to(outside, target_is_directory=True)
        artifact = grader_runs / "artifact-link"
        artifact.mkdir()
        (artifact / "run.json").write_text(
            json.dumps({"metric": "ndcg@10", "score": 1.0}), encoding="utf-8"
        )
        (artifact / "predictions.parquet").symlink_to(outside / "predictions.parquet")
    except OSError:
        return

    report = build_report(grader_runs)

    assert report["successful_calls"] == 0
    assert report["best_grader_call_score"] is None

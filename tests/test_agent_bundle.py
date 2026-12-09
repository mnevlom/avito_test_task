from pathlib import Path
from importlib.resources import files
import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pandas as pd
import pytest

from avito_rank.agent_bundle import build_agent_bundle


def test_bundle_has_rd_agent_layout_and_preserves_day_three_keys(tmp_path: Path) -> None:
    prepared = tmp_path / "prepared"
    (prepared / "public").mkdir(parents=True)
    (prepared / "private").mkdir()
    pd.DataFrame(
        {
            "search_id": ["s0", "s1"],
            "item_id": ["i0", "i1"],
            "day": [0, 2],
            "target": [1, 0],
            "feature": [10.5, 20.5],
        }
    ).to_parquet(prepared / "public" / "train.parquet", index=False)
    pd.DataFrame(
        {
            "search_id": ["s3", "s3"],
            "item_id": ["i1", "i2"],
            "day": [3, 3],
            "feature": [30.5, 40.5],
        }
    ).to_parquet(prepared / "public" / "dev.parquet", index=False)

    bundle = build_agent_bundle(prepared, tmp_path / "bundle")
    task = bundle / "avito-ranking"
    train = pd.read_csv(task / "train" / "train.csv", dtype={"search_id": str, "item_id": str})
    test = pd.read_csv(task / "test" / "test.csv", dtype={"search_id": str, "item_id": str})
    sample = pd.read_csv(task / "sample_submission.csv", dtype={"search_id": str, "item_id": str})

    assert set(train.columns) == {"search_id", "item_id", "day", "target", "feature"}
    assert "target" not in test.columns
    assert test[["search_id", "item_id"]].values.tolist() == [["s3", "i1"], ["s3", "i2"]]
    assert sample.to_dict("records") == [
        {"search_id": "s3", "item_id": "i1", "score": 0},
        {"search_id": "s3", "item_id": "i2", "score": 0},
    ]
    assert (task / "description.md").is_file()
    assert (task / "metric.py").read_bytes() == files("avito_rank").joinpath("metric.py").read_bytes()
    assert (bundle / "eval" / "avito-ranking" / "grade.py").is_file()
    assert (bundle / "eval" / "avito-ranking" / "valid.py").is_file()


def test_generated_description_requires_leakage_safe_validation_and_private_grading(
    tmp_path: Path,
) -> None:
    prepared = tmp_path / "prepared"
    (prepared / "public").mkdir(parents=True)
    pd.DataFrame(
        {"search_id": ["s0"], "item_id": ["i0"], "day": [0], "target": [1]}
    ).to_parquet(prepared / "public" / "train.parquet", index=False)
    pd.DataFrame(
        {"search_id": ["s3"], "item_id": ["i3"], "day": [3]}
    ).to_parquet(prepared / "public" / "dev.parquet", index=False)

    bundle = build_agent_bundle(prepared, tmp_path / "bundle")
    description = (bundle / "avito-ranking" / "description.md").read_text(encoding="utf-8")

    for requirement in (
        "days 0–1",
        "day 2",
        "mean NDCG@10",
        "linear target gain",
        "ascending string representation of `item_id`",
        "fold-local",
        "out-of-fold",
        "group-aware",
        "keep all rows for a `search_id` together",
        "target values are 0, 1, and 3",
        "contacts have weight 3",
        "calibration",
        "private grader",
        "self-reported scores",
        "placeholder scores",
        "first complete, validated candidate",
        "XGBoost with CUDA support",
    ):
        assert requirement in description


def test_bundle_contains_no_private_files_or_dev_labels(tmp_path: Path) -> None:
    prepared = tmp_path / "prepared"
    (prepared / "public").mkdir(parents=True)
    (prepared / "private").mkdir()
    pd.DataFrame(
        {"search_id": ["day3"], "item_id": ["item"], "day": [3], "feature": [1.0]}
    ).to_parquet(prepared / "public" / "dev.parquet", index=False)
    pd.DataFrame(
        {"search_id": ["s0"], "item_id": ["i0"], "day": [0], "target": [1], "feature": [1.0]}
    ).to_parquet(prepared / "public" / "train.parquet", index=False)
    pd.DataFrame(
        {"search_id": ["day4-secret"], "item_id": ["private-item"], "target": [3]}
    ).to_parquet(prepared / "private" / "dev_labels.parquet", index=False)

    bundle = build_agent_bundle(prepared, tmp_path / "bundle")
    files = [path for path in bundle.rglob("*") if path.is_file()]
    assert all("private" not in path.relative_to(bundle).parts for path in files)
    assert all("dev_labels" not in path.name for path in files)
    assert all(b"day3-secret" not in path.read_bytes() for path in files)
    assert all(b"private-item" not in path.read_bytes() for path in files)
    for script in (bundle / "eval" / "avito-ranking").glob("*.py"):
        assert b"target" not in script.read_bytes()


def test_bundle_refuses_nonempty_destination_to_prevent_stale_private_files(tmp_path: Path) -> None:
    prepared = tmp_path / "prepared"
    (prepared / "public").mkdir(parents=True)
    pd.DataFrame(
        {"search_id": ["s"], "item_id": ["i"], "day": [3], "feature": [1.0]}
    ).to_parquet(prepared / "public" / "dev.parquet", index=False)
    pd.DataFrame(
        {"search_id": ["s0"], "item_id": ["i0"], "day": [0], "target": [1]}
    ).to_parquet(prepared / "public" / "train.parquet", index=False)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "old_answers.parquet").write_bytes(b"private")

    with pytest.raises(FileExistsError, match="must be empty"):
        build_agent_bundle(prepared, bundle)


def test_rdagent_grade_cli_posts_submission_and_emits_expected_json(tmp_path: Path) -> None:
    received: list[bytes] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"score":0.75}')

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        prepared = tmp_path / "prepared"
        (prepared / "public").mkdir(parents=True)
        pd.DataFrame(
            {"search_id": ["s0"], "item_id": ["i0"], "day": [0], "target": [1], "feature": [1.0]}
        ).to_parquet(prepared / "public" / "train.parquet", index=False)
        pd.DataFrame(
            {"search_id": ["s"], "item_id": ["i"], "day": [3], "feature": [1.0]}
        ).to_parquet(prepared / "public" / "dev.parquet", index=False)
        bundle = build_agent_bundle(prepared, tmp_path / "bundle")
        eval_dir = bundle / "eval" / "avito-ranking"
        submission = b"search_id,item_id,score\ns,i,0.5\n"
        (eval_dir / "submission.csv").write_bytes(submission)
        env = os.environ.copy()
        env["AVITO_GRADER_URL"] = f"http://127.0.0.1:{server.server_port}/score"
        result = subprocess.run(
            [sys.executable, "grade.py"],
            cwd=eval_dir,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(result.stdout) == {"competition_id": "avito-ranking", "score": 0.75}
        assert received == [submission]
    finally:
        server.shutdown()
        thread.join()

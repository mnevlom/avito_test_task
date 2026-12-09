"""Verify private grader call artifacts without reading grader answers."""

import argparse
import hashlib
import json
import math
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

_REPORT_NAME = "grader_verification.json"
_PREDICTIONS_NAME = "predictions.parquet"


def _regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False


def _valid_call(call_dir: Path) -> dict[str, Any] | None:
    run_path = call_dir / "run.json"
    predictions_path = call_dir / _PREDICTIONS_NAME
    if not _regular_file(run_path) or not _regular_file(predictions_path):
        return None

    try:
        metadata = json.loads(run_path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
        if not isinstance(metadata, dict):
            return None
        score = metadata.get("score")
        artifacts = metadata.get("artifacts")
        if (
            metadata.get("metric") != "ndcg@10"
            or not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not 0 <= score <= 1
            or not math.isfinite(score)
            or not isinstance(artifacts, dict)
            or artifacts.get("predictions") != _PREDICTIONS_NAME
        ):
            return None
        digest = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError, RecursionError):
        return None

    return {
        "call_id": call_dir.name,
        "score": score,
        "predictions_sha256": digest,
    }


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON numeric constant: {value}")


def build_report(grader_run_dir: Path) -> dict[str, Any]:
    """Return a report for direct child grader-call directories only."""
    grader_run_dir = Path(grader_run_dir)
    try:
        if grader_run_dir.is_symlink() or not grader_run_dir.is_dir():
            candidates: list[Path] = []
        else:
            candidates = sorted(grader_run_dir.iterdir(), key=lambda path: path.name)
    except OSError:
        candidates = []

    calls: list[dict[str, Any]] = []
    for candidate in candidates:
        try:
            if candidate.is_symlink() or not stat.S_ISDIR(candidate.lstat().st_mode):
                continue
        except OSError:
            continue
        call = _valid_call(candidate)
        if call is not None:
            calls.append(call)

    best_score = max((call["score"] for call in calls), default=None)
    return {
        "best_grader_call_score": best_score,
        "successful_calls": len(calls),
        "grader_calls": calls,
        "selected_pipeline_verified": False,
    }


def _write_report(agent_run_dir: Path, report: dict[str, Any]) -> None:
    agent_run_dir = Path(agent_run_dir)
    if agent_run_dir.is_symlink() or not agent_run_dir.is_dir():
        raise ValueError("agent run directory must be an existing real directory")

    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=".grader_verification-", suffix=".tmp", dir=agent_run_dir
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as output:
            output.write(payload)
        os.replace(temporary_name, agent_run_dir / _REPORT_NAME)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-run-dir", required=True, type=Path)
    parser.add_argument("--grader-run-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        _write_report(args.agent_run_dir, build_report(args.grader_run_dir))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

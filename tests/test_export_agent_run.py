from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from avito_rank.export_agent_run import export_run


class MemoryStorage:
    messages: dict[str, list[object]] = {}
    tags_read: list[str] = []

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def iter_msg(self, tag: str) -> list[object]:
        self.tags_read.append(tag)
        return iter(self.messages.get(tag, []))


def _experiment(*, result: object, files: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        result=result,
        experiment_workspace=SimpleNamespace(file_dict=files),
    )


def test_exports_sota_score_history_and_only_allowlisted_pipeline_files(tmp_path: Path) -> None:
    MemoryStorage.tags_read = []
    best = _experiment(
        result={"ensemble": 0.81},
        files={
            "main.py": "print('pipeline')\n",
            "features/feature_engineering.py": "def features(): pass\n",
            "config/model.yaml": "model: ranker\n",
            "settings.py": "API_KEY = 'should not be archived'\n",
            "run.log": "private log content\n",
            "../escape.py": "bad path\n",
        },
    )
    earlier = _experiment(result={"ensemble": 0.77}, files={})
    trace = SimpleNamespace(
        hist=[
            (earlier, SimpleNamespace(decision=False)),
            (best, SimpleNamespace(decision=True)),
        ]
    )
    MemoryStorage.messages = {
        "trace": [SimpleNamespace(content=trace)],
        "SOTA experiment": [SimpleNamespace(content=best)],
    }

    output = tmp_path / "summary"
    summary = export_run(tmp_path, output, storage_factory=MemoryStorage)

    assert MemoryStorage.tags_read == ["trace", "SOTA experiment"]
    assert summary["status"] == "complete"
    assert summary["score"] == {"ensemble": 0.81}
    assert summary["score_source"] == "rdagent_trace"
    assert summary["score_verified"] is False
    assert summary["history"] == [
        {"iteration": 1, "score": {"ensemble": 0.77}, "decision": False},
        {"iteration": 2, "score": {"ensemble": 0.81}, "decision": True},
    ]
    archived = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    assert "artifacts/main.py" in archived
    assert "artifacts/features/feature_engineering.py" in archived
    assert "artifacts/config/model.yaml" in archived
    assert "artifacts/settings.py" not in archived
    assert "artifacts/run.log" not in archived
    assert all("should not be archived" not in path.read_text(encoding="utf-8") for path in output.rglob("*.py"))
    assert json.loads((output / "summary.json").read_text(encoding="utf-8"))["status"] == "complete"


def test_records_partial_status_and_missing_fields_when_run_has_no_sota(tmp_path: Path) -> None:
    MemoryStorage.tags_read = []
    MemoryStorage.messages = {
        "trace": [SimpleNamespace(content=SimpleNamespace(hist=[]))],
        "SOTA experiment": [SimpleNamespace(content=None)],
    }

    summary = export_run(tmp_path, tmp_path / "summary", storage_factory=MemoryStorage)

    assert summary["status"] == "partial"
    assert summary["score_source"] is None
    assert summary["score_verified"] is False
    assert summary["missing"] == ["best_experiment", "pipeline_files", "score", "history"]
    assert summary["history"] == []
    assert not list((tmp_path / "summary" / "artifacts").rglob("*"))


def test_skips_sensitive_named_and_secret_bearing_files(tmp_path: Path) -> None:
    MemoryStorage.messages = {
        "trace": [SimpleNamespace(content=SimpleNamespace(hist=[]))],
        "SOTA experiment": [
            SimpleNamespace(
                content=_experiment(
                    result=0.5,
                    files={
                        "model.py": "model = 'safe'\n",
                        "api_config.yaml": "api_key: do-not-export-this\n",
                        "private/credentials.json": '{"token":"do-not-export-this"}',
                    },
                )
            )
        ],
    }

    summary = export_run(tmp_path, tmp_path / "summary", storage_factory=MemoryStorage)

    artifact_files = [path for path in (tmp_path / "summary" / "artifacts").rglob("*") if path.is_file()]
    assert [path.name for path in artifact_files] == ["model.py"]
    assert summary["status"] == "partial"
    assert "pipeline_files" not in summary["missing"]


def test_storage_read_failure_is_recorded_without_exposing_exception_text(tmp_path: Path) -> None:
    class BrokenStorage(MemoryStorage):
        def iter_msg(self, tag: str) -> list[object]:
            raise RuntimeError("could contain source or credentials")

    summary = export_run(tmp_path, tmp_path / "summary", storage_factory=BrokenStorage)
    saved = (tmp_path / "summary" / "summary.json").read_text(encoding="utf-8")

    assert summary["status"] == "partial"
    assert summary["read_errors"] == ["trace", "SOTA experiment"]
    assert "could contain source" not in saved

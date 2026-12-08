from __future__ import annotations

from pathlib import Path

import avito_rank.grader_server as grader_server


def test_main_reads_paths_from_environment_and_starts_http_server(
    monkeypatch, tmp_path: Path
) -> None:
    labels_path = tmp_path / "labels.parquet"
    run_root = tmp_path / "grader-runs"
    calls: list[tuple[object, dict[str, object]]] = []
    app = object()

    monkeypatch.setenv("AVITO_LABELS_PATH", str(labels_path))
    monkeypatch.setenv("AVITO_GRADER_RUN_ROOT", str(run_root))
    monkeypatch.setenv("AVITO_GRADER_HOST", "0.0.0.0")
    monkeypatch.setenv("AVITO_GRADER_PORT", "8123")
    monkeypatch.setattr(grader_server, "create_app", lambda labels, runs: (labels, runs, app))
    monkeypatch.setattr(
        grader_server.uvicorn,
        "run",
        lambda value, **kwargs: calls.append((value, kwargs)),
    )

    grader_server.main()

    assert calls == [
        (
            (labels_path, run_root, app),
            {"host": "0.0.0.0", "port": 8123},
        )
    ]


def test_main_requires_private_path_configuration(monkeypatch) -> None:
    monkeypatch.delenv("AVITO_LABELS_PATH", raising=False)
    monkeypatch.delenv("AVITO_GRADER_RUN_ROOT", raising=False)

    try:
        grader_server.main()
    except RuntimeError as exc:
        assert "AVITO_LABELS_PATH" in str(exc)
        assert "AVITO_GRADER_RUN_ROOT" in str(exc)
    else:
        raise AssertionError("missing grader paths must be rejected")

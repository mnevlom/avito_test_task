"""Export a small, readable summary from an RD-Agent run directory.

Only the ``trace`` and ``SOTA experiment`` FileStorage tags are read. The
exporter never copies log files or serializes arbitrary RD-Agent objects.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Callable


_ALLOWED_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".toml", ".ini", ".cfg"}
_PIPELINE_MARKERS = {
    "config",
    "pipeline",
    "feature",
    "model",
    "hyperparam",
    "dataloader",
    "data_load",
    "preprocess",
    "ensemble",
    "train",
    "submission",
}
_SENSITIVE_PATH_MARKERS = {
    ".env",
    "auth",
    "credential",
    "key",
    "password",
    "secret",
    "setting",
    "token",
    "log",
    "test",
}
_SENSITIVE_ASSIGNMENT = re.compile(
    r"(?im)(?:api[_-]?key|api[_-]?token|password|passwd|secret|credential|authorization)"
    r"\s*[:=]\s*['\"]?\S+"
)
_MAX_ARTIFACT_BYTES = 2 * 1024 * 1024


def _latest_content(storage: Any, tag: str) -> tuple[Any | None, Any | None, bool]:
    selected = None
    selected_message = None
    try:
        for message in storage.iter_msg(tag=tag):
            content = getattr(message, "content", None)
            if content is not None:
                selected = content
                selected_message = message
        return selected, selected_message, False
    except Exception:
        # Exceptions can contain paths or source text; report only the tag.
        return selected, selected_message, True


def _get(value: Any, name: str, default: Any = None) -> Any:
    try:
        return getattr(value, name, default)
    except Exception:
        return default


def _json_safe(value: Any, depth: int = 0) -> Any:
    """Convert common score types without falling back to arbitrary repr()."""
    if depth > 8:
        return {"type": type(value).__name__, "omitted": "maximum depth reached"}
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth + 1) for item in value]
    item = _get(value, "item")
    if callable(item):
        try:
            scalar = item()
            if scalar is not value:
                return _json_safe(scalar, depth + 1)
        except Exception:
            pass
    to_dict = _get(value, "to_dict")
    if callable(to_dict):
        try:
            return _json_safe(to_dict(orient="split"), depth + 1)
        except TypeError:
            try:
                return _json_safe(to_dict(), depth + 1)
            except Exception:
                pass
        except Exception:
            pass
    return {"type": f"{type(value).__module__}.{type(value).__name__}", "value": None}


def _experiment_score(experiment: Any) -> Any:
    result = _get(experiment, "result")
    if result is None:
        running_info = _get(experiment, "running_info")
        result = _get(running_info, "result")
    return _json_safe(result) if result is not None else None


def _extract_history(trace: Any) -> tuple[list[dict[str, Any]], bool]:
    hist = _get(trace, "hist")
    if not isinstance(hist, (list, tuple)) or not hist:
        return [], False
    history: list[dict[str, Any]] = []
    for index, record in enumerate(hist, start=1):
        experiment = record[0] if isinstance(record, (list, tuple)) and record else None
        feedback = record[1] if isinstance(record, (list, tuple)) and len(record) > 1 else None
        decision = _get(feedback, "decision")
        history.append(
            {
                "iteration": index,
                "score": _experiment_score(experiment) if experiment is not None else None,
                "decision": decision if isinstance(decision, bool) else None,
            }
        )
    has_readable_entry = any(
        isinstance(record, (list, tuple)) and bool(record) and record[0] is not None for record in hist
    )
    return history, has_readable_entry


def _is_sensitive_path(path: PurePosixPath) -> bool:
    for part in path.parts:
        lowered = part.casefold()
        if part.startswith("."):
            return True
        if any(marker in lowered for marker in _SENSITIVE_PATH_MARKERS):
            return True
    return False


def _is_pipeline_path(path: PurePosixPath) -> bool:
    if path.suffix.casefold() not in _ALLOWED_SUFFIXES or _is_sensitive_path(path):
        return False
    if path.name.casefold() == "main.py":
        return True
    return any(marker in part.casefold() for part in path.parts for marker in _PIPELINE_MARKERS)


def _workspace_file_dict(experiment: Any) -> dict[str, Any]:
    workspace = _get(experiment, "experiment_workspace")
    files = _get(workspace, "file_dict")
    return files if isinstance(files, dict) else {}


def _export_pipeline_files(experiment: Any, output: Path) -> tuple[list[str], list[str]]:
    exported: list[str] = []
    omitted: list[str] = []
    artifacts = output / "artifacts"
    for original_name, content in _workspace_file_dict(experiment).items():
        normalized = str(original_name).replace("\\", "/")
        relative = PurePosixPath(normalized)
        if relative.is_absolute() or ".." in relative.parts or not _is_pipeline_path(relative):
            continue
        if not isinstance(content, (str, bytes)):
            omitted.append(normalized)
            continue
        encoded = content.encode("utf-8") if isinstance(content, str) else content
        if len(encoded) > _MAX_ARTIFACT_BYTES or _SENSITIVE_ASSIGNMENT.search(encoded.decode("utf-8", errors="replace")):
            omitted.append(normalized)
            continue
        target = artifacts.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(encoded)
        exported.append(relative.as_posix())
    return sorted(exported), sorted(omitted)


def _write_readme(output: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# RD-Agent run summary",
        "",
        f"Status: **{summary['status']}**",
        "",
        f"Storage: `{summary['storage_path']}`",
        f"Best experiment source: `{summary['best_experiment_source']}`",
        "",
        "## RD-Agent reported score (unverified)",
        "",
        "```json",
        json.dumps(summary["score"], ensure_ascii=False, indent=2, allow_nan=False),
        "```",
        "",
        f"History entries: {len(summary['history'])}",
        "",
        "## Exported pipeline files",
        "",
    ]
    lines.extend(f"- `{name}`" for name in summary["artifacts"])
    if not summary["artifacts"]:
        lines.append("- None found")
    if summary["omitted_artifacts"]:
        lines.extend(["", "## Omitted candidate files", ""])
        lines.extend(f"- `{name}`" for name in summary["omitted_artifacts"])
    if summary["missing"]:
        lines.extend(["", "## Missing fields", ""])
        lines.extend(f"- `{name}`" for name in summary["missing"])
    if summary["read_errors"]:
        lines.extend(["", "## Storage read issues", ""])
        for issue in summary["read_errors"]:
            if issue == "FileStorage unavailable":
                lines.append("- RD-Agent FileStorage is unavailable in this environment")
            else:
                lines.append(f"- Could not read the `{issue}` tag")
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_run(
    run_root: str | Path,
    output: str | Path,
    *,
    storage_factory: Callable[[str | Path], Any] | None = None,
) -> dict[str, Any]:
    """Export available SOTA code, score, and trace history into a new directory."""
    run_root = Path(run_root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if not run_root.is_dir():
        raise FileNotFoundError(f"run root does not exist: {run_root}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"export output must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    storage_path = run_root / "log" if (run_root / "log").is_dir() else run_root
    if storage_factory is None:
        try:
            from rdagent.log.storage import FileStorage

            storage_factory = FileStorage
        except Exception:
            storage_factory = None

    trace = None
    best = None
    best_message = None
    read_errors: list[str] = []
    if storage_factory is None:
        read_errors = ["FileStorage unavailable"]
    else:
        try:
            storage = storage_factory(storage_path)
        except Exception:
            storage = None
            read_errors = ["trace", "SOTA experiment"]
        if storage is not None:
            trace, _, trace_error = _latest_content(storage, "trace")
            best, best_message, sota_error = _latest_content(storage, "SOTA experiment")
            if trace_error:
                read_errors.append("trace")
            if sota_error:
                read_errors.append("SOTA experiment")
            if best is None and trace is not None:
                getter = _get(trace, "sota_experiment")
                if callable(getter):
                    try:
                        best = getter(search_type="all")
                    except Exception:
                        pass

    artifacts: list[str] = []
    omitted_artifacts: list[str] = []
    if best is not None:
        artifacts, omitted_artifacts = _export_pipeline_files(best, output)
    history, has_history = _extract_history(trace) if trace is not None else ([], False)
    score = _experiment_score(best) if best is not None else None

    missing: list[str] = []
    if best is None:
        missing.append("best_experiment")
    if not artifacts:
        missing.append("pipeline_files")
    if score is None:
        missing.append("score")
    if not has_history:
        missing.append("history")
    summary = {
        "status": "complete" if not missing and not read_errors else "partial",
        "run_root": str(run_root),
        "storage_path": str(storage_path),
        "best_experiment_source": (
            "SOTA experiment tag" if best_message is not None else "trace fallback" if best is not None else None
        ),
        "best_experiment_timestamp": _get(best_message, "timestamp").isoformat()
        if isinstance(_get(best_message, "timestamp"), datetime)
        else None,
        "score": score,
        "score_source": "rdagent_trace" if score is not None else None,
        "score_verified": False,
        "history": history,
        "artifacts": artifacts,
        "omitted_artifacts": omitted_artifacts,
        "missing": missing,
        "read_errors": read_errors,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_readme(output, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path, help="Host-mounted RD-Agent run directory")
    parser.add_argument("--output", required=True, type=Path, help="New, empty directory for readable artifacts")
    args = parser.parse_args(argv)
    try:
        summary = export_run(args.run_root, args.output)
    except (OSError, ValueError) as exc:
        print(f"RD-Agent export failed: {exc}", file=sys.stderr)
        return 2
    print(f"RD-Agent export status: {summary['status']} ({args.output})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

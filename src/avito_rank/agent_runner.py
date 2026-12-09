"""Run RD-Agent through a per-run accounting proxy with a wall-clock limit."""

from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


GATEWAY_URL = "http://127.0.0.1:8091"


def _read_usage() -> dict[str, Any]:
    request = urllib.request.Request(f"{GATEWAY_URL}/usage")
    with urllib.request.urlopen(request, timeout=2) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise RuntimeError("gateway returned invalid usage data")
    return value


def _terminate(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def _wait_for_gateway(process: subprocess.Popen[str], timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("accounting gateway exited before becoming ready")
        try:
            with urllib.request.urlopen(f"{GATEWAY_URL}/health", timeout=1) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError):
            time.sleep(0.2)
    raise RuntimeError("accounting gateway did not become ready")


def _write_artifact(run_dir: Path, payload: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"agent-usage-{payload['run_id']}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def _agent_child_environment(environment: dict[str, str], client_key: str) -> dict[str, str]:
    child_env = dict(environment)
    child_env.pop("GPT2GIGA_API_KEY", None)
    child_env["OPENAI_API_BASE"] = f"{GATEWAY_URL}/v1"
    child_env["OPENAI_API_KEY"] = client_key
    return child_env


def run_agent(command: list[str], *, env: dict[str, str] | None = None) -> int:
    environment = dict(os.environ if env is None else env)
    seconds_value = environment.get("AVITO_RUN_SECONDS", "").strip()
    token_budget_value = environment.get("AVITO_TOKEN_BUDGET", "").strip()
    if not seconds_value or not token_budget_value:
        raise ValueError("AVITO_RUN_SECONDS and AVITO_TOKEN_BUDGET must be set explicitly")
    seconds = int(seconds_value)
    token_budget = int(token_budget_value)
    request_bytes = int(environment.get("AVITO_MAX_REQUEST_BYTES", "262144"))
    completion_tokens = int(environment.get("AVITO_MAX_COMPLETION_TOKENS", "8192"))
    client_key = secrets.token_urlsafe(32)
    upstream_key = environment.get("GPT2GIGA_API_KEY", "")
    upstream_base_url = environment.get("AVITO_UPSTREAM_API_BASE", "")
    if min(seconds, token_budget, request_bytes, completion_tokens) <= 0:
        raise ValueError("wall-clock and token limits must be positive")
    if not upstream_key or not upstream_base_url:
        raise RuntimeError("upstream gateway credentials and URL must be configured")
    if not command:
        raise ValueError("an agent command is required after --")

    run_id = uuid.uuid4().hex
    gateway_env = dict(environment)
    gateway_env["AVITO_TOKEN_BUDGET"] = str(token_budget)
    gateway_env["AVITO_MAX_REQUEST_BYTES"] = str(request_bytes)
    gateway_env["AVITO_MAX_COMPLETION_TOKENS"] = str(completion_tokens)
    gateway_env["AVITO_GATEWAY_CLIENT_KEY"] = client_key
    gateway = subprocess.Popen(
        [sys.executable, "-m", "avito_rank.token_gateway"],
        env=gateway_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        text=True,
    )
    started = time.monotonic()
    wall_started = datetime.now(timezone.utc)
    agent: subprocess.Popen[str] | None = None
    termination_reason = "gateway_error"
    exit_code = 1
    usage: dict[str, Any] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "request_count": 0,
        "accounting_complete": False,
        "termination_reason": "usage_unavailable",
    }
    try:
        _wait_for_gateway(gateway)
        agent_env = _agent_child_environment(environment, client_key)
        agent_env["AVITO_TOKEN_BUDGET"] = str(token_budget)
        agent_env["AVITO_RUN_SECONDS"] = str(seconds)
        agent_workdir = Path(environment.get("AVITO_AGENT_WORKDIR", "/workspace/runs"))
        agent_workdir.mkdir(parents=True, exist_ok=True)
        agent_home = Path(agent_env.get("HOME", str(agent_workdir / "home")))
        agent_home.mkdir(parents=True, exist_ok=True)
        if os.geteuid() == 0:
            agent_workdir.chmod(0o777)
            agent_home.chmod(0o777)
        agent_env["HOME"] = str(agent_home)
        agent = subprocess.Popen(
            command,
            env=agent_env,
            cwd=agent_workdir,
            stdout=None,
            stderr=None,
            start_new_session=True,
            text=True,
            user=10001 if os.geteuid() == 0 else None,
            group=10001 if os.geteuid() == 0 else None,
            extra_groups=[] if os.geteuid() == 0 else None,
        )
        deadline = time.monotonic() + seconds
        while agent.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate(agent)
                termination_reason = "wall_time_limit"
                exit_code = 124
                break
            try:
                current_usage = _read_usage()
            except (OSError, urllib.error.URLError, ValueError, RuntimeError):
                _terminate(agent)
                termination_reason = "usage_unavailable"
                exit_code = 125
                break
            run_stop = current_usage.get("termination_reason")
            if run_stop in {"token_budget_limit", "usage_unavailable", "upstream_error"}:
                _terminate(agent)
                termination_reason = str(run_stop)
                exit_code = 124 if run_stop == "token_budget_limit" else 125
                break
            time.sleep(min(1.0, remaining))
        else:
            exit_code = agent.returncode or 0
            termination_reason = "completed" if exit_code == 0 else "agent_failed"
        try:
            usage = _read_usage()
        except (OSError, urllib.error.URLError, ValueError, RuntimeError):
            termination_reason = "usage_unavailable"
        if usage.get("termination_reason") == "token_budget_limit":
            termination_reason = "token_budget_limit"
            exit_code = 124
        elif usage.get("termination_reason") in {"usage_unavailable", "upstream_error"}:
            termination_reason = str(usage["termination_reason"])
            exit_code = 125
    except Exception:
        termination_reason = "gateway_error"
        exit_code = 125
        raise
    finally:
        if agent is not None:
            _terminate(agent)
        _terminate(gateway)
        duration = time.monotonic() - started
        usage.pop("token_budget", None)
        artifact = {
            "run_id": run_id,
            "started_at": wall_started.isoformat(),
            "duration_seconds": round(duration, 3),
            "wall_time_limit_seconds": seconds,
            "token_limit": token_budget,
        "max_request_bytes": request_bytes,
        "max_completion_tokens": completion_tokens,
            "termination_reason": termination_reason,
            "agent_exit_code": exit_code,
            "command": command,
            "usage": usage,
        }
        artifact_path = _write_artifact(Path(environment.get("AVITO_RUN_ARTIFACT_DIR", "/workspace/runs")), artifact)
        print(f"Agent run record: {artifact_path}", flush=True)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "--":
        arguments = arguments[1:]
    return run_agent(arguments)


if __name__ == "__main__":
    raise SystemExit(main())

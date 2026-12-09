from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from avito_rank.token_gateway import _read_limited_body, create_app


def build_client(handler, *, budget: int = 20) -> TestClient:
    transport = httpx.MockTransport(handler)
    upstream = httpx.AsyncClient(transport=transport)
    app = create_app(
        upstream_base_url="http://upstream/v1",
        client_api_key="client-secret",
        upstream_api_key="local-secret",
        token_budget=budget,
        max_request_bytes=32_768,
        max_completion_tokens=2_048,
        client=upstream,
    )
    return TestClient(app)


def test_counts_chat_and_embedding_usage_and_refuses_after_budget_exhaustion() -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7}},
            )
        return httpx.Response(200, json={"data": [], "usage": {"prompt_tokens": 5, "total_tokens": 5}})

    with build_client(upstream, budget=10) as client:
        headers = {"Authorization": "Bearer client-secret"}
        chat = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
        )
        embed = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": "test-embedding", "input": "hello"},
        )
        blocked = client.post(
            "/v1/embeddings",
            headers=headers,
            json={"model": "test-embedding", "input": "again"},
        )
        usage = client.get("/usage").json()

    assert chat.status_code == 200
    assert embed.status_code == 429
    assert blocked.status_code == 429
    assert usage["total_tokens"] == 12
    assert usage["prompt_tokens"] == 9
    assert usage["completion_tokens"] == 3
    assert usage["termination_reason"] == "token_budget_limit"


def test_local_embeddings_stay_offline_and_do_not_spend_provider_tokens() -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"local embedding request reached provider: {request.url}")

    app = create_app(
        upstream_base_url="http://upstream/v1",
        client_api_key="client-secret",
        upstream_api_key="local-secret",
        token_budget=20,
        max_request_bytes=32_768,
        max_completion_tokens=2_048,
        local_embeddings=True,
        client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "local-hypothesis-v1", "input": ["price ratio", "pctr rank"]},
        )
        usage = client.get("/usage").json()

    assert response.status_code == 200
    result = response.json()
    assert result["model"] == "local-hypothesis-v1"
    assert len(result["data"]) == 2
    assert result["data"][0]["index"] == 0
    assert usage["total_tokens"] == 0
    assert usage["local_embedding_requests"] == 1
    assert usage["local_embedding_texts"] == 2


def test_missing_upstream_usage_fails_closed_and_marks_run_unaccountable() -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    with build_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "test", "messages": []},
        )
        usage = client.get("/usage").json()

    assert response.status_code == 502
    assert "usage" in response.json()["detail"].lower()
    assert usage["termination_reason"] == "usage_unavailable"
    assert usage["accounting_complete"] is False
    assert usage["last_upstream_status"] == 200
    assert usage["last_upstream_content_type"].startswith("application/json")


@pytest.mark.parametrize("status", [429, 500])
def test_upstream_http_error_is_recorded_separately_from_missing_usage(status: int) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": "provider rejected request"})

    with build_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "test", "messages": []},
        )
        usage = client.get("/usage").json()

    assert response.status_code == 502
    assert response.json()["detail"] == f"upstream HTTP {status}"
    assert usage["termination_reason"] == "upstream_error"
    assert usage["accounting_complete"] is False
    assert usage["last_upstream_status"] == status
    assert usage["last_upstream_content_type"].startswith("application/json")
    assert usage["total_tokens"] == 0
    assert "provider rejected request" not in json.dumps(usage)


@pytest.mark.parametrize(
    "upstream_usage",
    [
        {},
        {"prompt_tokens": 9},
        {"completion_tokens": 2},
        {"total_tokens": 0},
        {"prompt_tokens": 100, "total_tokens": 1},
    ],
    ids=["empty", "prompt-only", "completion-only", "zero-total", "inconsistent-partial"],
)
def test_empty_or_partial_usage_without_total_fails_closed(upstream_usage: dict[str, int]) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [], "usage": upstream_usage})

    with build_client(upstream) as client:
        response = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "test-embedding", "input": "hello"},
        )
        usage = client.get("/usage").json()

    assert response.status_code == 502
    assert "usage" in response.json()["detail"].lower()
    assert usage["termination_reason"] == "usage_unavailable"
    assert usage["accounting_complete"] is False
    assert usage["total_tokens"] == 0


def test_total_only_usage_is_counted_without_inventing_prompt_breakdown() -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [], "usage": {"total_tokens": 5}})

    with build_client(upstream) as client:
        response = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "test-embedding", "input": "hello"},
        )
        usage = client.get("/usage").json()

    assert response.status_code == 200
    assert usage["total_tokens"] == 5
    assert usage["prompt_tokens"] is None
    assert usage["completion_tokens"] is None


def test_prompt_and_completion_without_total_are_counted_explicitly() -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [], "usage": {"prompt_tokens": 4, "completion_tokens": 2}},
        )

    with build_client(upstream) as client:
        response = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "test-embedding", "input": "hello"},
        )
        usage = client.get("/usage").json()

    assert response.status_code == 200
    assert usage["prompt_tokens"] == 4
    assert usage["completion_tokens"] == 2
    assert usage["total_tokens"] == 6


def test_oversized_body_stops_consuming_request_stream_at_limit() -> None:
    class ChunkedRequest:
        def __init__(self) -> None:
            self.consumed_chunks = 0
            self.headers = {}

        async def stream(self):
            for chunk in (b"a" * 100, b"b" * 100, b"c" * 100, b"d" * 100):
                self.consumed_chunks += 1
                yield chunk

    request = ChunkedRequest()
    try:
        asyncio.run(_read_limited_body(request, 250))
    except HTTPException as exc:
        assert exc.status_code == 413
    else:
        raise AssertionError("oversized request must be rejected")

    assert request.consumed_chunks == 3


def test_streaming_is_rejected_before_upstream_call() -> None:
    calls = 0

    def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    with build_client(upstream) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "test", "messages": [], "stream": True},
        )

    assert response.status_code == 400
    assert calls == 0


def test_rejects_oversized_requests_and_clamps_completion_tokens() -> None:
    seen: list[dict[str, object]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(
            200,
            json={"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        )

    transport = httpx.MockTransport(upstream)
    app = create_app(
        upstream_base_url="http://upstream/v1",
        client_api_key="client-secret",
        upstream_api_key="local-secret",
        token_budget=20,
        max_request_bytes=256,
        max_completion_tokens=5,
        client=httpx.AsyncClient(transport=transport),
    )
    with TestClient(app) as client:
        headers = {"Authorization": "Bearer client-secret"}
        response = client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": "test", "messages": [], "max_tokens": 10_000},
        )
        oversized = client.post(
            "/v1/embeddings",
            headers=headers,
            content=b'{"input":"' + (b"a" * 300) + b'"}',
        )

    assert response.status_code == 200
    assert seen[0]["max_tokens"] == 5
    assert oversized.status_code == 413
    assert len(seen) == 1


def test_agent_code_prompt_larger_than_old_limit_reaches_upstream() -> None:
    received: list[dict[str, object]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}},
        )

    app = create_app(
        upstream_base_url="http://upstream/v1",
        client_api_key="client-secret",
        upstream_api_key="local-secret",
        token_budget=100,
        max_request_bytes=262_144,
        max_completion_tokens=8_192,
        client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "GigaChat-3-Ultra", "messages": [{"role": "user", "content": "x" * 45_000}]},
        )

    assert response.status_code == 200
    assert len(received) == 1
    assert received[0]["max_tokens"] == 8_192


def test_pre_request_reserve_blocks_before_a_large_provider_call() -> None:
    calls = 0

    def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"choices": [], "usage": {"total_tokens": 1}})

    app = create_app(
        upstream_base_url="http://upstream/v1",
        client_api_key="client-secret",
        upstream_api_key="local-secret",
        token_budget=30_000,
        max_request_bytes=262_144,
        max_completion_tokens=8_192,
        pre_request_reserve=True,
        client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
    )
    with TestClient(app) as client:
        small = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "GigaChat-3-Ultra", "messages": [{"role": "user", "content": "ok"}]},
        )
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer client-secret"},
            json={"model": "GigaChat-3-Ultra", "messages": [{"role": "user", "content": "x" * 10_000}]},
        )
        usage = client.get("/usage").json()

    assert small.status_code == 200
    assert response.status_code == 429
    assert calls == 1
    assert usage["total_tokens"] == 1
    assert usage["termination_reason"] == "token_budget_limit"
    assert usage["accounting_complete"] is True


def test_serializes_parallel_requests_before_checking_cumulative_budget() -> None:
    calls = 0
    call_lock = threading.Lock()

    def upstream(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        with call_lock:
            calls += 1
        time.sleep(0.03)
        return httpx.Response(
            200,
            json={"data": [], "usage": {"prompt_tokens": 6, "total_tokens": 6}},
        )

    with build_client(upstream, budget=10) as client:
        headers = {"Authorization": "Bearer client-secret"}
        barrier = threading.Barrier(3)

        def send() -> int:
            barrier.wait()
            return client.post("/v1/embeddings", headers=headers, json={"input": "x"}).status_code

        with ThreadPoolExecutor(max_workers=3) as pool:
            statuses = list(pool.map(lambda _: send(), range(3)))
        usage = client.get("/usage").json()

    assert statuses.count(200) == 1
    assert statuses.count(429) == 2
    assert calls == 2
    assert usage["total_tokens"] == 12
    assert usage["total_tokens"] - usage["token_budget"] == 2


def test_uses_separate_client_and_upstream_api_keys() -> None:
    observed: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        observed.append(request.headers.get("authorization", ""))
        return httpx.Response(200, json={"data": [], "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    with build_client(upstream) as client:
        response = client.post(
            "/v1/embeddings",
            headers={"Authorization": "Bearer client-secret"},
            json={"input": "x"},
        )

    assert response.status_code == 200
    assert observed == ["Bearer local-secret"]


def test_models_request_authenticates_client_and_forwards_upstream_key() -> None:
    observed: list[str] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        observed.append(request.headers.get("authorization", ""))
        return httpx.Response(200, json={"data": []})

    with build_client(upstream) as client:
        unauthorized = client.get("/v1/models", headers={"Authorization": "Bearer local-secret"})
        response = client.get(
            "/v1/models", headers={"Authorization": "Bearer client-secret"}
        )

    assert unauthorized.status_code == 401
    assert response.status_code == 200
    assert observed == ["Bearer local-secret"]


def test_agent_runner_removes_upstream_key_from_agent_environment() -> None:
    from avito_rank.agent_runner import _agent_child_environment

    child_env = _agent_child_environment(
        {
            "GPT2GIGA_API_KEY": "upstream-local-key",
            "AVITO_UPSTREAM_API_BASE": "http://gpt2giga:8090/v1",
            "HOME": "/workspace/runs/home",
        },
        "random-per-run-client-key",
    )

    assert "GPT2GIGA_API_KEY" not in child_env
    assert child_env["OPENAI_API_KEY"] == "random-per-run-client-key"
    assert child_env["OPENAI_API_BASE"] == "http://127.0.0.1:8091/v1"


def test_runner_stops_agent_when_token_budget_is_reached_and_records_usage(
    monkeypatch, tmp_path: Path
) -> None:
    from avito_rank import agent_runner

    class Process:
        def __init__(self) -> None:
            self.returncode = None
            self.pid = 1

        def poll(self):
            return self.returncode

    processes = [Process(), Process()]
    monkeypatch.setattr(agent_runner.subprocess, "Popen", lambda *args, **kwargs: processes.pop(0))
    monkeypatch.setattr(agent_runner, "_wait_for_gateway", lambda process: None)
    usage_reads = iter(
        [
            {"termination_reason": None},
            {
                "termination_reason": "token_budget_limit",
                "prompt_tokens": 9,
                "completion_tokens": 3,
                "total_tokens": 12,
                "request_count": 2,
                "accounting_complete": True,
                "token_budget": 10,
            },
            {
                "termination_reason": "token_budget_limit",
                "prompt_tokens": 9,
                "completion_tokens": 3,
                "total_tokens": 12,
                "request_count": 2,
                "accounting_complete": True,
                "token_budget": 10,
            },
        ]
    )
    monkeypatch.setattr(agent_runner, "_read_usage", lambda: next(usage_reads))
    monkeypatch.setattr(agent_runner.time, "sleep", lambda seconds: None)

    def terminate(process):
        process.returncode = -15

    monkeypatch.setattr(agent_runner, "_terminate", terminate)
    env = {
        "GPT2GIGA_API_KEY": "upstream-local-key",
        "AVITO_UPSTREAM_API_BASE": "http://gpt2giga:8090/v1",
        "AVITO_RUN_SECONDS": "30",
        "AVITO_TOKEN_BUDGET": "10",
        "AVITO_RUN_ARTIFACT_DIR": str(tmp_path),
        "AVITO_AGENT_WORKDIR": str(tmp_path / "agent-work"),
        "HOME": str(tmp_path / "home"),
    }

    result = agent_runner.run_agent(["rdagent", "--loop-n", "1"], env=env)

    record_path = next(tmp_path.glob("agent-usage-*.json"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert result == 124
    assert record["termination_reason"] == "token_budget_limit"
    assert record["token_limit"] == 10
    assert record["usage"]["total_tokens"] == 12


def test_runner_rejects_missing_limits_before_starting_gateway(monkeypatch) -> None:
    from avito_rank import agent_runner

    def unexpected_process(*args, **kwargs):
        raise AssertionError("missing limits must fail before any process starts")

    monkeypatch.setattr(agent_runner.subprocess, "Popen", unexpected_process)

    try:
        agent_runner.run_agent(
            ["rdagent", "--loop-n", "1"],
            env={
                "GPT2GIGA_API_KEY": "mock-key",
                "AVITO_UPSTREAM_API_BASE": "http://127.0.0.1:9999/v1",
                "AVITO_RUN_SECONDS": "",
                "AVITO_TOKEN_BUDGET": "",
            },
        )
    except ValueError as exc:
        assert "must be set explicitly" in str(exc)
    else:
        raise AssertionError("missing run limits must be rejected")


def test_runner_rejects_non_positive_limits_before_starting_gateway(monkeypatch) -> None:
    from avito_rank import agent_runner

    def unexpected_process(*args, **kwargs):
        raise AssertionError("invalid limits must fail before any process starts")

    monkeypatch.setattr(agent_runner.subprocess, "Popen", unexpected_process)
    for seconds, token_budget in (("0", "1"), ("1", "0"), ("-1", "1"), ("1", "-1")):
        try:
            agent_runner.run_agent(
                ["rdagent", "--loop-n", "1"],
                env={
                    "GPT2GIGA_API_KEY": "mock-key",
                    "AVITO_UPSTREAM_API_BASE": "http://127.0.0.1:9999/v1",
                    "AVITO_RUN_SECONDS": seconds,
                    "AVITO_TOKEN_BUDGET": token_budget,
                },
            )
        except ValueError as exc:
            assert "positive" in str(exc)
        else:
            raise AssertionError("non-positive run limits must be rejected")


def test_runner_enforces_wall_clock_timeout_and_records_limit(
    monkeypatch, tmp_path: Path
) -> None:
    from avito_rank import agent_runner

    class Process:
        def __init__(self) -> None:
            self.returncode = None
            self.pid = 1

        def poll(self):
            return self.returncode

    processes = [Process(), Process()]
    monkeypatch.setattr(agent_runner.subprocess, "Popen", lambda *args, **kwargs: processes.pop(0))
    monkeypatch.setattr(agent_runner, "_wait_for_gateway", lambda process: None)
    monkeypatch.setattr(
        agent_runner,
        "_read_usage",
        lambda: {
            "termination_reason": None,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "request_count": 0,
            "accounting_complete": True,
            "token_budget": 10,
        },
    )
    clock = [0.0]
    monkeypatch.setattr(agent_runner.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(agent_runner.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    def terminate(process):
        process.returncode = -15

    monkeypatch.setattr(agent_runner, "_terminate", terminate)
    env = {
        "GPT2GIGA_API_KEY": "upstream-local-key",
        "AVITO_UPSTREAM_API_BASE": "http://gpt2giga:8090/v1",
        "AVITO_RUN_SECONDS": "1",
        "AVITO_TOKEN_BUDGET": "10",
        "AVITO_RUN_ARTIFACT_DIR": str(tmp_path),
        "AVITO_AGENT_WORKDIR": str(tmp_path / "agent-work"),
        "HOME": str(tmp_path / "home"),
    }

    result = agent_runner.run_agent(["rdagent", "--loop-n", "1"], env=env)

    record_path = next(tmp_path.glob("agent-usage-*.json"))
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert result == 124
    assert record["termination_reason"] == "wall_time_limit"
    assert record["wall_time_limit_seconds"] == 1
    assert record["duration_seconds"] == 1

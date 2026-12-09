"""Per-run OpenAI-compatible proxy that accounts for provider-reported usage."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response

from avito_rank.local_embeddings import embed_texts


def _usage_counts(payload: dict[str, Any]) -> tuple[int | None, int | None, int] | None:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None

    has_prompt = "prompt_tokens" in usage
    has_completion = "completion_tokens" in usage
    has_total = "total_tokens" in usage
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    if has_prompt and (type(prompt) is not int or prompt < 0):
        return None
    if has_completion and (type(completion) is not int or completion < 0):
        return None
    if has_total:
        if type(total) is not int or total <= 0:
            return None
        if prompt is not None and prompt > total:
            return None
        if completion is not None and completion > total:
            return None
        if prompt is not None and completion is not None:
            if prompt + completion > total:
                return None
        elif prompt is not None:
            completion = total - prompt
        elif completion is not None:
            prompt = total - completion
        return prompt, completion, total
    if not has_prompt or not has_completion:
        return None
    total = prompt + completion
    if total <= 0:
        return None
    return prompt, completion, total


async def _read_limited_body(request: Request, max_bytes: int) -> bytes:
    declared_length = request.headers.get("content-length")
    if declared_length is not None:
        try:
            declared_bytes = int(declared_length)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid content length") from exc
        if declared_bytes < 0:
            raise HTTPException(status_code=400, detail="invalid content length")
        if declared_bytes > max_bytes:
            raise HTTPException(status_code=413, detail="request exceeds bounded gateway size")
    chunks: list[bytes] = []
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > max_bytes:
            raise HTTPException(status_code=413, detail="request exceeds bounded gateway size")
        chunks.append(chunk)
    return b"".join(chunks)


def create_app(
    *,
    upstream_base_url: str,
    client_api_key: str,
    upstream_api_key: str,
    token_budget: int,
    max_request_bytes: int,
    max_completion_tokens: int,
    local_embeddings: bool = False,
    pre_request_reserve: bool = False,
    client: httpx.AsyncClient | None = None,
) -> FastAPI:
    if min(token_budget, max_request_bytes, max_completion_tokens) <= 0:
        raise ValueError("token budget and request limits must be positive")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if app.state.owns_upstream:
            await app.state.upstream.aclose()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.upstream = client or httpx.AsyncClient(timeout=180)
    app.state.owns_upstream = client is None
    app.state.base_url = upstream_base_url.rstrip("/")
    app.state.client_api_key = client_api_key
    app.state.upstream_api_key = upstream_api_key
    app.state.token_budget = token_budget
    app.state.max_request_bytes = max_request_bytes
    app.state.max_completion_tokens = max_completion_tokens
    app.state.accounting = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "request_count": 0,
        "local_embedding_requests": 0,
        "local_embedding_texts": 0,
        "termination_reason": None,
        "accounting_complete": True,
        "last_upstream_status": None,
        "last_upstream_content_type": None,
        "last_upstream_error_type": None,
    }
    app.state.request_lock = asyncio.Lock()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/usage")
    async def usage() -> dict[str, Any]:
        return {**app.state.accounting, "token_budget": token_budget}

    @app.get("/v1/models")
    async def models(request: Request) -> Response:
        _authenticate(request, client_api_key)
        try:
            response = await app.state.upstream.get(
                f"{app.state.base_url}/models",
                headers={"Authorization": f"Bearer {upstream_api_key}"},
            )
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail="upstream request failed") from exc
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get("content-type", "application/json"),
        )

    @app.post("/v1/{endpoint:path}")
    async def completion(request: Request, endpoint: str) -> Response:
        _authenticate(request, client_api_key)
        if endpoint not in {"chat/completions", "embeddings"}:
            raise HTTPException(status_code=404, detail="unsupported endpoint")

        body = await _read_limited_body(request, max_request_bytes)
        try:
            payload = httpx.Response(200, content=body).json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="request body must be JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="request body must be a JSON object")
        if endpoint == "embeddings" and local_embeddings:
            if payload.get("model") != "local-hypothesis-v1":
                raise HTTPException(status_code=400, detail="unsupported local embedding model")
            inputs = payload.get("input")
            if isinstance(inputs, str):
                texts = [inputs]
            elif isinstance(inputs, list) and all(isinstance(item, str) for item in inputs):
                texts = inputs
            else:
                raise HTTPException(status_code=400, detail="embedding input must be text or a list of texts")
            if not texts or len(texts) > 128:
                raise HTTPException(status_code=400, detail="embedding input count must be between 1 and 128")
            async with app.state.request_lock:
                accounting = app.state.accounting
                if accounting["termination_reason"] is not None or accounting["total_tokens"] >= token_budget:
                    accounting["termination_reason"] = "token_budget_limit"
                    raise HTTPException(status_code=429, detail="run token budget is exhausted")
                vectors = embed_texts(texts)
                accounting["local_embedding_requests"] += 1
                accounting["local_embedding_texts"] += len(texts)
            result = {
                "object": "list",
                "data": [
                    {"object": "embedding", "index": index, "embedding": vector}
                    for index, vector in enumerate(vectors)
                ],
                "model": "local-hypothesis-v1",
                "usage": {"prompt_tokens": 0, "total_tokens": 0},
            }
            return Response(content=json.dumps(result), media_type="application/json")
        if endpoint == "chat/completions":
            if payload.get("stream"):
                raise HTTPException(status_code=400, detail="streaming is disabled for usage accounting")
            if payload.get("n", 1) != 1:
                raise HTTPException(status_code=400, detail="only one completion per request is supported")
            token_keys = [
                key for key in ("max_tokens", "max_completion_tokens") if key in payload
            ]
            if not token_keys:
                token_keys = ["max_tokens"]
            for key in token_keys:
                requested = payload.get(key, max_completion_tokens)
                if type(requested) is not int or requested <= 0:
                    raise HTTPException(
                        status_code=400,
                        detail="completion token limit must be a positive integer",
                    )
                payload[key] = min(requested, max_completion_tokens)
            body = json.dumps(payload, separators=(",", ":")).encode()
            requested_completion_tokens = max(payload[key] for key in token_keys)
        else:
            requested_completion_tokens = 0

        async with app.state.request_lock:
            accounting = app.state.accounting
            if accounting["termination_reason"] is not None:
                raise HTTPException(status_code=429, detail="run budget is exhausted")
            if accounting["total_tokens"] >= token_budget:
                accounting["termination_reason"] = "token_budget_limit"
                raise HTTPException(status_code=429, detail="run token budget is exhausted")
            if pre_request_reserve:
                # Byte size plus a provider-side overhead allowance is a
                # conservative preflight guard; actual usage is still counted
                # from the provider response after each request.
                reserve = len(body) + requested_completion_tokens + 16_384
                if accounting["total_tokens"] + reserve > token_budget:
                    accounting["termination_reason"] = "token_budget_limit"
                    raise HTTPException(status_code=429, detail="run token budget reserve reached")
            try:
                upstream_response = await app.state.upstream.post(
                    f"{app.state.base_url}/{endpoint}",
                    content=body,
                    headers={
                        "Authorization": f"Bearer {upstream_api_key}",
                        "Content-Type": "application/json",
                    },
                )
            except httpx.HTTPError as exc:
                accounting["termination_reason"] = "upstream_error"
                accounting["accounting_complete"] = False
                accounting["last_upstream_error_type"] = type(exc).__name__
                raise HTTPException(status_code=502, detail="upstream request failed") from exc

            content_type = upstream_response.headers.get("content-type", "").lower()
            accounting["last_upstream_status"] = upstream_response.status_code
            accounting["last_upstream_content_type"] = content_type
            if upstream_response.status_code >= 400:
                accounting["termination_reason"] = "upstream_error"
                accounting["accounting_complete"] = False
                raise HTTPException(
                    status_code=502,
                    detail=f"upstream HTTP {upstream_response.status_code}",
                )
            if "text/event-stream" in content_type:
                accounting["termination_reason"] = "usage_unavailable"
                accounting["accounting_complete"] = False
                raise HTTPException(status_code=502, detail="streaming upstream response cannot be accounted")
            try:
                result = upstream_response.json()
            except ValueError:
                result = None
            counts = _usage_counts(result) if isinstance(result, dict) else None
            if counts is None:
                accounting["termination_reason"] = "usage_unavailable"
                accounting["accounting_complete"] = False
                raise HTTPException(status_code=502, detail="upstream response omitted valid usage counts")

            prompt_tokens, completion_tokens, total_tokens = counts
            if accounting["prompt_tokens"] is not None and prompt_tokens is not None:
                accounting["prompt_tokens"] += prompt_tokens
            else:
                accounting["prompt_tokens"] = None
            if accounting["completion_tokens"] is not None and completion_tokens is not None:
                accounting["completion_tokens"] += completion_tokens
            else:
                accounting["completion_tokens"] = None
            accounting["total_tokens"] += total_tokens
            accounting["request_count"] += 1
            if accounting["total_tokens"] >= token_budget:
                accounting["termination_reason"] = "token_budget_limit"
                return Response(
                    content='{"detail":"run token budget reached"}',
                    status_code=429,
                    media_type="application/json",
                )
            return Response(
                content=upstream_response.content,
                status_code=upstream_response.status_code,
                media_type=upstream_response.headers.get("content-type", "application/json"),
            )

    return app


def _authenticate(request: Request, expected: str) -> None:
    supplied = request.headers.get("authorization", "")
    wanted = f"Bearer {expected}"
    if not hmac.compare_digest(supplied, wanted):
        raise HTTPException(status_code=401, detail="invalid local gateway credentials")


def main() -> None:
    import uvicorn

    upstream_base_url = os.environ.get("AVITO_UPSTREAM_API_BASE", "")
    client_key = os.environ.get("AVITO_GATEWAY_CLIENT_KEY", "")
    upstream_key = os.environ.get("GPT2GIGA_API_KEY", "")
    token_budget_value = os.environ.get("AVITO_TOKEN_BUDGET", "").strip()
    max_request_bytes = int(os.environ.get("AVITO_MAX_REQUEST_BYTES", "262144"))
    max_completion_tokens = int(os.environ.get("AVITO_MAX_COMPLETION_TOKENS", "8192"))
    local_embeddings_value = os.environ.get("AVITO_LOCAL_EMBEDDINGS", "false").strip().lower()
    if local_embeddings_value not in {"true", "false"}:
        raise RuntimeError("AVITO_LOCAL_EMBEDDINGS must be true or false")
    reserve_value = os.environ.get("AVITO_PRE_REQUEST_RESERVE", "false").strip().lower()
    if reserve_value not in {"true", "false"}:
        raise RuntimeError("AVITO_PRE_REQUEST_RESERVE must be true or false")
    if not token_budget_value:
        raise RuntimeError("AVITO_TOKEN_BUDGET must be set explicitly")
    token_budget = int(token_budget_value)
    if not upstream_base_url or not client_key or not upstream_key:
        raise RuntimeError(
            "AVITO_UPSTREAM_API_BASE, AVITO_GATEWAY_CLIENT_KEY, and GPT2GIGA_API_KEY are required"
        )
    if min(token_budget, max_request_bytes, max_completion_tokens) <= 0:
        raise RuntimeError("gateway limits must be positive")
    uvicorn.run(
        create_app(
            upstream_base_url=upstream_base_url,
            client_api_key=client_key,
            upstream_api_key=upstream_key,
            token_budget=token_budget,
            max_request_bytes=max_request_bytes,
            max_completion_tokens=max_completion_tokens,
            local_embeddings=local_embeddings_value == "true",
            pre_request_reserve=reserve_value == "true",
        ),
        host="127.0.0.1",
        port=8091,
    )


if __name__ == "__main__":
    main()

"""Exercise the bounded runner against a local mock OpenAI upstream."""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from avito_rank.agent_runner import run_agent


class MockUpstream(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        authorization = self.headers.get("Authorization", "")
        assert authorization == "Bearer smoke-upstream-secret"
        size = int(self.headers.get("Content-Length", "0"))
        request_payload = json.loads(self.rfile.read(size))
        assert request_payload.get("model") == "mock-model"
        payload = {
            "id": "mock-response",
            "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    run_root = Path(os.environ.get("AVITO_RUN_ARTIFACT_DIR", "/workspace/runs"))
    run_root.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-c",
        "import json, os, urllib.request; assert os.geteuid() == 10001; "
        "assert 'GPT2GIGA_API_KEY' not in os.environ; "
        "path=os.path.join(os.environ['HOME'], 'bounded-smoke.txt'); open(path, 'w').write('ok'); "
        "request=urllib.request.Request('http://127.0.0.1:8091/v1/chat/completions', "
        "data=json.dumps({'model':'mock-model','messages':[{'role':'user','content':'hello'}]}).encode(), "
        "headers={'Authorization':'Bearer '+os.environ['OPENAI_API_KEY'],'Content-Type':'application/json'}); "
        "assert json.load(urllib.request.urlopen(request))['id']=='mock-response'; "
        "from openai import OpenAI; client=OpenAI(base_url=os.environ['OPENAI_API_BASE'], "
        "api_key=os.environ['OPENAI_API_KEY']); "
        "vectors=client.embeddings.create(model='local-hypothesis-v1', "
        "input=['price ratio','pctr rank']).data; assert len(vectors)==2; "
        "import torch; assert torch.tensor(vectors[0].embedding).norm().item()>0.99; "
        "import subprocess; subprocess.run(['conda','run','-n','kaggle','python','-c', "
        "'import pandas, pyarrow, coverage, lightgbm, xgboost'], check=True, stdout=subprocess.DEVNULL)",
    ]
    env = {
        "GPT2GIGA_API_KEY": "smoke-upstream-secret",
        "AVITO_UPSTREAM_API_BASE": f"http://{host}:{port}/v1",
        "AVITO_RUN_SECONDS": "30",
        "AVITO_TOKEN_BUDGET": "50000",
        "AVITO_MAX_REQUEST_BYTES": "262144",
        "AVITO_MAX_COMPLETION_TOKENS": "8192",
        "AVITO_LOCAL_EMBEDDINGS": "true",
        "AVITO_PRE_REQUEST_RESERVE": "true",
        "AVITO_RUN_ARTIFACT_DIR": str(run_root),
        "AVITO_AGENT_WORKDIR": str(run_root),
        "HOME": str(run_root / "home"),
        "PATH": os.environ.get("PATH", ""),
    }
    try:
        exit_code = run_agent(command, env=env)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    records = sorted(run_root.glob("agent-usage-*.json"), key=lambda path: path.stat().st_mtime)
    if exit_code != 0 or not records:
        raise SystemExit("bounded runner smoke did not complete successfully")
    record = json.loads(records[-1].read_text(encoding="utf-8"))
    if record["termination_reason"] != "completed" or record["usage"]["total_tokens"] != 3:
        raise SystemExit("bounded runner smoke did not record expected mock usage")
    if record["usage"]["local_embedding_requests"] != 1:
        raise SystemExit("bounded runner smoke did not record local embeddings")
    if not (run_root / "home" / "bounded-smoke.txt").is_file():
        raise SystemExit("non-root agent could not write to its configured HOME")
    print("Bounded runner smoke passed against local mock upstream.")


if __name__ == "__main__":
    main()

# Local Docker runtime

Task 5 separates the test/project image, private grader, GigaChat gateway, and
RD-Agent. It uses Docker Desktop Linux containers; Windows Python is not
needed.

## No-credential smoke check

With Docker Desktop running and `data/prepared/rdagent_bundle` materialized,
run:

```powershell
./scripts/smoke.ps1
```

The smoke builds the project, grader, and RD-Agent images; pulls the pinned
Gpt2Giga image; verifies Compose mounts, Python imports, creation and execution
of a disposable Conda environment, the RD-Agent CLI, the generated
`eval/avito-ranking/valid.py` command against the public sample, and grader
health. It performs no LLM calls and does not start Gpt2Giga because that
service requires credentials.

Run the test suite separately with `docker compose --profile tools run --rm
project`. To check the grader alone, run `docker compose up -d grader` and
query `http://127.0.0.1:8000/health`.

## Live GigaChat checks

Copy `.env.example` to `.env`, then set the GigaChat credentials and a random
local `GPT2GIGA_API_KEY`. `.env` is ignored by Git. Never print it in build or
runtime logs. Start the gateway with:

```powershell
docker compose --profile live up -d gpt2giga
```

Before an agent run, make separate limited calls to verify chat, JSON output,
tool calls, and embeddings against the selected GigaChat quota. The Compose
agent uses `GigaChat-3-Ultra` and `EmbeddingsGigaR` by default, and calls the
grader over the private Compose network. Start a bounded agent iteration with:

```powershell
docker compose --profile agent --profile live run --rm rdagent rdagent data_science --competition avito-ranking --loop-n 1
```

The agent container uses the documented Conda coder mode, receives only the
public bundle and `runs/agent`, and has no Docker socket. The grader alone
mounts `data/prepared/private/dev_labels.parquet` and writable `runs/grader`.
`data/raw`, the private label directory, and `runs/grader` are excluded from
the agent image/build context and are never mounted into the agent service.
`DS_SAMPLE_DATA_BY_LLM=True` makes RD-Agent 1.0.0 use the complete competition
folder as its debug path instead of writing a reduced `sample/` copy. This
preserves the read-only bundle mount and uses full-size data during debugging.
The Compose service also sets `ENABLE_CACHE=False` to prevent stale cached
runtime checks from surviving image rebuilds; RD-Agent's local command cache is
therefore disabled for the service.

# Local Docker runtime

Task 5 separates the test/project image, private grader, GigaChat gateway, and
RD-Agent. It uses Docker Desktop Linux containers; Windows Python is not
needed.

## Prepare data from a fresh checkout

The source folder must contain the supplied `train.csv.gz`, `test.csv.gz`,
and `sample_submission.csv`. Put those files in one directory and run the
setup script with Docker Desktop running:

```powershell
./scripts/setup.ps1 -SourceDir 'C:\path\to\DS Bootcamp Classic ML + LLM 27w1'
```

The script writes Parquet splits, `manifest.json`, the public
`rdagent_bundle`, and a copy of the sample template under `data/prepared/`.
Use `-OutputDir` to select a different empty output directory. Setup mounts the
source directory read-only in Docker; it does not use Windows Python or alter
the supplied archives. The agent bundle contains train days 0–2 with labels
and unlabeled day 3 only; day-3 labels and day-4 holdout stay private.

## Validate and finalize predictions

Create a CSV with exactly `search_id,item_id,score`, then run the Docker-only
finalizer against the supplied template:

```powershell
$repo = (Get-Location).Path
New-Item -ItemType Directory -Force submissions | Out-Null
docker run --rm --mount "type=bind,source=$repo,target=/workspace" -w /workspace avito-rank-project:task6 python -c 'import pandas as pd; from avito_rank.baselines import pctr_baseline; frame=pd.read_parquet("data/prepared/public/test.parquet"); pctr_baseline(frame).to_csv("submissions/pctr_test_scores.csv", index=False)'

./scripts/finalize.ps1 `
  -TemplatePath 'data/prepared/sample_submission.csv' `
  -PredictionsPath 'submissions/pctr_test_scores.csv' `
  -OutputPath 'submissions/final_submission.csv' `
  -PackOutputPath 'submissions/final_submission.txt'
```

The finalizer validates unique and complete key pairs and finite scores,
preserves string IDs, and writes rows in template order. `-PackOutputPath` is
optional; when supplied it invokes the unchanged `tools/pack_submission.py`
and writes the compact Stepik encoding. Choose output paths that do not
already exist; the helper refuses to overwrite a final or packed artifact.
Omit that option to create only the CSV.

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
local `GPT2GIGA_API_KEY`. `.env` is ignored by Git. GigaChat credentials stay
in the Gpt2Giga service. The bounded runner uses the local API key only for its
accounting proxy; RD-Agent receives a separate random per-run key and runs
under a separate UID, without `GPT2GIGA_API_KEY` in its environment.

Before a real run, make separate limited calls to verify chat, JSON output,
tool calls, and embeddings against the selected GigaChat quota. The Compose
agent uses `GigaChat-3-Ultra` and `EmbeddingsGigaR` by default, and calls the
grader over the private Compose network. Start the authenticated upstream
gateway with:

```powershell
docker compose --profile live up -d gpt2giga
```

Start one bounded iteration with:

```powershell
./scripts/run-agent.ps1
```

The Docker image default command also invokes the bounded runner, so running
the Compose service cannot skip these controls. Set positive
`AVITO_RUN_SECONDS` and `AVITO_TOKEN_BUDGET` values explicitly in `.env`; there
are no run-limit defaults, and the runner fails before starting its gateway
when either value is missing or invalid. On wall-time expiry it terminates the
RD-Agent process group, with a five-second grace before forced kill. The runner serializes
chat and embedding requests, rejects streaming, caps each request body at
32,768 bytes and each chat completion at 2,048 tokens, and blocks further
requests when cumulative reported usage reaches the budget. A single request
that began below the threshold can cross it; that one request is the maximum
overshoot opportunity. Its input and requested output are bounded as above,
but provider-side prompt transformations mean the exact token overshoot
cannot be guaranteed. If the provider omits valid usage, the gateway fails
closed and the run record marks accounting incomplete.

Each run writes an ignored `runs/agent/agent-usage-<run-id>.json` artifact
with duration, configured limits, actual reported prompt/completion/total
tokens, request count, exit code, and termination reason. The agent container
uses the documented Conda coder mode, receives only the public bundle and
`runs/agent`, and has no Docker socket. The grader alone mounts
`data/prepared/private/dev_labels.parquet` and writable `runs/grader`.
`data/raw`, the private label directory, and `runs/grader` are excluded from
the agent image/build context and are never mounted into the agent service.
`DS_SAMPLE_DATA_BY_LLM=True` makes RD-Agent 1.0.0 use the complete competition
folder as its debug path instead of writing a reduced `sample/` copy. This
preserves the read-only bundle mount and uses full-size data during debugging.
The Compose service also sets `ENABLE_CACHE=False` to prevent stale cached
runtime checks from surviving image rebuilds; RD-Agent's local command cache is
therefore disabled for the service.

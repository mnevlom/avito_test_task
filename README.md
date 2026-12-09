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

Supply `GIGACHAT_CREDENTIALS` through the shell environment, or through an
ignored `.env` file. The launcher generates a fresh random local
`GPT2GIGA_API_KEY` on each run. GigaChat credentials stay in the Gpt2Giga
service. The bounded runner uses the local API key only for its accounting
proxy; RD-Agent receives a separate random per-run key and runs under a
separate UID, without `GPT2GIGA_API_KEY` in its environment.

Before a real run, make separate limited calls to verify chat, JSON output,
and tool calls against the selected GigaChat quota. The Compose agent uses
`GigaChat-3-Ultra` for chat and a local deterministic word and character
ngram vectorizer for comparing its own text hypotheses. These vectors are
not advertisement features and do not call the GigaChat embeddings API.
RD-Agent model names include LiteLLM's `openai/` routing prefix; the gateway
forwards the bare `GigaChat-3-Ultra` model name to Gpt2Giga.
The agent calls the grader over the private Compose network. Compose mounts the trusted root
documented in `certs/README.md` for verified TLS to GigaChat. Start the
authenticated upstream gateway before a long unattended run. The following
check resolves Compose, the prepared inputs, credential presence, and the two
limits without starting services or calling GigaChat:

```powershell
$env:GIGACHAT_CREDENTIALS = Read-Host 'Authorization Key' -MaskInput
$env:GIGACHAT_MODEL = 'GigaChat-3-Ultra'
./scripts/run-agent.ps1 -RunSeconds 10800 -TokenBudget 5000000 -CheckOnly
```

After the separate limited provider checks, start the bounded search with:

```powershell
./scripts/run-agent.ps1 -RunSeconds 10800 -TokenBudget 5000000
```

The Docker image default command also invokes the bounded runner, so running
the Compose service uses the same controls. Set positive `AVITO_RUN_SECONDS`
and `AVITO_TOKEN_BUDGET` values explicitly through the command parameters or
the environment; there are no run-limit defaults. RD-Agent code execution has
`DS_DEBUG_TIMEOUT=3600` seconds per command for the next run; set
`AVITO_CODE_TIMEOUT_SECONDS` to change it. This is separate from the
three-hour overall run limit. The agent container is limited to 18 GiB RAM and
12 CPU cores; Docker Desktop needs 24 GiB assigned to its WSL2 backend. On
Windows, put `[wsl2]` and `memory=24GB` in `%USERPROFILE%\.wslconfig`, then
restart WSL2/Docker Desktop before the run. The launcher checks that Docker
exposes at least 23 GiB after accounting for WSL2 overhead.
The agent container receives the NVIDIA GPU and has CUDA-capable XGBoost 3.2.0.
A short same-parameter XGBRanker comparison on the 1,965,827-row public train
used 415 MiB peak VRAM and took 3.581 seconds on GPU versus 4.572 seconds on
CPU for ten trees. This confirms GPU access and fit for that benchmark; actual
agent-generated candidates must still be checked in their own logs.
The launcher creates a
separate host directory for each run and captures its console output. The
agent loop has no iteration cap unless `-LoopCount N` is specified; it may
still finish early on an error or exhausted quota. On wall-time expiry the
runner terminates the RD-Agent process group, with a five-second grace before
forced kill. The runner serializes chat and local embedding requests, rejects
streaming, caps each request body at
262,144 bytes and each chat completion at 8,192 tokens, and blocks further
requests when cumulative reported usage reaches the budget. A single request
that began below the threshold can cross it; that one request is the maximum
overshoot opportunity. Its input and requested output are bounded as above,
and a pre-request reserve blocks calls that may exceed the remaining budget.
Provider-side prompt transformations mean the exact token overshoot cannot be
guaranteed. The `/usage` record separates local embedding requests
from provider token usage. If the provider omits valid usage, the gateway fails
closed and the run record marks accounting incomplete.

Each run writes ignored artifacts under `runs/agent/<run-id>/`: `launch.json`
with the code revision, data-manifest hash, limits and model names;
`console.log`; redacted `services.log` with the Gpt2Giga and grader diagnostics;
`agent-usage-*.json` with duration, reported token usage,
request count, exit code, termination reason and last upstream HTTP status;
RD-Agent's `log/` trace; and
a best-effort readable `summary/` export of the selected experiment's source
and agent-reported results. That exported score is explicitly unverified.
`grader_verification.json` separately reports successful private grader calls
and their best score; it does not assert that the exported pipeline produced
that score. An incomplete run may have no selected experiment; the summary
must report that state rather than present a model as finished. Successful
grader calls also write private evaluation artifacts under
`runs/grader/<run-id>/`.
These are day-3 development evaluations, not a final test submission.

The agent container uses the documented Conda coder mode, receives only the
public bundle and its run directory, and has no Docker socket. The public bundle
includes the exact `metric.py` function for local NDCG calculation; the
launcher refreshes it and the task description before each run and records
their hashes. The grader alone mounts
`data/prepared/private/dev_labels.parquet` and writable `runs/grader`.
`data/raw`, the private label directory, and `runs/grader` are excluded from
the agent image/build context and are never mounted into the agent service.
`DS_SAMPLE_DATA_BY_LLM=True` makes RD-Agent 1.0.0 use the complete competition
folder as its debug path instead of writing a reduced `sample/` copy. This
preserves the read-only bundle mount and uses full-size data during debugging.
The Compose service also sets `ENABLE_CACHE=False` to prevent stale cached
runtime checks from surviving image rebuilds; RD-Agent's local command cache is
therefore disabled for the service.

# RD-Agent container

The image pins RD-Agent `1.0.0`, Miniforge `24.11.3-0`, Python `3.11`, and
CPU PyTorch `2.5.1` for the agent's hypothesis selection step.
It uses the supported `DS_CODER_COSTEER_ENV_TYPE=conda` execution mode and
does not mount the Docker socket. The image imports the custom DataScience
scenario during build; the smoke script repeats this check against the built
image.

Compose gives RD-Agent a read-only mount of `data/prepared/rdagent_bundle`
at `/data/bundle` and its own writable host directory at `/workspace/runs`.
The launcher binds a new `runs/agent/<run-id>` directory for each run. Its
working directory is that writable mount, so default relative `log/` artifacts
are retained under that run directory.
`DS_LOCAL_DATA_PATH=/data/bundle` points at the directory containing the
`avito-ranking` competition folder. `DS_SCEN` selects
`DataScienceScen`. `DS_SAMPLE_DATA_BY_LLM=True` makes this pinned RD-Agent
version use the complete competition folder as its debug path and skip writing
a reduced `sample/avito-ranking` copy. This keeps the public bundle read-only,
at the cost of using full-size data during early debugging. Compose also sets
`ENABLE_CACHE=False` so cached command results from an older image cannot mask
runtime checks after a rebuild; this disables RD-Agent's local execution cache
for this service. The bounded launcher is:

```powershell
./scripts/run-agent.ps1 -RunSeconds 25200 -TokenBudget 15000000
```

The image command lets the RD-Agent loop continue until the runner's time or
token limit, or until RD-Agent exits. The run's working directory is
`/workspace/runs`, so default `log/` output stays on the host. Its scoring adapter
posts predictions to `http://grader:8000/score`; only the grader container can
read day-3 labels and write `runs/grader`.

Before a live run, set `GIGACHAT_CREDENTIALS` in the shell or an ignored
`.env` file and complete separate limited-call checks for GigaChat chat, JSON
output, and tool calls. Hypothesis embeddings are produced locally from word
and character ngrams, without a provider request. The no-key
smoke validates imports and the public `valid.py` CLI without running the
RD-Agent loop or making an LLM request.

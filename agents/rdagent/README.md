# RD-Agent container

The image pins RD-Agent `1.0.0`, Miniforge `24.11.3-0`, and Python `3.11`.
It uses the supported `DS_CODER_COSTEER_ENV_TYPE=conda` execution mode and
does not mount the Docker socket. The image imports the custom DataScience
scenario during build; the smoke script repeats this check against the built
image.

Compose gives RD-Agent a read-only mount of `data/prepared/rdagent_bundle`
at `/data/bundle` and its own writable host directory at `/workspace/runs`.
Its working directory is that writable mount, so default relative `log/`
artifacts are retained under host `runs/agent/log/`.
`DS_LOCAL_DATA_PATH=/data/bundle` points at the directory containing the
`avito-ranking` competition folder. `DS_SCEN` selects
`DataScienceScen`; the run command is:

```powershell
docker compose --profile agent --profile live run --rm rdagent rdagent data_science --competition avito-ranking --loop-n 1
```

The run's working directory is `/workspace/runs`, mounted from host
`runs/agent`, so default `log/` output stays under `runs/agent/log/`. Its scoring adapter
posts predictions to `http://grader:8000/score`; only the grader container can
read day-3 labels and write `runs/grader`.

Before a live run, configure `.env` and complete the separate limited-call
checks for GigaChat chat, JSON output, tool calls, and embeddings. The no-key
smoke validates imports and the public `valid.py` CLI without running the
RD-Agent loop or making an LLM request.

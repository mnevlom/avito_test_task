# Agentic AutoML Infrastructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Подготовить воспроизводимую локальную инфраструктуру экспериментов с R&D-Agent для ранжирования Авито.

**Architecture:** Доверенный код владеет исходными данными, сплитами и точной метрикой; агент видит только разрешённый пакет и получает оценку через отдельный адаптер. Все зависимости запускаются в Docker Desktop Linux-контейнерах, а результаты сохраняются по запускам вне Git.

**Tech Stack:** Python 3.11 в Docker, pytest, pandas/pyarrow, CatBoost или LightGBM для последующих контролей, R&D-Agent, Gpt2Giga, Docker Compose.

**Spec:** `docs/design.md`

## Next experiment: approved resource envelope (2026-12-09)

- Outer wall time: 3 hours (10,800 seconds); GigaChat token budget: 5,000,000
  provider-reported tokens. Both values are passed explicitly at launch.
- RD-Agent code execution timeout: 60 minutes per command. This is separate
  from the outer three-hour run limit.
- Docker Desktop WSL2 RAM ceiling: 24 GiB; agent container: 18 GiB and 12 CPU.
  Apply the WSL2 memory setting only after the short GPU benchmark completes.
- RTX 4070 Laptop 8 GiB: compare identical XGBoost training on CPU and GPU.
  Enable GPU for the next run only if the representative benchmark fits and
  improves elapsed training time.
  Result: XGBoost 3.2.0 on all 1,965,827 public train rows and 16 numeric
  features used 415 MiB peak VRAM; ten trees took 4.572 seconds on CPU and
  3.581 seconds on GPU. GPU access is enabled for the next run.
- Discuss any subsequent changes to time, token budget, CPU, RAM, GPU access,
  or resource connections with the user before applying them; these are
  experiment-design decisions.
- Before starting, verify the prepared task description, accounting diagnostics,
  per-run grader evidence, redacted support logs, Docker memory, and full tests.
  A local RD-Agent score alone is not a verified NDCG result.
- See `docs/incident-2026-12-09.md` for the failed 40-minute run and leakage
  audit. Inspect the next candidate's source for leakage before accepting it.

## Global Constraints

- Исходные архивы и `sample_submission.csv` в `DS Bootcamp Classic ML + LLM 27w1/` не изменять и не добавлять в Git.
- Разработка в текущей папке, ветка `infra/agentic-automl`; не создавать отдельный WSL-дистрибутив и не полагаться на Windows Python.
- Средний NDCG@10 считать только по выдачам с `target > 0`, с линейным gain и строковой развязкой равных `score` по `item_id`.
- Дни 0–2 train, день 3 dev, день 4 holdout; метки holdout не доступны агенту до выбора решения.
- Финальный CSV: ровно `search_id,item_id,score`, 979 632 пар из шаблона, конечные скоры.
- Не хранить ключи API в Git, логах или артефактах агента.

## Review Focus

- Выдача без положительных меток не должна войти в среднее.
- Равные скоры должны разрешаться строковым порядком `item_id`, включая числоподобные значения.
- Повторяющаяся или отсутствующая пара в submission должна приводить к ошибке.
- Строка с `NaN` или бесконечным `score` должна приводить к ошибке.
- День 4 не должен попасть в пакет для итераций агента.

---

### Task 1: Метрика и контракт ответа

**Files:** Create `src/avito_rank/metric.py`, `src/avito_rank/submission.py`, `tests/test_metric.py`, `tests/test_submission.py`, `pyproject.toml`, `Dockerfile`; copy the original task description and packer to `docs/source/README.md` and `tools/pack_submission.py` without modifying originals.

**Interfaces:** `mean_ndcg_at_10(frame: pandas.DataFrame) -> float` consumes `search_id,item_id,target,score`; `validate_submission(template: pandas.DataFrame, predictions: pandas.DataFrame) -> pandas.DataFrame` returns predictions aligned to template rows.

- [ ] Write tests for exact DCG/IDCG, empty-positive groups, string tie-breaking, duplicate/missing pairs and non-finite scores.
- [ ] Run tests and confirm they fail before implementation.
- [ ] Implement the two interfaces, package metadata and a minimal Python 3.11 test image.
- [ ] Run focused tests and confirm pass; copy source task files.
- [ ] Commit this task.

### Task 2: Воспроизводимая подготовка данных

**Files:** Create `src/avito_rank/data.py`, `src/avito_rank/splits.py`, `tests/test_splits.py`, `configs/splits.yaml`.

**Interfaces:** `prepare_data(source_dir: pathlib.Path, output_dir: pathlib.Path) -> dict[str, pathlib.Path]` reads raw files and writes Parquet plus `manifest.json`; `split_train(frame: pandas.DataFrame) -> tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]` returns train days 0–2, dev day 3, holdout day 4. Output layout: `output_dir/public/train.parquet` with target, `output_dir/public/dev.parquet` without target, `output_dir/private/dev_labels.parquet`, `output_dir/private/holdout.parquet` with target, `output_dir/public/test.parquet` without target. Keys `search_id,item_id` stay strings. The returned dictionary maps `train`, `dev`, `dev_labels`, `holdout`, `test`, `manifest` to these paths. Only `public/train.parquet` and `public/dev.parquet` may be mounted for iterative agent runs.

- [ ] Write tests for complete search groups, day allocation, row/key counts and no day-4 labels in agent-visible output.
- [ ] Run tests and confirm failure.
- [ ] Implement streaming or bounded-memory preparation and manifest hashes.
- [ ] Run focused tests; verify output counts against full raw data without editing it.
- [ ] Commit this task.

### Task 3: Контроли и воспроизводимый запуск

**Files:** Create `src/avito_rank/baselines.py`, `src/avito_rank/experiment.py`, `tests/test_baselines.py`, `configs/baseline.yaml`.

**Interfaces:** `pctr_baseline(frame: pandas.DataFrame) -> pandas.DataFrame` returns keys and score; `evaluate_run(predictions: pandas.DataFrame, answers: pandas.DataFrame, run_dir: pathlib.Path) -> float` verifies pairs, logs config/artifacts and calls the metric. A later model baseline may use the same interface.

- [ ] Write tests for pctr scores, metric integration and run artifact metadata.
- [ ] Run tests and confirm failure.
- [ ] Implement pctr baseline and experiment registry; add a tabular baseline only after the control path is stable.
- [ ] Run on the prepared day-3 split and record the first reference NDCG@10.
- [ ] Commit this task.

### Task 4: Пакет агента и закрытый оценщик

**Files:** Create `src/avito_rank/agent_bundle.py`, `src/avito_rank/grader.py`, `agents/rdagent/description.md`, `agents/rdagent/grade.py`, `agents/rdagent/valid.py`, `tests/test_agent_bundle.py`, `tests/test_grader.py`; update `pyproject.toml` for a small HTTP server and test client.

**Interfaces:** `build_agent_bundle(prepared_dir: pathlib.Path, bundle_dir: pathlib.Path) -> pathlib.Path` creates an RD-Agent custom-task layout: `avito-ranking/train/train.csv` (days 0–2 with target), `avito-ranking/test/test.csv` (day 3 without target), `avito-ranking/sample_submission.csv` (day-3 keys and zero score), `avito-ranking/description.md`, plus `eval/avito-ranking/grade.py` and `valid.py`. The eval scripts contain no labels. `create_app(labels_path: pathlib.Path, run_root: pathlib.Path) -> FastAPI` has `GET /health` and `POST /score` accepting raw CSV bytes and returning JSON with `score`; it reads labels only from its private mount and invokes `evaluate_run` from Task 3. Its `run_root` contains answer artifacts and is private to the grader. Neither bundle nor HTTP response exposes labels or day-4 data.

- [ ] Write tests for bundle layout, key/count preservation, public label isolation, malformed CSV and exact grader score.
- [ ] Run tests and confirm failure.
- [ ] Implement bundle materialization and grader; use only the trusted day-3 labels for scoring.
- [ ] Run the full suite in Docker and materialize the full day-3 bundle; verify its counts.
- [ ] Commit this task.

### Task 5: Контейнеры и R&D-Agent runtime

**Files:** Create `compose.yaml`, `.env.example`, `README.md`, `agents/rdagent/Dockerfile`, `agents/rdagent/README.md`, `src/avito_rank/grader_server.py`, `scripts/smoke.ps1`; keep the Task-1 `Dockerfile` as the test/project image and preserve the root `.dockerignore`.

**Interfaces:** Compose services `project`, `grader`, `gpt2giga`, `rdagent`. `python -m avito_rank.grader_server` reads `AVITO_LABELS_PATH` and `AVITO_GRADER_RUN_ROOT` from environment and serves the Task-4 app on port 8000. The grader alone mounts `data/prepared/private/dev_labels.parquet` and a private writable `runs/grader`; the agent mounts only the materialized bundle and its own writable `runs/agent`, never `runs/grader`. Start with `DS_CODER_COSTEER_ENV_TYPE=conda` inside the agent container, no Docker socket mount. Use the pinned published `ghcr.io/ai-forever/gpt2giga:0.3.1` image, `GIGACHAT_MODEL=GigaChat-3-Ultra` and `GIGACHAT_SCOPE=GIGACHAT_API_PERS`; keep credentials in ignored `.env`. Pin a tested R&D-Agent version in the agent image. A no-credential smoke test checks Compose configuration, images, mounts, imports and grader health without invoking an LLM. Live chat/JSON/tool/embedding compatibility requires separate limited calls after credentials are provided.

- [ ] Write a smoke script that fails if the agent mounts raw or private paths, imports fail, the generated `valid.py` cannot validate `sample_submission.csv`, or the grader is unreachable.
- [ ] Run the smoke script and confirm expected failure before wiring services.
- [ ] Pin container dependencies; wire mounts, resource limits, secrets through environment and agent configuration.
- [ ] Build and run the no-credential smoke test; document live GigaChat checks requiring credentials.
- [ ] Commit this task.

### Task 6: Финальный путь к отправке

**Files:** Create `src/avito_rank/finalize.py`, `tests/test_finalize.py`, `scripts/finalize.ps1`, `scripts/setup.ps1`; update `README.md` and, if the packer needs to run inside the project image, `Dockerfile`.

**Interfaces:** `finalize_predictions(template_path: pathlib.Path, predictions_path: pathlib.Path, output_path: pathlib.Path) -> pathlib.Path` validates all pairs and writes `search_id,item_id,score` in template order. The CLI has optional `--pack-output` to invoke the original packer.

`scripts/setup.ps1` gives a reproducible Docker-only path from the supplied raw folder to `data/prepared/manifest.json` and the public RD-Agent bundle. It must not alter the raw archives, expose private labels to the agent service, or rely on Windows Python. The README documents setup, smoke, and finalization commands for a fresh checkout.

- [ ] Write tests using a small template with missing, duplicate, non-finite and valid predictions.
- [ ] Run tests and confirm failure.
- [ ] Implement finalizer and CLI; integrate the copied original packer.
- [ ] Run setup through Docker from a fresh output directory, and document the source-data prerequisite.
- [ ] Run focused tests and a full-size format check with a pctr-derived test score file.
- [ ] Commit this task.

## Completion

- [ ] Run all tests inside Docker and record results.
- [ ] Review the complete branch against `docs/design.md` and this plan.
- [ ] Confirm Git tracks only source, documentation and small configuration files.
- [ ] Report what works locally and what awaits GigaChat credentials or a long agent run.

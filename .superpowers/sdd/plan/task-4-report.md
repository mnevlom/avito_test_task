# Task 4 report — RD-Agent bundle and private grader

## Result

Implemented the public RD-Agent custom-task bundle and the private FastAPI
grader. `build_agent_bundle()` reads only `public/train.parquet` and
`public/dev.parquet`; it rejects nonempty destinations so old answer files
cannot remain in a reused bundle directory. The generated tree contains the
required train, test, sample submission, task description, and label-free
`grade.py` / `valid.py` helpers. The helpers are embedded as package resources,
so bundle generation works from the project image without mounting `agents/`.

The grader accepts raw CSV request bytes, enforces the exact three-column
schema, and calls the existing `validate_submission()` and `evaluate_run()`.
It returns only `{"score": ...}`; validation and evaluation errors are
sanitized. Each run writes evaluation artifacts under a unique subdirectory of
the caller-provided private `run_root`, including the answer copy written by
Task 3.

The helper CLI follows the RD-Agent custom-dataset behavior: `grade.py` reads
`submission.csv` and prints JSON with `competition_id` and `score`; `valid.py`
checks that file against the public sample keys. This matches the [RD-Agent
custom dataset guide](https://github.com/microsoft/RD-Agent/blob/main/docs/scens/data_science.rst)
and its [example grader](https://github.com/microsoft/RD-Agent/blob/main/rdagent/scenarios/data_science/example/eval/arf-12-hours-prediction-task/grade.py).

## RED / GREEN evidence

- Initial focused Docker run was RED during collection: `avito_rank.agent_bundle`
  did not exist and FastAPI was not installed.
- After implementation, focused runs exposed the missing packaged eval scripts
  and a test fixture issue; the scripts were moved into package resources and
  the fixture was corrected.
- The stale-destination guard test was RED first (`DID NOT RAISE
  FileExistsError`) and GREEN after the guard was added.
- Focused grader and bundle suite: **6 passed**.
- Final full Docker suite after pinning the test client compatibility range:
  **23 passed in 1.72s**, clean output, no warnings.
- The warning had come from Starlette's `TestClient` importing AnyIO's
  deprecated `anyio.abc.BlockingPortal` alias. Optional test dependencies now
  constrain AnyIO to `<4.15`, before the alias became deprecated ([upstream
  issue](https://github.com/Kludex/starlette/issues/3497)).

## Full public bundle counts

Materialized at `data/prepared/rdagent_bundle` from the prepared parquet files.
The manifest and generated files agree:

| File role | Rows | Search groups |
| --- | ---: | ---: |
| Train, days 0–2 with target | 1,965,827 | 57,655 |
| Test, day 3 without target | 628,634 | 18,301 |
| Sample submission, day-3 keys with zero score | 628,634 | 18,301 |

The generated train columns include `target`; the day-3 test columns do not.
The sample keys match the day-3 keys in their original order. No private labels,
day-4 records, raw archives, or answer artifacts were copied into the bundle.

## Self-review

- The bundle builder validates the day partitions and target-column boundary
  before writing CSVs, and only reads the two public parquet paths.
- Packaged evaluator scripts contain no labels and use the public sample for
  key validation.
- The endpoint validates complete unique key pairs and finite scores with the
  project validator. Public error bodies do not include parser, validator, or
  label details.
- `evaluate_run()` writes answers, so the caller must keep `run_root` on the
  grader's private mount as specified in the task brief. Compose mount wiring
  remains Task 5 work.
- The full suite was run in Docker Linux. No Windows Python was used.

## Commit scope

Only Task 4 files are included: the two grader/bundle modules, package-bundled
RD-Agent eval helpers, `agents/rdagent` task files, the two test files,
`pyproject.toml`, and this report. The generated full-size bundle remains in
the ignored prepared-data directory. No raw archives were changed.

## Fix round 1 — standalone Docker config

Review found that the earlier full-suite run used a workspace bind mount, which
made `configs/baseline.yaml` available to `evaluate_run()`. The standalone image
did not contain this runtime config. Before the fix:

```text
$ docker run --rm avito-rank-task4
.....F...F.............                                                  [100%]
...
FileNotFoundError: /usr/local/lib/python3.11/configs/baseline.yaml
...
2 failed, 21 passed in 1.16s
```

Root cause: the project image copied `pyproject.toml`, `src/`, and `tests/`, but
not the small `configs/` directory that `evaluate_run()` reads. Added
`COPY configs ./configs` to the project Dockerfile. After rebuilding, ran the
full suite in the image with no bind mount:

```text
$ docker run --rm avito-rank-task4
.......................                                                  [100%]
23 passed in 1.13s
```

This verifies both the existing experiment artifact test and the grader `/score`
path in the standalone image.

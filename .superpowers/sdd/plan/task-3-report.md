# Task 3 — контроль pctr и журнал экспериментов

## Результат

Реализованы pctr-контроль и доверенная оценка запуска. Baseline использует `pctr` как score, сохраняя исходные ключи; оценщик проверяет точное соответствие пар через `validate_submission`, считает `mean_ndcg_at_10` и сохраняет конфиг, прогнозы, ответы, `run.json` и `run.log`.

На полном подготовленном dev day 3: **628 634 строки, 18 301 выдача, NDCG@10 = 0.26206070443915896**. Оценка выполнена по `data/prepared/public/dev.parquet` и доверенным `data/prepared/private/dev_labels.parquet`. Разбиение day4 и его метки не открывались.

## TDD и проверка

Все Python-команды выполнялись в Docker Linux. RED до реализации:

```powershell
docker run --rm avito-rank-task3 python -m pytest -q tests/test_baselines.py
```

Итог: сборка тестов остановилась с ожидаемым `ModuleNotFoundError: No module named 'avito_rank.baselines'`.

Во время self-review добавлена проверка, что журнал сохраняет идентификатор кода. RED этого случая:

```powershell
docker run --rm -e PYTHONPATH=/workspace/src -v "C:\Users\anna\хацкер\avito_bootcamp_second_chance:/workspace" -w /workspace avito-rank-task3 python -m pytest -q tests/test_baselines.py
```

Результат до исправления: `1 failed, 3 passed`; slim-образ не содержит Git. Журнал дополнен стабильным SHA-256 исходных модулей как fallback, когда Git недоступен.

GREEN, текущий код:

```powershell
docker run --rm -e PYTHONPATH=/workspace/src -v "C:\Users\anna\хацкер\avito_bootcamp_second_chance:/workspace" -w /workspace avito-rank-task3 python -m pytest -q tests/test_baselines.py
```

Результат: `4 passed`.

Полный suite:

```powershell
docker run --rm -e PYTHONPATH=/workspace/src -v "C:\Users\anna\хацкер\avito_bootcamp_second_chance:/workspace" -w /workspace avito-rank-task3 python -m pytest -q
```

Результат: `16 passed`.

Full-dev контроль запущен в том же образе через `pctr_baseline(dev)` и `evaluate_run(..., Path('runs/pctr-day3'))`; вывел `rows=628634 searches=18301 score=0.262060704439159`.

## Артефакты и self-review

- `configs/baseline.yaml` фиксирует имя baseline, seed, метрику и версию подготовленных данных.
- `runs/pctr-day3/run.json` содержит точный score, seed, версию данных, code revision/fingerprint, elapsed time, token cost, hash конфига и список артефактов. `run.log` содержит краткую запись запуска.
- Проверка пар идёт до создания каталога или файлов запуска. Прогнозы сохраняются в порядке ключей answers. Тесты покрывают pctr, NDCG интеграцию, метаданные, неполные и дублирующиеся пары.
- **Доверенность каталога:** `answers.parquet` содержит приватные dev labels. `run_dir` должен указывать только на доверенный каталог оценщика и не должен монтироваться в агентский контейнер. `runs/` исключён из Git.
- Docker slim-образ не имеет `git`; поэтому `code_revision` содержит SHA-256 исходных модулей как воспроизводимый fallback. При наличии Git записывается commit SHA.
- `git diff --check` пройден. Исходные архивы и day4 labels не менялись.

## Изменённые файлы

- `src/avito_rank/baselines.py`
- `src/avito_rank/experiment.py`
- `tests/test_baselines.py`
- `configs/baseline.yaml`
- `.superpowers/sdd/plan/task-3-report.md`

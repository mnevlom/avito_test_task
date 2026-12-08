# Task 2 — подготовка данных

## Статус

Реализованы day-based сплиты train/dev/holdout и чанковая подготовка Parquet с манифестом SHA-256. Исходные gzip-файлы не изменялись. Полная подготовка и проверки запускались только в Docker с Python 3.11.

## TDD и проверки

**RED:** тесты `tests/test_splits.py` были написаны до реализации. Команда:

```powershell
docker run --rm -v "${PWD}:/app" -w /app -e PYTHONPATH=/app/src avito-rank-task2 python -m pytest -q tests/test_splits.py
```

Результат до реализации: ожидаемый `ModuleNotFoundError: No module named 'avito_rank.data'` при сборе тестов.

**GREEN, focused:** та же команда после реализации — `3 passed in 0.85s`.

**Полный набор тестов:**

```powershell
docker run --rm -v "${PWD}:/app" -w /app -e PYTHONPATH=/app/src avito-rank-task2 python -m pytest -q
```

Результат: `12 passed in 1.89s`.

**Полный raw count check:** `prepare_data(Path('DS Bootcamp Classic ML + LLM 27w1'), Path('data/prepared'))` выполнился в контейнере; отдельная проверка Parquet подтвердила:

| Набор | Строк |
| --- | ---: |
| raw train | 3,241,272 |
| `public/train.parquet` (дни 0–2) | 1,965,827 |
| `public/dev.parquet` (день 3) | 628,634 |
| `private/dev_labels.parquet` | 628,634 |
| `private/holdout.parquet` (день 4) | 646,811 |
| raw test / `public/test.parquet` | 979,632 |

Сумма train/dev/holdout совпала с raw train. Для полных выходов проверены распределения дней, отсутствие `target` в public dev/test, наличие метки в train и private holdout, строковый тип ключей и counts search groups: train 57,655, dev 18,301, holdout 19,084, test 29,368. SHA-256 записан в `data/prepared/manifest.json` для обоих источников и каждого Parquet файла.

## Изменённые файлы

- `src/avito_rank/data.py` — чанковое чтение CSV gzip, запись Parquet и manifest.
- `src/avito_rank/splits.py` — проверка и разделение по дням с сохранением целых search groups.
- `tests/test_splits.py` — проверки сплитов, ключей, counts и изоляции меток.
- `configs/splits.yaml` — политика дней и пути, доступные агенту.
- `pyproject.toml` — добавлен `pyarrow>=20,<25` для Parquet.

`Dockerfile` не менялся: установка зависимостей идёт через `pyproject.toml` в существующем Python 3.11 образе. Подготовленные данные лежат в исключённом из Git `data/prepared/`.

## Self-review

- Размер читаемого чанка ограничен 100,000 строками; дополнительно в памяти хранится только соответствие около 95 тыс. `search_id` дню для выявления группы, пересекающей границу чанка.
- Ключи читаются как pandas `string`, поэтому числоподобные значения вроде `0007` сохраняются текстом.
- В manifest открыты только `public/train.parquet` и `public/dev.parquet`; day 4 метки записываются только в `private/holdout.parquet`.
- Каждый Parquet файл публикуется после окончания чтения источников и имеет SHA-256 в manifest. Публикация пяти файлов идёт последовательно, поэтому аварийное завершение в коротком промежутке между заменами может оставить смешанную версию; хеши manifest позволят обнаружить несоответствие.
- Diff проверен через `git diff --check`; полный тестовый набор и полная проверка counts прошли.

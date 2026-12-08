"""Bounded-memory preparation of the raw Avito ranking files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from avito_rank.splits import split_train

_CHUNK_ROWS = 100_000
_KEY_COLUMNS = {"search_id", "item_id"}
_TEXT_COLUMNS = {"query", "title"}
_OUTPUT_NAMES = ("train", "dev", "dev_labels", "holdout", "test")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_chunk(frame: pd.DataFrame, *, has_target: bool) -> pd.DataFrame:
    for key in _KEY_COLUMNS.intersection(frame.columns):
        frame[key] = frame[key].astype("string")
    for column in _TEXT_COLUMNS.intersection(frame.columns):
        frame[column] = frame[column].astype("string")
    for column in frame.columns:
        if column in _KEY_COLUMNS or column in _TEXT_COLUMNS:
            continue
        values = pd.to_numeric(frame[column], errors="raise")
        frame[column] = values.astype("Int64" if column in {"day", "target"} else "Float64")
    if "day" not in frame:
        raise ValueError("raw data is missing required day column")
    if has_target and "target" not in frame:
        raise ValueError("train data is missing required target column")
    return frame


def _project_outputs(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    train, dev, holdout = split_train(frame)
    label_columns = [column for column in ("search_id", "item_id", "target") if column in dev]
    features = dev.drop(columns=["target"], errors="ignore")
    return {
        "train": train,
        "dev": features,
        "dev_labels": dev[label_columns],
        "holdout": holdout,
    }


def _file_metadata(path: Path, rows: int) -> dict[str, Any]:
    return {
        "path": path.as_posix(),
        "rows": rows,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def prepare_data(source_dir: Path, output_dir: Path) -> dict[str, Path]:
    """Prepare Parquet splits and a hash manifest without loading full CSVs."""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    train_source = source_dir / "train.csv.gz"
    test_source = source_dir / "test.csv.gz"
    for source in (train_source, test_source):
        if not source.is_file():
            raise FileNotFoundError(source)

    public_dir = output_dir / "public"
    private_dir = output_dir / "private"
    public_dir.mkdir(parents=True, exist_ok=True)
    private_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": public_dir / "train.parquet",
        "dev": public_dir / "dev.parquet",
        "dev_labels": private_dir / "dev_labels.parquet",
        "holdout": private_dir / "holdout.parquet",
        "test": public_dir / "test.parquet",
        "manifest": output_dir / "manifest.json",
    }
    temporary_paths = {name: path.with_suffix(path.suffix + ".partial") for name, path in paths.items() if name != "manifest"}
    for path in temporary_paths.values():
        path.unlink(missing_ok=True)

    writers: dict[str, pq.ParquetWriter] = {}
    schemas: dict[str, pa.Schema] = {}
    row_counts = dict.fromkeys(_OUTPUT_NAMES, 0)
    source_rows = {"train.csv.gz": 0, "test.csv.gz": 0}
    observed_search_days: dict[str, int] = {}

    def write_frames(named_frames: dict[str, pd.DataFrame]) -> None:
        for name, part in named_frames.items():
            table = pa.Table.from_pandas(part, preserve_index=False)
            if name not in writers:
                schemas[name] = table.schema
                writers[name] = pq.ParquetWriter(temporary_paths[name], table.schema, compression="zstd")
            elif table.schema != schemas[name]:
                table = table.cast(schemas[name], safe=False)
            writers[name].write_table(table)
            row_counts[name] += len(part)

    try:
        for source_path, source_name, is_train in (
            (train_source, "train.csv.gz", True),
            (test_source, "test.csv.gz", False),
        ):
            chunks = pd.read_csv(
                source_path,
                compression="gzip",
                chunksize=_CHUNK_ROWS,
                dtype={"search_id": "string", "item_id": "string", "query": "string", "title": "string"},
            )
            for chunk in chunks:
                chunk = _normalize_chunk(chunk, has_target=is_train)
                source_rows[source_name] += len(chunk)
                if is_train:
                    for search_id, group in chunk[["search_id", "day"]].groupby("search_id", sort=False, dropna=False):
                        days = group["day"].dropna().unique()
                        if len(days) != 1:
                            raise ValueError("a search_id appears on multiple days or has no day")
                        day = int(days[0])
                        previous_day = observed_search_days.setdefault(str(search_id), day)
                        if previous_day != day:
                            raise ValueError("a search_id appears on multiple days")
                    projected = _project_outputs(chunk)
                    # Initialize all split files even when this particular chunk has no rows for a split.
                    empty = _project_outputs(chunk.iloc[:0])
                    projected = {name: projected[name] if len(projected[name]) else empty[name] for name in projected}
                    write_frames(projected)
                else:
                    test_features = chunk.drop(columns=["target"], errors="ignore")
                    write_frames({"test": test_features})
    finally:
        for writer in writers.values():
            writer.close()

    for name in _OUTPUT_NAMES:
        temporary_paths[name].replace(paths[name])

    manifest = {
        "format_version": 1,
        "split_policy": {"train_days": [0, 1, 2], "dev_day": 3, "holdout_day": 4},
        "agent_visible_paths": ["public/train.parquet", "public/dev.parquet"],
        "sources": {
            source.name: {"bytes": source.stat().st_size, "rows": source_rows[source.name], "sha256": _sha256(source)}
            for source in (train_source, test_source)
        },
        "files": {
            name: {
                **_file_metadata(paths[name], row_counts[name]),
                "path": paths[name].relative_to(output_dir).as_posix(),
            }
            for name in _OUTPUT_NAMES
        },
    }
    temporary_manifest = paths["manifest"].with_suffix(".json.partial")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary_manifest.replace(paths["manifest"])
    return paths

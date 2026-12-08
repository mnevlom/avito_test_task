import json

import pandas as pd
import pytest

from avito_rank.data import prepare_data
from avito_rank.splits import split_train


def _train_frame() -> pd.DataFrame:
    rows = []
    for day in range(5):
        for search in range(2):
            search_id = f"day{day}-search{search}"
            rows.extend(
                [
                    {"search_id": search_id, "item_id": f"{search}-1", "day": day, "target": 1},
                    {"search_id": search_id, "item_id": f"{search}-2", "day": day, "target": 0},
                ]
            )
    return pd.DataFrame(rows)


def test_split_train_allocates_complete_search_groups_by_day() -> None:
    frame = _train_frame()

    train, dev, holdout = split_train(frame)

    assert set(train["day"]) == {0, 1, 2}
    assert set(dev["day"]) == {3}
    assert set(holdout["day"]) == {4}
    assert train["search_id"].nunique() == 6
    assert dev["search_id"].nunique() == 2
    assert holdout["search_id"].nunique() == 2
    assert not (set(train.search_id) & set(dev.search_id))
    assert not (set(train.search_id) & set(holdout.search_id))
    assert not (set(dev.search_id) & set(holdout.search_id))
    allocated_pairs = pd.concat([train, dev, holdout])[['search_id', 'item_id']]
    original_pairs = frame[['search_id', 'item_id']]
    assert len(allocated_pairs.drop_duplicates()) == len(frame)
    assert set(map(tuple, allocated_pairs.to_numpy())) == set(map(tuple, original_pairs.to_numpy()))
    assert train.groupby('search_id').size().eq(2).all()
    assert dev.groupby('search_id').size().eq(2).all()
    assert holdout.groupby('search_id').size().eq(2).all()
    assert all(group["day"].nunique() == 1 for _, group in frame.groupby("search_id"))


def test_prepare_data_writes_expected_rows_and_hides_dev_and_holdout_labels(tmp_path) -> None:
    source = tmp_path / "source"
    output = tmp_path / "prepared"
    source.mkdir()
    _train_frame().to_csv(source / "train.csv.gz", index=False, compression="gzip")
    test = pd.DataFrame(
        [
            {"search_id": "900000000000000001", "item_id": "0007", "day": 8, "feature": 1.0},
            {"search_id": "900000000000000001", "item_id": "10", "day": 8, "feature": 2.0},
        ]
    )
    test.to_csv(source / "test.csv.gz", index=False, compression="gzip")

    paths = prepare_data(source, output)

    assert set(paths) == {"train", "dev", "dev_labels", "holdout", "test", "manifest"}
    train = pd.read_parquet(paths["train"])
    dev = pd.read_parquet(paths["dev"])
    dev_labels = pd.read_parquet(paths["dev_labels"])
    holdout = pd.read_parquet(paths["holdout"])
    test_out = pd.read_parquet(paths["test"])
    assert len(train) == 12
    assert len(dev) == 4
    assert len(dev_labels) == 4
    assert len(holdout) == 4
    assert len(test_out) == 2
    assert "target" in train and "target" not in dev and "target" not in test_out
    assert set(dev_labels.columns) == {"search_id", "item_id", "target"}
    assert "target" in holdout and set(holdout.day) == {4}
    assert set(dev.day) == {3}
    assert dev.search_id.nunique() == 2 and holdout.search_id.nunique() == 2
    assert train.search_id.nunique() == 6
    assert train[["search_id", "item_id"]].drop_duplicates().shape[0] == len(train)
    assert dev[["search_id", "item_id"]].drop_duplicates().shape[0] == len(dev)
    assert dev_labels[["search_id", "item_id"]].drop_duplicates().shape[0] == len(dev_labels)
    assert holdout[["search_id", "item_id"]].drop_duplicates().shape[0] == len(holdout)
    assert test_out[["search_id", "item_id"]].drop_duplicates().shape[0] == len(test_out)
    assert train.search_id.map(type).eq(str).all()
    assert test_out.search_id.map(type).eq(str).all()
    assert test_out.item_id.tolist() == ["0007", "10"]
    assert "target" not in pd.read_parquet(output / "public" / "dev.parquet").columns
    assert "target" not in pd.read_parquet(output / "public" / "test.parquet").columns
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["files"]["train"]["rows"] == 12
    assert manifest["files"]["test"]["rows"] == 2
    assert manifest["sources"]["train.csv.gz"]["sha256"]
    assert all(manifest["files"][name]["sha256"] for name in paths if name != "manifest")


def test_split_train_rejects_a_search_group_spanning_days() -> None:
    frame = pd.DataFrame(
        [
            {"search_id": "same", "item_id": "a", "day": 2, "target": 0},
            {"search_id": "same", "item_id": "b", "day": 3, "target": 1},
        ]
    )

    with pytest.raises(ValueError, match="multiple days"):
        split_train(frame)

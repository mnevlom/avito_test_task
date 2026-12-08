from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from avito_rank.finalize import finalize_predictions


def _write_csv(path: Path, frame: pd.DataFrame) -> Path:
    frame.to_csv(path, index=False)
    return path


def test_finalize_predictions_validates_pairs_and_writes_template_order(tmp_path: Path) -> None:
    template = _write_csv(
        tmp_path / "template.csv",
        pd.DataFrame({"search_id": ["0002", "0001"], "item_id": ["002", "010"], "score": [0.0, 0.0]}),
    )
    predictions = _write_csv(
        tmp_path / "predictions.csv",
        pd.DataFrame({"search_id": ["0001", "0002"], "item_id": ["010", "002"], "score": [0.2, 0.9]}),
    )
    output = tmp_path / "submission.csv"

    result = finalize_predictions(template, predictions, output)

    assert result == output
    written = pd.read_csv(output, dtype={"search_id": "string", "item_id": "string"})
    assert list(written.columns) == ["search_id", "item_id", "score"]
    assert written[["search_id", "item_id"]].values.tolist() == [["0002", "002"], ["0001", "010"]]
    assert written["score"].tolist() == [0.9, 0.2]


def test_finalize_cli_can_pack_to_original_stepik_format(tmp_path: Path) -> None:
    template = _write_csv(
        tmp_path / "template.csv",
        pd.DataFrame({"search_id": ["s1", "s1", "s2"], "item_id": ["a", "b", "c"]}),
    )
    predictions = _write_csv(
        tmp_path / "predictions.csv",
        pd.DataFrame({"search_id": ["s1", "s1", "s2"], "item_id": ["a", "b", "c"], "score": [0.1, 0.9, 0.5]}),
    )
    output = tmp_path / "submission.csv"
    packed = tmp_path / "packed.txt"

    subprocess.run(
        [
            sys.executable,
            "-m",
            "avito_rank.finalize",
            "--template",
            str(template),
            "--predictions",
            str(predictions),
            "--output",
            str(output),
            "--pack-output",
            str(packed),
        ],
        check=True,
    )

    assert packed.read_text(encoding="ascii").startswith("BOOTCAMP-TOP10-1\n")


@pytest.mark.parametrize(
    "pairs,scores,error",
    [
        ([ ("s1", "a") ], [0.1], "exactly match"),
        ([ ("s1", "a"), ("s1", "a") ], [0.1, 0.2], "duplicate"),
        ([ ("s1", "a"), ("s2", "b") ], [0.1, float("inf")], "finite"),
    ],
)
def test_finalize_predictions_rejects_invalid_pair_sets_and_scores(
    tmp_path: Path, pairs: list[tuple[str, str]], scores: list[float], error: str
) -> None:
    template = _write_csv(
        tmp_path / "template.csv",
        pd.DataFrame({"search_id": ["s1", "s2"], "item_id": ["a", "b"]}),
    )
    predictions = _write_csv(
        tmp_path / "predictions.csv",
        pd.DataFrame({"search_id": [p[0] for p in pairs], "item_id": [p[1] for p in pairs], "score": scores}),
    )

    with pytest.raises(ValueError, match=error):
        finalize_predictions(template, predictions, tmp_path / "submission.csv")

"""Validate predictions and write a submission in the public template order."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from avito_rank.submission import validate_submission

_KEY_COLUMNS = ["search_id", "item_id"]
_OUTPUT_COLUMNS = ["search_id", "item_id", "score"]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path,
        dtype={column: "string" for column in _KEY_COLUMNS},
        keep_default_na=False,
        float_precision="round_trip",
    )


def finalize_predictions(
    template_path: Path, predictions_path: Path, output_path: Path
) -> Path:
    """Validate predictions against a key template and write aligned CSV output."""
    template_path = Path(template_path)
    predictions_path = Path(predictions_path)
    output_path = Path(output_path)

    template = _read_csv(template_path)
    predictions = _read_csv(predictions_path)
    if set(template.columns) not in (set(_KEY_COLUMNS), set(_OUTPUT_COLUMNS)):
        raise ValueError("template must contain search_id,item_id and an optional score column")
    if set(predictions.columns) != set(_OUTPUT_COLUMNS) or len(predictions.columns) != 3:
        raise ValueError("predictions must contain exactly search_id,item_id,score")

    aligned = validate_submission(template[_KEY_COLUMNS], predictions[_OUTPUT_COLUMNS])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    aligned[_OUTPUT_COLUMNS].to_csv(output_path, index=False)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pack-output",
        type=Path,
        help="also create the compact Stepik encoding at this path",
    )
    args = parser.parse_args()

    try:
        output = finalize_predictions(args.template, args.predictions, args.output)
        if args.pack_output is not None:
            packer = Path("/app/tools/pack_submission.py")
            if not packer.is_file():
                packer = Path(__file__).resolve().parents[2] / "tools" / "pack_submission.py"
            if not packer.is_file():
                raise FileNotFoundError("tools/pack_submission.py is missing from the project image")
            subprocess.run(
                [
                    sys.executable,
                    str(packer),
                    str(output),
                    "--candidates",
                    str(args.template),
                    "--output",
                    str(args.pack_output),
                ],
                check=True,
            )
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Finalization failed: {error}\n")
    print(output)


if __name__ == "__main__":
    main()

"""RD-Agent grading adapter: submit submission.csv to the private grader."""

import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


def grade(prediction_csv: bytes, grader_url: str | None = None) -> float:
    url = grader_url or os.environ.get("AVITO_GRADER_URL", "http://grader:8000/score")
    request = Request(url, data=prediction_csv, headers={"Content-Type": "text/csv"}, method="POST")
    with urlopen(request, timeout=120) as response:
        result = json.loads(response.read())
    return float(result["score"])


if __name__ == "__main__":
    value = grade(Path("submission.csv").read_bytes())
    print(json.dumps({"competition_id": "avito-ranking", "score": value}))

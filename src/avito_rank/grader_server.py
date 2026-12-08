"""Run the private Task 4 grader as an HTTP service."""

from __future__ import annotations

import os
from pathlib import Path

import uvicorn

from avito_rank.grader import create_app


def main() -> None:
    """Read private paths from the environment and serve on port 8000."""
    labels_value = os.environ.get("AVITO_LABELS_PATH")
    run_root_value = os.environ.get("AVITO_GRADER_RUN_ROOT")
    missing = [
        name
        for name, value in (
            ("AVITO_LABELS_PATH", labels_value),
            ("AVITO_GRADER_RUN_ROOT", run_root_value),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    host = os.environ.get("AVITO_GRADER_HOST", "0.0.0.0")
    port = int(os.environ.get("AVITO_GRADER_PORT", "8000"))
    app = create_app(Path(labels_value), Path(run_root_value))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()

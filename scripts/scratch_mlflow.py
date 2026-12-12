"""Make a self-contained scratch copy of the project's MLflow store (database and artifacts).

Usage: uv run python scripts/scratch_mlflow.py /tmp/my-chapter/ml
Then:  export TSF_MLFLOW_DIR=/tmp/my-chapter/ml

The copy's artifact paths are rewritten to point inside the copy, so runs logged against it (forecast
files included) never touch the project's mlflow.db or mlruns/.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path

from tsf import config


def main(dest: str) -> None:
    dst = Path(dest).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    src_db, src_runs = config.PROJECT_ROOT / "mlflow.db", config.PROJECT_ROOT / "mlruns"
    shutil.copy2(src_db, dst / "mlflow.db")
    if (dst / "mlruns").exists():
        shutil.rmtree(dst / "mlruns")
    shutil.copytree(src_runs, dst / "mlruns")
    old, new = src_runs.as_uri(), (dst / "mlruns").as_uri()
    con = sqlite3.connect(dst / "mlflow.db")
    con.execute("UPDATE experiments SET artifact_location = replace(artifact_location, ?, ?)", (old, new))
    con.execute("UPDATE runs SET artifact_uri = replace(artifact_uri, ?, ?)", (old, new))
    con.commit()
    left = con.execute(
        "SELECT (SELECT count(*) FROM experiments WHERE artifact_location LIKE ?) + "
        "(SELECT count(*) FROM runs WHERE artifact_uri LIKE ?)",
        (old + "%", old + "%"),
    ).fetchone()[0]
    con.close()
    if left:
        raise RuntimeError(f"{left} artifact paths still point at the project store")
    print(f"Scratch MLflow store ready at {dst}. Use: export TSF_MLFLOW_DIR={dst}")


if __name__ == "__main__":
    main(sys.argv[1])

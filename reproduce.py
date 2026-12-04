"""Run the TALIS paper analysis, generate exhibits and validate the estimates."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--offline", action="store_true", help="Use verified local archives only.")
    args = parser.parse_args()

    data_dir = str(args.data_dir.resolve())
    prepare_args = ["--data-dir", data_dir]
    if args.offline:
        prepare_args.append("--offline")
    tasks = [
        ("prepare_data.py", prepare_args),
        ("analyse_international.py", ["--data", data_dir]),
        ("diagnose_selection.py", ["--data", data_dir]),
        ("render_international.py", []),
        ("validate_international.py", ["--data", data_dir]),
    ]
    environment = dict(os.environ)
    for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        environment.setdefault(setting, "1")

    for script, arguments in tasks:
        print(f"Running {script}", flush=True)
        subprocess.run(
            [sys.executable, str(SCRIPTS / script), *arguments],
            cwd=ROOT,
            env=environment,
            check=True,
        )
    print(f"Results and exhibits are in {ROOT / 'outputs'}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CORE_STEPS = [
    "02_ml_benchmark.py",
    "03_evaluation_plots.py",
    "04_shap_analysis.py",
]


def run_script(script_name: str) -> None:
    script_path = ROOT / "src" / script_name
    print(f"Running {script_name}", flush=True)
    subprocess.run([sys.executable, str(script_path)], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the exploratory ML benchmark, evaluation, and SHAP outputs."
    )
    parser.add_argument(
        "--preprocess",
        action="store_true",
        help="Download the GEO cohorts and regenerate the processed input matrices first.",
    )
    args = parser.parse_args()

    if args.preprocess:
        run_script("01_data_preprocessing.py")

    required_inputs = [
        ROOT / "data" / "processed" / "data_train.csv",
        ROOT / "data" / "processed" / "data_valid.csv",
    ]
    missing_inputs = [path for path in required_inputs if not path.exists()]
    if missing_inputs:
        missing = "\n".join(str(path.relative_to(ROOT)) for path in missing_inputs)
        raise FileNotFoundError(f"Required processed input files are missing:\n{missing}")

    for script_name in CORE_STEPS:
        run_script(script_name)


if __name__ == "__main__":
    main()

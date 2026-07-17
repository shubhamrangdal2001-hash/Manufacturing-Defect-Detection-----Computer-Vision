"""Download the exact Kaggle dataset used by this project.

Windows PowerShell example:
    python scripts/download_kaggle_data.py

Kaggle credentials can be provided through ``~/.kaggle/kaggle.json`` or the environment
variables KAGGLE_USERNAME and KAGGLE_KEY. The script never stores credentials in the repo.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_SLUG = "kaustubhdikshit/neu-surface-defect-database"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET_SLUG)
    parser.add_argument("--output", default=str(PROJECT_ROOT / "data" / "raw" / "neu_surface_defect"))
    parser.add_argument("--force", action="store_true", help="Download again even when files already exist.")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    existing_files = [path for path in output.rglob("*") if path.is_file()]
    if existing_files and not args.force:
        logging.warning("Dataset directory already contains %d files. Use --force to redownload.", len(existing_files))
        return 0

    command = [
        sys.executable,
        "-m",
        "kaggle",
        "datasets",
        "download",
        "-d",
        args.dataset,
        "-p",
        str(output),
        "--unzip",
    ]
    logging.info("Running Kaggle download into %s", output)
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError:
        logging.error("Kaggle CLI not found. Install requirements first.")
        return 1
    except subprocess.CalledProcessError as exc:
        logging.error("Kaggle download failed with exit code %s. Check credentials and internet access.", exc.returncode)
        return exc.returncode

    file_count = sum(1 for path in output.rglob("*") if path.is_file())
    logging.info("Download complete. Found %d extracted files.", file_count)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    raise SystemExit(main())

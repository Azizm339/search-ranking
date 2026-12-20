import os
import subprocess
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
os.environ.update(POLARS_MAX_THREADS="2", OPENBLAS_NUM_THREADS="1")
for file in ["train.csv.gz", "test.csv.gz", "sample_submission.csv"]:
    if not Path(file).is_file():
        sys.exit(f"Поместите {file} рядом с run.py")
if Path("submission-top10.txt").exists():
    sys.exit("Переместите прежний submission-top10.txt перед повторным запуском.")
for args in [
    ["prep.py", "test", "train"],
    ["model.py"],
    ["pack_submission.py", "submission.csv", "--candidates", "test.csv.gz",
     "--output", "submission-top10.txt"],
]:
    subprocess.run([sys.executable, "-u", *args], check=True)

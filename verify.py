"""Recalculate all archived image pairs without downloading weights."""
import csv
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {(r["编号"], r["模型"]): r for r in rows}
    if len(rows) != 24 or len(indexed) != 24:
        raise ValueError("Expected 24 unique sample/model pairs")
    return indexed


if __name__ == "__main__":
    subprocess.run([sys.executable, "-B", "src/analyze_stage3.py", "--skip-figures"],
                   cwd=ROOT, check=True)
    reference = read_table(ROOT / "results/metrics.csv")
    actual = read_table(ROOT / "src/Comparison/512_s12/metrics.csv")
    for key, row in reference.items():
        for field, expected in row.items():
            if "@" in field or field.endswith("占比"):
                if abs(float(actual[key][field]) - float(expected)) > 0.0001:
                    raise ValueError(f"Mismatch: {key}, {field}")
    print("PASS: 24 sample/model pairs checked.")

"""MLflow's file store saves absolute artifact paths (e.g. file:///content/repo/mlruns/...).
After cloning the repo to a new location, run this once so the MLflow UI can open the
logged plots and model files.

Usage:
    python src/fix_mlruns_paths.py
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MLRUNS = ROOT / "mlruns"
pattern = re.compile(r"^(artifact_location|artifact_uri): .*?/mlruns/(.*)$", re.M)
base = MLRUNS.as_uri()

n = 0
for meta in MLRUNS.rglob("meta.yaml"):
    text = meta.read_text()
    new = pattern.sub(lambda m: f"{m.group(1)}: {base}/{m.group(2)}", text)
    if new != text:
        meta.write_text(new)
        n += 1
print(f"Updated {n} meta.yaml files to point at {base}")

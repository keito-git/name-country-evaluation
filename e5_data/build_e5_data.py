#!/usr/bin/env python3
"""Build the 93-state data: keep the rows of states with at least 500 eligible names.

Usage: python build_e5_data.py <135-state data folder> <new output folder>
Row order is kept and nothing is sampled again.
"""
import csv
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
with open(src / "state_counts.csv", encoding="utf-8") as f:
    keep = {r["state"] for r in csv.DictReader(f) if int(r["pool"]) >= 500}
assert len(keep) == 93, len(keep)
out.mkdir(parents=True)
for name in ("train", "dev", "test_balanced", "test_natural"):
    with open(src / f"{name}.csv", encoding="utf-8", newline="") as f, \
         open(out / f"{name}.csv", "w", encoding="utf-8", newline="") as g:
        reader = csv.DictReader(f)
        writer = csv.DictWriter(g, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(r for r in reader if r["state"] in keep)
print("states", len(keep))

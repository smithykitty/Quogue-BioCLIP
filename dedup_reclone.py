#!/usr/bin/env python
"""Remove originals re-copied into the clone by an accidental clone re-run.

A clone rebuild after the full-archive classify run re-copied every original
into its YYYY/MM bucket alongside the renamed+tagged copy, duplicating the
whole archive. The rename plan defines the pairs: for each row, the re-copy
sits at old_name and the finished file at new_name (same bucket, or _review/
for review kind). A re-copy is deleted only when its renamed twin exists on
disk at delete time; everything else is left alone, so files with no
prediction (new photos) are never touched. Dry run by default — every planned
deletion is logged to OUTPUT_DIR/classification/archive/dedup_reclone.csv.

    uv run scripts/dedup_reclone.py           # plan only
    uv run scripts/dedup_reclone.py --apply   # delete re-copies
"""

import csv
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
clone = Path(os.environ["DATASET_CLONE"])
out = Path(os.getenv("OUTPUT_DIR", "data")) / "classification" / "archive"
APPLY = "--apply" in sys.argv

rows = []
no_pair = same = 0
with open(out / "rename_plan.csv", newline="") as f:
    for rec in csv.DictReader(f):
        src = clone / rec["old_name"]
        folder = (
            clone / "_review"
            if rec["kind"] == "review"
            else src.parent
        )
        twin = folder / rec["new_name"]
        if src == twin:  # never delete the finished file itself
            same += 1
            continue
        if not (src.exists() and twin.exists()):
            no_pair += 1
            continue
        rows.append((str(src), str(twin)))
        if APPLY:
            src.unlink()

with open(out / "dedup_reclone.csv", "w", newline="") as f:
    csv.writer(f).writerows([("deleted", "kept_twin"), *rows])

verb = "deleted" if APPLY else "planned"
tail = "" if APPLY else " (dry run — pass --apply to delete)"
print(
    f"{verb} {len(rows)} re-copied original(s){tail}; "
    f"{no_pair} without both copies on disk, {same} identical paths skipped"
)

#!/usr/bin/env python
"""Backfill dates for already-renamed nodate_* files from their clone bucket.

The full-archive run predates the YYYY/MM bucket fallback in bioclip_rename,
so ~9k files carry a 'nodate' prefix even though the clone path recorded the
month. The current path isn't enough on its own (review files were moved to
_review/, losing their bucket), so this reads the archive rename_plan.csv —
old_name holds the bucket, new_name the current filename — and swaps 'nodate'
for YYYYMM01 in place. Dry run by default; every planned rename is logged to
OUTPUT_DIR/classification/archive/nodate_backfill.csv. rename_plan.csv itself
is left untouched as the reversibility record.

    uv run scripts/backfill_nodate.py           # plan only
    uv run scripts/backfill_nodate.py --apply   # rename
"""

import csv
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
clone = Path(os.environ["DATASET_CLONE"])
out = Path(os.getenv("OUTPUT_DIR", "data")) / "classification" / "archive"
BUCKET_RE = re.compile(r"^(\d{4})/(\d{2})/")
APPLY = "--apply" in sys.argv

rows = []
no_bucket = unfound = 0
with open(out / "rename_plan.csv", newline="") as f:
    for rec in csv.DictReader(f):
        if rec["date_prefix"] != "nodate":
            continue
        m = BUCKET_RE.match(rec["old_name"])
        if m is None or not 1 <= int(m.group(2)) <= 12:
            no_bucket += 1
            continue
        # review files live flat in _review/; species/scene stayed in-bucket
        folder = (
            clone / "_review"
            if rec["kind"] == "review"
            else clone / Path(rec["old_name"]).parent
        )
        src = folder / rec["new_name"]
        dst = folder / (
            f"{m.group(1)}{m.group(2)}01"
            + rec["new_name"].removeprefix("nodate")
        )
        if not src.exists() or dst.exists():
            unfound += 1
            continue
        rows.append((str(src), str(dst)))
        if APPLY:
            src.rename(dst)

with open(out / "nodate_backfill.csv", "w", newline="") as f:
    csv.writer(f).writerows([("src", "dest"), *rows])

verb = "renamed" if APPLY else "planned"
tail = "" if APPLY else " (dry run — pass --apply to rename)"
print(
    f"{verb} {len(rows)} nodate file(s){tail}; "
    f"{unfound} missing/conflicting, {no_bucket} without a bucket"
)

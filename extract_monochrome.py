#!/usr/bin/env python
"""Gather true black-and-white scans into DATASET_CLONE/_monochrome/.

Single-channel (grayscale) images are flagged; the source subfolder path is
folded into the filename to stay collision-safe. Dry run by default — pass
--apply to move. Every match is logged to OUTPUT_DIR/monochrome.csv.

    uv run scripts/extract_monochrome.py           # plan only
    uv run scripts/extract_monochrome.py --apply   # move into _monochrome/
"""

import csv
import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

load_dotenv()
root = Path(os.environ["DATASET_CLONE"])
dest = root / "_monochrome"
out = Path(os.getenv("OUTPUT_DIR", "data"))
out.mkdir(parents=True, exist_ok=True)
SINGLE = {"1", "L", "I", "I;16", "LA", "La"}
APPLY = "--apply" in sys.argv

rows = []
for p in root.rglob("*"):
    if not p.is_file() or dest in p.parents:
        continue
    try:
        with Image.open(p) as im:
            mono = im.mode in SINGLE
    except Exception:
        continue
    if mono:
        target = dest / "__".join(p.relative_to(root).parts)
        rows.append((str(p), str(target)))
        if APPLY:
            dest.mkdir(exist_ok=True)
            shutil.move(p, target)

with open(out / "monochrome.csv", "w", newline="") as f:
    csv.writer(f).writerows([("src", "dest"), *rows])

verb = "moved" if APPLY else "found"
tail = "" if APPLY else " (dry run — pass --apply to move)"
print(f"{verb} {len(rows)} monochrome image(s){tail} -> {dest}")

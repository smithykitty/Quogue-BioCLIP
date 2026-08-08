#!/usr/bin/env python
"""Remove bucket stragglers whose content already exists renamed.

The rename refuses to give two byte-identical files the same name — the
first copy wins, later ones are skipped and stay behind under their
original names ("Skipped N duplicate-content target(s)"). Their renamed
twins then collect keywords, and exiftool rewrites bytes, so a raw
sha256 comparison against the twin can't prove the kinship anymore.
The proof used instead: the straggler's rename_plan row carries a
new_name whose 6-hex token was minted from the straggler's OWN pristine
bytes — recompute sha256(bytes)[:6] and require it to equal that token
(file unchanged since planning); require at least two plan rows sharing
that destination (only identical bytes can collide there); and require
the token to exist on disk in some renamed file (prefix/slug renames
never touch the token). Everything without a plan row or a live twin is
left for a resumed classify run. Dry run by
default; log: OUTPUT_DIR/classification/archive/dedup_stragglers.csv.

    uv run scripts/dedup_stragglers.py           # plan only
    uv run scripts/dedup_stragglers.py --apply   # delete proven duplicates
"""

import csv
import hashlib
import os
import re
import sys
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
clone = Path(os.environ["DATASET_CLONE"])
out = Path(os.getenv("OUTPUT_DIR", "data")) / "classification" / "archive"
APPLY = "--apply" in sys.argv
# keep in sync with classification/bioclip_rename.py
NAMED_RE = re.compile(r"^(?:\d{8}|nodate)_[a-z0-9-]+_[0-9a-f]{6}_")
BUCKET_RE = re.compile(r"^\d{4}$")


def sha6(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:6]


plan: dict[str, tuple[str, str]] = {}
targets: Counter = Counter()
with open(out / "rename_plan.csv", newline="") as f:
    for r in csv.DictReader(f):
        plan[r["old_name"]] = (r["new_name"], r["kind"])
        # the rename skips a row only when another row claimed the SAME
        # destination — count them; >=2 proves a byte-identical set
        dst_dir = (
            "_review" if r["kind"] == "review"
            else str(Path(r["old_name"]).parent)
        )
        targets[(dst_dir, r["new_name"])] += 1

disk_tokens: set[str] = set()
stragglers: list[Path] = []
for top in clone.iterdir():
    if not (BUCKET_RE.match(top.name)
            or top.name in ("_review", "undated")):
        continue
    in_bucket = bool(BUCKET_RE.match(top.name))
    for p in top.rglob("*"):
        if not p.is_file():
            continue
        if NAMED_RE.match(p.stem + "_"):
            # the id token survives every prefix/slug rename — it is the
            # one durable link to the twin, ledgers or no ledgers
            disk_tokens.add(p.stem.rsplit("_", 1)[-1])
        elif in_bucket:
            stragglers.append(p)

rows = []
unique = changed = 0
for p in stragglers:
    entry = plan.get(p.relative_to(clone).as_posix())
    if entry is None:
        unique += 1
        continue
    planned, kind = entry
    token = Path(planned).stem.rsplit("_", 1)[-1]
    if sha6(p) != token:
        changed += 1  # bytes differ from planning time — keep, be safe
        continue
    dst_dir = (
        "_review" if kind == "review"
        else str(p.relative_to(clone).parent)
    )
    if targets[(dst_dir, planned)] < 2 or token not in disk_tokens:
        unique += 1
        continue
    rows.append((str(p), planned))
    if APPLY:
        p.unlink()

out.mkdir(parents=True, exist_ok=True)
with open(out / "dedup_stragglers.csv", "w", newline="") as f:
    csv.writer(f).writerows([("deleted", "kept_twin"), *rows])

verb = "deleted" if APPLY else "planned"
tail = "" if APPLY else " (dry run — pass --apply to delete)"
print(
    f"{verb} {len(rows)} duplicate straggler(s){tail}; "
    f"{unique} without a plan row or live twin and {changed} changed "
    f"since planning, left for a resumed classify run"
)

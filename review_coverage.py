#!/usr/bin/env python
"""Measure how much of the _review pile folder names could tag. Read-only.

Most review images are people/event photos whose original folder states the
event ("Benefit 2018", "SEP 2012"). Before building the event-tagging stage,
this measures the opportunity: each review row in the archive rename_plan.csv
is mapped back to its source folder(s) via dataset_clone_report.csv, then
matched against classification/event_terms.txt. Aliases match on whole words,
so "sep" hits "SEP 2012" but not "september".

Prints the coverage split plus the most common folder components among
unmatched files (vocabulary gaps worth adding to event_terms.txt). Full
per-file detail goes to OUTPUT_DIR/classification/archive/review_coverage.csv.
Nothing is renamed or moved.

    uv run scripts/review_coverage.py
"""

import csv
import os
import re
from collections import Counter
from pathlib import Path, PurePath

from dotenv import load_dotenv

load_dotenv()
out = Path(os.getenv("OUTPUT_DIR", "data"))
arch = out / "classification" / "archive"
repo = Path(__file__).resolve().parent.parent
TERMS = repo / "classification" / "event_terms.txt"


# tokens/load_terms/contains predate classification/folder_terms.py and
# are kept local so this stays a standalone diagnostic — keep in sync
def tokens(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def load_terms() -> list[tuple[str, tuple[str, ...]]]:
    terms = []
    for line in TERMS.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        tag, aliases = line.split("=", 1)
        for alias in aliases.split(","):
            toks = tuple(tokens(alias))
            if toks:
                terms.append((tag.strip(), toks))
    return terms


def contains(seq: list[str], sub: tuple[str, ...]) -> bool:
    n = len(sub)
    return any(tuple(seq[i : i + n]) == sub for i in range(len(seq) - n + 1))


# destination bucket path (YYYY/MM/name) -> source folder(s) on the share
sources: dict[str, set[str]] = {}
with open(out / "dataset_clone_report.csv", newline="") as f:
    for r in csv.DictReader(f):
        dest = r["destination_path"]
        if not dest:
            continue
        key = "/".join(PurePath(dest).parts[-3:])
        folder = str(PurePath(r["source_path"]).parent)
        sources.setdefault(key, set()).add(folder)

terms = load_terms()
rows = []
tag_counts: Counter = Counter()
unmatched_parts: Counter = Counter()
total = unmapped = matched = 0

with open(arch / "rename_plan.csv", newline="") as f:
    for r in csv.DictReader(f):
        if r["kind"] != "review":
            continue
        total += 1
        folders = sorted(sources.get(r["old_name"], set()))
        tags = sorted(
            {
                tag
                for folder in folders
                for tag, alias in terms
                if contains(tokens(folder), alias)
            }
        )
        rows.append(
            {
                "old_name": r["old_name"],
                "new_name": r["new_name"],
                "source_folders": " | ".join(folders),
                "tags": ";".join(tags),
            }
        )
        if not folders:
            unmapped += 1
        elif tags:
            matched += 1
            tag_counts.update(tags)
        else:
            for folder in folders:
                unmatched_parts.update(PurePath(folder).parts)

coverage_csv = arch / "review_coverage.csv"
with open(coverage_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=["old_name", "new_name", "source_folders", "tags"]
    )
    writer.writeheader()
    writer.writerows(rows)

unmatched = total - matched - unmapped
print(f"review files:      {total}")
print(f"  tagged by folder: {matched} ({matched / total:.1%})")
print(f"  no term matched:  {unmatched} ({unmatched / total:.1%})")
print(f"  no source mapping:{unmapped} ({unmapped / total:.1%})")
print("\ntag counts:")
for tag, n in tag_counts.most_common():
    print(f"{n:8}  {tag}")
print("\ntop folder components among unmatched (vocabulary gaps?):")
for part, n in unmatched_parts.most_common(30):
    print(f"{n:8}  {part}")
print(f"\ndetail: {coverage_csv}")

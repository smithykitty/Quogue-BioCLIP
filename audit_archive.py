#!/usr/bin/env python
"""Archive health audit: reconcile the ledgers against a disk listing.

Read-only. Reproduces the July 2026 audit so it can be re-run after any
maintenance pass. Takes a fresh recursive listing of DATASET_CLONE
(relative path TAB size, optionally gzipped), generated on Rivanna with:

    find "$DATASET_CLONE" -type f -printf '%P\\t%s\\n' \\
        | gzip > clone_listing.tsv.gz

Checks: inventory/clone/plan funnel counts, naming conformance in the
YYYY/MM buckets and _review/, straggler files the pipeline never
processed, fictional 20260501 date prefixes, zero-byte files, and plan
new_names missing from disk (net of logged monochrome and date-backfill
moves). Stragglers are written to
OUTPUT_DIR/classification/archive/audit_stragglers.csv.

    uv run scripts/audit_archive.py --listing clone_listing.tsv.gz
"""

import argparse
import csv
import gzip
import os
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
out = Path(os.getenv("OUTPUT_DIR", "data"))
arch = out / "classification" / "archive"
# keep in sync with classification/bioclip_rename.py
NAMED_RE = re.compile(r"^(?:\d{8}|nodate)_[a-z0-9-]+_[0-9a-f]{6}_")
BUCKET_RE = re.compile(r"^\d{4}/\d{2}/")
SPECIAL = ("_review/", "_monochrome/", "unknown/", "undated/")
FICTIONAL = "20260501"


def read_listing(path: Path) -> list[tuple[str, int]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows = []
    with opener(path, "rt") as f:
        for line in f:
            rel, _, size = line.rstrip("\n").rpartition("\t")
            rows.append((rel, int(size)))
    return rows


def conforms(rel: str) -> bool:
    stem = Path(rel).stem
    return bool(NAMED_RE.match(stem + "_"))


def csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--listing", required=True, type=Path)
    args = parser.parse_args()
    files = read_listing(args.listing)

    print("== ledgers ==")
    inv = csv_rows(out / "inventory.csv")
    if inv:
        zero = sum(1 for r in inv if r["size_bytes"] == "0")
        print(f"inventory: {len(inv)} rows ({zero} zero-byte)")
    clone_report = csv_rows(out / "dataset_clone_report.csv")
    if clone_report:
        print(f"clone report: {len(clone_report)} rows,",
              dict(Counter(r["status"] for r in clone_report)))
    plan = csv_rows(arch / "rename_plan.csv")
    print(f"rename plan: {len(plan)} rows,",
          dict(Counter(r["kind"] for r in plan)))
    fict_plan = sum(1 for r in plan if r["date_prefix"] == FICTIONAL)
    print(f"plan rows with fictional {FICTIONAL} prefix: {fict_plan}")

    print("\n== disk ==")
    print(f"files: {len(files)}")
    print(f"zero-byte: {sum(1 for _, s in files if s == 0)}")
    for prefix in SPECIAL:
        n = sum(1 for rel, _ in files if rel.startswith(prefix))
        print(f"{prefix} {n}")
    bucket_files = [rel for rel, _ in files if BUCKET_RE.match(rel)]
    stragglers = [rel for rel in bucket_files if not conforms(rel)]
    review_bad = [
        rel for rel, _ in files
        if rel.startswith("_review/") and not conforms(rel)
    ]
    print(f"bucket files: {len(bucket_files)} "
          f"({len(bucket_files) - len(stragglers)} conforming)")
    print(f"stragglers (bucket files never processed): {len(stragglers)}")
    for rel in stragglers[:10]:
        print("   ", rel)
    print(f"non-conforming in _review/: {len(review_bad)}", review_bad[:5])
    fict_disk = sum(
        1 for rel, _ in files if Path(rel).name.startswith(FICTIONAL)
    )
    print(f"files with fictional {FICTIONAL} prefix on disk: {fict_disk}")

    print("\n== plan vs disk ==")
    on_disk = {rel for rel, _ in files}
    # move logs add candidate locations; logs are written even by dry
    # runs and a file can appear in several, so a file counts as present
    # at any logged destination
    moved: dict[str, list[str]] = {}
    for log in ("monochrome.csv",
                "classification/archive/source_date_backfill.csv",
                "classification/archive/event_rename.csv",
                "classification/archive/review_graduation.csv"):
        for r in csv_rows(out / log):
            dest = r["dest"].split("qwr_image_clone/")[-1]
            moved.setdefault(Path(r["src"]).name, []).append(dest)
    # the id token survives every prefix/slug rename; use it as the
    # fallback account when ledger hops are incomplete (24-bit, so a
    # handful of token coincidences are possible — reported separately)
    disk_tokens = {
        Path(rel).stem.rsplit("_", 1)[-1]
        for rel, _ in files
        if conforms(rel)
    }
    missing = []
    by_token = 0
    for r in plan:
        folder = (
            "_review" if r["kind"] == "review"
            else str(Path(r["old_name"]).parent)
        )
        # chase rename hops (backfill then event can rename the same
        # file twice) — bounded so a cycle can't hang the audit
        candidates = [f"{folder}/{r['new_name']}"]
        frontier = [r["new_name"]]
        for _ in range(3):
            nxt = []
            for name in frontier:
                for dest in moved.get(name, []):
                    if dest not in candidates:
                        candidates.append(dest)
                        nxt.append(Path(dest).name)
            frontier = nxt
        if any(c in on_disk for c in candidates):
            continue
        if Path(r["new_name"]).stem.rsplit("_", 1)[-1] in disk_tokens:
            by_token += 1
            continue
        missing.append(candidates[0])
    print(f"plan new_names missing from disk: {len(missing)} "
          f"(+{by_token} accounted by id token only)")
    for rel in missing[:10]:
        print("   ", rel)

    arch.mkdir(parents=True, exist_ok=True)
    with open(arch / "audit_stragglers.csv", "w", newline="") as f:
        csv.writer(f).writerows([("path",), *((s,) for s in stragglers)])
    print(f"\nstragglers written to {arch / 'audit_stragglers.csv'}")


if __name__ == "__main__":
    main()

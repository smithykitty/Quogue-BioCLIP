"""Build a cleaned photo clone from DATASET_ROOT into DATASET_CLONE.

Pass 1 copies photos into YYYY/MM/ folders (EXIF date, then mtime fallback).
Pass 2 resolves filename collisions from the pass-1 report. DATASET_ROOT is
never modified. Requires DATASET_ROOT, DATASET_CLONE, and data/inventory.csv.

Args:
    --dry-run: Plan both passes without copying files.
    --limit N: Process only the first N rows in each pass.
    --min-year Y: Reject dates before year Y in pass 1 (default: 2000).

Output:
    DATASET_CLONE/YYYY/MM/photo: Cleaned photo archive.
    data/dataset_clone_report.csv: Pass-1 copy log (paths relative to roots).
    data/dataset_clone_collisions_report.csv: Pass-2 collision log.
"""

import argparse

from . import clone_photos, clone_photos_collisions
from .config import DEFAULT_MIN_YEAR


def parse_args():
    parser = argparse.ArgumentParser(
        description="Clone and clean photos into DATASET_CLONE."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan both passes without copying files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N rows in each pass.",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=DEFAULT_MIN_YEAR,
        help=(
            "Reject dates before this year in pass 1 "
            f"(default: {DEFAULT_MIN_YEAR})."
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    clone_photos.run(
        dry_run=args.dry_run, limit=args.limit, min_year=args.min_year
    )
    clone_photos_collisions.run(dry_run=args.dry_run, limit=args.limit)


if __name__ == "__main__":
    main()

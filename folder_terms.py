"""Shared folder-vocabulary machinery for event tagging.

Parses classification/event_terms.txt, maps clone destinations back to
their original source folders via dataset_clone_report.csv, and defines
the calendar windows for fixed-date events. Consumers: event_tag (tags
and renames) and retag_labels (current-name chaining).
scripts/review_coverage.py predates this module and keeps its own copies
(keep in sync) — it stays a standalone read-only diagnostic.
"""

import csv
import os
import re
from pathlib import Path, PurePath

from .config import OUTPUT_DIR

TERMS_PATH = Path(__file__).resolve().parent / "event_terms.txt"

# fixed-date events: (tag, (start_month, start_day), (end_month, end_day)),
# inclusive. Used only when the source folder names no event. Files whose
# date prefix ends in 01 window-match only when the date came from EXIF —
# bucket-derived and folder-derived prefixes fabricate day 01, and a
# wrong "fourth of july" beats a missed one. new-years is deliberately
# two entries: the window wraps the year end.
EVENT_WINDOWS = [
    ("new-years", (1, 1), (1, 2)),
    ("groundhog-day", (2, 1), (2, 3)),
    ("egg-hunt", (3, 22), (4, 15)),
    ("earth-day", (4, 18), (4, 26)),
    ("fourth-of-july", (7, 1), (7, 7)),
    ("halloween", (10, 15), (10, 31)),
    ("thanksgiving", (11, 22), (11, 28)),
    ("christmas", (12, 20), (12, 26)),
    ("new-years", (12, 29), (12, 31)),
]

# which tag wins the filename slug when several events match; only tags
# listed here (the # events section) ever replace a 'review' slug —
# content categories stay keywords-only
EVENT_SLUG_PRIORITY = [
    "halloween",
    "gala",
    "benefit",
    "earth-day",
    "egg-hunt",
    "fourth-of-july",
    "christmas",
    "thanksgiving",
    "new-years",
    "groundhog-day",
    "enchanted",
    "auction",
    "annual-appeal",
    "summer-ecology-program",
    "little-naturalists",
    "camp",
    "bench-building",
    "kayaking",
    "photobooth",
    "teaching-photos",
]

_by_start = sorted(EVENT_WINDOWS, key=lambda w: w[1])
assert all(
    a[2] < b[1] for a, b in zip(_by_start, _by_start[1:])
), "event windows must not overlap"


def tokens(text: str) -> list[str]:
    # keep in sync with scripts/review_coverage.py
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def load_terms() -> list[tuple[str, tuple[str, ...]]]:
    # keep in sync with scripts/review_coverage.py
    terms = []
    for line in TERMS_PATH.read_text().splitlines():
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
    # keep in sync with scripts/review_coverage.py
    n = len(sub)
    return any(tuple(seq[i : i + n]) == sub for i in range(len(seq) - n + 1))


def folder_tags(
    folders: set[str], terms: list[tuple[str, tuple[str, ...]]]
) -> set[str]:
    return {
        tag
        for folder in folders
        for tag, alias in terms
        if contains(tokens(folder), alias)
    }


def source_map() -> tuple[dict[str, set[str]], dict[str, str]]:
    """Clone destination (last 3 path parts, YYYY/MM/name) -> original
    source folder(s), plus the same key -> clone date_source. Collision
    copies resolve through the collisions report when present (they
    inherit their source row's date_source). Keep consistent with the
    local copy in scripts/backfill_source_dates.py."""
    sources: dict[str, set[str]] = {}
    date_src: dict[str, str] = {}
    src_date: dict[str, str] = {}

    def add(dest: str, source: str, date_source: str | None) -> None:
        if not dest:
            return
        key = "/".join(PurePath(dest).parts[-3:])
        folder = str(PurePath(source).parent)
        sources.setdefault(key, set()).add(folder)
        if date_source:
            date_src[key] = date_source

    with open(OUTPUT_DIR / "dataset_clone_report.csv", newline="") as f:
        for r in csv.DictReader(f):
            ds = r.get("date_source", "")
            src_date[r["source_path"]] = ds
            add(r["destination_path"], r["source_path"], ds)
    coll = OUTPUT_DIR / "dataset_clone_collisions_report.csv"
    if coll.exists():
        with open(coll, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("resolved_path"):
                    add(r["resolved_path"], r["source_path"],
                        src_date.get(r["source_path"]))
    return sources, date_src


def window_tag(prefix: str, exif_dated: bool = False) -> str | None:
    """Event whose calendar window contains the date prefix, if any.
    Day-01 prefixes are refused unless the date came from EXIF — a real
    Jan 1 camera date may match new-years, a fabricated bucket/folder
    day may not (see above)."""
    if not re.fullmatch(r"\d{8}", prefix):
        return None
    if prefix.endswith("01") and not exif_dated:
        return None
    month, day = int(prefix[4:6]), int(prefix[6:8])
    for tag, start, end in EVENT_WINDOWS:
        if start <= (month, day) <= end:
            return tag
    return None


def _canon(path: str) -> str:
    # ledgers written by scripts/ record raw env paths (/project/...)
    # while config resolves symlinks (/sfs/...); canonicalize both sides
    # or chain lookups silently miss every moved file
    return os.path.realpath(path)


def rename_chain(ledgers: list[Path]) -> dict[str, str]:
    """Full-path src -> dest hops from the rename ledgers, for resolve().
    Paths are canonicalized (realpath) on both build and lookup."""
    chain: dict[str, str] = {}
    for ledger in ledgers:
        if not ledger.exists():
            continue
        with open(ledger, newline="") as f:
            for r in csv.DictReader(f):
                if r["src"] != r["dest"]:
                    chain[_canon(r["src"])] = _canon(r["dest"])
    return chain


def resolve(path: str, chain: dict[str, str]) -> str:
    """Follow rename hops to the current on-disk path."""
    path = _canon(path)
    for _ in range(5):
        nxt = chain.get(path)
        if nxt is None:
            return path
        path = nxt
    return path

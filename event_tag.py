"""Event keywords (and review renames) from folders and the calendar.

Most review images are people/event photos whose original folder states
the event ("Benefit 2018", "Holloween 2012"). For every file in the
archive rename plan this matches the original source folders against
classification/event_terms.txt and writes each match as an IPTC/XMP
keyword. When the folders name no event, fixed-date events fall back to
calendar windows on the filename date (folder_terms.EVENT_WINDOWS) —
day-01 prefixes window-match only when the clone report says the date
came from EXIF, since bucket and folder guesses fabricate day 01.

Files still carrying the review placeholder slug are also renamed to the
highest-priority matched event (nodate_review_ab12cd.jpg ->
nodate_halloween_ab12cd.jpg). Model-earned species/scene slugs are never
touched, and review files stay in _review/ — a folder-derived tag is a
hint for the human pass, not a promotion out of quarantine. needs-review
keywords stay for the same reason.

Runs after backfill_source_dates (it follows that ledger to the current
names) and before the multi-label pass. Keywords use the remove-then-add
exiftool idiom, so re-running never duplicates. Dry run prints the
coverage split; when DATASET_CLONE isn't mounted, disk checks are
skipped so it also dry-runs locally against copied reports.
Ledger: OUTPUT_DIR/classification/archive/event_rename.csv.

    uv run python -m classification.event_tag            # dry run
    uv run python -m classification.event_tag --apply    # rename + tag
"""

import argparse
import csv
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from .config import CLASSIFICATION_DIR, DATASET_CLONE
from .folder_terms import (
    EVENT_SLUG_PRIORITY,
    folder_tags,
    load_terms,
    rename_chain,
    resolve,
    source_map,
    window_tag,
)

EXIFTOOL = shutil.which("exiftool")
# keep in sync with classification/bioclip_rename.py NAMED_RE
REVIEW_RE = re.compile(r"^(\d{8}|nodate)_review_([0-9a-f]{6})$")
BATCH = 400


def add_keywords(paths: list[str], keywords: tuple[str, ...]) -> None:
    if EXIFTOOL is None:
        print(f"exiftool not on PATH — skipped tagging {keywords}")
        return
    args = []
    for k in keywords:
        args += [
            f"-IPTC:Keywords-={k}", f"-IPTC:Keywords+={k}",
            f"-XMP-dc:Subject-={k}", f"-XMP-dc:Subject+={k}",
        ]
    for i in range(0, len(paths), BATCH):
        subprocess.run(
            [EXIFTOOL, "-overwrite_original", "-q", "-charset", "iptc=UTF8",
             *args, *paths[i : i + BATCH]],
            check=False,
        )


def run(apply: bool = False) -> None:
    arch = CLASSIFICATION_DIR / "archive"
    check_disk = DATASET_CLONE is not None and DATASET_CLONE.exists()
    clone = DATASET_CLONE if check_disk else Path("CLONE")
    if not check_disk:
        print("note: DATASET_CLONE not mounted — planning without disk "
              "checks")

    terms = load_terms()
    sources, date_sources = source_map()
    # own ledger included so a re-run resolves already-event-renamed files
    chain = rename_chain([
        arch / "source_date_backfill.csv",
        arch / "event_rename.csv",
        arch / "review_graduation.csv",
    ])
    event_set = set(EVENT_SLUG_PRIORITY)

    rows = []  # (src, dest, tags, matched)
    groups: dict[tuple[str, ...], list[str]] = {}
    origin = Counter()
    tag_counts: Counter = Counter()
    renames = missing = conflicts = 0

    with open(arch / "rename_plan.csv", newline="") as f:
        for r in csv.DictReader(f):
            in_review = r["kind"] == "review"
            start = (
                clone / "_review" / r["new_name"]
                if in_review
                else clone / Path(r["old_name"]).parent / r["new_name"]
            )
            path = Path(resolve(str(start), chain))
            folders = sources.get(r["old_name"], set())
            tags = folder_tags(folders, terms)
            kind = "folder" if tags else ""
            matched = " | ".join(sorted(folders)) if tags else ""
            # calendar fallback only when the folders matched NOTHING — a
            # folder that names a content category ("Animal care") has
            # described the photo, and overlaying an event guess on it
            # trades precision for coverage in the wrong direction
            if not tags:
                wtag = window_tag(
                    path.name.split("_", 1)[0],
                    exif_dated=date_sources.get(r["old_name"]) == "exif",
                )
                if wtag is not None:
                    tags.add(wtag)
                    kind = "window"
                    matched = f"window:{wtag}"
            if not tags:
                origin["untagged"] += 1
                continue
            origin[kind] += 1
            if check_disk and not path.exists():
                missing += 1
                continue

            dest = path
            m = REVIEW_RE.fullmatch(path.stem)
            events = sorted(tags & event_set, key=EVENT_SLUG_PRIORITY.index)
            if m and events:
                new_name = f"{m.group(1)}_{events[0]}_{m.group(2)}"
                dest = path.with_name(new_name + path.suffix)
                if check_disk and dest.exists() and dest != path:
                    conflicts += 1
                    dest = path
            if dest != path:
                renames += 1
                if apply:
                    path.rename(dest)

            tag_counts.update(tags)
            rows.append(
                (str(path), str(dest), ";".join(sorted(tags)), matched)
            )
            keywords = tuple(sorted(t.replace("-", " ") for t in tags))
            groups.setdefault(keywords, []).append(str(dest))

    if apply:
        for keywords, paths in groups.items():
            add_keywords(paths, keywords)

    # append-only journal: reruns must never destroy earlier rename hops,
    # the audit and dedup chase file history through this ledger
    arch.mkdir(parents=True, exist_ok=True)
    ledger = arch / "event_rename.csv"
    fresh = not ledger.exists() or not ledger.stat().st_size
    if apply or fresh:
        with open(ledger, "a", newline="") as f:
            w = csv.writer(f)
            if fresh:
                w.writerow(("src", "dest", "tags", "matched"))
            if apply:
                w.writerows(rows)

    verb = "tagged" if apply else "planned"
    tail = "" if apply else " (dry run — pass --apply to rename/tag)"
    print(
        f"{verb} {len(rows)} file(s){tail}: {origin['folder']} from "
        f"folders, {origin['window']} from calendar windows; "
        f"{renames} review slugs renamed, {conflicts} name conflicts, "
        f"{missing} missing on disk, {origin['untagged']} untagged"
    )
    print("tag counts:")
    for tag, n in tag_counts.most_common():
        print(f"{n:8}  {tag}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Event keywords + review renames from folder terms."
    )
    parser.add_argument("--apply", action="store_true")
    run(apply=parser.parse_args().apply)


if __name__ == "__main__":
    main()

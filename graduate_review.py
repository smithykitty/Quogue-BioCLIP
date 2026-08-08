"""Graduate the review pile — review becomes a keyword, not a place.

The v2 rebuild left ~26k files quarantined in _review/, but most aren't
pending anything: the event pass recovered real event names for the
majority, and every file carries a date (real or honest nodate) plus
embedded keywords. The archive should present as one browsable YYYY/MM
tree; "review" should be a searchable signal, not a directory holding a
third of the collection.

Everything graduates: dated files move to their YYYY/MM bucket, nodate
files to undated/. The emptied _review/ directory is KEPT — it becomes
the staging area for the flora_fauna_tagger intake workflow. Files whose
slug is an event name were identified by provenance, so needs-review is
stripped from them; files still slugged "review" get a second chance
from the SigLIP argmax at a lowered threshold (--reslug-threshold,
default 0.05) — re-slugged files keep needs-review (still below the
normal confidence bar) and gain their label as a keyword, and still-low
files keep the honest review slug. The review queue afterwards is the
needs-review keyword / review slug, not a folder.

Walks _review/ on disk (disk is truth); scene rows are keyed through
the rename chain because the --all scan predates the event-repair
renames. Ledger: review_graduation.csv (src, dest, slug_source in
event|scene|review) — append-only journal, applied rows only. Keywords
use the remove-then-add exiftool idiom, so re-running never duplicates.
Dry run prints moves-by-year, the re-slug per-label tuning report, and
keyword strip/keep counts.

    uv run python -m classification.graduate_review            # dry run
    uv run python -m classification.graduate_review --apply    # move+tag
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from .config import CLASSIFICATION_DIR, require_archive_root
from .event_tag import add_keywords
from .folder_terms import rename_chain, resolve

EXIFTOOL = shutil.which("exiftool")
# keep in sync with classification/bioclip_rename.py NAMED_RE
GRAD_RE = re.compile(r"^(\d{8}|nodate)_([a-z0-9-]+)_([0-9a-f]{6})$")
BATCH = 400


def remove_keywords(paths: list[str], keywords: tuple[str, ...]) -> None:
    if EXIFTOOL is None:
        print(f"exiftool not on PATH — skipped stripping {keywords}")
        return
    args = []
    for k in keywords:
        args += [f"-IPTC:Keywords-={k}", f"-XMP-dc:Subject-={k}"]
    for i in range(0, len(paths), BATCH):
        subprocess.run(
            [EXIFTOOL, "-overwrite_original", "-q", "-charset",
             "iptc=UTF8", *args, *paths[i : i + BATCH]],
            check=False,
        )


def _scene_map(
    scenes_csv: Path, chain: dict[str, str]
) -> dict[str, tuple[str, float]]:
    """Current on-disk path -> (scene slug, score) from the --all scan.
    Scan-time paths predate the event-repair renames, so key through the
    rename chain."""
    scenes: dict[str, tuple[str, float]] = {}
    if not scenes_csv.exists():
        print(f"note: {scenes_csv} missing — no re-slugging this run")
        return scenes
    with open(scenes_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("scene"):
                scenes[resolve(r["file_name"], chain)] = (
                    r["scene"], float(r["scene_score"] or 0.0)
                )
    return scenes


def run(apply: bool = False, reslug_threshold: float = 0.05) -> None:
    arch = CLASSIFICATION_DIR / "archive"
    clone = require_archive_root()
    review_dir = clone / "_review"
    if not review_dir.exists():
        print(f"nothing to do: {review_dir} does not exist")
        return

    chain = rename_chain([
        arch / "source_date_backfill.csv",
        arch / "event_rename.csv",
        arch / "review_graduation.csv",
    ])
    scenes = _scene_map(arch / "siglip2_scenes.csv", chain)

    rows = []  # (src, dest, slug_source)
    strip_paths: list[str] = []
    scene_groups: dict[str, list[str]] = {}
    by_year: Counter = Counter()
    by_source: Counter = Counter()
    reslug_report: Counter = Counter()
    conflicts = nonconforming = 0

    for path in sorted(p for p in review_dir.iterdir() if p.is_file()):
        m = GRAD_RE.fullmatch(path.stem)
        if m is None:
            nonconforming += 1
            continue
        prefix, slug, token = m.groups()

        name = path.name
        if slug != "review":
            slug_source = "event"
        else:
            hit = scenes.get(os.path.realpath(str(path)))
            if hit is None:
                reslug_report["no scene row"] += 1
                slug_source = "review"
            elif hit[1] < reslug_threshold:
                reslug_report["below threshold"] += 1
                slug_source = "review"
            else:
                reslug_report[hit[0]] += 1
                slug_source = "scene"
                name = f"{prefix}_{hit[0]}_{token}{path.suffix}"

        bucket = (
            clone / "undated" if prefix == "nodate"
            else clone / prefix[:4] / prefix[4:6]
        )
        dest = bucket / name
        if dest.exists():
            conflicts += 1
            continue

        if apply:
            bucket.mkdir(parents=True, exist_ok=True)
            path.rename(dest)

        by_year[bucket.name if prefix == "nodate" else prefix[:4]] += 1
        by_source[slug_source] += 1
        rows.append((str(path), str(dest), slug_source))
        if slug_source == "event":
            strip_paths.append(str(dest))
        elif slug_source == "scene":
            label = name.split("_")[1].replace("-", " ")
            scene_groups.setdefault(label, []).append(str(dest))

    if apply:
        remove_keywords(strip_paths, ("needs-review",))
        for label, paths in scene_groups.items():
            add_keywords(paths, (label,))

    # append-only journal: reruns must never destroy earlier rename hops
    arch.mkdir(parents=True, exist_ok=True)
    ledger = arch / "review_graduation.csv"
    fresh = not ledger.exists() or not ledger.stat().st_size
    if apply or fresh:
        with open(ledger, "a", newline="") as f:
            w = csv.writer(f)
            if fresh:
                w.writerow(("src", "dest", "slug_source"))
            if apply:
                w.writerows(rows)

    verb = "graduated" if apply else "planned"
    tail = "" if apply else " (dry run — pass --apply to move/tag)"
    kept = by_source["scene"] + by_source["review"]
    print(
        f"{verb} {len(rows)} file(s){tail}: {by_source['event']} "
        f"event-slugged, {by_source['scene']} re-slugged from scenes, "
        f"{by_source['review']} keeping the review slug; "
        f"{conflicts} destination conflicts, "
        f"{nonconforming} non-conforming left in _review/"
    )
    print(f"needs-review stripped: {by_source['event']}, kept: {kept}")
    print("moves by year:")
    for year, n in sorted(by_year.items()):
        print(f"{n:8}  {year}")
    print(f"re-slug report (threshold {reslug_threshold}):")
    for label, n in reslug_report.most_common():
        print(f"{n:8}  {label}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Graduate _review/ files into the dated archive."
    )
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--reslug-threshold", type=float, default=0.05)
    args = parser.parse_args()
    run(apply=args.apply, reslug_threshold=args.reslug_threshold)


if __name__ == "__main__":
    main()

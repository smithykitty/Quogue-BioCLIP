#!/usr/bin/env python
"""Replace dates the camera didn't write with real or derived ones.

Targets every suspect date: the fictional 20260501 transfer stamp,
nodate files, and any file the clone report says was mtime-dated — a
plausible-looking mtime bucket is still a guess. Each gets an EXIF-first
cascade:

1. re-read the file's EXIF (sub-IFD first; exiftool fallback for
   formats PIL can't open, e.g. NEF) — a genuine camera date gives an
   exact rename and the true YYYY/MM bucket, no keyword needed;
2. else derive year/month from the original source folder path
   ("SEP 2012 Pictures", "Benefit 2016", "3-31-10") via
   dataset_clone_report.csv (plus the collisions report for __hash
   copies) — keyword date-approximate;
3. else fictional/nodate files return to an honest nodate_ prefix
   (bucket files move to undated/) — keyword date-unknown; mtime-dated
   files keep their bucket but gain date-approximate.

Keywords are added with exiftool on --apply so search stays honest.

'sep' is deliberately not a month here: in this archive SEP is the Summer
Ecology Program (runs mid-summer), so it contributes a year only.

Dry run prints the coverage split without touching disk. When
DATASET_CLONE isn't mounted the EXIF pass and missing-file checks are
skipped, so it also runs locally against copied reports (folder-only
coverage). Log: OUTPUT_DIR/classification/archive/source_date_backfill.csv.

    uv run scripts/backfill_source_dates.py           # plan + coverage
    uv run scripts/backfill_source_dates.py --apply   # rename/move/tag
"""

import csv
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

# keep in sync with classification/config.py — HEIC and truncated JPEGs
# must get a real EXIF read, not an exception
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

from PIL import Image, ImageFile, UnidentifiedImageError  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

load_dotenv()
clone = Path(os.environ["DATASET_CLONE"])
out = Path(os.getenv("OUTPUT_DIR", "data"))
arch = out / "classification" / "archive"
APPLY = "--apply" in sys.argv
FICTIONAL = "20260501"
# keep in sync with classification/bioclip_rename.py
DATE_TAGS = (36867, 36868, 306)
SENTINELS = {"19791231", "19800101"}
EXIFTOOL = shutil.which("exiftool")

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7,
    "july": 7, "aug": 8, "august": 8, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
YEAR = r"(19[89]\d|20[0-2]\d)"
ISO_RE = re.compile(rf"\b{YEAR}-(\d{{1,2}})\b")
MDY_RE = re.compile(r"\b(\d{1,2})-(\d{1,2})-(\d{2}|\d{4})\b")
MONTH_YEAR_RE = re.compile(
    rf"\b([a-z]+)\.? ?,? ?{YEAR}\b|\b{YEAR} ?([a-z]+)\b", re.IGNORECASE
)
YEAR_RE = re.compile(rf"\b{YEAR}\b")


def _valid(year: int, month: int | None) -> bool:
    return 1980 <= year <= 2026 and (month is None or 1 <= month <= 12)


def _usable(prefix: str) -> bool:
    # camera-default sentinels must not become "exact" dates
    return prefix not in SENTINELS and _valid(
        int(prefix[:4]), int(prefix[4:6])
    )


def _parse_exif_datetime(value: object) -> datetime | None:
    # keep in sync with classification/bioclip_rename.py
    if value is None:
        return None
    text = str(value).strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt)
        except ValueError:
            pass
    return None


def exif_date(path: Path) -> str | None:
    # keep in sync with classification/bioclip_rename.py _exif_date,
    # plus the sentinel/range gate
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            ifd = exif.get_ifd(0x8769)
            for source in (ifd, exif):
                for tag in DATE_TAGS:
                    dt = _parse_exif_datetime(source.get(tag))
                    if dt is not None:
                        prefix = dt.strftime("%Y%m%d")
                        return prefix if _usable(prefix) else None
    except (OSError, UnidentifiedImageError):
        pass
    return None


def exiftool_date(path: Path) -> str | None:
    """Fallback for formats PIL can't open (NEF); None without exiftool."""
    if EXIFTOOL is None:
        return None
    proc = subprocess.run(
        [EXIFTOOL, "-s3", "-d", "%Y%m%d",
         "-DateTimeOriginal", "-CreateDate", str(path)],
        capture_output=True, text=True, check=False,
    )
    for line in proc.stdout.splitlines():
        line = line.strip()
        if re.fullmatch(r"\d{8}", line) and _usable(line):
            return line
    return None


def _from_component(text: str) -> tuple[int, int | None] | None:
    """(year, month|None) from one folder-name component, or None."""
    m = ISO_RE.search(text)  # 2010-02-02...
    if m and _valid(int(m.group(1)), int(m.group(2))):
        return int(m.group(1)), int(m.group(2))
    m = MDY_RE.search(text)  # 3-31-10, 08-22-2015
    if m:
        year = int(m.group(3))
        year += 2000 if year < 80 else 1900 if year < 100 else 0
        if _valid(year, int(m.group(1))):
            return year, int(m.group(1))
    for m in MONTH_YEAR_RE.finditer(text):  # SEP 2012, March 2015
        word = (m.group(1) or m.group(4) or "").lower()
        year = int(m.group(2) or m.group(3))
        month = MONTHS.get(word)
        if month and _valid(year, month):
            return year, month
    years = set(YEAR_RE.findall(text))
    if len(years) == 1:  # exactly one year -> unambiguous
        year = int(years.pop())
        if _valid(year, None):
            return year, None
    return None


def derive_date(source_path: str) -> tuple[str, str] | None:
    """(YYYYMMDD prefix, matched component) from deepest folder up."""
    for part in reversed(Path(source_path).parts[:-1]):
        found = _from_component(part)
        if found:
            year, month = found
            return f"{year}{month or 1:02d}01", part
    return None


def source_map() -> tuple[dict[str, str], dict[str, str]]:
    """clone-relative destination -> (original source path, date_source)."""
    mapping: dict[str, str] = {}
    date_src: dict[str, str] = {}
    with open(out / "dataset_clone_report.csv", newline="") as f:
        for rec in csv.DictReader(f):
            mapping[rec["destination_path"]] = rec["source_path"]
            date_src[rec["destination_path"]] = rec.get("date_source", "")
    coll = out / "dataset_clone_collisions_report.csv"
    if coll.exists():
        with open(coll, newline="") as f:
            for rec in csv.DictReader(f):
                if rec.get("resolved_path"):
                    mapping[rec["resolved_path"]] = rec["source_path"]
    return mapping, date_src


sources, date_sources = source_map()
check_disk = clone.exists()
if not check_disk:
    print(f"note: {clone} not mounted — planning without disk checks")

if not check_disk:
    print("EXIF pass skipped (DATASET_CLONE not mounted) — "
          "folder-only coverage below")

rows = []  # (src, dest, prefix, origin, matched_component)
tag_files: dict[str, list[Path]] = {"date-approximate": [], "date-unknown": []}
years = Counter()
origins = Counter()
no_source = unfound = unchanged = 0
with open(arch / "rename_plan.csv", newline="") as f:
    for rec in csv.DictReader(f):
        # every date the camera didn't write: the fictional transfer
        # stamp, nodate files, and any mtime-bucketed file (the clone
        # report knows which) — a plausible-looking mtime bucket is
        # still a guess, and the folders often know better
        suspect = (
            rec["date_prefix"] in (FICTIONAL, "nodate")
            or date_sources.get(rec["old_name"]) == "mtime"
        )
        if not suspect:
            continue
        source = sources.get(rec["old_name"])
        derived = derive_date(source) if source else None
        if source is None:
            no_source += 1
        # review files live flat in _review/; species/scene in their bucket
        in_review = rec["kind"] == "review"
        folder = (
            clone / "_review"
            if in_review
            else clone / Path(rec["old_name"]).parent
        )
        src = folder / rec["new_name"]
        if check_disk and not src.exists():
            unfound += 1
            continue
        # a real camera date beats the folder guess: exact prefix, true
        # bucket, and no honesty keyword needed
        exact = (
            exif_date(src) or exiftool_date(src) if check_disk else None
        )
        old_prefix = rec["new_name"].split("_", 1)[0]
        rest = rec["new_name"][len(old_prefix):]
        if exact:
            prefix, component, origin = exact, "", "exif"
            keyword = None
            dst_dir = folder if in_review else clone / prefix[:4] / prefix[4:6]
        elif derived:
            prefix, component = derived
            origin, keyword = "folder", "date-approximate"
            dst_dir = folder if in_review else clone / prefix[:4] / prefix[4:6]
        elif rec["date_prefix"] in (FICTIONAL, "nodate"):
            prefix, component, origin = "nodate", "", "none"
            keyword = "date-unknown"
            dst_dir = folder if in_review else clone / "undated"
        else:
            # plausible-looking mtime bucket, nothing better found:
            # stays put, but flagged approximate
            prefix, component, origin = old_prefix, "", "mtime"
            keyword = "date-approximate"
            dst_dir = folder
        dst = dst_dir / (prefix + rest)
        if dst == src and keyword is None:
            unchanged += 1
            continue
        if check_disk and dst != src and dst.exists():
            unfound += 1
            continue
        rows.append((str(src), str(dst), prefix, origin, component))
        years[prefix[:4] if prefix != "nodate" else "nodate"] += 1
        origins[origin] += 1
        if keyword is not None:
            tag_files[keyword].append(dst)
        if APPLY and dst != src:
            dst_dir.mkdir(parents=True, exist_ok=True)
            src.rename(dst)


def add_keyword(paths: list[Path], keyword: str) -> None:
    if not paths:
        return
    if EXIFTOOL is None:
        print(f"exiftool not on PATH — skipped tagging {keyword}")
        return
    # remove-then-add so a re-run never duplicates the keyword
    for i in range(0, len(paths), 400):
        subprocess.run(
            [EXIFTOOL, "-overwrite_original", "-q",
             f"-IPTC:Keywords-={keyword}", f"-IPTC:Keywords+={keyword}",
             f"-XMP-dc:Subject-={keyword}", f"-XMP-dc:Subject+={keyword}",
             *map(str, paths[i:i + 400])],
            check=False,
        )


if APPLY:
    for keyword, paths in tag_files.items():
        add_keyword(paths, keyword)

arch.mkdir(parents=True, exist_ok=True)
with open(arch / "source_date_backfill.csv", "w", newline="") as f:
    csv.writer(f).writerows(
        [("src", "dest", "date_prefix", "source", "matched_folder"), *rows]
    )

verb = "renamed" if APPLY else "planned"
tail = "" if APPLY else " (dry run — pass --apply to rename/move/tag)"
print(
    f"{verb} {len(rows)} file(s){tail}: {origins['exif']} exact from exif, "
    f"{origins['folder']} approximate from folders, "
    f"{origins['mtime']} keeping their mtime bucket (flagged), "
    f"{origins['none']} back to nodate/undated; "
    f"{no_source} had no source mapping, {unfound} missing/conflicting, "
    f"{unchanged} already correct"
)
print("by year:", dict(sorted(years.items())))

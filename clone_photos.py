import argparse
import shutil
import warnings
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import polars as pl
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from .config import (
    CLONE_REPORT,
    DATASET_ROOT,
    DEFAULT_MIN_YEAR,
    OUTPUT_DIR,
    format_rel_path,
    require_dataset_clone,
    require_dataset_root,
)

DATE_TAGS = (36867, 36868, 306)
PHOTO_MIMES = frozenset(
    {
        "image/jpeg",
        "image/png",
        "image/heic",
        "image/tiff",
        "image/gif",
        "image/webp",
    }
)
PHOTO_EXTENSIONS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".heic",
        ".tif",
        ".tiff",
        ".gif",
        ".webp",
        ".nef",
    }
)
SENTINEL_DATES = frozenset({date(1979, 12, 31), date(1980, 1, 1)})
REPORT_COLUMNS = [
    "source_path",
    "destination_path",
    "date_source",
    "status",
    "error",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Copy image files into a YYYY/MM dataset clone."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Plan copies and write the report without creating directories "
            "or files."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N eligible image rows.",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=DEFAULT_MIN_YEAR,
        help=(
            "Reject EXIF/mtime dates before this year "
            f"(default: {DEFAULT_MIN_YEAR})."
        ),
    )
    return parser.parse_args()


def parse_exif_date(value):
    if value is None:
        return None
    text = str(value).strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt)
        except ValueError:
            pass
    return None


def read_exif_date(path: Path):
    # DateTimeOriginal/Digitized (36867/36868) live in the Exif sub-IFD,
    # which getexif() alone does not expose — reading only the top level
    # silently dated ~43% of the archive by mtime. Keep in sync with
    # classification/bioclip_rename.py _exif_date.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                exif = image.getexif()
                ifd = exif.get_ifd(0x8769)
    except (OSError, UnidentifiedImageError):
        return None

    for source in (ifd, exif):
        for tag in DATE_TAGS:
            date_value = parse_exif_date(source.get(tag))
            if date_value is not None:
                return date_value
    return None


def parse_inventory_mtime(value):
    if value is None:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def is_sentinel_date(value: datetime) -> bool:
    return value.date() in SENTINEL_DATES


def is_usable_date(value: datetime, min_year: int) -> bool:
    if is_sentinel_date(value):
        return False
    max_year = datetime.now().year + 1
    return min_year <= value.year <= max_year


def resolve_date(source_path: Path, mtime, min_year: int):
    exif_date = read_exif_date(source_path)
    if exif_date is not None and is_usable_date(exif_date, min_year):
        return exif_date, "exif"

    mtime_date = parse_inventory_mtime(mtime)
    if mtime_date is not None and is_usable_date(mtime_date, min_year):
        return mtime_date, "mtime"

    return None, "unknown"


def destination_dir(root: Path, date_value):
    if date_value is None:
        return root / "unknown"
    return root / f"{date_value.year:04d}" / f"{date_value.month:02d}"


def image_rows(inventory_csv: Path, limit: int | None):
    if not inventory_csv.exists():
        raise FileNotFoundError(f"inventory.csv not found: {inventory_csv}")

    df = pl.read_csv(inventory_csv)
    for column in ("mime", "ext", "size_bytes"):
        if column not in df.columns:
            raise ValueError(
                f"inventory.csv is missing required column: {column}"
            )

    total_images = df.filter(pl.col("mime").str.starts_with("image/")).height
    # zero-byte files (failed uploads, .crdownload leftovers) can never be
    # photos, whatever their extension claims
    df = df.filter(
        (pl.col("size_bytes") > 0)
        & (
            pl.col("mime").is_in(sorted(PHOTO_MIMES))
            | pl.col("ext").str.to_lowercase().is_in(sorted(PHOTO_EXTENSIONS))
        )
    )
    excluded = total_images - df.height
    if limit is not None:
        df = df.head(limit)
    return df.to_dicts(), excluded


def write_report(rows, output_path: Path):
    if rows:
        pl.DataFrame(rows).write_csv(output_path)
    else:
        schema = {name: pl.String for name in REPORT_COLUMNS}
        pl.DataFrame(schema=schema).write_csv(output_path)


def copy_row(
    row,
    clone_root: Path,
    planned_destinations: set[Path],
    dry_run: bool,
    min_year: int,
):
    source_rel = row["path"]
    source_path = DATASET_ROOT / source_rel
    if not source_path.exists():
        return {
            "source_path": source_rel,
            "destination_path": "",
            "date_source": "unknown",
            "status": "error",
            "error": "source file not found",
        }

    date_value, date_source = resolve_date(
        source_path, row.get("mtime"), min_year
    )
    dest_dir = destination_dir(clone_root, date_value)
    dest_path = dest_dir / source_path.name
    dest_rel = format_rel_path(dest_path, clone_root)

    if dest_path in planned_destinations or dest_path.exists():
        return {
            "source_path": source_rel,
            "destination_path": dest_rel,
            "date_source": date_source,
            "status": "skipped_collision",
            "error": "destination already exists",
        }

    planned_destinations.add(dest_path)
    if dry_run:
        status = "planned"
    else:
        try:
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, dest_path)
            status = "copied"
        except OSError as error:
            return {
                "source_path": source_rel,
                "destination_path": dest_rel,
                "date_source": date_source,
                "status": "error",
                "error": str(error),
            }

    return {
        "source_path": source_rel,
        "destination_path": dest_rel,
        "date_source": date_source,
        "status": status,
        "error": "",
    }


def progress_text(counts: Counter):
    copied = counts["copied"]
    planned = counts["planned"]
    collisions = counts["skipped_collision"]
    errors = counts["error"]
    exif = counts["date_exif"]
    mtime = counts["date_mtime"]
    unknown = counts["date_unknown"]
    return (
        f"C:{copied:,} P:{planned:,} "
        f"S:{collisions:,} E:{errors:,} "
        f"EXIF:{exif:,} MT:{mtime:,} U:{unknown:,}"
    )


def run(*, dry_run=False, limit=None, min_year=DEFAULT_MIN_YEAR):
    require_dataset_root()
    clone_root = require_dataset_clone()

    inventory_csv = OUTPUT_DIR / "inventory.csv"
    rows, excluded_non_photos = image_rows(inventory_csv, limit)
    report_rows = []
    planned_destinations = set()
    counts = Counter()

    progress = tqdm(
        rows, desc="copying photos", unit="file", dynamic_ncols=True
    )
    for row in progress:
        report_row = copy_row(
            row,
            clone_root,
            planned_destinations,
            dry_run,
            min_year,
        )
        report_rows.append(report_row)
        counts[report_row["status"]] += 1
        counts[f"date_{report_row['date_source']}"] += 1
        progress.set_postfix_str(progress_text(counts))

    write_report(report_rows, CLONE_REPORT)

    print(f"DATASET_ROOT: {DATASET_ROOT}")
    print(f"DATASET_CLONE: {clone_root}")
    print(f"Inventory: {inventory_csv}")
    print(f"Report: {CLONE_REPORT}")
    print(f"Excluded non-photo image/* rows: {excluded_non_photos:,}")
    print(f"Eligible photo rows: {len(rows):,}")
    print(f"Min year: {min_year}")
    print(f"Copied: {counts['copied']:,}")
    print(f"Planned: {counts['planned']:,}")
    print(f"Skipped collisions: {counts['skipped_collision']:,}")
    print(f"Errors: {counts['error']:,}")
    print(f"EXIF dates: {counts['date_exif']:,}")
    print(f"mtime fallbacks: {counts['date_mtime']:,}")
    print(f"Unknown dates: {counts['date_unknown']:,}")


def main():
    args = parse_args()
    run(dry_run=args.dry_run, limit=args.limit, min_year=args.min_year)


if __name__ == "__main__":
    main()

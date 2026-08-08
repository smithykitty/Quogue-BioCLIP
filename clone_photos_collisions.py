import argparse
import hashlib
import shutil
from collections import Counter
from pathlib import Path

import polars as pl
from tqdm import tqdm

from .config import (
    CLONE_REPORT,
    COLLISIONS_REPORT,
    DATASET_ROOT,
    format_rel_path,
    require_dataset_clone,
    require_dataset_root,
    resolve_path,
)

REPORT_COLUMNS = [
    "source_path",
    "winner_path",
    "destination_path",
    "resolved_path",
    "status",
    "error",
]
REQUIRED_INPUT_COLUMNS = [
    "source_path",
    "destination_path",
    "status",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Resolve clone collisions using dataset_clone_report.csv."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Classify collisions and write the report without copying files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N skipped_collision rows.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help=(
            "Input clone report CSV "
            f"(default: {CLONE_REPORT})."
        ),
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256")
    return digest.hexdigest()


def unique_dest_path(
    dest_dir: Path, stem: str, suffix: str, file_hash: str
) -> Path:
    for length in range(8, len(file_hash) + 1):
        candidate = dest_dir / f"{stem}__{file_hash[:length]}{suffix}"
        if not candidate.exists():
            return candidate
    raise OSError(f"could not find free destination under {dest_dir}")


def load_report(report_path: Path) -> pl.DataFrame:
    if not report_path.exists():
        raise FileNotFoundError(f"clone report not found: {report_path}")
    df = pl.read_csv(report_path)
    for column in REQUIRED_INPUT_COLUMNS:
        if column not in df.columns:
            raise ValueError(f"report is missing required column: {column}")
    return df


def build_winner_map(df: pl.DataFrame) -> dict[str, str]:
    winners = {}
    duplicate_destinations = []
    copied = df.filter(
        (pl.col("status") == "copied")
        & pl.col("destination_path").is_not_null()
        & (pl.col("destination_path") != "")
    )
    for row in copied.iter_rows(named=True):
        dest = row["destination_path"]
        if dest in winners:
            duplicate_destinations.append(dest)
            continue
        winners[dest] = row["source_path"]
    if duplicate_destinations:
        print(
            f"Warning: {len(duplicate_destinations):,} destinations had "
            "multiple copied rows; using first winner only."
        )
    return winners


def collision_rows(df: pl.DataFrame, limit: int | None) -> list[dict]:
    collisions = df.filter(pl.col("status") == "skipped_collision")
    if limit is not None:
        collisions = collisions.head(limit)
    return collisions.to_dicts()


def write_report(rows: list[dict], output_path: Path):
    if rows:
        pl.DataFrame(rows).write_csv(output_path)
    else:
        schema = {name: pl.String for name in REPORT_COLUMNS}
        pl.DataFrame(schema=schema).write_csv(output_path)


def resolve_collision(
    row: dict, winner_map: dict[str, str], clone_root: Path, dry_run: bool
):
    source_text = row["source_path"]
    destination_text = row.get("destination_path") or ""

    if not destination_text:
        return {
            "source_path": source_text,
            "winner_path": "",
            "destination_path": destination_text,
            "resolved_path": "",
            "status": "error",
            "error": "missing destination_path",
        }

    source_path = resolve_path(source_text, DATASET_ROOT)
    destination_path = resolve_path(destination_text, clone_root)
    winner_path_text = winner_map.get(destination_text, "")
    winner_path = (
        resolve_path(winner_path_text, DATASET_ROOT)
        if winner_path_text
        else None
    )

    if not source_path.exists():
        return {
            "source_path": source_text,
            "winner_path": winner_path_text,
            "destination_path": destination_text,
            "resolved_path": "",
            "status": "error",
            "error": "source file not found",
        }

    if not destination_path.exists():
        return {
            "source_path": source_text,
            "winner_path": winner_path_text,
            "destination_path": destination_text,
            "resolved_path": "",
            "status": "error",
            "error": "winner file not found in clone",
        }

    same_source = (
        winner_path is not None
        and source_path.resolve() == winner_path.resolve()
    )
    if same_source:
        return {
            "source_path": source_text,
            "winner_path": winner_path_text,
            "destination_path": destination_text,
            "resolved_path": "",
            "status": "skipped_identical",
            "error": "",
        }

    try:
        source_hash = file_sha256(source_path)
        winner_hash = file_sha256(destination_path)
    except OSError as error:
        return {
            "source_path": source_text,
            "winner_path": winner_path_text,
            "destination_path": destination_text,
            "resolved_path": "",
            "status": "error",
            "error": str(error),
        }

    if source_hash == winner_hash:
        return {
            "source_path": source_text,
            "winner_path": winner_path_text,
            "destination_path": destination_text,
            "resolved_path": "",
            "status": "skipped_identical",
            "error": "",
        }

    resolved_path = unique_dest_path(
        destination_path.parent,
        destination_path.stem,
        destination_path.suffix,
        source_hash,
    )
    resolved_rel = format_rel_path(resolved_path, clone_root)

    if dry_run:
        status = "planned_resolved"
    else:
        try:
            shutil.copy2(source_path, resolved_path)
            status = "copied_resolved"
        except OSError as error:
            return {
                "source_path": source_text,
                "winner_path": winner_path_text,
                "destination_path": destination_text,
                "resolved_path": resolved_rel,
                "status": "error",
                "error": str(error),
            }

    return {
        "source_path": source_text,
        "winner_path": winner_path_text,
        "destination_path": destination_text,
        "resolved_path": resolved_rel,
        "status": status,
        "error": "",
    }


def progress_text(counts: Counter) -> str:
    identical = counts["skipped_identical"]
    resolved = counts["copied_resolved"] + counts["planned_resolved"]
    errors = counts["error"]
    return f"I:{identical:,} R:{resolved:,} E:{errors:,}"


def run(*, dry_run=False, limit=None, report=None):
    require_dataset_root()
    clone_root = require_dataset_clone()

    report_path = report or CLONE_REPORT
    df = load_report(report_path)
    winner_map = build_winner_map(df)
    rows = collision_rows(df, limit)

    report_rows = []
    counts = Counter()
    progress = tqdm(
        rows, desc="resolving collisions", unit="file", dynamic_ncols=True
    )
    for row in progress:
        result = resolve_collision(row, winner_map, clone_root, dry_run)
        report_rows.append(result)
        counts[result["status"]] += 1
        progress.set_postfix_str(progress_text(counts))

    write_report(report_rows, COLLISIONS_REPORT)

    print(f"Input report: {report_path}")
    print(f"Output report: {COLLISIONS_REPORT}")
    print(f"DATASET_CLONE: {clone_root}")
    print(f"Collision rows processed: {len(rows):,}")
    print(f"Skipped identical: {counts['skipped_identical']:,}")
    print(f"Copied resolved: {counts['copied_resolved']:,}")
    print(f"Planned resolved: {counts['planned_resolved']:,}")
    print(f"Errors: {counts['error']:,}")


def main():
    args = parse_args()
    run(dry_run=args.dry_run, limit=args.limit, report=args.report)


if __name__ == "__main__":
    main()

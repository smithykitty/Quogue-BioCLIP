"""Validate inventory outputs against filesystem counts and bytes."""

import os
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .config import OUTPUT_DIR, require_dataset_root
from .inventory import _is_system_part


@dataclass
class FilesystemTotals:
    total_files_seen: int = 0
    files_included: int = 0
    files_skipped: int = 0
    bytes_included: int = 0
    stat_errors: int = 0


def collect_filesystem_totals(root: Path) -> FilesystemTotals:
    totals = FilesystemTotals()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not _is_system_part(d)]
        dir_path = Path(dirpath)
        for filename in filenames:
            totals.total_files_seen += 1
            if _is_system_part(filename):
                totals.files_skipped += 1
                continue
            file_path = dir_path / filename
            try:
                st = file_path.stat()
                totals.files_included += 1
                totals.bytes_included += st.st_size
            except OSError:
                totals.files_included += 1
                totals.stat_errors += 1
    return totals


def collect_inventory_totals(inventory_csv: Path) -> dict:
    if not inventory_csv.exists():
        raise FileNotFoundError(f"inventory.csv not found: {inventory_csv}")
    df = pl.read_csv(inventory_csv)
    row_count = len(df)
    error_rows = (
        df.filter(pl.col("error").is_not_null()).height
        if "error" in df.columns
        else 0
    )
    bytes_sum = 0
    if "size_bytes" in df.columns:
        bytes_sum = int(df["size_bytes"].drop_nulls().sum() or 0)
    return {
        "rows": row_count,
        "error_rows": error_rows,
        "bytes_sum": bytes_sum,
    }


def main():
    dataset_root = require_dataset_root()
    inventory_csv = OUTPUT_DIR / "inventory.csv"
    fs = collect_filesystem_totals(dataset_root)
    inv = collect_inventory_totals(inventory_csv)

    count_match = inv["rows"] == fs.files_included
    bytes_match = inv["bytes_sum"] == fs.bytes_included
    error_match = inv["error_rows"] == fs.stat_errors
    all_ok = count_match and bytes_match and error_match

    print(f"DATASET_ROOT: {dataset_root}")
    print(f"INVENTORY_CSV: {inventory_csv}")
    print()
    print("Filesystem")
    print(f"- Total Files Seen: {fs.total_files_seen:,}")
    print(f"- Files Included: {fs.files_included:,}")
    print(f"- Files Skipped: {fs.files_skipped:,}")
    print(f"- Included Bytes: {fs.bytes_included:,}")
    print(f"- Stat Errors: {fs.stat_errors:,}")
    print()
    print("Inventory CSV")
    print(f"- Rows: {inv['rows']:,}")
    print(f"- Size Bytes Sum: {inv['bytes_sum']:,}")
    print(f"- Error Rows: {inv['error_rows']:,}")
    print()
    print("Checks")
    print(f"- Row Count Match: {count_match}")
    print(f"- Bytes Match: {bytes_match}")
    print(f"- Error Rows Match: {error_match}")
    print()
    print(f"INTEGRITY: {'PASS' if all_ok else 'FAIL'}")


if __name__ == "__main__":
    main()

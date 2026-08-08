"""Scan dataset files, build inventory metadata, and write summary CSVs.

Includes performance optimizations from the initial script.
Run/tested on UNIX system.

Output:
- inventory.csv: full per-file inventory
- inventory_ext.csv: summary grouped by extension
- inventory_mime.csv: summary grouped by MIME type

workers configured for external HDD - zk-local
"""

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import local
from typing import NamedTuple

import magic
import polars as pl
from tqdm import tqdm

from .config import OUTPUT_DIR, require_dataset_root

# identified from v1 script output as system junk.
SYSTEM_JUNK = {
    "names": {"System Volume Information", "Thumbs.db", "desktop.ini"},
    "prefixes": (".", "$", "~$"),
}
# throttle progress UI updates to optimize
PROGRESS_EVERY = 250
# tuned for external HDD
# raise to ~6-8 on local SSD, or ~16+ for cloud/network storage.
MIME_WORKERS = 3
_MAGIC_LOCAL = local()


class PendingRow(NamedTuple):
    file_path: str
    rel_path: str
    name: str
    ext: str
    size_bytes: int
    mtime: datetime
    depth: int


def _is_system_part(part: str) -> bool:
    return part in SYSTEM_JUNK["names"] or part.startswith(
        SYSTEM_JUNK["prefixes"]
    )


def _detect_mime(file_path: str) -> str:
    detector = getattr(_MAGIC_LOCAL, "detector", None)
    if detector is None:
        detector = magic.Magic(mime=True)
        _MAGIC_LOCAL.detector = detector
    return detector.from_file(file_path)


def _update_type_summary(
    summary: dict, key: str, size_bytes: int, mtime: datetime
):
    current = summary.setdefault(
        key,
        {"count": 0, "total_size_bytes": 0, "oldest": mtime, "newest": mtime},
    )
    current["count"] += 1
    current["total_size_bytes"] += size_bytes
    if mtime < current["oldest"]:
        current["oldest"] = mtime
    if mtime > current["newest"]:
        current["newest"] = mtime


def _progress_status(
    total_files: int, files_wrote: int, files_skipped: int
) -> str:
    return f"T:{total_files:,} W:{files_wrote:,} S:{files_skipped:,}"


def scan(root: Path):
    """Scan files under root and return inventory rows plus summary stats."""
    rows = []
    ext_summary = {}
    mime_summary = {}
    total_files = 0
    files_wrote = 0
    files_skipped = 0
    pending_mime_rows = []

    progress = tqdm(
        desc="scanning",
        unit="file",
        mininterval=0.5,
        dynamic_ncols=True,
    )
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not _is_system_part(d)]
        dir_path = Path(dirpath)
        for filename in filenames:
            total_files += 1
            if _is_system_part(filename):
                files_skipped += 1
            else:
                file_path = dir_path / filename
                rel = file_path.relative_to(root)
                try:
                    st = file_path.stat()
                    mtime = datetime.fromtimestamp(st.st_mtime)
                    pending_mime_rows.append(
                        PendingRow(
                            file_path=str(file_path),
                            rel_path=str(rel),
                            name=file_path.name,
                            ext=file_path.suffix.lower(),
                            size_bytes=st.st_size,
                            mtime=mtime,
                            depth=len(rel.parts),
                        )
                    )
                    files_wrote += 1
                except OSError as e:
                    rows.append(
                        {
                            "path": str(rel),
                            "name": file_path.name,
                            "ext": file_path.suffix.lower(),
                            "size_bytes": None,
                            "mtime": None,
                            "depth": len(rel.parts),
                            "mime": None,
                            "error": str(e),
                        }
                    )
                    files_wrote += 1
            progress.update(1)
            if total_files % PROGRESS_EVERY == 0:
                progress.set_postfix_str(
                    _progress_status(total_files, files_wrote, files_skipped)
                )
    progress.set_postfix_str(
        _progress_status(total_files, files_wrote, files_skipped)
    )
    progress.close()

    with ThreadPoolExecutor(max_workers=MIME_WORKERS) as executor:
        mime_values = list(
            tqdm(
                executor.map(
                    _detect_mime,
                    (item.file_path for item in pending_mime_rows),
                ),
                total=len(pending_mime_rows),
                desc="detecting mime",
                unit="file",
            )
        )

    for item, mime in zip(pending_mime_rows, mime_values):
        ext_summary_key = item.ext or "[no_ext]"
        row = {
            "path": item.rel_path,
            "name": item.name,
            "ext": item.ext,
            "size_bytes": item.size_bytes,
            "mtime": item.mtime.isoformat(),
            "depth": item.depth,
            "mime": mime,
            "error": None,
        }
        rows.append(row)
        _update_type_summary(
            ext_summary, ext_summary_key, item.size_bytes, item.mtime
        )
        _update_type_summary(mime_summary, mime, item.size_bytes, item.mtime)

    return (
        rows,
        ext_summary,
        mime_summary,
        total_files,
        files_wrote,
        files_skipped,
    )


def print_type_summary(title: str, key_name: str, summary: dict):
    print(f"\n{title}")
    print(f"{key_name},count,oldest,newest,total_size_bytes")
    for key in sorted(
        summary, key=lambda k: summary[k]["count"], reverse=True
    ):
        item = summary[key]
        print(
            f"{key},{item['count']:,},{item['oldest'].isoformat()},"
            f"{item['newest'].isoformat()},{item['total_size_bytes']:,}"
        )


def write_type_summary_csv(key_name: str, summary: dict, output_path: Path):
    rows = []
    for key in sorted(
        summary, key=lambda k: summary[k]["count"], reverse=True
    ):
        item = summary[key]
        rows.append(
            {
                key_name: key,
                "count": item["count"],
                "oldest": item["oldest"].isoformat(),
                "newest": item["newest"].isoformat(),
                "total_size_bytes": item["total_size_bytes"],
            }
        )
    pl.DataFrame(rows).write_csv(output_path)


if __name__ == "__main__":
    (
        rows,
        ext_summary,
        mime_summary,
        total_files,
        files_wrote,
        files_skipped,
    ) = scan(require_dataset_root())
    df = pl.DataFrame(rows)
    out_csv = OUTPUT_DIR / "inventory.csv"
    ext_summary_csv = OUTPUT_DIR / "inventory_ext.csv"
    mime_summary_csv = OUTPUT_DIR / "inventory_mime.csv"
    df.write_csv(out_csv)
    write_type_summary_csv("ext", ext_summary, ext_summary_csv)
    write_type_summary_csv("mime", mime_summary, mime_summary_csv)
    print(f"Total Files: {total_files:,}")
    print(f"Files Wrote: {files_wrote:,}")
    print(f"Files Skipped: {files_skipped:,}")
    print_type_summary("Extension Summary", "ext", ext_summary)
    print_type_summary("MIME Summary", "mime", mime_summary)
    print(f"wrote {len(df):,} rows → {out_csv}")
    print(f"wrote extension summary → {ext_summary_csv}")
    print(f"wrote mime summary → {mime_summary_csv}")

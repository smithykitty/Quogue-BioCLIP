"""BioCLIP 2 Tree-of-Life labels for images in TEST_ROOT.

Output:
- OUTPUT_DIR/classification/bioclip2_predictions.csv: top-k rows per image
- OUTPUT_DIR/classification/bioclip2_summary.md: top prediction per file

For threshold-based renaming, run classification.bioclip_rename after predict.
"""

import argparse
import csv
import time
from pathlib import Path

import polars as pl
import torch
from bioclip import Rank
from bioclip.predict import TreeOfLifeClassifier
from PIL import Image

from .bioclip_rename import NAMED_RE
from .config import image_paths, resolve_target

RANK = Rank.SPECIES
TOP_K = 5
BATCH_SIZE = 10
CHUNK = 400        # images per predict call -> bounds memory, enables resume
# skip absurdly large scans (decode would blow memory; not wildlife anyway)
Image.MAX_IMAGE_PIXELS = 150_000_000
RESULT_COLUMNS = [
    "file_name",
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
    "species_epithet",
    "species",
    "common_name",
    "score",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="BioCLIP 2 species predictions."
    )
    parser.add_argument(
        "--large",
        action="store_true",
        help="Use TEST_LARGE_ROOT; outputs -> classification/large/.",
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help=(
            "Whole nested DATASET_CLONE (recursive); "
            "outputs -> classification/archive/."
        ),
    )
    return parser.parse_args()


def _md_table_cell(value: object) -> str:
    s = str(value).replace("\n", " ").strip()
    return s.replace("|", "\\|").replace("\r", "")


def _predict_chunk(classifier, paths: list[Path]) -> tuple[list[dict], int]:
    """Predict a chunk; on any failure, isolate per-image so one bad file
    (corrupt/truncated/oversized) is skipped, not fatal.
    Returns (rows, skipped)."""
    strs = [str(p) for p in paths]
    try:
        rows = classifier.predict(
            strs, rank=RANK, k=TOP_K, batch_size=BATCH_SIZE
        )
        return rows, 0
    except Exception:
        rows, skipped = [], 0
        for s in strs:
            try:
                rows += classifier.predict(
                    [s], rank=RANK, k=TOP_K, batch_size=BATCH_SIZE
                )
            except Exception as exc:
                skipped += 1
                print(f"  skip {Path(s).name}: {type(exc).__name__}")
        return rows, skipped


def run(large: bool = False, archive: bool = False) -> None:
    test_root, out_dir, recursive, label = resolve_target(
        large=large, archive=archive
    )
    paths = image_paths(test_root, recursive=recursive)
    if archive:
        # graduated review files carry conforming names in the buckets;
        # a resumed classify must not re-predict them
        paths = [p for p in paths if not NAMED_RE.match(p.stem + "_")]

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "bioclip2_predictions.csv"
    md_path = out_dir / "bioclip2_summary.md"

    # resume: skip files already written so a re-submit picks up where
    # it died
    done: set[str] = set()
    if csv_path.exists() and csv_path.stat().st_size:
        try:
            done = set(
                pl.read_csv(csv_path, columns=["file_name"])
                .get_column("file_name")
                .to_list()
            )
        except Exception:
            done = set()
    todo = [p for p in paths if str(p) not in done]
    print(f"{label}={test_root}")
    print(f"Images: {len(paths)}  (done {len(done)}, todo {len(todo)})")
    print(f"rank={RANK.name} k={TOP_K} chunk={CHUNK}  CSV: {csv_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    classifier = TreeOfLifeClassifier(device=device)
    print(f"Device: {classifier.device}")

    # append incrementally so memory stays flat and progress survives a crash
    new_file = not csv_path.exists() or not csv_path.stat().st_size
    f = open(csv_path, "a", newline="")
    writer = csv.DictWriter(
        f, fieldnames=RESULT_COLUMNS, extrasaction="ignore", restval=""
    )
    if new_file:
        writer.writeheader()
    skipped = 0
    for i in range(0, len(todo), CHUNK):
        rows, bad = _predict_chunk(classifier, todo[i : i + CHUNK])
        writer.writerows(rows)
        f.flush()
        skipped += bad
        written = min(i + CHUNK, len(todo))
        print(f"  {written}/{len(todo)} written  (skipped {skipped})")
    f.close()

    elapsed = time.perf_counter() - t0
    df = pl.read_csv(csv_path)
    top = (
        df.sort("score", descending=True)
        .group_by("file_name", maintain_order=True)
        .first()
        .sort("file_name")
    )
    lines = [
        "# BioCLIP 2 summary",
        "",
        f"- **{label}:** {test_root}",
        f"- **Images:** {len(paths)}",
        f"- **Rank:** {RANK.name}, **k:** {TOP_K}",
        f"- **Elapsed (s):** {elapsed:.1f}",
        f"- **Device:** {classifier.device}",
        f"- **Skipped (unreadable/oversized):** {skipped}",
        "",
        "## Top prediction per file",
        "",
        "| file | species | common_name | score |",
        "| --- | --- | --- | --- |",
    ]
    for rec in top.iter_rows(named=True):
        fn = _md_table_cell(Path(str(rec["file_name"])).name)
        sp = _md_table_cell(rec.get("species", ""))
        cn = _md_table_cell(rec.get("common_name", ""))
        sc = float(rec["score"])
        lines.append(f"| {fn} | {sp} | {cn} | {sc:.6f} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Done in {elapsed:.1f}s.")


def main() -> None:
    args = _parse_args()
    run(large=args.large, archive=args.archive)


if __name__ == "__main__":
    main()

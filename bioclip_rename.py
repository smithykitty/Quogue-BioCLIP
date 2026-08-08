"""Build rename plans from BioCLIP predictions and optionally apply them.

Reads OUTPUT_DIR/classification/bioclip2_predictions.csv (run bioclip_predict
first). Writes rename_plan.csv each run; --apply renames using that in-run
plan and writes IPTC/XMP taxonomy via exiftool on named files. Idempotent via
NAMED_RE — already-named files are skipped.

ExifTool install / PATH on Rivanna: README Setup section
"""

import argparse
import hashlib
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import polars as pl
from PIL import Image, UnidentifiedImageError

from .config import (
    NAME_THRESHOLD,
    image_paths,
    resolve_target,
)

TAXONOMY_RANKS = (
    "kingdom",
    "phylum",
    "class",
    "order",
    "family",
    "genus",
)
EXIFTOOL = shutil.which("exiftool")

# EXIF date tag IDs — original, digitized, fallback. First one that parses
# becomes the YYYYMMDD prefix in the new filename; missing → fall back to the
# clone's YYYY/MM bucket (as YYYYMM01), else nodate.
DATE_TAGS = (36867, 36868, 306)
BUCKET_RE = re.compile(r"^(\d{4})/(\d{2})/")
COMMON_SLUG_MAX_LEN = 40
# Strict: hex id required. The loose legacy alternative (two slug tokens,
# no id) was retired after the July 2026 archive audit found it skipping
# real files (Facebook-style names like 10483997_69853..._n.jpg) and no
# old-scheme names left on disk. 6 hex = the flora_fauna_tagger content
# hash (see _file_id); the 8-hex name-hash era ended with the v2 rebuild.
# Keep in sync with scripts/audit_archive.py and dedup_stragglers.py.
NAMED_RE = re.compile(r"^(?:\d{8}|nodate)_[a-z0-9-]+_[0-9a-f]{6}_")
PLAN_COLUMNS = [
    "old_name",
    "new_name",
    "named",
    "kind",
    "score",
    "species",
    "common_name",
    "scene",
    "scene_score",
    "date_prefix",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a rename plan from BioCLIP predictions and optionally "
            "apply it to TEST_ROOT."
        )
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=NAME_THRESHOLD,
        help=f"Score cutoff for species naming (default: {NAME_THRESHOLD}).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Rename files in TEST_ROOT per the plan built in this run.",
    )
    parser.add_argument(
        "--large",
        action="store_true",
        help="Use TEST_LARGE_ROOT; outputs under classification/large/.",
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help=(
            "Whole nested DATASET_CLONE; rename in place, "
            "review -> _review/."
        ),
    )
    return parser.parse_args()


def _slugify(text: object) -> str:
    s = str(text or "").lower().strip()
    s = re.sub(r"[\s_]+", "-", s)
    s = re.sub(r"[^a-z0-9-]", "", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s or "unknown"


def _file_id(path: Path) -> str:
    """Content hash at naming time.

    Byte-identical to flora_fauna_tagger app/hashing.py file_hash6 — do
    not change; the archive and the intake app must share this id. Both
    pipelines hash before exiftool writes any tags, so the id is the
    hash of the original bytes and becomes an opaque stable token after
    tagging, not a live checksum. 24 bits means a few shared ids across
    the archive are expected; full names only collide when date and slug
    also match, i.e. for true byte-duplicates.
    """
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()[:6]


def _common_slug(row: dict) -> str:
    slug = _slugify(row.get("common_name", ""))
    if len(slug) > COMMON_SLUG_MAX_LEN:
        slug = slug[:COMMON_SLUG_MAX_LEN].rstrip("-")
    return slug


def _parse_exif_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip().replace("\x00", "")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[:19], fmt)
        except ValueError:
            pass
    return None


def _exif_date(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            ifd = exif.get_ifd(0x8769)
            for tag in DATE_TAGS:
                dt = _parse_exif_datetime(ifd.get(tag))
                if dt is not None:
                    return dt.strftime("%Y%m%d")
            for tag in DATE_TAGS:
                dt = _parse_exif_datetime(exif.get(tag))
                if dt is not None:
                    return dt.strftime("%Y%m%d")
    except (OSError, UnidentifiedImageError):
        pass
    return None


def _bucket_date(old_name: str) -> str | None:
    """Approximate date from the clone's YYYY/MM bucket in the relative path.

    Files landed in these buckets by EXIF date at clone time, so the bucket
    is a reliable month even when the copy's EXIF is unreadable here. Day is
    unknown -> pinned to 01. Flat test dirs have no bucket -> None."""
    match = BUCKET_RE.match(old_name)
    if match is None:
        return None
    year, month = match.groups()
    if not 1 <= int(month) <= 12:
        return None
    return f"{year}{month}01"


def _new_name(
    path: Path,
    old_name: str,
    row: dict,
    threshold: float,
    scene: dict | None,
) -> tuple[str, str, str]:
    """Return (new_name, kind, date_prefix). kind: species | scene | review.

    Cascade: confident BioCLIP species -> species; else a SigLIP scene
    that cleared its threshold -> scene; else -> review (quarantined for
    a human)."""
    date_prefix = _exif_date(path) or _bucket_date(old_name) or "nodate"
    suffix = path.suffix.lower()
    file_id = _file_id(path)
    score = float(row["score"])
    if score >= threshold:
        common_slug = _common_slug(row)
        name = f"{date_prefix}_{common_slug}_{file_id}{suffix}"
        return name, "species", date_prefix
    if scene is not None and str(scene.get("decision")) == "scene":
        scene_slug = _slugify(scene.get("scene", ""))
        name = f"{date_prefix}_{scene_slug}_{file_id}{suffix}"
        return name, "scene", date_prefix
    return f"{date_prefix}_review_{file_id}{suffix}", "review", date_prefix


def _load_top_predictions(predictions_csv: Path) -> pl.DataFrame:
    df = pl.read_csv(predictions_csv)
    return (
        df.sort("score", descending=True)
        .group_by("file_name", maintain_order=True)
        .first()
    )


def _prediction_lookup(top: pl.DataFrame) -> dict[str, dict]:
    # keyed by full path (as predict wrote it) so nested basenames
    # don't collide
    lookup: dict[str, dict] = {}
    for rec in top.iter_rows(named=True):
        lookup[str(rec["file_name"])] = rec
    return lookup


def _scene_lookup(scenes_csv: Path) -> dict[str, dict]:
    """SigLIP2 scene decisions by full path, or {} if scene_predict
    hasn't run."""
    if not scenes_csv.exists():
        return {}
    df = pl.read_csv(scenes_csv)
    if df.is_empty():
        return {}
    return {str(r["file_name"]): r for r in df.iter_rows(named=True)}


def _keywords(row: dict) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for key in (*TAXONOMY_RANKS, "species", "common_name"):
        val = str(row.get(key, "") or "").strip()
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _caption(row: dict, old_name: str) -> str:
    species = str(row.get("species", "") or "").strip()
    common = str(row.get("common_name", "") or "").strip()
    score = float(row["score"])
    return (
        f"BioCLIP2: {species} ({common}) p={score:.2f} | original: {old_name}"
    )


def _write_tags(
    path: Path, keywords: list[str], caption: str, old_name: str
) -> None:
    args = [
        EXIFTOOL,
        "-q",
        "-overwrite_original",
        "-codedcharacterset=utf8",
        "-charset",
        "IPTC=UTF8",
        "-IPTC:Keywords=",
        "-XMP-dc:Subject=",
    ]
    for k in keywords:
        args += [f"-IPTC:Keywords+={k}", f"-XMP-dc:Subject+={k}"]
    args += [
        f"-IPTC:Caption-Abstract={caption}",
        f"-XMP-dc:Description={caption}",
        f"-IPTC:Source={old_name}",
        f"-XMP-dc:Source={old_name}",
        str(path),
    ]
    res = subprocess.run(args, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "exiftool failed")


def _write_for_kind(
    path: Path, kind: str, row: dict, scene: dict | None, old_name: str
) -> None:
    """Embed keywords appropriate to the file's kind (species/scene/review)."""
    if kind == "species":
        _write_tags(path, _keywords(row), _caption(row, old_name), old_name)
    elif kind == "scene":
        label = str(scene.get("scene", "") if scene else "").strip()
        score = float(scene.get("scene_score", 0.0) if scene else 0.0)
        caption = (
            f"SigLIP2 scene: {label} p={score:.2f} | original: {old_name}"
        )
        _write_tags(path, [label.replace("-", " ")], caption, old_name)
    else:  # review
        caption = f"needs review (no confident tag) | original: {old_name}"
        _write_tags(path, ["needs-review"], caption, old_name)


def _build_plan(
    test_root: Path,
    lookup: dict[str, dict],
    threshold: float,
    scenes: dict[str, dict],
    recursive: bool = False,
) -> pl.DataFrame:
    rows: list[dict] = []
    skipped_named = 0
    skipped_no_pred = 0

    for path in image_paths(test_root, recursive=recursive):
        # old_name is the path RELATIVE to root: a bare filename for the flat
        # test dirs, "YYYY/MM/foo.jpg" for the nested archive. Keeps file_id
        # unique across buckets and lets _apply_plan rebuild the source path.
        old_name = path.relative_to(test_root).as_posix()
        if NAMED_RE.match(path.stem + "_"):
            skipped_named += 1
            continue
        key = str(path)
        row = lookup.get(key)
        if row is None:
            skipped_no_pred += 1
            continue
        scene = scenes.get(key)
        new_name, kind, date_prefix = _new_name(
            path, old_name, row, threshold, scene
        )
        rows.append(
            {
                "old_name": old_name,
                "new_name": new_name,
                "named": kind == "species",
                "kind": kind,
                "score": float(row["score"]),
                "species": row.get("species", ""),
                "common_name": row.get("common_name", ""),
                "scene": (scene or {}).get("scene", ""),
                "scene_score": float((scene or {}).get("scene_score", 0.0)),
                "date_prefix": date_prefix,
            }
        )

    if skipped_named:
        print(f"Skipped {skipped_named} already-named file(s).")
    if skipped_no_pred:
        print(f"Skipped {skipped_no_pred} file(s) with no prediction.")

    return (
        pl.DataFrame(rows, schema=PLAN_COLUMNS)
        if rows
        else pl.DataFrame(schema=PLAN_COLUMNS)
    )


def _apply_plan(
    test_root: Path,
    plan: pl.DataFrame,
    lookup: dict[str, dict],
    scenes: dict[str, dict],
) -> None:
    pending = plan.filter(pl.col("old_name") != pl.col("new_name"))
    if pending.is_empty():
        print("No renames to apply.")
        return

    tagging = EXIFTOOL is not None
    if not tagging:
        print("exiftool not on PATH — renaming only, no keywords embedded.")

    review_dir = test_root / "_review"
    renamed = quarantined = tagged = tag_failed = dupes = 0
    applied: set[str] = set()
    for rec in pending.iter_rows(named=True):
        old_name = str(rec["old_name"])          # path relative to test_root
        kind = str(rec["kind"])
        src = test_root / old_name
        key = str(src)
        # species/scene rename in place (same bucket); review -> _review/.
        dst_dir = review_dir if kind == "review" else src.parent
        dst = dst_dir / str(rec["new_name"])
        if not src.exists():
            continue
        # same date + slug + content id means same bytes: the first copy
        # wins, later ones are left in place for a dedup pass
        if str(dst) in applied:
            dupes += 1
            continue
        if dst.exists() and dst != src:
            raise FileExistsError(
                f"Target already exists: {dst.name} (from {src.name})"
            )
        applied.add(str(dst))
        dst_dir.mkdir(parents=True, exist_ok=True)
        src.rename(dst)
        renamed += 1
        if kind == "review":
            quarantined += 1
        if not tagging:
            continue
        try:
            _write_for_kind(dst, kind, lookup.get(key, {}),
                            scenes.get(key), old_name)
            tagged += 1
        except Exception as exc:
            tag_failed += 1
            print(f"  tag failed: {dst.name} ({exc})")

    print(f"Renamed {renamed} file(s) in {test_root}.")
    if dupes:
        print(f"Skipped {dupes} duplicate-content target(s), left in place.")
    if quarantined:
        print(f"Quarantined {quarantined} for review -> {review_dir}")
    if tagged or tag_failed:
        print(f"Tagged {tagged} file(s); {tag_failed} tag failure(s).")


def run(
    threshold: float = NAME_THRESHOLD,
    apply: bool = False,
    large: bool = False,
    archive: bool = False,
) -> None:
    test_root, out_dir, recursive, label = resolve_target(
        large=large, archive=archive
    )
    predictions_csv = out_dir / "bioclip2_predictions.csv"
    plan_csv = out_dir / "rename_plan.csv"

    if not predictions_csv.exists():
        cmd = "uv run python -m classification.bioclip_predict"
        cmd += " --archive" if archive else (" --large" if large else "")
        raise FileNotFoundError(
            f"Predictions not found: {predictions_csv}\nRun: {cmd}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    top = _load_top_predictions(predictions_csv)
    lookup = _prediction_lookup(top)
    scenes = _scene_lookup(out_dir / "siglip2_scenes.csv")
    plan = _build_plan(test_root, lookup, threshold, scenes, recursive)
    plan.write_csv(plan_csv)

    counts = plan["kind"].value_counts() if len(plan) else None
    print(f"{label}={test_root}")
    print(f"Threshold: {threshold}")
    kinds = counts.to_dicts() if counts is not None else ""
    print(f"Plan rows: {len(plan)}  ({kinds})")
    print(f"Scenes CSV: {'found' if scenes else 'none (run scene_predict)'}")
    print(f"Plan CSV: {plan_csv}")

    if apply:
        _apply_plan(test_root, plan, lookup, scenes)


def main() -> None:
    args = _parse_args()
    run(
        threshold=args.threshold,
        apply=args.apply,
        large=args.large,
        archive=args.archive,
    )


if __name__ == "__main__":
    main()

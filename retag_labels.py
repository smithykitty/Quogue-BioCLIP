"""Append multi-label, season, and broad-group keywords to every file.

Three keyword sources, all additive — nothing here ever clears a tag:

1. SigLIP multi-label scores from siglip2_labels.csv (the scene_predict
   --all pass), slug -> space form ("fall-foliage" -> "fall foliage");
2. a season keyword derived from the filename date month — calendar
   facts beat zero-shot for this;
3. a broad-group keyword for confident species files from the BioCLIP
   taxonomy class (Aves -> bird, ...), so "bird" finds every bird even
   when the species tag says "northern cardinal".

Runs LAST in the pipeline, after the multi-label GPU pass — the paths in
siglip2_labels.csv are the final on-disk names by then; plan rows are
still chained through the backfill and event ledgers for safety.
Keywords use the remove-then-add exiftool idiom so re-running never
duplicates, and existing taxonomy/scene/event keywords survive (this is
why _write_tags in bioclip_rename, which clears first, is NOT reused).

Dry run prints per-label file counts — the tuning report for
MULTILABEL_THRESHOLD: a label firing on a third of the archive (or
never) wants its prompt or threshold adjusted before --apply.
Ledger: OUTPUT_DIR/classification/archive/retag_labels.csv.

    uv run python -m classification.retag_labels            # dry run
    uv run python -m classification.retag_labels --apply    # write tags
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import polars as pl

from .config import CLASSIFICATION_DIR, DATASET_CLONE
from .event_tag import add_keywords
from .folder_terms import rename_chain, resolve

GROUP_BY_CLASS = {
    "Aves": "bird",
    "Mammalia": "mammal",
    "Reptilia": "reptile",
    "Insecta": "insect",
    "Amphibia": "amphibian",
}
SEASONS = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "fall", 10: "fall", 11: "fall",
}


def _season(name: str) -> str | None:
    prefix = name.split("_", 1)[0]
    if len(prefix) == 8 and prefix.isdigit():
        month = int(prefix[4:6])
        if 1 <= month <= 12:
            return SEASONS[month]
    return None


def _top_class(predictions_csv: Path) -> dict[str, str]:
    """file_name (pre-rename path) -> taxonomy class of the top score."""
    top = (
        pl.read_csv(predictions_csv)
        .sort("score", descending=True)
        .group_by("file_name", maintain_order=True)
        .first()
    )
    return {
        str(r["file_name"]): str(r["class"])
        for r in top.iter_rows(named=True)
        if r.get("class")
    }


def run(apply: bool = False) -> None:
    arch = CLASSIFICATION_DIR / "archive"
    check_disk = DATASET_CLONE is not None and DATASET_CLONE.exists()
    clone = DATASET_CLONE if check_disk else Path("CLONE")
    if not check_disk:
        print("note: DATASET_CLONE not mounted — planning without disk "
              "checks")

    classes = _top_class(arch / "bioclip2_predictions.csv")
    chain = rename_chain([
        arch / "source_date_backfill.csv",
        arch / "event_rename.csv",
        arch / "review_graduation.csv",
    ])

    # label paths are as-scanned; resolve them through the chain so files
    # renamed after the GPU pass still find their labels
    labels: dict[str, list[str]] = {}
    labels_csv = arch / "siglip2_labels.csv"
    if labels_csv.exists():
        with open(labels_csv, newline="") as f:
            for r in csv.DictReader(f):
                labels.setdefault(
                    resolve(r["file_name"], chain), []
                ).append(r["label"])
    else:
        print(f"note: {labels_csv} missing — season/group keywords only")

    groups: dict[tuple[str, ...], list[str]] = {}
    label_counts: Counter = Counter()
    rows = []
    missing = 0
    with open(arch / "rename_plan.csv", newline="") as f:
        for r in csv.DictReader(f):
            in_review = r["kind"] == "review"
            start = (
                clone / "_review" / r["new_name"]
                if in_review
                else clone / Path(r["old_name"]).parent / r["new_name"]
            )
            path = Path(resolve(str(start), chain))
            if check_disk and not path.exists():
                missing += 1
                continue
            keywords = {
                s.replace("-", " ") for s in labels.get(str(path), [])
            }
            season = _season(path.name)
            if season:
                keywords.add(season)
            if r["kind"] == "species":
                group = GROUP_BY_CLASS.get(
                    classes.get(str(clone / r["old_name"]), ""), None
                )
                if group:
                    keywords.add(group)
            if not keywords:
                continue
            label_counts.update(keywords)
            key = tuple(sorted(keywords))
            groups.setdefault(key, []).append(str(path))
            rows.append((str(path), ";".join(key)))

    if apply:
        for keywords, paths in groups.items():
            add_keywords(paths, keywords)

    arch.mkdir(parents=True, exist_ok=True)
    with open(arch / "retag_labels.csv", "w", newline="") as f:
        csv.writer(f).writerows([("path", "keywords"), *rows])

    calls = sum(1 + (len(p) - 1) // 400 for p in groups.values())
    verb = "tagged" if apply else "planned"
    tail = "" if apply else " (dry run — pass --apply to write keywords)"
    print(
        f"{verb} {len(rows)} file(s){tail} in {len(groups)} keyword "
        f"group(s), ~{calls} exiftool call(s); {missing} missing on disk"
    )
    print("keyword counts (tune MULTILABEL_THRESHOLD on outliers):")
    for kw, n in label_counts.most_common():
        print(f"{n:8}  {kw}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append SigLIP/season/group keywords to all files."
    )
    parser.add_argument("--apply", action="store_true")
    run(apply=parser.parse_args().apply)


if __name__ == "__main__":
    main()

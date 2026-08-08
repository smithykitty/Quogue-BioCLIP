"""Build DATASET_DEMO: a handoff set for the flora_fauna_tagger peer.

Two folders plus a ground-truth key, so the intake app can be validated
against this pipeline's results:

- Pictures/  (~500) — a stratified mirror of the processed archive
  (YYYY/MM buckets plus a small undated/ sample; after graduation
  review is a keyword/slug, not a folder, and _review/ stays as empty
  intake staging), current filenames and embedded tags intact. Shows
  the structure and how it searches.
- inbox_images/ (~100) — pristine ORIGINALS from DATASET_ROOT, flat,
  untagged, whose processed counterparts are NOT in Pictures/ (and
  share no content hash with any Pictures pick). A stress mix: mostly
  EXIF-dated confident species, plus mtime-dated, scene, and review
  oddballs.
- demo_key.csv — per inbox image, what THIS pipeline produced: current
  filename, date prefix, kind, species/scene, embedded keywords, and
  the 6-hex content hash. The hash is the convergence check: both
  pipelines hash the original bytes before tagging, so the tagger's
  file_hash6 of an inbox file must equal ours exactly.

Read-only on the archive, clone, and ledgers; copies only. Dry run
prints the stratification table; --apply refuses a non-empty
DATASET_DEMO so regeneration is an explicit rm -rf first.

    uv run python -m classification.make_demo             # plan
    uv run python -m classification.make_demo --apply     # build
"""

import argparse
import csv
import hashlib
import random
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from .config import (
    CLASSIFICATION_DIR,
    DATASET_CLONE,
    require_demo_roots,
)
from .folder_terms import rename_chain, resolve

EXIFTOOL = shutil.which("exiftool")
INBOX_STRATA = [  # (name, share, predicate)
    ("exif species", 0.60,
     lambda c: c["date_source"] == "exif" and c["kind"] == "species"),
    ("mtime dated", 0.20, lambda c: c["date_source"] == "mtime"),
    ("scene", 0.10, lambda c: c["kind"] == "scene"),
    ("review", 0.10, lambda c: c["kind"] == "review"),
]


def sha6(path: Path) -> str:
    # same digest as bioclip_rename._file_id / the tagger's file_hash6
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()[:6]


def load_candidates(arch: Path, clone: Path, check_disk: bool) -> list[dict]:
    from .config import OUTPUT_DIR

    src_info: dict[str, tuple[str, str]] = {}  # dest_rel -> (source, ds)
    with open(OUTPUT_DIR / "dataset_clone_report.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["status"] == "copied":
                src_info[r["destination_path"]] = (
                    r["source_path"], r.get("date_source", "")
                )

    chain = rename_chain(
        [arch / "source_date_backfill.csv", arch / "event_rename.csv"]
    )
    cands, seen_targets = [], set()
    with open(arch / "rename_plan.csv", newline="") as f:
        for r in csv.DictReader(f):
            info = src_info.get(r["old_name"])
            if info is None:
                continue
            in_review = r["kind"] == "review"
            start = (
                clone / "_review" / r["new_name"]
                if in_review
                else clone / Path(r["old_name"]).parent / r["new_name"]
            )
            if str(start) in seen_targets:  # intra-plan byte-dupe, skipped
                continue
            seen_targets.add(str(start))
            cur = Path(resolve(str(start), chain))
            if check_disk and not cur.exists():
                continue
            name = cur.name
            cands.append({
                "dest_rel": r["old_name"],
                "source_path": info[0],
                "date_source": info[1],
                "kind": r["kind"],
                "species": r.get("species", ""),
                "common_name": r.get("common_name", ""),
                "scene": r.get("scene", ""),
                "current": cur,
                "current_rel": str(cur.relative_to(clone)),
                "hash6": Path(name).stem.rsplit("_", 1)[-1],
                "date_prefix": name.split("_", 1)[0],
            })
    return cands


def pick_pictures(
    cands: list[dict], n: int, rng: random.Random
) -> list[dict]:
    dated, review, undated = [], [], []
    for c in sorted(cands, key=lambda c: c["dest_rel"]):
        top = c["current_rel"].split("/", 1)[0]
        (review if top == "_review" else
         undated if top == "undated" else dated).append(c)

    total = len(cands) or 1
    q_review = min(50, max(10, round(n * len(review) / total)))
    q_undated = min(50, max(10, round(n * len(undated) / total)))
    picks = rng.sample(review, min(q_review, len(review)))
    picks += rng.sample(undated, min(q_undated, len(undated)))

    groups: dict[str, list[dict]] = {}
    for c in dated:
        groups.setdefault(c["current_rel"][:7], []).append(c)  # YYYY/MM
    for g in groups.values():
        rng.shuffle(g)
    order = sorted(groups)
    while len(picks) < n and any(groups[k] for k in order):
        for k in order:  # round-robin across months -> year/season spread
            if groups[k] and len(picks) < n:
                picks.append(groups[k].pop())
    return picks


def pick_inbox(cands: list[dict], pictures: list[dict], n: int,
               rng: random.Random) -> list[tuple[str, dict]]:
    picked_ids = {id(c) for c in pictures}
    picked_hashes = {c["hash6"] for c in pictures}
    pool = [
        c for c in sorted(cands, key=lambda c: c["dest_rel"])
        if id(c) not in picked_ids and c["hash6"] not in picked_hashes
    ]
    picks, used = [], set()
    for name, share, pred in INBOX_STRATA:
        want = round(n * share)
        avail = [c for c in pool if id(c) not in used and pred(c)]
        take = rng.sample(avail, min(want, len(avail)))
        used |= {id(c) for c in take}
        picks += [(name, c) for c in take]
    if len(picks) < n:  # backfill short strata from anything left
        rest = [c for c in pool if id(c) not in used]
        picks += [("backfill", c)
                  for c in rng.sample(rest, min(n - len(picks), len(rest)))]
    return picks


def uniquify(picks: list[tuple[str, dict]]) -> dict[int, str]:
    names: dict[int, str] = {}
    taken: set[str] = set()
    for _, c in picks:
        base = Path(c["source_path"]).name
        name = base
        if name.lower() in taken:
            parent = Path(c["source_path"]).parent.name
            slug = "".join(
                ch if ch.isalnum() else "-" for ch in parent.lower()
            ).strip("-") or "dup"
            name = f"{slug}__{base}"
        k = 2
        while name.lower() in taken:
            name = f"{k}__{base}"
            k += 1
        taken.add(name.lower())
        names[id(c)] = name
    return names


def keywords_for(c: dict, live: bool) -> str:
    if live and EXIFTOOL is not None:
        out = subprocess.run(
            [EXIFTOOL, "-s3", "-IPTC:Keywords", str(c["current"])],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
        if out:
            return ";".join(ln.strip() for ln in out.splitlines())
    parts = [c["common_name"], c["species"],
             c["scene"].replace("-", " ") if c["scene"] else "",
             "needs-review" if c["kind"] == "review" else ""]
    return ";".join(p for p in parts if p)


def run(pictures: int = 500, inbox: int = 100, seed: int = 42,
        apply: bool = False) -> None:
    root, demo = require_demo_roots(require_exists=apply)
    if DATASET_CLONE is None:
        raise FileNotFoundError("DATASET_CLONE not set in .env")
    clone = DATASET_CLONE
    check_disk = clone.exists()
    if not check_disk:
        print("note: DATASET_CLONE not mounted — planning without disk "
              "checks")
    if apply and demo.exists() and any(demo.iterdir()):
        raise SystemExit(
            f"{demo} exists and is not empty — rm -rf it first, "
            "regeneration is deliberate"
        )

    arch = CLASSIFICATION_DIR / "archive"
    rng = random.Random(seed)
    cands = load_candidates(arch, clone, check_disk)
    pics = pick_pictures(cands, pictures, rng)
    inbox_picks = pick_inbox(cands, pics, inbox, rng)
    names = uniquify(inbox_picks)

    print(f"candidates: {len(cands)}")
    print(f"Pictures/: {len(pics)} planned")
    by_bucket = Counter(c["current_rel"].split("/", 1)[0] for c in pics)
    for top, cnt in sorted(by_bucket.items()):
        print(f"{cnt:8}  {top}")
    print(f"inbox_images/: {len(inbox_picks)} planned")
    for stratum, cnt in Counter(s for s, _ in inbox_picks).items():
        print(f"{cnt:8}  {stratum}")

    if not apply:
        print("(dry run — pass --apply to build the demo set)")
        return

    for c in pics:
        dst = demo / "Pictures" / c["current_rel"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(c["current"], dst)

    key_rows = []
    (demo / "inbox_images").mkdir(parents=True, exist_ok=True)
    for stratum, c in inbox_picks:
        orig = root / c["source_path"]
        if not orig.exists():
            print(f"  original missing, skipped: {orig}")
            continue
        h = sha6(orig)
        if h != c["hash6"]:
            print(f"  original changed since clone, skipped: {orig}")
            continue
        dst = demo / "inbox_images" / names[id(c)]
        shutil.copy2(orig, dst)
        key_rows.append([
            names[id(c)], h, c["current"].name, c["current_rel"],
            c["date_prefix"], c["kind"], c["species"], c["common_name"],
            c["scene"], keywords_for(c, live=check_disk),
        ])

    with open(demo / "demo_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["inbox_file", "hash6", "our_filename", "our_relpath",
                    "date_prefix", "kind", "species", "common_name",
                    "scene", "keywords"])
        w.writerows(key_rows)
    (demo / "README.md").write_text(README)
    print(f"built {demo}: {len(pics)} Pictures, {len(key_rows)} inbox "
          f"+ key rows")


README = """\
# QWR demo set

- `Pictures/` — a ~500-image stratified mirror of the processed archive
  (`YYYY/MM/` buckets plus a small `undated/` sample; review is a
  keyword/slug rather than a folder, and the empty `_review/` is the
  intake staging area). Files carry their pipeline names
  `{date}_{slug}_{6hex}.ext` and embedded IPTC/XMP keywords — browse
  or search to see the result.
- `inbox_images/` — pristine originals straight from the source
  archive: original filenames, no renames, no tags. Run the tagger on
  this folder. No `.manifest.json` is provided (no photographer data).
- `demo_key.csv` — per inbox image, what the archive pipeline produced
  for the same photo.

Comparing tagger output against the key:

1. **hash6** — the 6-hex token in the tagger's output filename must
   EQUAL the key's `hash6` (both tools hash the original bytes before
   tagging). Any mismatch is a convergence bug.
2. **date prefix** — should agree when the photo has EXIF; the key's
   `date_prefix` shows what we derived (bucket/folder-derived dates end
   in 01 and may differ legitimately).
3. **species** — the tagger's Species token vs our `species` /
   `common_name` columns: expect semantic agreement, not identical
   strings (slug casing and vocabulary differ).
4. **keywords** — overlap, not equality: the archive pipeline adds
   event/season/scene keywords the intake app doesn't attempt.

The two folders are content-disjoint by construction — no inbox photo's
bytes appear anywhere in Pictures/.
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Build the DATASET_DEMO set.")
    p.add_argument("--pictures", type=int, default=500)
    p.add_argument("--inbox", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--apply", action="store_true")
    a = p.parse_args()
    run(pictures=a.pictures, inbox=a.inbox, seed=a.seed, apply=a.apply)


if __name__ == "__main__":
    main()

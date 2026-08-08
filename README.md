# Smart Image Search: An Information Extraction Pipeline for Organizing and Tagging a Nature Preserve's Photographic Archive

UVA MSDS Capstone | Summer 2026

An information extraction pipeline that makes the photographic archive of the [Quogue Wildlife Refuge](https://www.quoguewildliferefuge.org/), a nonprofit nature preserve on Long Island, New York, searchable by the people who own it. The Refuge's archive of roughly 72,000 files and 312 GB, accumulated over more than a decade, arrived by email, memory card, and cloud share, and is described only by whatever folder someone happened to drop it in.

This project treats searchability as a metadata problem rather than a search-engine problem: descriptive tags are written directly into each file's IPTC/XMP fields, so the operating system's own file search (Windows Explorer at the Refuge) becomes the query interface, with nothing to install or maintain.

The project has two deliverables that share one set of conventions:

- **This repo — the archive pipeline.** A batch job that processed the existing archive on UVA's Rivanna cluster: date recovery, species and scene classification, renaming, and keyword embedding.
- **[flora_fauna_tagger](https://github.com/christopherpandalee/flora_fauna_tagger) — the intake app.** A desktop application that applies the same naming and tagging conventions to new photographs as they arrive, so the archive stays searchable after the batch work ends. The two tools share the same content-hash file ID.

Full write-up: [documents/Smart_Image_Search_QWR_Capstone_2026.pdf](documents/Smart_Image_Search_QWR_Capstone_2026.pdf)

## What it produces

Every image in the archive ends up:

- **Named** `{YYYYMMDD}_{slug}_{id}.ext`, e.g. `20130122_bald-eagle_5b3f6f.jpg`, where the 6-hex ID is a content hash
- **Filed** in a `YYYY/MM/` tree by recovered capture date
- **Tagged** with embedded IPTC/XMP keywords (species with full taxonomic lineage, scene, event, season) that Windows Explorer's search reads directly
- **Flagged** with a `review` keyword when nothing confident was found: a searchable signal rather than a permanent folder

## Setup

Uses [uv](https://docs.astral.sh/uv/getting-started/installation/). Requires Python 3.14+, which uv installs automatically. From repo root:

```bash
uv sync
cp .env.example .env
```

Edit `.env` and set `DATASET_ROOT`, `DATASET_CLONE`, `TEST_ROOT` (the default target for classification dry runs), and `OUTPUT_DIR`. Do not commit secrets.

Tag embedding (`--apply`) needs **[exiftool](https://exiftool.org/)** on `PATH`; dry runs don't. On Rivanna, install it with conda and add its bin dir to `~/.bashrc`:

```bash
conda create -n exiftool -c conda-forge exiftool
export PATH="$HOME/.conda/envs/exiftool/bin:$PATH"
```

## How it works

### Phase 1: Inventory, clone, and verify (`eda/`)

Inventory the original archive, then build the cleaned `YYYY/MM/` clone: run `eda.inventory`, then `eda.clean`, then `eda.data_integrity`. The original archive is never written to.

### Phase 2: Species, scenes, and naming (`classification/`)

Three stages chained by one entry point:

1. `bioclip_predict` — BioCLIP 2 species predictions (GPU)
2. `scene_predict` — SigLIP 2 scene labels for images BioCLIP can't name, scored against the vocabulary in `classification/scene_labels.txt` (GPU)
3. `bioclip_rename` — renames each file and embeds its tags via exiftool

```bash
uv run python -m classification.classify             # dry run on TEST_ROOT
uv run python -m classification.classify --apply     # rename + embed tags
uv run python -m classification.classify --archive   # rename in place across DATASET_CLONE
```

Everything dry-runs by default; `--apply` makes changes. Low-confidence files are quarantined to `_review/` along the way.

### Keyword passes

- `event_tag` — event keywords recovered from the original folder names (vocabulary in `classification/event_terms.txt`), plus calendar windows for recurring events
- `retag_labels` — multi-label scene keywords, a season keyword, and a broad group (bird/mammal/reptile)
- `graduate_review` — empties the quarantine: every file moves to its dated bucket, and review becomes a searchable keyword rather than a place

All passes are additive and idempotent: they never clear existing keywords, and re-running never duplicates.

### Reproducibility

Every stage writes a ledger, and `scripts/audit_archive.py` reconciles those ledgers against a fresh disk listing. A single runbook, `scripts/rebuild_archive.sh`, drives a from-scratch rebuild with checkpointed stages and a dry run before every apply, submitting the SLURM jobs in `scripts/`. `classification.make_demo` builds the handoff set used to validate that this pipeline and the intake app converge on identical names and IDs.

## Results

From the full rebuild of the cleaned archive:

![How each named file is made findable](documents/figs/searchability.png)

Species identification alone makes under a quarter of the 43,959 named files findable by content. The layered fallbacks (scene labels, and above all event keywords recovered from folder provenance) lift content-based findability to 85%. The fallbacks, not the species model alone, are what make the archive searchable.

The gap between the roughly 72,000 delivered files and the 43,959 named ones is deliberate. The inventory pass counts 69,340 files after excluding filesystem detritus; from those, about 11,400 byte-duplicates were skipped at cloning, and documents and scans, nearly a fifth of the inventory, were quarantined rather than handed to models that have no sensible output for them.

![Date recovery and resolution of the review pile](documents/figs/coverage.png)

Reading EXIF dates from the sub-IFD (where `DateTimeOriginal` actually lives) raised the EXIF-dated share of the clone from 57% to 81%, recovering real capture dates for roughly ten thousand files that had been dated from a filesystem timestamp. When the quarantine was cleared, 56% of its files took an event name from folder provenance, 5% a rescored scene label, and 39% remain in the searchable review queue.

These figures measure coverage, not correctness: the zero-shot species and scene predictions are unvalidated against expert ground truth, and a labeled golden test set remains future work (see the paper's limitations).

The run ledgers behind these figures are not included in the repo: original filenames appear in them, and many contain people's names.

## Conventions

**Dates.** A filename date comes from EXIF when available, else the clone's `YYYY/MM` bucket or the original folder name (keyword `date-approximate`). Files with no recoverable date keep a `nodate_` prefix, live in `undated/`, and carry a `date-unknown` keyword.

**File IDs.** The 6-hex token is `sha256(file bytes)[:6]`, computed at naming time before any tags are written. It is byte-identical to `flora_fauna_tagger`'s `file_hash6`, so the archive and new-photo intake share one ID convention.

## Acknowledgments

By John Z. Karlovich, Christopher Lee, Enock Samalenge, and Catherine Smith.

Sponsored by Cara Fernandes, Program Director, Quogue Wildlife Refuge.

Computing resources provided by [UVA Research Computing](https://rc.virginia.edu/) (Rivanna).

## Declaration on Generative AI

During development the authors used Claude (Anthropic) for formatting and coding support. All such content was reviewed and edited by the authors, who bear full responsibility for the final work.

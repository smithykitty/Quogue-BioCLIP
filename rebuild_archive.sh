#!/bin/bash
# Full from-scratch archive rebuild on Rivanna: fresh clone with the fixed
# EXIF reader -> monochrome quarantine -> classify (GPU) -> date backfill ->
# event tags -> multi-label (GPU) -> retag -> audit.
#
# Failsafes: refuses to start on a non-empty DATASET_CLONE, checks free
# disk before cloning, gates on the clone's exif-date fraction (the reader
# fix must show), runs every mutating stage's dry run first and asks
# before --apply, and never touches the OLD clone — retire it yourself
# once the final audit looks right. Each finished step drops a marker in
# OUTPUT_DIR/rebuild_state/, so re-running this script resumes; the
# underlying GPU stages also resume internally, so a walltime death just
# needs a re-run.
#
#   bash scripts/rebuild_archive.sh            # interactive
#   bash scripts/rebuild_archive.sh --yes      # no confirmations
#   DRY_RUN=1 bash scripts/rebuild_archive.sh  # walk steps, execute nothing
#
# Point DATASET_CLONE at a FRESH dir in .env first (e.g. qwr_image_clone2).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
# .env fills in anything not already exported (same not-override
# semantics as python-dotenv, so env vars can override for a test run).
# Inline comments and trailing whitespace are stripped like dotenv does —
# sbatch propagates this environment into the jobs, so a polluted value
# here poisons every stage.
while IFS= read -r line; do
    [[ "$line" =~ ^[A-Za-z_][A-Za-z_0-9]*= ]] || continue
    k="${line%%=*}"
    v="${line#*=}"
    v="${v%%[[:space:]]\#*}"
    v="${v%"${v##*[![:space:]]}"}"
    [[ -z "${!k:-}" ]] && export "$k=$v"
done < .env

OUTPUT_DIR="${OUTPUT_DIR:-./data}"
STATE="$OUTPUT_DIR/rebuild_state"
METRICS="$OUTPUT_DIR/rebuild_metrics"
DRY_RUN="${DRY_RUN:-0}"
EXIF_GATE="${EXIF_GATE:-0.60}"     # old broken-reader clone managed 0.57
MIN_FREE_GB="${MIN_FREE_GB:-320}"
YES=0
[[ "${1:-}" == "--yes" ]] && YES=1
mkdir -p "$STATE" "$METRICS" logs
LOG="$STATE/rebuild.log"
RUN_T0=$(date +%s)
STEP_T0=$RUN_T0

say()  { printf '\n=== %s ===\n' "$*" | tee -a "$LOG"; }
step() { STEP_T0=$(date +%s); say "$@"; }
run()  {
    printf '+ %s\n' "$*" | tee -a "$LOG"
    [[ "$DRY_RUN" == 1 ]] || "$@" 2>&1 | tee -a "$LOG"
}
confirm() {
    [[ "$YES" == 1 || "$DRY_RUN" == 1 ]] && return 0
    read -rp "$1 [y/N] " a
    [[ "$a" == y* || "$a" == Y* ]]
}
step_done() { [[ -f "$STATE/$1.done" ]]; }
mark_done() {
    [[ "$DRY_RUN" == 1 ]] && return 0
    touch "$STATE/$1.done"
    [[ -f "$METRICS/steps.csv" ]] \
        || echo "step,finished,seconds" > "$METRICS/steps.csv"
    echo "$1,$(date -Is),$(( $(date +%s) - STEP_T0 ))" \
        >> "$METRICS/steps.csv"
}
sbatch_wait() {
    local job="$1" name
    name=$(basename "$job" .slurm)
    if ! command -v sbatch >/dev/null; then
        say "sbatch not found — running $job payload inline (no GPU?)"
        run bash "$job"
        return
    fi
    printf '+ sbatch --wait %s\n' "$job" | tee -a "$LOG"
    [[ "$DRY_RUN" == 1 ]] && return 0
    local jid
    jid=$(sbatch --wait --parsable "$job")
    echo "job $jid finished" | tee -a "$LOG"
    # usage stats for the finished job, plus the stage's own Meter output
    sacct -j "$jid" --units=G -P --format=JobID,JobName,Partition,Elapsed,\
TotalCPU,MaxRSS,AllocTRES,State \
        | tee "$METRICS/sacct_${name}.txt" | tee -a "$LOG"
    for ext in json md; do
        src="$OUTPUT_DIR/classification/archive/run_metrics.$ext"
        # if-form, not `[[ ]] &&` — a false condition as the function's
        # last status would trip set -e in the caller
        if [[ -f "$src" ]]; then
            cp "$src" "$METRICS/run_metrics_${name}.$ext"
        fi
    done
    return 0
}

# ---------- preflight -------------------------------------------------------
say "preflight"
[[ -n "${DATASET_ROOT:-}" && -d "$DATASET_ROOT" ]] \
    || { echo "DATASET_ROOT missing or not a directory"; exit 1; }
[[ -n "${DATASET_CLONE:-}" ]] \
    || { echo "DATASET_CLONE not set in .env"; exit 1; }
if ! step_done 01_clone; then
    if [[ -d "$DATASET_CLONE" ]] && [[ -n "$(ls -A "$DATASET_CLONE" \
            2>/dev/null)" ]]; then
        echo "DATASET_CLONE exists and is not empty: $DATASET_CLONE"
        echo "This script builds a FRESH clone — point .env at a new dir."
        echo "The old clone is never touched or deleted by this script."
        exit 1
    fi
    free_gb=$(df -BG --output=avail "$(dirname "$DATASET_CLONE")" \
        | tail -1 | tr -dc '0-9')
    if (( free_gb < MIN_FREE_GB )); then
        echo "only ${free_gb}G free at $(dirname "$DATASET_CLONE");"
        echo "need ~${MIN_FREE_GB}G to hold old + new clone side by side."
        echo "free space or retire the old clone first (your call)."
        exit 1
    fi
    echo "free space ok (${free_gb}G)"
fi
# same exiftool the slurm jobs use (README Setup section)
[[ -d "$HOME/.conda/envs/exiftool/bin" ]] \
    && export PATH="$HOME/.conda/envs/exiftool/bin:$PATH"
command -v exiftool >/dev/null \
    || echo "WARNING: exiftool not on PATH — tag writes will be skipped"

# ---------- 01 fresh clone (fixed EXIF reader) ------------------------------
if ! step_done 01_clone; then
    step "01 inventory + clone -> $DATASET_CLONE (clone.slurm, CPU node)"
    confirm "build fresh clone from $DATASET_ROOT?" || exit 1
    sbatch_wait scripts/clone.slurm
    say "01 gate: exif date fraction must be >= $EXIF_GATE"
    if [[ "$DRY_RUN" != 1 ]]; then
        uv run python - "$OUTPUT_DIR" "$EXIF_GATE" <<'PY' | tee -a "$LOG"
import csv, sys
out, gate = sys.argv[1], float(sys.argv[2])
with open(f"{out}/dataset_clone_report.csv", newline="") as f:
    rows = list(csv.DictReader(f))
n = len(rows)
exif = sum(r["date_source"] == "exif" for r in rows)
frac = exif / n if n else 0.0
print(f"clone report: {n} rows, exif-dated {exif} ({frac:.1%})")
if frac < gate:
    print(f"BELOW GATE {gate:.0%}: the reader fix is not showing — "
          "stop and investigate before renaming anything.")
    sys.exit(1)
PY
    fi
    mark_done 01_clone
fi

# ---------- 02 monochrome quarantine ----------------------------------------
if ! step_done 02_monochrome; then
    step "02 monochrome scans -> _monochrome/"
    run uv run scripts/extract_monochrome.py
    confirm "apply monochrome moves?" || exit 1
    run uv run scripts/extract_monochrome.py --apply
    mark_done 02_monochrome
fi

# ---------- 03 classify (GPU): predict -> scenes -> rename+tag --------------
if ! step_done 03_classify; then
    step "03 classify.slurm (GPU; resumes on resubmit)"
    confirm "submit classify job (renames the whole clone)?" || exit 1
    sbatch_wait scripts/classify.slurm
    mark_done 03_classify
fi

# ---------- 04 date backfill (exif-first) -----------------------------------
if ! step_done 04_backfill; then
    step "04 backfill_source_dates: fix residual 20260501 files"
    run uv run scripts/backfill_source_dates.py
    confirm "apply date backfill renames/moves/keywords?" || exit 1
    run uv run scripts/backfill_source_dates.py --apply
    mark_done 04_backfill
fi

# ---------- 05 event tags ---------------------------------------------------
if ! step_done 05_event; then
    step "05 event_tag: folder/calendar event keywords + review renames"
    run uv run python -m classification.event_tag
    confirm "apply event renames + keywords?" || exit 1
    run uv run python -m classification.event_tag --apply
    mark_done 05_event
fi

# ---------- 06 multi-label pass (GPU) ---------------------------------------
if ! step_done 06_multilabel; then
    step "06 multilabel.slurm (GPU; resumes on resubmit)"
    confirm "submit multi-label scoring job?" || exit 1
    sbatch_wait scripts/multilabel.slurm
    mark_done 06_multilabel
fi

# ---------- 07 retag keywords -----------------------------------------------
if ! step_done 07_retag; then
    step "07 retag_labels: siglip/season/group keywords"
    run uv run python -m classification.retag_labels
    confirm "apply keyword writes?" || exit 1
    run uv run python -m classification.retag_labels --apply
    mark_done 07_retag
fi

# ---------- 08 final audit --------------------------------------------------
if ! step_done 08_audit; then
    step "08 fresh listing + audit"
    listing="$OUTPUT_DIR/clone_listing.tsv.gz"
    if [[ "$DRY_RUN" != 1 ]]; then
        find "$DATASET_CLONE" -type f -printf '%P\t%s\n' | gzip > "$listing"
    fi
    run uv run scripts/audit_archive.py --listing "$listing"
    mark_done 08_audit
fi

say "done in $(( ($(date +%s) - RUN_T0) / 60 )) min (this invocation)"
echo "Review the audit above. Ledgers live in"
echo "$OUTPUT_DIR/classification/archive/; copy them somewhere safe."
echo "Runtime/usage stats: $METRICS (steps.csv, sacct + Meter snapshots"
echo "per GPU/CPU job). Next: build the sponsor demo set with"
echo "  uv run python -m classification.make_demo --apply"

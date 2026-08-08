#!/bin/bash
#SBATCH --job-name=qwr-clone
#SBATCH -A sds_capstone_atashman
#SBATCH -p standard
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH --output=logs/%x-%j.out

# Rebuild the pristine clone: catalog the read-only originals, then copy them
# into DATASET_CLONE (YYYY/MM, collision-safe). Originals are never modified.
# Point DATASET_CLONE at a FRESH dir in .env first (e.g. qwr_image_clone2), and
# dry-run `uv run python -m eda.clean --dry-run` interactively before submitting.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
module load uv

uv run python -m eda.inventory     # -> data/inventory.csv (catalog of DATASET_ROOT)
uv run python -m eda.clean         # copy DATASET_ROOT -> DATASET_CLONE (+ collisions)

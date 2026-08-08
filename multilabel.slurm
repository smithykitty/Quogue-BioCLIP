#!/bin/bash
#SBATCH --job-name=qwr-multilabel
#SBATCH -A sds_capstone_atashman
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH --output=logs/%x-%j.out

# SigLIP2 multi-label pass over EVERY archive image (including _review/,
# excluding _monochrome/): writes siglip2_labels.csv, the input for
# classification.retag_labels which turns labels into IPTC/XMP keywords.
# Run AFTER classify.slurm and event_tag so the paths it records are the
# final on-disk names retag_labels will look up. Writes no tags itself.
#
# NOTE: scene_predict appends both CSVs in chunks and skips already-done
# files, so if this job hits the walltime, just resubmit and it resumes.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
module load uv
export HF_HOME=/scratch/$USER/hf

uv run python -m classification.scene_predict --archive --all

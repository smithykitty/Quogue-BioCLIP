#!/bin/bash
#SBATCH --job-name=qwr-classify
#SBATCH -A sds_capstone_atashman
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH --output=logs/%x-%j.out

# One autonomous pass over the whole nested clone (DATASET_CLONE): BioCLIP2
# predict -> SigLIP2 scenes -> rename in place + embed IPTC/XMP tags. Renames
# happen inside qwr_image_clone/YYYY/MM; low-confidence files move to
# qwr_image_clone/_review/. The plan (data/classification/archive/rename_plan.csv)
# records every old->new for reversibility. Originals in DATASET_ROOT are never
# touched, so recovery = re-wipe the clone and re-run scripts/clone.slurm.
#
# NOTE: bioclip_predict appends its CSV in chunks and skips already-done
# files, so if this job hits the walltime, just resubmit and it resumes.
# ~44k images took ~6h on an A100; gres asks for ANY gpu since the stack
# fits comfortably on smaller cards - a slower card still beats queueing
# for an a100, and a walltime death just needs a resubmit.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
module load uv
export PATH="$HOME/.conda/envs/exiftool/bin:$PATH"
export HF_HOME=/scratch/$USER/hf

uv run python -m classification.classify --archive --apply

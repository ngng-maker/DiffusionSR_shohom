#!/bin/bash
#SBATCH -J simulti_nb26
#SBATCH -p batch
#SBATCH --exclude=trace09
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -o logs/si_multi/nb26_%j.log
#
# Execute notebook 26 (new-data N1/N2 results) on TRACE into a static copy with all figures (no GPU needed: it reads
# result JSONs and decodes only the plotted frames of the 16-bit headline predictions, ~2-4 GB peak).
# NB26_SOURCE=snap (default: the Dec 3 snapshot evals) or final (300-epoch evals). Re-run whenever more evals finish;
# slurm/si_multi/snapshot.sh submits it after the snapshot evals.
set -eo pipefail
REPO_GUESS="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$REPO_GUESS/slurm/cluster_env.sh"
cd "$CL_REPO"
cluster_activate_env
unset MPLBACKEND                      # nbconvert's inline backend must capture the figures
export SI_REPO=$PWD NB26_STATIC=1 NB26_SOURCE=${NB26_SOURCE:-snap}
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output 26_si_multi_new_data_results.executed.ipynb diffusionsr/notebooks/26_si_multi_new_data_results.ipynb
echo "=== notebook 26 executed ($NB26_SOURCE) ==="

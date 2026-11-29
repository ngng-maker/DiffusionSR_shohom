#!/bin/bash
#SBATCH -J simulti_nb25
#SBATCH -p batch
#SBATCH --exclude=trace09
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o logs/si_multi/nb25_%j.log
#
# Execute notebook 25 (old-data SI results) on TRACE into a static copy with all figures (no GPU needed:
# it only reads result JSONs and decodes the 16-bit headline predictions). Re-run whenever more phase-2 evals finish.
set -eo pipefail
REPO_GUESS="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$REPO_GUESS/slurm/cluster_env.sh"
cd "$CL_REPO"
cluster_activate_env
unset MPLBACKEND                      # nbconvert's inline backend must capture the figures
export SI_REPO=$PWD NB25_STATIC=1
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output 25_si_multi_old_data_results.executed.ipynb diffusionsr/notebooks/25_si_multi_old_data_results.ipynb
echo "=== notebook 25 executed ==="

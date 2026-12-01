#!/bin/bash
#SBATCH -J abl3_nb28
#SBATCH -p batch
#SBATCH --exclude=trace09
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/ablation_v3/nb28_%j.log
#
# Execute notebook 28 (ablation v3 interim results) on TRACE into a static copy with all figures. No GPU needed: it
# reads the result JSONs and decodes six 16-bit prediction files. Can also run inside a running job's allocation:
#   srun --jobid=<own job> --overlap --ntasks=1 -c 4 --mem=32G bash slurm/ablation_v3/run_nb28.sh
set -eo pipefail
REPO_GUESS="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$REPO_GUESS/slurm/cluster_env.sh"
cd "$CL_REPO"
cluster_activate_env
unset MPLBACKEND                      # nbconvert's inline backend must capture the figures
export AB3_REPO=$PWD
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  --output 28_ablation_v3_interim_results.executed.ipynb diffusionsr/notebooks/28_ablation_v3_interim_results.ipynb
echo "=== notebook 28 executed ==="

#!/bin/bash
#SBATCH -J simulti_snap
#SBATCH -p batch
#SBATCH --exclude=trace09
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o logs/si_multi/snapshot_%j.log
#
# Deadline snapshot of the N1/N2 models (user decision 2026-11-30: N1/N2 headline results by Dec 3, scored at each
# model's best checkpoint so far; SI models that start from the upscaled LR are dropped for now). Submit with a
# start time, e.g.  sbatch --begin=2026-12-02T00:00:00 slurm/si_multi/snapshot.sh
#   1. pause the N1/N2 trainings ($TRAIN_JOB) so the evals get the GPUs: hold pending tasks, requeue-hold running
#      ones (they resume from ckpt.pth later, losing at most one epoch);
#   2. copy bestmodel_saved.pth (best val loss; EMA at [5]) + configuration.yml + loss curves of every headline model
#      to diffusionsr/runs/si_multi_snap/<setting>/<name>, so training can continue without touching what is scored;
#   3. write slurm/si_multi/eval_snap.tsv: the phase-3 headline rows of eval.tsv (preds != none) minus *_ulr and
#      encoder_only (those evals use the final encoders and run separately), pointing at the copies, with results in
#      eval_results/{si_multi,fm_study}_snap/<setting> so the later 300-epoch evals are not skipped;
#   4. submit those evals (24 h limit, W&B run tag 'snap'; the eval artifact keeps its name, so the 300-epoch eval
#      later replaces it: one artifact per config) and a release job that frees every held job afterwards.
set -eo pipefail
REPO_GUESS="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$REPO_GUESS/slurm/cluster_env.sh"
cd "$CL_REPO"
cluster_activate_env
TRAIN_JOB=${TRAIN_JOB:-750703}
RELEASE_JOBS=${RELEASE_JOBS:-"750703 750702 756560 756561 759247"}
SNAP_TSV=slurm/si_multi/eval_snap.tsv
echo "=== $(date) snapshot: pausing $TRAIN_JOB ==="
scontrol hold "$TRAIN_JOB" || true
for j in $(squeue -h -r -j "$TRAIN_JOB" -t R,CG -o %i); do scontrol requeuehold "$j" && echo "requeue-held $j"; done
sleep 90   # let killed trainings stop writing their checkpoints

awk -F'\t' -v OFS='\t' 'NR == 1 {print; next}
  $13 == 3 && $14 != "none" && $1 !~ /_ulr$/ && $1 !~ /encoder_only/ {
    sub("runs/si_multi/", "runs/si_multi_snap/", $3)
    sub("eval_results/si_multi/", "eval_results/si_multi_snap/", $11)
    sub("eval_results/fm_study/", "eval_results/fm_study_snap/", $11)
    print }' slurm/si_multi/eval.tsv > "$SNAP_TSV"
N=$(($(wc -l < "$SNAP_TSV") - 1))
echo "$N snapshot evals -> $SNAP_TSV"
[ "$N" -gt 0 ] || { echo "ERROR: no rows"; exit 1; }

for dst in $(awk -F'\t' 'NR > 1 {print $3}' "$SNAP_TSV" | sort -u); do
  src=${dst/runs\/si_multi_snap\//runs\/si_multi\/}
  mkdir -p "$dst"
  for f in bestmodel_saved.pth configuration.yml loss_epoch.txt validation_loss_epoch.txt; do
    [ -f "$src/$f" ] && cp -p "$src/$f" "$dst/$f"
  done
  echo "$(basename "$dst"): $(grep -c . "$src/loss_epoch.txt" 2>/dev/null || echo 0) epochs trained, best val at epoch" \
       "$(awk '{v=$NF+0; if (NR == 1 || v < b) {b = v; e = NR}} END {print e}' "$src/validation_loss_epoch.txt" 2>/dev/null)"
done
python - "$SNAP_TSV" <<'EOF'
import sys, csv, torch
dirs = sorted({r['model_dir'] for r in csv.DictReader(open(sys.argv[1]), delimiter='\t')})
for d in dirs:
    ck = torch.load(f'{d}/bestmodel_saved.pth', map_location='cpu', weights_only=False)
    print('loads OK:', d, 'entries', len(ck))
EOF

EVJ=$(sbatch --parsable --array=0-$((N - 1)) --time=1-00:00:00 \
      --export=ALL,EVAL_TSV="$SNAP_TSV",SI_SCHED_TAG=snap slurm/si_multi/02_eval.sh)
echo "submitted snapshot evals $EVJ"
# Notebook 26 twice: early, once the fast SI / FM evals are done (DDPM rows still missing), and after all of them.
FAST=$(awk -F'\t' 'NR > 1 && $6 != "ddpm" {printf ":'"$EVJ"'_%d", NR - 2}' "$SNAP_TSV")
NB1=$(sbatch --parsable --dependency=afterany${FAST} slurm/si_multi/run_nb26.sh)
NB2=$(sbatch --parsable --dependency=afterany:"$EVJ" slurm/si_multi/run_nb26.sh)
echo "notebook 26 runs: $NB1 (after the SI/FM evals), $NB2 (after all)"
REL=$(sbatch --parsable -J simulti_release -p batch --exclude=trace09 -c 1 --mem=1G -t 00:10:00 \
      -o logs/si_multi/release_%j.log --dependency=afterany:"$EVJ" \
      --wrap "for j in $RELEASE_JOBS; do scontrol release \$j && echo released \$j; done")
echo "release job $REL (afterany:$EVJ) frees: $RELEASE_JOBS"

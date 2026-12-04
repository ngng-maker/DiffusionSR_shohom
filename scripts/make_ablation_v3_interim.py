"""
Ablation v3 INTERIM evaluation (2026-11-30, for results needed by 2026-12-03, before training finishes).

Freezes each model's current bestmodel_saved.pth into diffusionsr/runs/ablation_v3_interim/<name>/ (training keeps
overwriting the original) and writes slurm/ablation_v3/eval_interim.tsv: the eval.tsv rows of those models, pointed
at the snapshots and at eval_results/ablation_v3_interim. Submit with

    TSV=slurm/ablation_v3/eval_interim.tsv \
    EVAL_ARGS="--frame_stride 8 --frames_per_batch 8 --save_predictions q16 --no_upload" \
    sbatch --array=0-<n-1>%20 slurm/ablation_v3/02_eval.sh

Do NOT add --partial_current_frame: ablation_adapter already returns frame t only, so slicing frame t again leaves
0 channels ("0 prediction channels" from to_current_frame, after all the sampling is done).

Every 8th test frame (~513 of 4,100, every P-V condition), K = 10, the final evals' samplers. Models below
MIN_EPOCHS and the LR-conditioned arms (started 2026-11-27) are left out. snapshot.json in each snapshot records the
epoch reached and the best checkpoint's epoch, so the notebook can show how far each model had trained.

    python scripts/make_ablation_v3_interim.py            # on TRACE, from the repo root

Later snapshots of chosen models only (2026-12-03: the retrained concat-conditioned LDMs, at ~60-75 epochs):

    python scripts/make_ablation_v3_interim.py --only abl3_ldmcat_enc_temp_std ... --min_epochs 0 --dst_tsv slurm/ablation_v3/eval_interim_ldmcat.tsv

--only also admits lrcond arms; snapshots.json is merged by name, so earlier snapshots stay listed.
"""
import argparse
import csv
import json
import os
import shutil

import torch

MIN_EPOCHS = 135
RUNS = 'diffusionsr/runs/ablation_v3'
SNAP = 'diffusionsr/runs/ablation_v3_interim'
OUT = 'eval_results/ablation_v3_interim'
SRC_TSV, DST_TSV = 'slurm/ablation_v3/eval.tsv', 'slurm/ablation_v3/eval_interim.tsv'


def lines(p):
    return [float(x) for x in open(p).read().split()] if os.path.exists(p) else []


def snapshot(name):
    src, dst = os.path.join(RUNS, name), os.path.join(SNAP, name)
    os.makedirs(dst, exist_ok=True)
    for attempt in range(3):                 # training may be rewriting bestmodel_saved.pth right now
        tmp = os.path.join(dst, 'bestmodel_saved.pth.tmp')
        shutil.copy2(os.path.join(src, 'bestmodel_saved.pth'), tmp)
        try:
            torch.load(tmp, map_location='cpu', weights_only=False)
        except Exception as e:
            print(f'  {name}: copy {attempt} unreadable ({str(e)[:80]}), retrying')
            continue
        os.replace(tmp, os.path.join(dst, 'bestmodel_saved.pth'))
        break
    else:
        raise RuntimeError(f'{name}: could not snapshot a readable bestmodel_saved.pth')
    for f in ('configuration.yml', 'information.txt'):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy2(os.path.join(src, f), dst)
    val = lines(os.path.join(src, 'validation_loss_epoch.txt'))
    # best_epoch / best_val_loss = the checkpoint actually scored (from bestmodel_saved.pth). Before 317e90f a
    # resume could reset best tracking, so it is not always the epoch of min(val): min_val_* records that one.
    b = torch.load(os.path.join(dst, 'bestmodel_saved.pth'), map_location='cpu', weights_only=False)
    ck_val = float(b[4]) if len(b) > 4 else None
    info = dict(name=name, epochs_trained=len(lines(os.path.join(src, 'loss_epoch.txt'))),
                best_epoch=int(b[2]) + 1, best_val_loss=ck_val,
                min_val_epoch=(int(min(range(len(val)), key=val.__getitem__)) + 1) if val else None,
                min_val_loss=min(val) if val else None)
    info['ckpt_val_gap_pct'] = (100 * (ck_val / info['min_val_loss'] - 1)
                                if ck_val is not None and info['min_val_loss'] else None)
    json.dump(info, open(os.path.join(dst, 'snapshot.json'), 'w'), indent=1)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='+', help='snapshot just these models (lrcond allowed)')
    ap.add_argument('--min_epochs', type=int, default=MIN_EPOCHS)
    ap.add_argument('--dst_tsv', default=DST_TSV)
    a = ap.parse_args()
    rows = list(csv.reader(open(SRC_TSV), delimiter='\t'))
    header, body = rows[0], rows[1:]
    keep, info = [], []
    if a.only:
        missing = set(a.only) - {r[0] for r in body}
        if missing:
            raise SystemExit(f'not in {SRC_TSV}: {sorted(missing)}')
    for r in body:
        name, model_dir, phase = r[0], r[2], r[12]
        if a.only:
            if name not in a.only:
                continue
        elif phase != '3' or 'lrcond' in name or model_dir == '-':
            continue
        n = len(lines(os.path.join(RUNS, name, 'loss_epoch.txt')))
        if n < a.min_epochs or not os.path.exists(os.path.join(RUNS, name, 'bestmodel_saved.pth')):
            print(f'skip {name}: {n} epochs')
            continue
        s = snapshot(name)
        info.append(s)
        r = list(r)
        r[2] = os.path.abspath(os.path.join(SNAP, name))
        r[10] = os.path.abspath(OUT)
        keep.append(r)
        print(f'{name}: {s["epochs_trained"]} epochs, best at {s["best_epoch"]}')
    with open(a.dst_tsv, 'w', newline='\n') as fh:
        fh.write('\t'.join(header) + '\n')
        fh.writelines('\t'.join(r) + '\n' for r in keep)
    sj = os.path.join(SNAP, 'snapshots.json')       # merged by name, so earlier snapshots stay listed
    merged = {d['name']: d for d in (json.load(open(sj)) if a.only and os.path.exists(sj) else [])}
    merged.update({d['name']: d for d in info})
    json.dump(list(merged.values()), open(sj, 'w'), indent=1)
    print(f'{len(keep)} interim evals -> {a.dst_tsv}')


if __name__ == '__main__':
    main()

"""Writes diffusionsr/notebooks/28_ablation_v3_interim_results.ipynb (ablation v3 interim results, Dec 3 2026).

    python scripts/make_nb28_ablation_v3_interim.py
Execute on TRACE with slurm/ablation_v3/run_nb28.sh (writes the .executed copy with all figures).
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r"""
# Ablation v3 on the new data: interim results (Dec 3 snapshot)

The DiffusionSR / Flow-Matching / LDM architecture ablation of notebook 18, redone on the **regenerated FLOW-3D data**
(Sep 2026 release, `regen_2d/x2_20to10`: 20 → 10 µm, 2×, 64 × 64 px HR window, split by condition 324 / 41 / 41) with:

- **one shared RRDB encoder per (field, normalisation)**, trained 600 epochs and frozen for every model (ablation v2
  gave each run its own encoder, which confounded the comparison);
- a **5-frame consecutive history** (t−4 … t) as input; **frame t is scored**;
- 24 arms: {DiffusionSR (DSR), Flow-Matching (FM), latent diffusion (LDM)} × {with encoder (enc), without (noenc)} ×
  {temperature (temp), temperature + liquid-label SDF (multi)} × {standardise (std), global standardise (gstd)};
- an **LDM width sweep** (latent U-Net width 16 / 48 / 96 / 192 / 256 = 0.07 – 13.1 M parameters) and **seed-1 repeats**;
- samplers: ancestral DDPM, 1,000 steps (DSR, LDM), Euler 50 steps (FM); K = 10 samples per frame; the SI metrics
  (CRPS, spread–skill, calibration, P–V maps, speed, size, GIFs).

**Section 0 has the final evaluations finished so far** (all 4,100 test frames); the rest of the notebook is the
interim snapshot.

**The interim snapshot is not the final result.** Training (600 epochs per model) was about half done, so on
2026-11-30 every model with ≥ 135 epochs had its **best checkpoint so far** frozen and scored on **every 8th test frame**
(513 of 4,100 frames, all 41 test conditions). Section 1 lists the epochs. Left out: 5 models still below 135 epochs
(`dsr_enc_temp_std` is replaced by its seed-1 twin, marked †) and the 12 LR-conditioned arms (started Nov 27).

`noenc` arms are **unconditional**: they never see the low-resolution input, so they show what the generator alone
produces, not a super-resolution baseline. The LR-conditioned arms (training) fill that gap in the final run.
""")

code(r"""
# -- Configuration ------------------------------------------------------------------------------------------------
import os, sys, json, re, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown

REPO    = Path(os.getenv('AB3_REPO', '/trace/group/forgelab/ngng/multifield/DiffusionSR_shohom'))
RESULTS = REPO / 'eval_results' / 'ablation_v3_interim'
SNAP    = REPO / 'diffusionsr' / 'runs' / 'ablation_v3_interim'
DIAG    = RESULTS / '_diagnostics' / 'ldm_diag.json'
LOAD_PREDICTIONS = not os.getenv('NB28_NO_PREDS')

# Identical to notebooks 21-26, so figures compare one to one.
VMIN_T, VMAX_T = 293, 5000
MP_THRESHOLD_K = 1900.0
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
warnings.filterwarnings('ignore', category=RuntimeWarning)
pd.set_option('display.max_rows', 200); pd.set_option('display.width', 220)
""")

code(r"""
# -- Load every interim evaluation --------------------------------------------------------------------------------
KIND = {'dsr': 'DSR', 'fm': 'FM', 'ldm': 'LDM', 'enc': 'Encoder alone'}
NAME_RE = re.compile(r'^abl3_(?P<kind>dsr|fm|ldm)_(?P<cond>enc|noenc)_(?P<field>temp|multi)_(?P<norm>std|gstd)'
                     r'(?:_w(?P<width>\d+))?(?:_s(?P<seed>\d+))?$')
ENC_RE = re.compile(r'^abl3_enc_(?P<field>temp|multi)_(?P<norm>std|gstd)$')

def parse(name):
    m = NAME_RE.match(name)
    if m:
        d = m.groupdict()
        return dict(kind=KIND[d['kind']], cond=d['cond'], field=d['field'], norm=d['norm'],
                    width=int(d['width'] or 16) if d['kind'] == 'ldm' else None, seed=int(d['seed'] or 0))
    m = ENC_RE.match(name)
    return dict(kind='Encoder alone', cond='enc', field=m['field'], norm=m['norm'], width=None, seed=0)

rows = []
for p in sorted(RESULTS.glob('*/*_results.json')):
    r = json.load(open(p))
    d = p.parent
    sub = json.load(open(d / 'depth_subpx.json')) if (d / 'depth_subpx.json').exists() else {}
    sn = SNAP / r['train_name'] / 'snapshot.json'
    sn = json.load(open(sn)) if sn.exists() else {}
    row = dict(name=r['train_name'][5:], **parse(r['train_name']),
               epochs=sn.get('epochs_trained'), best_epoch=sn.get('best_epoch'), min_val_epoch=sn.get('min_val_epoch'),
               val_gap_pct=sn.get('ckpt_val_gap_pct'),
               T_MAE=r.get('MAE_temperature', r['MAE_mean']),
               T_MAE_ens=r.get('MAE_ensemble_mean_temperature', r['MAE_ensemble_mean']),
               depth_um=sub.get('MP_MAE_subpx_mean', r['depth_mae_um']),
               area_um2=r['area_mae_um2'], CRPS_K=r.get('crps_all_K'), SSR=r.get('ssr_all'),
               cal_2s=sub.get('calibration_2sigma_subpx', r.get('calibration_2sigma')),
               s_per_sample=r.get('sec_per_sample'), nfe=r.get('nfe_per_sample'),
               Mparams=(r.get('params_generator') or 0) / 1e6, N=r['N'], K=r['K'],
               rank_hist=r.get('rank_hist_all'), eval_dir=str(d), plot_frame=r.get('plot_frame_idx'))
    rows.append(row)
df = pd.DataFrame(rows).set_index('name')
if 'Encoder alone' in set(df.kind):
    # deterministic: one sample, no spread
    df.loc[df.kind == 'Encoder alone', ['SSR', 'cal_2s']] = np.nan
print(f'{len(df)} evaluations, {df.N.iloc[0]} frames each (every 8th test frame), K = {df.K.max()}')
print('Encoder-alone rows:', int((df.kind == 'Encoder alone').sum()), '(the other evals use the same frames)')
""")

md(r"""
## 0 - Final evaluations finished so far (all 4,100 test frames)

The final evaluations score each finished model's best checkpoint on **every** test frame (4,100, all 41
conditions, K = 10), with the same samplers and metrics. They run as trainings finish, so this list grows; the
models below finished 600 epochs or were stopped early once their validation loss had plateaued (FM enc arms).
`interim` columns are the same model's Section 2 numbers on every 8th frame, at its Nov 30 checkpoint; `Δ %` is
final against interim. Temperature metrics only (`T_MAE_ens` is the temperature channel for multi models too).
""")

code(r"""
FINAL = REPO / 'eval_results' / 'ablation_v3'
RUNS = REPO / 'diffusionsr' / 'runs' / 'ablation_v3'
fin = []
for p in sorted(FINAL.glob('*/*_results.json')):
    r = json.load(open(p))
    d = p.parent
    sub = json.load(open(d / 'depth_subpx.json')) if (d / 'depth_subpx.json').exists() else {}
    le = RUNS / r['train_name'] / 'loss_epoch.txt'
    fin.append(dict(name=r['train_name'][5:], **parse(r['train_name']),
                    epochs=len(open(le).read().split()) if le.exists() else np.nan,
                    T_MAE_ens=r.get('MAE_ensemble_mean_temperature', r['MAE_ensemble_mean']),
                    depth_um=sub.get('MP_MAE_subpx_mean', r['depth_mae_um']), CRPS_K=r.get('crps_all_K'),
                    SSR=r.get('ssr_all'), cal_2s=sub.get('calibration_2sigma_subpx', r.get('calibration_2sigma')),
                    s_per_sample=r.get('sec_per_sample'), N=r['N']))
if fin:
    dff = pd.DataFrame(fin).set_index('name')
    dff.loc[dff.kind == 'Encoder alone', ['SSR', 'cal_2s']] = np.nan
    for m in ('T_MAE_ens', 'depth_um', 'CRPS_K'):
        dff[f'{m} interim'] = df[m].reindex(dff.index)
        dff[f'{m} Δ %'] = 100 * (dff[m] / dff[f'{m} interim'] - 1)
    order = {'Encoder alone': 0, 'DSR': 1, 'FM': 2, 'LDM': 3}
    dff = dff.sort_values(['cond', 'kind', 'field', 'norm', 'seed'],
                          key=lambda c: c.map(order) if c.name == 'kind' else c)
    cols = ['epochs', 'T_MAE_ens', 'T_MAE_ens interim', 'T_MAE_ens Δ %', 'depth_um', 'depth_um interim',
            'CRPS_K', 'CRPS_K interim', 'SSR', 'cal_2s', 's_per_sample']
    display(dff[cols].style.format({c: ('{:+.1f}' if 'Δ' in c else '{:.3g}') for c in cols}, na_rep='–')
            .format({'epochs': '{:.0f}', 's_per_sample': '{:.3f}'}, na_rep='–')
            .background_gradient(subset=['T_MAE_ens', 'depth_um', 'CRPS_K'], cmap='RdYlGn_r'))
    both = dff['T_MAE_ens Δ %'].dropna()
    print(f'{len(dff)} final evaluations ({dff.N.iloc[0]} frames each); final vs interim T_MAE_ens: '
          f'median {both.median():+.1f} %, range {both.min():+.1f} to {both.max():+.1f} %')
    pending = [n for n in df.index if n not in dff.index and (pd.isna(df.loc[n, 'width']) or df.loc[n, 'width'] == 16)]
    print('no final evaluation yet (training, queued, or cancelled LDM enc arms):', ', '.join(pending))
else:
    print('no final evaluations yet in', FINAL)
""")

md(r"""
## 1 - Which checkpoint was scored

Epochs trained when the snapshot was taken (target 600) and the epoch of the weights scored (`best_epoch`).
Models are at different stages, so small differences between them are not conclusive.

**Checkpoint caveat (found 2026-12-02, fixed in 317e90f).** An old image-logging helper rewrote `ckpt.pth` without
the best validation loss, so a job preempted at the wrong moment resumed with best-tracking reset and the next epoch
replaced `bestmodel_saved.pth`. For some models the weights scored are therefore not the lowest-validation epoch
(`min_val_epoch`); `val_gap_pct` is how much higher their validation loss is. Most gaps are within the epoch-to-epoch
noise of the validation loss (about ±8 %); gaps above 8 % are in red.
""")

code(r"""
ck = df[df.kind != 'Encoder alone'][['kind', 'cond', 'field', 'norm', 'width', 'seed', 'epochs', 'best_epoch',
                                     'min_val_epoch', 'val_gap_pct']]
display(ck.sort_values(['kind', 'cond', 'field', 'norm', 'width', 'seed']).style.format(
    {'width': lambda v: '' if pd.isna(v) else f'{v:.0f}', 'epochs': '{:.0f}', 'best_epoch': '{:.0f}',
     'min_val_epoch': '{:.0f}', 'val_gap_pct': '{:+.1f}'}, na_rep='')
    .background_gradient(subset=['epochs'], cmap='Greens', vmin=100, vmax=600)
    .map(lambda v: 'color: #c0392b; font-weight: bold' if pd.notna(v) and v > 8 else '', subset=['val_gap_pct']))
print(f"median epochs {ck.epochs.median():.0f}; range {ck.epochs.min():.0f}-{ck.epochs.max():.0f} of 600")
""")

md(r"""
## 2 - Headline table

Temperature metrics on the current frame. `T_MAE` = mean over the K samples of the per-sample MAE (K);
`T_MAE_ens` = MAE of the ensemble mean; `depth_um` = melt-pool depth error (sub-pixel, 1900 K isotherm, µm);
`area_um2` = melt-pool area error; `CRPS_K` per pixel; `SSR` = spread / skill (1 is ideal, < 1 over-confident);
`cal_2s` = fraction of melt frames whose true depth lies inside the ensemble's ±2σ (0.95 ideal). LDM rows here are
the width-16 default; the width sweep is in section 5. † = seed-1 model standing in for a seed-0 model still in training.
""")

code(r"""
COLS = ['epochs', 'T_MAE', 'T_MAE_ens', 'depth_um', 'area_um2', 'CRPS_K', 'SSR', 'cal_2s', 's_per_sample', 'Mparams']
main = df[(df.width.isna() | (df.width == 16))].copy()
# the seed-0 arm, or its seed-1 twin when the seed-0 model is not in the snapshot (dsr_enc_temp_std)
main['arm'] = main.kind + ' ' + main.cond + ' ' + main.field + ' ' + main.norm
pick = main.sort_values('seed').groupby('arm', sort=False).head(1).copy()
pick.index = [n + (' †' if s else '') for n, s in zip(pick.index, pick.seed)]
order = {'Encoder alone': 0, 'DSR': 1, 'FM': 2, 'LDM': 3}
pick = pick.sort_values(['cond', 'kind', 'field', 'norm'], key=lambda c: c.map(order) if c.name == 'kind' else c)
FMT = {'epochs': '{:.0f}', 'T_MAE': '{:.1f}', 'T_MAE_ens': '{:.1f}', 'depth_um': '{:.1f}', 'area_um2': '{:.0f}',
       'CRPS_K': '{:.1f}', 'SSR': '{:.2f}', 'cal_2s': '{:.2f}', 's_per_sample': '{:.3f}', 'Mparams': '{:.2f}'}
display(pick[COLS].style.format(FMT, na_rep='–')
        .background_gradient(subset=['T_MAE_ens', 'depth_um', 'CRPS_K'], cmap='RdYlGn_r'))
""")

md(r"""
## 3 - The four factors at a glance

Log scale: the unconditional (`noenc`) models are 4–6× worse than the encoder-conditioned ones, so both fit on one
axis. Bars = seed 0 (or †), black dots = seed-1 repeats. The grey band is the encoder alone (min–max over the four
field/norm encoders).
""")

code(r"""
GROUPS = [('DSR', 'enc'), ('FM', 'enc'), ('LDM', 'enc'), ('DSR', 'noenc'), ('FM', 'noenc'), ('LDM', 'noenc')]
VARIANTS = [('temp', 'std'), ('temp', 'gstd'), ('multi', 'std'), ('multi', 'gstd')]
VCOL = ['#1f77b4', '#9ecae1', '#d62728', '#ff9896']
base = main[main.seed == 0]
seed1 = main[main.seed == 1]
enc_alone = df[df.kind == 'Encoder alone']
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
for ax, (m, lab) in zip(axes, [('T_MAE_ens', 'ensemble-mean temperature MAE (K)'),
                               ('depth_um', 'melt-pool depth error (µm)'), ('CRPS_K', 'CRPS per pixel (K)')]):
    for gi, (k, c) in enumerate(GROUPS):
        for vi, (f, n) in enumerate(VARIANTS):
            x = gi + (vi - 1.5) * 0.2
            sel = base[(base.kind == k) & (base.cond == c) & (base.field == f) & (base.norm == n)]
            if not len(sel):        # seed-0 still training: draw its seed-1 twin hatched
                sel = seed1[(seed1.kind == k) & (seed1.cond == c) & (seed1.field == f) & (seed1.norm == n)]
                hatch = '//'
            else:
                hatch = None
            if len(sel):
                ax.bar(x, sel[m].iloc[0], 0.19, color=VCOL[vi], hatch=hatch, edgecolor='k', lw=0.3,
                       label=f'{f} {n}' if gi == 0 else None)
            s1 = seed1[(seed1.kind == k) & (seed1.cond == c) & (seed1.field == f) & (seed1.norm == n)]
            if len(s1) and hatch is None:
                ax.plot(x, s1[m].iloc[0], 'ko', ms=4, label='seed 1' if (gi, vi) == (0, 0) else None)
    if len(enc_alone) and enc_alone[m].notna().any():
        ax.axhspan(enc_alone[m].min(), enc_alone[m].max(), color='0.6', alpha=0.4, label='encoder alone')
    ax.set_xticks(range(len(GROUPS))); ax.set_xticklabels([f'{k}\n{c}' for k, c in GROUPS])
    ax.set_yscale('log'); ax.set_ylabel(lab); ax.grid(alpha=0.3, axis='y')
axes[0].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()
""")

md(r"""
## 4 - Seed spread against the field and normalisation effects

Seed noise first: the same arm trained twice (seed 0 vs 1, same shared encoder and data) at the snapshot. Then the
field (multi − temp) and normalisation (gstd − std) differences for the encoder-conditioned DSR and FM arms, seed 0
(† twin where needed). An effect smaller than the seed difference is not evidence of anything.
""")

code(r"""
pairs = []
for n1 in df[df.seed == 1].index:
    n0 = n1[:-3]
    if n0 in df.index:
        a, b = df.loc[n0], df.loc[n1]
        pairs.append(dict(arm=n0, epochs=f'{a.epochs:.0f} / {b.epochs:.0f}',
                          **{f'{m} s0': a[m] for m in ('T_MAE_ens', 'depth_um')},
                          **{f'{m} s1': b[m] for m in ('T_MAE_ens', 'depth_um')},
                          dT=abs(a.T_MAE_ens - b.T_MAE_ens), d_depth=abs(a.depth_um - b.depth_um)))
pairs = pd.DataFrame(pairs).set_index('arm')
display(pairs.style.format('{:.2f}', subset=pairs.columns[1:]))
print('median |seed difference|: T_MAE_ens %.2f K, depth %.2f um' % (pairs.dT.median(), pairs.d_depth.median()))

eff = []
for k in ('DSR', 'FM'):
    p = pick[(pick.kind == k) & (pick.cond == 'enc')].set_index(['field', 'norm'])
    for m in ('T_MAE_ens', 'depth_um'):
        eff.append(dict(model=k, metric=m,
                        **{'multi - temp (std)': p.loc[('multi', 'std'), m] - p.loc[('temp', 'std'), m],
                           'multi - temp (gstd)': p.loc[('multi', 'gstd'), m] - p.loc[('temp', 'gstd'), m],
                           'gstd - std (temp)': p.loc[('temp', 'gstd'), m] - p.loc[('temp', 'std'), m],
                           'gstd - std (multi)': p.loc[('multi', 'gstd'), m] - p.loc[('multi', 'std'), m]}))
display(pd.DataFrame(eff).set_index(['model', 'metric']).style.format('{:+.2f}')
        .background_gradient(cmap='RdBu_r', vmin=-5, vmax=5))
""")

md(r"""
## 5 - LDM: why it fails, and why width does not help

The width sweep (seed 0 and 1) against DSR, FM and the encoder alone, all temperature / std / with encoder:
""")

code(r"""
sw = df[(df.kind == 'LDM') & (df.cond == 'enc') & (df.field == 'temp') & (df.norm == 'std')].sort_values('Mparams')
ref = {'DSR enc (†)': df.loc['dsr_enc_temp_std_s1'] if 'dsr_enc_temp_std_s1' in df.index else None,
       'FM enc': df.loc['fm_enc_temp_std'] if 'fm_enc_temp_std' in df.index else None,
       'encoder alone': df.loc['enc_temp_std'] if 'enc_temp_std' in df.index else None,
       'LDM unconditional': df.loc['ldm_noenc_temp_std'] if 'ldm_noenc_temp_std' in df.index else None}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
for ax, (m, lab) in zip(axes, [('T_MAE_ens', 'ensemble-mean temperature MAE (K)'), ('depth_um', 'depth error (µm)')]):
    for s, mk in ((0, 'o-'), (1, 's--')):
        q = sw[sw.seed == s]
        ax.plot(q.Mparams, q[m], mk, color='#8c564b', label=f'LDM enc, seed {s}')
        for _, r in q.iterrows():
            ax.annotate(f'w{r.width:.0f}\n{r.epochs:.0f} ep', (r.Mparams, r[m]), fontsize=6,
                        textcoords='offset points', xytext=(4, 4))
    for (lab2, r), col in zip(ref.items(), ['#d62728', '#1f77b4', '0.4', '#bcbd22']):
        if r is not None:
            ax.axhline(r[m], color=col, ls=':', label=lab2)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('latent U-Net parameters (M)'); ax.set_ylabel(lab)
    ax.grid(alpha=0.3, which='both')
axes[0].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(sw[['width', 'seed', 'epochs', 'Mparams', 'T_MAE_ens', 'depth_um', 'CRPS_K', 'SSR', 's_per_sample']]
        .style.format('{:.3g}'))
""")

md(r"""
**Every conditioned LDM, at every width, is worse than the unconditional LDM**, which never sees the input. A
diagnostic (`scripts/diag_ablation_v3_ldm.py`, 129 test frames) separates the pieces:

- **The VAE is fine.** Encoding and decoding the true HR costs 6 K MAE. Decoding the conditioning latent
  z_e = VAE(encoder(LR)) gives 24 K, the same as the encoder alone, and z_e is within 2 % (relative MSE) of the true
  latent. So the information the LDM needs is in its conditioning.
- **The latent U-Net gains nothing from z_e where it matters.** Below, one denoising step from a noised true latent:
  the error of the predicted clean field, decoded to K (dotted grey line: z_e alone, 24 K). At high noise
  (t ≥ 800), where the conditioning should carry the answer, the conditioned networks are no better than the
  unconditional one (146–264 K against 129 K at t = 800); in latent units they are 5–10× worse. At low noise they are
  no better either. Replacing z_e by zeros or by another frame's z_e makes things much worse, so the network does read
  z_e, it just cannot use it. Sampling starts at t = 1000, so the large-scale structure is built from noise without
  the conditioning, and it never recovers: hence the blobs in section 9.
- **Most likely cause: a 4-channel input bottleneck.** The latent U-Net is built with `init_dim = 4` (the latent
  channels), and implicit conditioning *adds* z_e to the first convolution's output, so the whole network only ever
  sees `mish(conv(z_t)) + z_e`: a 4-channel sum from which z_t and z_e cannot be separated. Widening the U-Net after
  this point cannot recover the lost information, which fits 0.07 M and 13 M parameters failing alike. (DiffusionSR
  adds 64-channel encoder features to a 64-channel first layer.)
- **Fix (needs retraining, not yet tested):** a wide first layer (`init_dim` = U-Net width) with a learned
  projection of z_e, or concatenating [z_t, z_e] before the first convolution. The four LR-conditioned LDM arms in
  training have the same flaw.
""")

code(r"""
if DIAG.exists():
    dg = json.load(open(DIAG))
    tab = pd.DataFrame({n.replace('abl3_', ''): {'latent std': o['z_std'], 'VAE recon MAE (K)': o['vae_recon_MAE_K'],
                        'decode(z_e) MAE (K)': o.get('vae_decode_ze_MAE_K'), 'encoder alone MAE (K)': o.get('encoder_alone_MAE_K'),
                        'z_e vs z rel. MSE': o.get('ze_vs_z_rel_mse')} for n, o in dg.items()}).T
    display(tab.style.format('{:.3g}', na_rep='–'))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    styles = {'true': '-', 'zero': ':', 'other_frame': '--'}
    for (n, o), col in zip(dg.items(), plt.cm.tab10.colors):
        ts = sorted(o['one_step'], key=int)
        for c, ls in styles.items():
            if c in o['one_step'][ts[0]]:
                y = [o['one_step'][t][c]['x0_MAE_K'] for t in ts]
                ax.plot([int(t) for t in ts], y, ls, color=col, marker='o', ms=3,
                        label=f"{n.replace('abl3_', '')}" + ('' if c == 'true' else f' ({c} z_e)'))
    ze = [o['vae_decode_ze_MAE_K'] for o in dg.values() if o.get('vae_decode_ze_MAE_K')]
    if ze:
        ax.axhline(ze[0], color='0.5', ls=':', lw=1.5, label='decode(z_e): the conditioning alone')
    ax.set_yscale('log'); ax.set_xlabel('diffusion step t (1000 = pure noise)'); ax.set_ylabel('one-step x̂₀ MAE (K)')
    ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=6, ncol=2)
    ax.set_title('One denoising step from a noised true latent', fontsize=10)
    plt.tight_layout(); plt.show()
else:
    print('no LDM diagnostic at', DIAG)
""")

md(r"""
## 6 - Accuracy against sampling cost

Seconds per sample on one A40 (8 frames × K = 10, mean of 3 repeats) against ensemble-mean MAE; marker size ∝
generator parameters. FM uses 50 network evaluations, DSR and LDM 1,000.
""")

code(r"""
CK = {'DSR': '#d62728', 'FM': '#1f77b4', 'LDM': '#8c564b', 'Encoder alone': '0.3'}
fig, ax = plt.subplots(figsize=(8, 5))
for _, r in df.iterrows():
    if pd.isna(r.s_per_sample):
        continue
    ax.scatter(r.s_per_sample, r.T_MAE_ens, s=20 + 12 * r.Mparams, color=CK[r.kind],
               marker='o' if r.cond == 'enc' else 'x', alpha=0.8)
for k, c in CK.items():
    ax.scatter([], [], color=c, label=k)
ax.scatter([], [], marker='x', color='k', label='noenc (unconditional)')
ax.set_xscale('log'); ax.set_yscale('log'); ax.grid(alpha=0.3, which='both')
ax.set_xlabel('seconds per sample (A40)'); ax.set_ylabel('ensemble-mean temperature MAE (K)'); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")

md(r"""
## 7 - Uncertainty: spread–skill and rank histograms

SSR < 1 means the K samples spread less than their error (over-confident). Rank histograms of the true value among
the K = 10 samples, per pixel, all pixels: flat is ideal, U-shaped is over-confident. Encoder-conditioned arms only.
""")

code(r"""
enc_arms = pick[(pick.cond == 'enc') & (pick.kind != 'Encoder alone')]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2), gridspec_kw={'width_ratios': [1.3, 1]})
x = np.arange(len(enc_arms))
axes[0].bar(x - 0.2, enc_arms.SSR, 0.4, label='SSR (all pixels)', color='#2ca02c')
axes[0].bar(x + 0.2, enc_arms.cal_2s, 0.4, label='depth within ±2σ', color='#9467bd')
axes[0].axhline(1, color='#2ca02c', ls=':'); axes[0].axhline(0.95, color='#9467bd', ls=':')
axes[0].set_xticks(x); axes[0].set_xticklabels(enc_arms.index, rotation=60, ha='right', fontsize=7)
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, axis='y')
for n, r in enc_arms[enc_arms.field == 'temp'].iterrows():
    h = np.asarray(r.rank_hist, float)
    if h.size:
        axes[1].plot(np.arange(h.size), h / h.sum() * h.size, marker='o', ms=3, color=CK[r.kind],
                     ls='-' if r.norm == 'std' else '--', label=n)
axes[1].axhline(1, color='k', lw=0.8); axes[1].set_xlabel('rank of truth among K = 10 samples')
axes[1].set_ylabel('relative frequency (1 = flat)'); axes[1].legend(fontsize=6); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()
""")

md(r"""
## 8 - Per process condition (P, V)

Each test condition's ensemble-mean MAE and depth error (`pv_metrics.json`); marker size ∝ the true melt-pool depth.
Rows: the best DSR and best FM (with encoder, by ensemble-mean MAE) and the encoder alone.
""")

code(r"""
def pv(name):
    p = Path(df.loc[name, 'eval_dir']) / 'pv_metrics.json'
    return pd.DataFrame(json.load(open(p))['per_condition']) if p.exists() else None

cand = []
for k in ('DSR', 'FM'):
    q = df[(df.kind == k) & (df.cond == 'enc') & (df.width.isna())]
    if len(q):
        cand.append(q.T_MAE_ens.idxmin())
cand += [n for n in ('enc_temp_std',) if n in df.index]
tabs = {n: pv(n) for n in cand}
tabs = {n: t for n, t in tabs.items() if t is not None}
if tabs:
    vmax = max(float(t.ens_mae_K.quantile(0.95)) for t in tabs.values())
    dmax = max(float(t.mp_mae_subpx_um.quantile(0.95)) for t in tabs.values())
    fig, axes = plt.subplots(len(tabs), 2, figsize=(11, 3.6 * len(tabs)), squeeze=False)
    for i, (n, t) in enumerate(tabs.items()):
        size = 15 + 150 * t.true_mp_depth_um / max(t.true_mp_depth_um.max(), 1)
        for j, (m, cmap, hi, lab) in enumerate([('ens_mae_K', 'magma_r', vmax, 'ensemble MAE (K)'),
                                                 ('mp_mae_subpx_um', 'magma_r', dmax, 'depth error (µm)')]):
            ax = axes[i, j]
            sc = ax.scatter(t.V, t.P, c=t[m], s=size, cmap=cmap, vmin=0, vmax=hi, edgecolors='k', linewidths=0.3)
            plt.colorbar(sc, ax=ax, label=lab)
            ax.set_xlabel('scan speed V (mm/s)'); ax.set_ylabel('power P (W)'); ax.grid(alpha=0.3)
            ax.set_title(f'{n}: mean {t[m].mean():.3g} over {len(t)} conditions', fontsize=9)
    plt.tight_layout(); plt.show()
""")

md(r"""
## 9 - Samples on the largest melt pool

Fixed 293–5000 K scale; the error and spread scales are shared by every row (99th percentile). The frame is the
test frame (of the 513 scored) with the largest true melt pool. Rows: the encoder alone, the best-trained DSR and FM
with encoder, the widest LDM with encoder, and the unconditional DSR for contrast.
""")

code(r"""
from diffusionsr.analysis.eval_extras import load_predictions
SHOW = [n for n in ('enc_temp_std', 'dsr_enc_temp_std_s1', 'fm_enc_temp_std', 'ldm_enc_temp_std_w256',
                    'ldm_enc_temp_std', 'dsr_noenc_temp_std') if n in df.index]
FR = {}
if LOAD_PREDICTIONS:
    for n in SHOW:
        p = Path(df.loc[n, 'eval_dir']) / 'predictions.npz'
        if p.exists():
            z = load_predictions(str(p))
            FR[n] = z
if FR:
    g_all = next(iter(FR.values()))['gt'][:, 0]
    f = int(np.argmax((g_all > MP_THRESHOLD_K).sum(axis=(1, 2))))
    g = g_all[f]
    P = {n: FR[n]['pred'][f, :, 0] for n in FR}
    em = float(np.percentile(np.stack([np.abs(P[n].mean(0) - g) for n in P]), 99)) or 1.0
    sm = float(np.percentile(np.stack([P[n].std(0) for n in P]), 99)) or 1.0
    ncol = 7
    fig, axes = plt.subplots(len(P), ncol, figsize=(2.2 * ncol, 2.3 * len(P)), squeeze=False)
    titles = ['ground truth', 'sample 1', 'sample 2', 'sample 3', 'ensemble mean', f'|mean − GT| 0–{em:.0f} K',
              f'ensemble std 0–{sm:.0f} K']
    for i, (n, p) in enumerate(P.items()):
        m = p.mean(0)
        panels = [(g, 'jet', VMIN_T, VMAX_T)] + [(p[k], 'jet', VMIN_T, VMAX_T) if k < len(p) else None for k in range(3)]
        panels += [(m, 'jet', VMIN_T, VMAX_T), (np.abs(m - g), 'magma', 0, em), (p.std(0), 'hot', 0, sm)]
        for c, pan in enumerate(panels):
            ax = axes[i, c]; ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[c], fontsize=8)
            if pan is None:
                ax.axis('off'); continue
            ax.imshow(pan[0].T, origin='lower', cmap=pan[1], vmin=pan[2], vmax=pan[3])
        axes[i, 0].set_ylabel(n, fontsize=7)
    fig.suptitle(f'temperature (K), scored frame {f} (largest true melt pool)', fontsize=10)
    plt.tight_layout(); plt.show()
""")

md(r"""
## 10 - Over simulation time

`simtime.gif` from each eval: one test condition through time (ground truth, a sample, ensemble mean, error).
""")

code(r"""
for n in [n for n in ('dsr_enc_temp_std_s1', 'fm_enc_temp_std', 'ldm_enc_temp_std_w256') if n in df.index]:
    p = Path(df.loc[n, 'eval_dir']) / 'simtime.gif'
    if p.exists():
        display(Markdown(f'**{n}**'))
        display(Image(filename=str(p)))
""")

md(r"""
## 11 - What the interim results say

These read the numbers above; check them against the executed tables.

1. **Conditioning on the encoder is what makes super-resolution work.** With the shared encoder, DSR and FM reach
   25–31 K ensemble-mean MAE and 5.7–6.3 µm depth error; the unconditional (`noenc`) models are at 117–171 K and
   100–123 µm, because they never see the input. The LR-conditioned arms (training) will show how much the raw
   low-resolution input gives without an encoder.
2. **FM matches or beats DSR at 1/20 of the cost.** FM with encoder: 25.1–25.3 K, 5.7–5.9 µm, CRPS 19–21 K, for all
   four field/norm variants; DSR: 25.8–30.9 K, 5.8–6.3 µm, CRPS 18–23 K. FM samples in 50 steps (0.05 s per sample),
   DSR in 1,000 (1.0 s).
3. **Field and normalisation barely matter for FM** (differences ≤ 0.2 K, section 4). For DSR, multi is 2–5 K worse
   than temp, but DSR's seed-to-seed differences reach 4 K at this stage, so that is not conclusive yet.
4. **The LDM fails at every width, worse than unconditional** (section 5). The VAE and the conditioning latent are
   fine; the latent U-Net does not use its conditioning, most likely because of a 4-channel input bottleneck. This is
   a design flaw to fix, so the LDM numbers here should not be read as "latent diffusion does not work".
5. **The encoder alone is a strong baseline.** On ensemble-mean MAE it matches FM (24.1–25.3 K), as in ablation v2.
   The generative models add a better depth error (FM 5.7–5.9 µm against 6.2–6.7), a better probabilistic score (CRPS
   19–21 K against the encoder's 24–25 K), samples with sharp keyhole walls where the encoder is smooth (section 9),
   and an uncertainty estimate.
6. **The ensembles are over-confident.** SSR 0.46–0.75 and depth ±2σ coverage 0.55–0.73 (ideal 1 and 0.95).
7. **The final evaluations confirm the interim numbers** (Section 0): on all 4,100 test frames the conditioned
   models' ensemble-mean MAE is 3–5 % higher than on the every-8th-frame subset (the encoders as well, so it is the
   frame subset, not the later checkpoints), and the ranking is unchanged. The unconditional LDM temp/gstd moved
   most (−16 %).

**Caveats.** Interim checkpoints at 135–600 of 600 epochs (section 1); for some models the weights scored are not the
lowest-validation epoch (resume bug, fixed in 317e90f; worst: FM enc temp/gstd seed 1, +27 % validation loss, and
FM enc temp/gstd, +9 %); every 8th test frame; one seed for most arms;
temperature metrics only (multi models also predict the liquid-label SDF); physics metrics assume 10 µm per HR pixel.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                                                 'language': 'python'}})
nbf.write(nb, 'diffusionsr/notebooks/28_ablation_v3_interim_results.ipynb')
print('wrote diffusionsr/notebooks/28_ablation_v3_interim_results.ipynb with', len(cells), 'cells')

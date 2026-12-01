"""
Ablation v3 LDM diagnostic (2026-12-01): why do the encoder-conditioned LDMs score worse than the unconditional ones?

For each LDM given (rows of an eval TSV), on every `--stride`-th test frame:
  1. latent statistics: std of mu(HR) and of the conditioning z_e = mu(VAE(encoder(LR)));
  2. VAE ceilings in K on the current frame: decode(mu(HR)) vs HR, decode(z_e) vs HR (the LDM's conditioning, decoded),
     and the encoder alone vs HR;
  3. one-step denoising: at t in T_LIST, z_t = q(z | t); x0_hat from the U-Net's eps; relative latent error
     |x0_hat - z|^2 / |z|^2 with (a) the true z_e, (b) z_e = 0, (c) z_e of a different frame. If (a) ~ (b) ~ (c), the
     network ignores its conditioning;
  4. the training objective (huber on eps) at uniform t, to compare with the logged loss.

    python scripts/diag_ablation_v3_ldm.py slurm/ablation_v3/eval_interim.tsv abl3_ldm_enc_temp_std_w256 ... [--stride 32]
"""
import argparse
import csv
import json
import types

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from diffusionsr.analysis.ablation_adapter import build_ablation_model

T_LIST = (10, 50, 200, 500, 800, 990)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tsv')
    ap.add_argument('names', nargs='+')
    ap.add_argument('--stride', type=int, default=32)
    ap.add_argument('--out', default='ldm_diag.json')
    a = ap.parse_args()
    rows = {r['name']: r for r in csv.DictReader(open(a.tsv), delimiter='\t')}
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    report = {}
    for name in a.names:
        r = rows[name]
        cfg = yaml.safe_load(open(r['config']))
        args = types.SimpleNamespace(model_dir=r['model_dir'], enc_dir=None if r['enc_dir'] == '-' else r['enc_dir'],
                                     data_root=r['data_root'], weights='raw')
        ad, ds, fields = build_ablation_model(args, cfg, dev)
        m = ad.m
        g = torch.Generator(device=dev).manual_seed(0)
        idx = list(range(0, len(ds), a.stride))
        items = [ds.ds[i] for i in idx]                              # full-channel items
        hr = torch.stack([torch.as_tensor(it[1]) for it in items]).float().to(dev)
        lr = torch.stack([torch.as_tensor(it[2]) for it in items]).float().to(dev)
        ulr = torch.stack([torch.as_tensor(it[3]) for it in items]).float().to(dev)
        n_ch = len(fields)
        out = dict(n_frames=len(idx), hr_shape=list(hr.shape))
        with torch.no_grad():
            z = m.prepare_batch(hr)
            ze = ad.compute_x_e(lr, ulr)
            out['z_std'] = float(z.std()); out['z_mean'] = float(z.mean()); out['z_absmax'] = float(z.abs().max())
            out['z_channel_std'] = [float(s) for s in z.std(dim=(0, 2, 3))]
            if ze is not None:
                out['ze_std'] = float(ze.std())
                out['ze_vs_z_rel_mse'] = float(((ze - z) ** 2).mean() / (z ** 2).mean())

            def k_mae(pix):                                           # current-frame temperature MAE in K
                p = ds.ds.unscale_data(pix, input_type='hr', maintain_torch=True)[:, -n_ch:][:, 0]
                t = ds.ds.unscale_data(hr, input_type='hr', maintain_torch=True)[:, -n_ch:][:, 0]
                return float((p - t).abs().mean())
            out['vae_recon_MAE_K'] = k_mae(m.vae.decode(z))
            if ze is not None:
                out['vae_decode_ze_MAE_K'] = k_mae(m.vae.decode(ze))
            if m.encoding:
                out['encoder_alone_MAE_K'] = k_mae(m.encode_lr(lr, output=True))

            ab = torch.as_tensor(m.sqrt_alphas_cumprod).to(dev).float() ** 2
            perm = torch.roll(torch.arange(len(idx)), len(idx) // 2)
            conds = {'true': ze}
            if ze is not None:
                conds.update(zero=torch.zeros_like(ze), other_frame=ze[perm])
            one_step = {}
            for t in T_LIST:
                noise = torch.randn(z.shape, device=dev, generator=g)
                s, s1 = ab[t].sqrt(), (1 - ab[t]).sqrt()
                zt = s * z + s1 * noise
                tt = torch.full((len(idx),), t, device=dev, dtype=torch.long)
                row = {}
                for k, c in conds.items():
                    e = m.model(zt, tt, c)
                    x0 = (zt - s1 * e) / s
                    row[k] = dict(x0_rel_mse=float(((x0 - z) ** 2).mean() / (z ** 2).mean()),
                                  eps_huber=float(F.smooth_l1_loss(e, noise)),
                                  x0_MAE_K=k_mae(m.vae.decode(x0)))
                one_step[t] = row
            out['one_step'] = one_step
            # the training objective at uniform t
            tt = torch.randint(0, m.timesteps, (len(idx),), device=dev, generator=g)
            noise = torch.randn(z.shape, device=dev, generator=g)
            zt = ab[tt].sqrt()[:, None, None, None] * z + (1 - ab[tt]).sqrt()[:, None, None, None] * noise
            out['train_obj_huber'] = float(F.smooth_l1_loss(m.model(zt, tt, ze), noise))
        report[name] = out
        print(name, json.dumps(out, indent=1), flush=True)
        del ad, m
        torch.cuda.empty_cache()
    json.dump(report, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()

import argparse
import datetime
import os
import shutil

import torch
import yaml
from diffusionsr.datasets.dataset import SimulationXZDataset
from torch.utils.data import DataLoader

from diffusionsr.runners.train_diffusion import DiffusionModel
from diffusionsr.runners.train_mobilenet import train_mobilenet
from diffusionsr.runners.train_rrdn_encoder import pretrain_encoder
from diffusionsr.utils import (dict2namespace, config_to_field_names,
                               make_run_name, restore_checkpoint_from_wandb as _restore_ckpt)
import wandb

def parse_args_and_config():
    parser = argparse.ArgumentParser(description=globals()["__doc__"])
    parser.add_argument('--config', type=str, default='implicit_diffusion.yml',
                        help="Path to the config file (relative to configs/)")
    parser.add_argument('--gpu', type=str, default="7",
                        help='Index of GPU to use')
    parser.add_argument('--modeltype', type=str, default='mobilenet',
                        help="SR model to run. Options: diffusion | flow_matching | uncond_diffusion | ldm | vae | encoder | mobilenet | coupled")
    parser.add_argument('--restart_dir', type=str, default='',
                        help="Legacy: diffusion restart dir (use --force_run_dir instead)")
    # Stable-path args for preemption-safe SLURM restart
    parser.add_argument('--force_enc_dir', type=str, default='',
                        help="Fixed encoder results dir (overrides datetime-based naming). "
                             "If bestmodel_saved.pth exists here, encoder training is skipped.")
    parser.add_argument('--force_run_dir', type=str, default='',
                        help="Fixed diffusion results dir (overrides datetime-based naming). "
                             "If ckpt.pth exists here, training is automatically resumed.")
    parser.add_argument('--wandb_run_name', type=str, default='',
                        help="Override auto-generated W&B run name (D_Mon_YYYY_<model>_<downscale>)")
    # Lets one config run on several clusters. Without it, root_folder is read from the YAML, which
    # pins every config to the machine it was written on.
    parser.add_argument('--data_root', type=str, default='',
                        help="override the config's root_folder (for running the same config on a "
                             "different cluster)")
    parser.add_argument('--resume_from_wandb', type=str, default='',
                        help="W&B run name to restore 'latest' checkpoint artifact from "
                             "(used when local ckpt.pth is absent after SLURM preemption)")
    # SI-schedules study: one deterministic W&B run and ONE single-version checkpoint artifact per config.
    parser.add_argument('--ckpt_artifact', type=str, default='',
                        help="W&B artifact holding this config's only checkpoint version; restored when "
                             "--force_run_dir has no ckpt.pth, and overwritten on every sync "
                             "(si_process: scheduled only)")
    parser.add_argument('--wandb_run_id', type=str, default='',
                        help="Deterministic W&B run id, resumed with resume='allow' (si_process: scheduled)")
    parser.add_argument('--epochs', type=int, default=None,
                        help="Override the epochs value in the config (useful for pilot runs)")
    args = parser.parse_args()

    # Support absolute paths, cwd-relative paths (e.g. configs/multifield/...),
    # and legacy bare filenames (looked up under configs/)
    _cfg = args.config
    if os.path.isabs(_cfg) or os.path.exists(_cfg):
        config_path = _cfg
    else:
        config_path = os.path.join("configs", _cfg)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    new_config = dict2namespace(config)
    return args, new_config, config_path

args, new_config, config_path = parse_args_and_config()
# Copy first: vars(args) IS args.__dict__, so updating it in place overwrote any argument that shares a
# name with a config key -- `--epochs` was silently replaced by the config's epochs. Every args.X read
# below is a CLI argument, so nothing relied on that side effect.
combined_dict = dict(vars(args))
combined_dict.update(vars(new_config))

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
residual_flag = new_config.residual_flag
modeltype = args.modeltype
normalize_method = new_config.normalize_method
conditioning = new_config.conditioning
downscale_method = new_config.downscale_method
use_pretrained = new_config.use_pretrained
if 'enc_output' in new_config:
    enc_output = new_config.enc_output
else:
    enc_output = False

# Conditioning-encoder architecture. getattr with a default means every config predating this study
# resolves to 'rrdb' and reproduces the original hardcoded behaviour exactly.
encoder_type = getattr(new_config, 'encoder_type', 'rrdb')
encoder_kwargs = getattr(new_config, 'encoder_kwargs', None)
# dict2namespace recursively converts nested YAML mappings to argparse Namespaces, so an
# `encoder_kwargs:` block arrives as a Namespace. vars() restores the plain dict build_encoder wants.
if encoder_kwargs is not None and not isinstance(encoder_kwargs, dict):
    encoder_kwargs = vars(encoder_kwargs)

# Determine restart state for diffusion model
if args.force_run_dir:
    # Stable path: always use force_run_dir; auto-detect whether to restart
    diffusion_run_dir_fixed = args.force_run_dir
    restart = os.path.exists(os.path.join(args.force_run_dir, 'ckpt.pth'))
    restart_dir = args.force_run_dir if restart else ''
elif args.restart_dir:
    diffusion_run_dir_fixed = None
    restart = True
    restart_dir = args.restart_dir
else:
    diffusion_run_dir_fixed = None
    restart = False
    restart_dir = ''

# W&B artifact fallback: if --force_run_dir set but ckpt.pth is missing (SLURM scratch cleared),
# try to pull the latest checkpoint from W&B before continuing.
if args.force_run_dir and args.resume_from_wandb and not restart:
    _wandb_entity = os.getenv("WANDB_ENTITY", "")
    if _restore_ckpt(_wandb_entity, "Flow3D_SuperResolution",
                     args.resume_from_wandb, args.force_run_dir):
        restart = True
        restart_dir = args.force_run_dir

# Single-artifact fallback (SI-schedules study): the run directory is gone or empty (new cluster,
# cleared scratch), so rebuild it from the config's one checkpoint artifact, loss history included.
if args.force_run_dir and args.ckpt_artifact and not restart:
    from diffusionsr.utils import restore_single_version_artifact
    if restore_single_version_artifact(os.getenv("WANDB_ENTITY", ""), "Flow3D_SuperResolution",
                                       args.ckpt_artifact, args.force_run_dir) \
            and os.path.exists(os.path.join(args.force_run_dir, 'ckpt.pth')):
        restart = True
        restart_dir = args.force_run_dir

use_pretrained = new_config.use_pretrained
if use_pretrained and not args.force_enc_dir:
    encoder_results_dir = new_config.encoder_results_dir
# --data_root wins over the config so a TRACE-written config can run elsewhere unmodified.
root_folder = args.data_root or new_config.root_folder
if args.data_root:
    print(f"root_folder overridden by --data_root: {root_folder}")
schedule = new_config.schedule
n_steps = int(new_config.n_steps)
timesteps = int(new_config.timesteps)
batch_size = int(new_config.batch_size)
encoding_flag = bool(new_config.encoding)
if encoding_flag:
    encoder = 'encoded'
else:
    encoder = 'upscaled'

field_names = config_to_field_names(combined_dict)
print(field_names)

device = "cuda" if torch.cuda.is_available() else "cpu"
epochs = args.epochs if args.epochs is not None else int(new_config.epochs)
learning_rate = float(new_config.learning_rate)
loss_type = getattr(new_config, 'loss_type', 'huber')
out_steps = getattr(new_config, 'out_steps', None)
transform_rescale = getattr(new_config, 'transform_rescale', False)
# Ablation-v2 follow-ups. Defaults reproduce every earlier run: seed 0, encoder normalised like the data,
# original latent U-Net size.
seed = int(getattr(new_config, 'seed', 0))
encoder_normalize = getattr(new_config, 'encoder_normalize', None)
latent_unet_dim = getattr(new_config, 'latent_unet_dim', None)
latent_unet_mults = tuple(getattr(new_config, 'latent_unet_mults', None) or (1,))
latent_cond = str(getattr(new_config, 'latent_cond', 'add'))   # LDM: how z_e enters the latent U-Net (LDMModel)

# 'consecutive' history (frames t-(n-1)..t of the same simulation) for n_steps > 1; 'legacy' = earlier runs.
history = str(getattr(new_config, 'history', 'legacy'))

# Datasets
train_dataset = SimulationXZDataset(downscale_method=downscale_method,
                                     normalize=normalize_method,
                                     split='train',
                                     root_folder=root_folder,
                                     n_steps=n_steps, field_names=field_names, out_steps=out_steps, history=history)
test_dataset = SimulationXZDataset(downscale_method=downscale_method,
                                    normalize=normalize_method,
                                    split='test',
                                    root_folder=root_folder,
                                    n_steps=n_steps, field_names=field_names, out_steps=out_steps, history=history)
dev_dataset = SimulationXZDataset(downscale_method=downscale_method,
                                   normalize=normalize_method,
                                   split='dev',
                                   root_folder=root_folder,
                                   n_steps=n_steps, field_names=field_names, out_steps=out_steps, history=history)

dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
dev_dataloader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)

now = datetime.datetime.now()
print("Current date and time:")
datetime_string = now.strftime("%Y_%m_%d_%H_%M_%S")
print(datetime_string)

residual_tag = 'residual' if residual_flag else ''

# ── W&B run naming ─────────────────────────────────────────────────────────────
_MODEL_LABELS = {
    'diffusion':        'diffusion_sr',
    'flow_matching':    'flow_matching',
    'uncond_diffusion': 'uncond_diffusion',
    'ldm':              'latent_diffusion',
    'encoder':          'encoder',
    'mobilenet':        'mobilenet',
    'coupled':          'coupled_interpolant',
}


def _init_wandb():
    """Init W&B — resumes the same run on SLURM restart, creates a new run otherwise."""
    label = _MODEL_LABELS.get(modeltype, modeltype)
    run_name = args.wandb_run_name or make_run_name(label, suffix=downscale_method)
    run_id_file = os.path.join(args.force_run_dir, 'wandb_run_id.txt') if args.force_run_dir else None
    if run_id_file and os.path.exists(run_id_file):
        with open(run_id_file) as _f:
            _saved_id = _f.read().strip()
        wandb.init(
            id=_saved_id,
            resume='must',
            project="Flow3D_SuperResolution",
            entity=os.getenv("WANDB_ENTITY"),
        )
    else:
        wandb.init(
            project="Flow3D_SuperResolution",
            entity=os.getenv("WANDB_ENTITY"),
            name=run_name,
            group=label,
            tags=[label, downscale_method, conditioning],
            config=combined_dict,
        )
        if run_id_file:
            with open(run_id_file, 'w') as _f:
                _f.write(wandb.run.id)
    return wandb.run.name


# ── MOBILENET ─────────────────────────────────────────────────────────────────
if modeltype == 'mobilenet':
    results_dir = os.path.join('runs', downscale_method, modeltype, datetime_string,
                               normalize_method, f'n_steps_{n_steps}')
    os.makedirs(results_dir, exist_ok=True)
    train_mobilenet(results_folder=results_dir,
                    train_dataset=train_dataset,
                    dev_dataset=dev_dataset,
                    test_dataset=test_dataset,
                    num_epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate)


# ── SHARED: encoder training helper ───────────────────────────────────────────
def _run_or_skip_encoder(enc_dir):
    """Train encoder unless it already finished.

    bestmodel_saved.pth is written whenever the validation loss improves, so it also exists after a
    preemption part-way through encoder training. Finished means bestmodel_saved.pth exists and either
    there is no encoder_ckpt.pth (copied or pre-checkpointing encoder) or the checkpoint is at the last
    epoch; otherwise pretrain_encoder resumes from encoder_ckpt.pth."""
    os.makedirs(enc_dir, exist_ok=True)
    best = os.path.join(enc_dir, 'bestmodel_saved.pth')
    ckpt = os.path.join(enc_dir, 'encoder_ckpt.pth')
    n_epochs = int(combined_dict['epochs']) if 'epochs' in combined_dict else 250
    if os.path.exists(best):
        last = torch.load(ckpt, map_location='cpu')['epoch'] if os.path.exists(ckpt) else None
        if last is None or last + 1 >= n_epochs:
            print(f"Encoder already trained at {enc_dir} — skipping encoder stage.")
            return
        print(f"Encoder at {enc_dir} stopped after epoch {last} of {n_epochs} — resuming encoder stage.")
    shutil.copy(config_path, os.path.join(enc_dir, 'configuration.yml'))
    pretrain_encoder(enc_dir,
                     train_dataset=train_dataset,
                     dev_dataset=dev_dataset,
                     test_dataset=test_dataset,
                     config=combined_dict)


# ── DIFFUSION (DiffusionSR) ───────────────────────────────────────────────────
if modeltype == 'diffusion':
    if encoding_flag:
        if args.force_enc_dir:
            encoder_results_dir = args.force_enc_dir
        elif use_pretrained:
            encoder_results_dir = new_config.encoder_results_dir
        else:
            encoder_results_dir = os.path.join(
                'runs', downscale_method, 'encoder', datetime_string,
                normalize_method, f'n_steps_{n_steps}')
        _run_or_skip_encoder(encoder_results_dir)
    else:
        encoder_results_dir = 'no_encoder_used'

    if diffusion_run_dir_fixed:
        diffusion_results_dir = diffusion_run_dir_fixed
    else:
        diffusion_results_dir = os.path.join(
            'runs', downscale_method,
            f'diffusion{residual_tag}{conditioning}{encoder}',
            datetime_string, normalize_method, f'n_steps_{n_steps}')

    os.makedirs(diffusion_results_dir, exist_ok=True)
    shutil.copy(config_path,
                os.path.join(diffusion_results_dir, 'configuration.yml'))
    with open(os.path.join(diffusion_results_dir, 'information.txt'), 'w') as f:
        f.write(f'schedule: {schedule}, timesteps: {timesteps} fields: {combined_dict.get("fields")}\n'
                f'pretrained_encoder: {encoder_results_dir}\n'
                f'diffusion timesteps {timesteps}')
    if restart:
        with open(os.path.join(diffusion_results_dir, 'information_restart.txt'), 'w') as f:
            f.write(f'Restarted from ckpt.pth')

    print("Training DiffusionSR...")
    _init_wandb()

    diffusion_model = DiffusionModel(
        results_folder=diffusion_results_dir,
        lr_encoder_folder=encoder_results_dir,
        train_dataset=train_dataset,
        dev_dataset=dev_dataset,
        test_dataset=test_dataset,
        timesteps=timesteps,
        conditioning=conditioning,
        encoding=encoding_flag,
        schedule=schedule,
        device='cuda:0',
        enc_output=enc_output,
        out_steps=out_steps,
        transform_rescale=transform_rescale,
        encoder_type=encoder_type,
        encoder_kwargs=encoder_kwargs,
        seed=seed,
        encoder_normalize=encoder_normalize,
    )
    diffusion_model.train(epochs=epochs, restart=restart, restart_dir=restart_dir,
                          batch_size=batch_size, learning_rate=learning_rate,
                          loss_type=loss_type)


# ── FLOW MATCHING ─────────────────────────────────────────────────────────────
if modeltype == 'flow_matching':
    from diffusionsr.runners.train_flow_matching import FlowMatchingModel
    fm_timescale = float(getattr(new_config, 'fm_timescale', timesteps))
    fm_n_steps = int(getattr(new_config, 'fm_n_steps', 100))

    if encoding_flag:
        if args.force_enc_dir:
            encoder_results_dir = args.force_enc_dir
        elif use_pretrained:
            encoder_results_dir = new_config.encoder_results_dir
        else:
            encoder_results_dir = os.path.join(
                'runs', downscale_method, 'encoder', datetime_string,
                normalize_method, f'n_steps_{n_steps}')
        _run_or_skip_encoder(encoder_results_dir)
    else:
        encoder_results_dir = 'no_encoder_used'

    if diffusion_run_dir_fixed:
        diffusion_results_dir = diffusion_run_dir_fixed
    else:
        diffusion_results_dir = os.path.join(
            'runs', downscale_method,
            f'flowmatching{conditioning}{encoder}',
            datetime_string, normalize_method, f'n_steps_{n_steps}')

    os.makedirs(diffusion_results_dir, exist_ok=True)
    shutil.copy(config_path,
                os.path.join(diffusion_results_dir, 'configuration.yml'))

    print("Training Flow Matching...")
    _init_wandb()

    fm_model = FlowMatchingModel(
        results_folder=diffusion_results_dir,
        lr_encoder_folder=encoder_results_dir,
        train_dataset=train_dataset,
        dev_dataset=dev_dataset,
        test_dataset=test_dataset,
        timesteps=timesteps,
        conditioning=conditioning,
        encoding=encoding_flag,
        schedule=schedule,
        device='cuda:0',
        enc_output=enc_output,
        out_steps=out_steps,
        transform_rescale=transform_rescale,
        fm_timescale=fm_timescale,
        encoder_type=encoder_type,
        encoder_kwargs=encoder_kwargs,
        seed=seed,
        encoder_normalize=encoder_normalize,
    )
    fm_model.train(epochs=epochs, restart=restart, restart_dir=restart_dir,
                   batch_size=batch_size, learning_rate=learning_rate,
                   loss_type=loss_type)


# ── UNCONDITIONAL DIFFUSION ────────────────────────────────────────────────────
if modeltype == 'uncond_diffusion':
    if diffusion_run_dir_fixed:
        diffusion_results_dir = diffusion_run_dir_fixed
    else:
        diffusion_results_dir = os.path.join(
            'runs', downscale_method, 'uncond_diffusion',
            datetime_string, normalize_method, f'n_steps_{n_steps}')

    os.makedirs(diffusion_results_dir, exist_ok=True)
    shutil.copy(config_path,
                os.path.join(diffusion_results_dir, 'configuration.yml'))

    print("Training Unconditional Diffusion...")
    _init_wandb()

    uncond_model = DiffusionModel(
        results_folder=diffusion_results_dir,
        lr_encoder_folder='no_encoder_used',
        train_dataset=train_dataset,
        dev_dataset=dev_dataset,
        test_dataset=test_dataset,
        timesteps=timesteps,
        conditioning='none',
        encoding=False,
        schedule=schedule,
        device='cuda:0',
        enc_output=False,
        out_steps=out_steps,
        transform_rescale=False,
    )
    uncond_model.train(epochs=epochs, restart=restart, restart_dir=restart_dir,
                       batch_size=batch_size, learning_rate=learning_rate,
                       loss_type=loss_type)


# ── LATENT DIFFUSION MODEL ────────────────────────────────────────────────────
if modeltype == 'ldm':
    from diffusionsr.runners.train_ldm import pretrain_vae, LDMModel

    vae_epochs = int(getattr(new_config, 'vae_epochs', 100))

    # Stage 1: encoder
    if encoding_flag:
        if args.force_enc_dir:
            encoder_results_dir = args.force_enc_dir
        elif use_pretrained:
            encoder_results_dir = new_config.encoder_results_dir
        else:
            encoder_results_dir = os.path.join(
                'runs', downscale_method, 'encoder', datetime_string,
                normalize_method, f'n_steps_{n_steps}')
        _run_or_skip_encoder(encoder_results_dir)
    else:
        encoder_results_dir = 'no_encoder_used'

    # Stage 2: VAE
    vae_dir_key = getattr(new_config, 'vae_results_dir', '')
    if vae_dir_key:
        vae_results_dir = vae_dir_key
    elif args.force_enc_dir:
        # Store VAE alongside the encoder
        vae_results_dir = args.force_enc_dir.replace('/encoder/', '/vae/') \
            if '/encoder/' in args.force_enc_dir \
            else args.force_enc_dir + '_vae'
    else:
        vae_results_dir = os.path.join(
            'runs', downscale_method, 'vae', datetime_string,
            normalize_method, f'n_steps_{n_steps}')

    # Stage 3: latent DDPM
    if diffusion_run_dir_fixed:
        diffusion_results_dir = diffusion_run_dir_fixed
    else:
        diffusion_results_dir = os.path.join(
            'runs', downscale_method, f'ldm{conditioning}{encoder}',
            datetime_string, normalize_method, f'n_steps_{n_steps}')

    os.makedirs(diffusion_results_dir, exist_ok=True)
    shutil.copy(config_path,
                os.path.join(diffusion_results_dir, 'configuration.yml'))

    print("Training Latent Diffusion Model...")
    _init_wandb()

    os.makedirs(vae_results_dir, exist_ok=True)
    vae_n_epochs = pretrain_vae(vae_results_dir, train_dataset=train_dataset,
                                dev_dataset=dev_dataset, test_dataset=test_dataset,
                                num_epochs=vae_epochs)

    ldm_model = LDMModel(
        vae_folder=vae_results_dir,
        results_folder=diffusion_results_dir,
        lr_encoder_folder=encoder_results_dir,
        train_dataset=train_dataset,
        dev_dataset=dev_dataset,
        test_dataset=test_dataset,
        timesteps=timesteps,
        conditioning=conditioning,
        encoding=encoding_flag,
        schedule=schedule,
        device='cuda:0',
        enc_output=enc_output,
        out_steps=out_steps,
        encoder_type=encoder_type,
        encoder_kwargs=encoder_kwargs,
        seed=seed,
        latent_unet_dim=latent_unet_dim,
        latent_unet_mults=latent_unet_mults,
        latent_cond=latent_cond,
    )
    # Offset DDPM W&B step counter by the number of VAE epochs so the two
    # training phases don't overlap on the same x-axis.
    ldm_model._wandb_step_offset = vae_n_epochs or 0
    ldm_model.train(epochs=epochs, restart=restart, restart_dir=restart_dir,
                    batch_size=batch_size, learning_rate=learning_rate,
                    loss_type=loss_type)


# ── ENCODER ONLY ──────────────────────────────────────────────────────────────
if modeltype == 'encoder':
    if args.force_enc_dir:
        encoder_results_dir = args.force_enc_dir
    else:
        encoder_results_dir = os.path.join(
            'runs', downscale_method, 'encoder', datetime_string,
            normalize_method, f'n_steps_{n_steps}')
    _run_or_skip_encoder(encoder_results_dir)


# ── VAE ONLY (the LDM's first stage, trained once and shared by several LDM runs) ──────────────────
if modeltype == 'vae':
    from diffusionsr.runners.train_ldm import pretrain_vae
    vae_results_dir = getattr(new_config, 'vae_results_dir', '') or args.force_run_dir
    if not vae_results_dir:
        raise SystemExit('modeltype vae needs vae_results_dir in the config or --force_run_dir')
    os.makedirs(vae_results_dir, exist_ok=True)
    if not args.force_run_dir:                # keeps the W&B run id with the VAE, for resume on requeue
        args.force_run_dir = vae_results_dir
    _init_wandb()
    pretrain_vae(vae_results_dir, train_dataset=train_dataset, dev_dataset=dev_dataset,
                 test_dataset=test_dataset, num_epochs=int(getattr(new_config, 'vae_epochs', 100)))


# ── COUPLED STOCHASTIC INTERPOLANT ────────────────────────────────────────────
if modeltype == 'coupled':
    from diffusionsr.datasets.flipped_dataset import FlippedDataset
    # si_process selects the GENERATIVE PROCESS while leaving the training harness identical.
    # 'interpolant' (default) is the stochastic interpolant; 'ddpm' runs a standard DDPM through the
    # very same loop (EMA, grad clipping, per-step LR schedule, FlippedDataset), which is what makes
    # the comparison attributable to the process rather than to the harness.
    si_process = str(getattr(new_config, 'si_process', 'interpolant')).strip().lower()
    if si_process == 'ddpm':
        from diffusionsr.runners.train_ddpm_matched import DDPMMatchedHarnessModel as _SIModelClass
    elif si_process == 'interpolant':
        from diffusionsr.runners.train_coupled import CoupledInterpolantModel as _SIModelClass
    elif si_process == 'scheduled':
        # Selectable interpolant schedule + dual head (SI-schedules study, configs/si_schedules/).
        from diffusionsr.runners.train_si_schedules import ScheduledInterpolantModel as _SIModelClass
    elif si_process == 'fm_library':
        # Standard flow matching from facebookresearch/flow_matching, single velocity head, same harness
        # (configs/fm_library/, docs/plans/2026-11_si_multifield_fm_plan.md, Experiment 2).
        from diffusionsr.runners.train_fm_library import FMLibraryModel as _SIModelClass
    else:
        raise ValueError(f"si_process must be 'interpolant', 'scheduled', 'fm_library' or 'ddpm', "
                         f"got {si_process!r}")
    _extra_si_kwargs = {}
    if si_process == 'scheduled':
        _extra_si_kwargs = dict(si_schedule=str(getattr(new_config, 'si_schedule', 'linear')),
                                si_gamma_scale=float(getattr(new_config, 'si_gamma_scale', 0.0)),
                                ckpt_artifact=args.ckpt_artifact or None,
                                wandb_run_id=args.wandb_run_id or None)
    elif si_process == 'fm_library':
        _extra_si_kwargs = dict(fm_source=str(getattr(new_config, 'fm_source', 'paired')),
                                ckpt_artifact=args.ckpt_artifact or None,
                                wandb_run_id=args.wandb_run_id or None)

    si_sigma     = float(getattr(new_config, 'si_sigma',     0.1))
    si_gamma_c   = float(getattr(new_config, 'si_gamma_c',   0.0))
    si_cond      = str(  getattr(new_config, 'si_cond',      'ulr_concat'))
    # 'ulr' starts the transport at the bicubic upscale (every arm before si_base existed);
    # 'enc' starts it at the frozen encoder's own HR prediction.
    si_base      = str(  getattr(new_config, 'si_base',      'ulr'))
    fm_timescale = float(getattr(new_config, 'fm_timescale', 1000.0))
    # How often the checkpoints are mirrored to W&B. Small enough that a TRACE preemption costs at
    # most this many epochs; large enough that the run's Files tab is not rewritten every epoch.
    ckpt_every   = int(  getattr(new_config, 'ckpt_every',   5))
    ema_decay    = float(getattr(new_config, 'ema_decay',    0.999))
    grad_clip    = float(getattr(new_config, 'grad_clip',    1.0))
    p_flip       = float(getattr(new_config, 'p_flip',       0.2))

    # Use FlippedDataset (pre-normalization flip, dims=[1]) for the coupled model.
    flip_kw = dict(downscale_method=downscale_method, normalize=normalize_method,
                   root_folder=root_folder, n_steps=n_steps, field_names=field_names,
                   out_steps=out_steps, p_flip=p_flip, history=history)
    train_dataset_si = FlippedDataset(split='train', **flip_kw)
    dev_dataset_si   = FlippedDataset(split='dev',   **flip_kw)
    test_dataset_si  = FlippedDataset(split='test',  **flip_kw)

    if encoding_flag:
        if args.force_enc_dir:
            encoder_results_dir = args.force_enc_dir
        elif use_pretrained:
            encoder_results_dir = new_config.encoder_results_dir
        else:
            encoder_results_dir = os.path.join(
                'runs', downscale_method, 'encoder', datetime_string,
                normalize_method, f'n_steps_{n_steps}')
        _run_or_skip_encoder(encoder_results_dir)
    else:
        encoder_results_dir = 'no_encoder_used'

    if diffusion_run_dir_fixed:
        si_results_dir = diffusion_run_dir_fixed
    else:
        _proc_tag = 'ddpm' if si_process == 'ddpm' else 'si'
        si_tag = f'{_proc_tag}_s{int(si_sigma*100):03d}_g{int(si_gamma_c*100):03d}_{si_cond}'
        if si_base != 'ulr':
            si_tag += f'_base{si_base}'
        si_results_dir = os.path.join(
            'runs', downscale_method, si_tag,
            datetime_string, normalize_method, f'n_steps_{n_steps}')

    os.makedirs(si_results_dir, exist_ok=True)
    shutil.copy(config_path, os.path.join(si_results_dir, 'configuration.yml'))

    print(f"Training with si_process={si_process} (harness: EMA + grad clip + StepLR + FlippedDataset)")

    coupled_model = _SIModelClass(
        results_folder=si_results_dir,
        lr_encoder_folder=encoder_results_dir,
        train_dataset=train_dataset_si,
        dev_dataset=dev_dataset_si,
        test_dataset=test_dataset_si,
        timesteps=timesteps,
        conditioning=conditioning if si_cond == 'enc_implicit' else 'explicit',
        encoding=encoding_flag,
        schedule=schedule,
        device='cuda:0',
        enc_output=enc_output,
        out_steps=out_steps,
        encoder_type=encoder_type,
        encoder_kwargs=encoder_kwargs,
        sigma=si_sigma,
        gamma_c=si_gamma_c,
        si_cond=si_cond,
        si_base=si_base,
        fm_timescale=fm_timescale,
        ema_decay=ema_decay,
        grad_clip=grad_clip,
        **_extra_si_kwargs,
    )
    coupled_model.train(
        ckpt_every=ckpt_every,
        epochs=epochs,
        restart=restart,
        restart_dir=restart_dir,
        batch_size=batch_size,
        learning_rate=learning_rate,
        loss_type=loss_type,
        wandb_run_name=args.wandb_run_name,
        wandb_entity=os.getenv('WANDB_ENTITY', ''),
    )

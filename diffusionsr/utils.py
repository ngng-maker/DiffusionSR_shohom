import argparse
import os
from datetime import date
from pathlib import Path
from typing import List, Optional

import torch

import diffusionsr


PACKAGE_DIR = Path(diffusionsr.__file__).resolve().parent        # <repo>/diffusionsr
REPO_ROOT = PACKAGE_DIR.parent                                    # <repo>


# ── Beta schedules ────────────────────────────────────────────────────────────
# Canonical definitions — import from here instead of redefining locally.
# CLAUDE.md warning: all copies must stay in sync with the training schedule.

def linear_beta_schedule(timesteps: int) -> torch.Tensor:
    return torch.linspace(0.0001, 0.02, int(timesteps))


def quadratic_beta_schedule(timesteps: int) -> torch.Tensor:
    return torch.linspace(0.0001 ** 0.5, 0.02 ** 0.5, int(timesteps)) ** 2


def sigmoid_beta_schedule(timesteps: int) -> torch.Tensor:
    betas = torch.linspace(-6, 6, int(timesteps))
    return torch.sigmoid(betas) * (0.02 - 0.0001) + 0.0001


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule as proposed in https://arxiv.org/abs/2102.09672."""
    steps = int(timesteps) + 1
    x = torch.linspace(0, int(timesteps), steps)
    alphas_cumprod = torch.cos(((x / int(timesteps)) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


# ── Config helpers ────────────────────────────────────────────────────────────

def dict2namespace(config: dict) -> argparse.Namespace:
    """Recursively convert a config dict to a nested argparse.Namespace."""
    namespace = argparse.Namespace()
    for key, value in config.items():
        setattr(namespace, key, dict2namespace(value) if isinstance(value, dict) else value)
    return namespace


def config_to_field_names(config_dict) -> Optional[List[str]]:
    """Map the 'fields' config value to a list of field name strings.

    Accepts either a config dict (reads ``config_dict['fields']``) or a raw
    string/list value directly.  Returns None for "all available fields".
    """
    fields = config_dict.get("fields") if isinstance(config_dict, dict) else config_dict
    field_aliases = {"melt_region": "meltregion"}
    if fields == "temperature":
        return ["temperature"]
    if fields == "temperature_liqlabel":
        return ["temperature", "liqlabel"]
    if fields == "temperature_sdfliqlabel":
        return ["temperature", "sdfliqlabel"]
    if fields in ["temperature_liqlabel_meltregion", "temperature_liqlabel_melt_region"]:
        return ["temperature", "liqlabel", "meltregion"]
    if fields == "all_but_pressure":
        return ["vx", "temperature", "vy", "vz", "liqlabel"]
    if fields in ["all", None]:
        return None
    if isinstance(fields, (list, tuple)):
        return [field_aliases.get(field, field) for field in fields]
    raise ValueError(f"Unsupported fields config: {fields}")


def relocate_config_paths(config):
    """Rewrite path-like fields pulled from a W&B config to point at the current repo.

    W&B runs store absolute paths from the training machine. This rewrites them
    to their equivalents under the current checkout:
      - root_folder: rerooted to <REPO_ROOT>/data/<basename> (matches download_data.sh)
      - encoder_results_dir, restart_dir: anchored on 'runs/' and re-rooted under
        <PACKAGE_DIR>, since training is launched from inside diffusionsr/

    Fields without a recognized structure are left untouched.
    """
    if "root_folder" in config:
        basename = Path(str(config["root_folder"]).rstrip("/")).name
        config["root_folder"] = str(REPO_ROOT / "data" / basename)

    for key in ("encoder_results_dir", "restart_dir"):
        if key not in config:
            continue
        s = str(config[key])
        i = s.find("runs/")
        if i != -1:
            config[key] = str(PACKAGE_DIR / s[i:])

    return config


# ── W&B run naming and checkpoint helpers ─────────────────────────────────────

def make_run_name(model_type: str, suffix: str = "") -> str:
    """Return a W&B run name in the format D_Mon_YYYY_<model_type>[_suffix].

    Example: make_run_name('latent_diffusion', 'direct') → '1_Aug_2026_latent_diffusion_direct'
    """
    today = date.today()
    name = f"{today.day}_{today.strftime('%b')}_{today.year}_{model_type}"
    if suffix:
        name += f"_{suffix}"
    return name


def train_images_enabled() -> bool:
    """Whether training loops upload their per-epoch progress images to W&B. OFF by default.

    The DiffusionSR, encoder, LDM and VAE loops logged ~20 PNGs every epoch or two (samples, GT, LR,
    fluid-fraction overlays): ~6-7k files per 300-epoch run, ~66 GB of W&B storage across the project
    (audit 2026-11-30), never read after training. Evaluation images (eval artifacts: overlay.png,
    GIFs) are unaffected. Set WANDB_TRAIN_IMAGES=1 to turn the training images back on.
    """
    return os.getenv('WANDB_TRAIN_IMAGES', '0').strip().lower() in ('1', 'true', 'yes')


def log_train_image(key, path, step=None) -> None:
    """wandb.log({key: wandb.Image(path)}, step=step) for a training-progress image, only when
    train_images_enabled(). The local PNG (if the caller saved one) is left alone."""
    if not train_images_enabled():
        return
    import wandb
    if wandb.run is None:
        return
    wandb.log({key: wandb.Image(path)}, step=step)


def sync_checkpoint_file(path, base_path) -> None:
    """Mirror a checkpoint into the current W&B run's Files tab, OVERWRITING the previous copy.

    This is how every training loop syncs checkpoints: one file per name per run, however long the
    run trains or however often it is requeued. Use it instead of upload_checkpoint_artifact(), which
    adds a new 70-160 MB artifact version per call and filled W&B with ~370 GB of old versions.
    No-op if ``wandb.run`` is None. Upload failures are non-fatal.
    """
    import wandb
    if wandb.run is None or not os.path.exists(str(path)):
        return
    try:
        wandb.save(str(path), base_path=str(base_path), policy='now')
    except Exception as _e:
        print(f"W&B checkpoint sync skipped (non-fatal): {_e}")


def upload_checkpoint_artifact(ckpt_path: str, run_name: str, epoch: int,
                                is_best: bool = False, freq: int = 20) -> None:
    """Upload a checkpoint file to W&B as a versioned artifact.

    DEPRECATED for training loops: use sync_checkpoint_file(). Every call creates a new version, so a
    run accumulates one full checkpoint per improvement. Kept for one-off uploads.

    The artifact is named ``{run_name}_ckpt`` (type ``checkpoint``) with
    aliases ``['latest', 'epoch_{epoch}']`` (plus ``'best'`` when is_best).
    Non-best uploads are skipped unless ``epoch % freq == 0``.
    No-op if ``wandb.run`` is None (W&B disabled or not initialised yet).
    """
    import wandb  # local import so utils stays importable without W&B installed
    if wandb.run is None:
        return
    if not is_best and epoch % freq != 0:
        return
    art = wandb.Artifact(
        name=f"{run_name}_ckpt",
        type="checkpoint",
        metadata={"epoch": epoch},
    )
    aliases = ["latest", f"epoch_{epoch}"]
    if is_best:
        aliases.append("best")
    try:
        art.add_file(str(ckpt_path), name="ckpt.pth")
        wandb.run.log_artifact(art, aliases=aliases)
    except Exception as _e:
        print(f"W&B artifact upload skipped (non-fatal): {_e}")


def cleanup_old_checkpoint_versions(run_name: str, project: str = None,
                                     entity: str = None) -> None:
    """Delete all checkpoint artifact versions except those tagged 'latest' or 'best'.

    Call once at the end of training to avoid accumulating hundreds of versions.
    No-op if wandb.run is None.
    """
    import wandb
    if wandb.run is None:
        return
    api = wandb.Api()
    _entity = entity or wandb.run.entity
    _project = project or wandb.run.project
    artifact_name = f"{run_name}_ckpt"
    try:
        versions = list(api.artifacts(
            'checkpoint', f'{_entity}/{_project}/{artifact_name}'))
    except Exception as e:
        # Training loops now sync ckpt.pth into the run's Files (sync_checkpoint_file) and never create
        # a <run>_ckpt artifact, so W&B answers 404 for runs started after that change: nothing to prune.
        if '404' in str(e):
            print(f'Checkpoint cleanup: no {artifact_name} artifact (checkpoints are run files); nothing to prune.')
        else:
            print(f'Checkpoint cleanup skipped for {artifact_name}: {e}')
        return
    keep = {'latest', 'best'}
    deleted = failed = 0
    for v in versions:
        if any(a in keep for a in v.aliases):
            continue
        # delete_aliases=True: every version carries an `epoch_N` alias, and W&B refuses to delete
        # an aliased version without it. Before this, the first delete raised and the cleanup gave up,
        # so no version was ever removed. Per-version try: one failure no longer aborts the rest.
        try:
            v.delete(delete_aliases=True)
            deleted += 1
        except Exception:
            failed += 1
    print(f'Cleaned up {deleted} old checkpoint versions for {artifact_name}'
          + (f' ({failed} could not be deleted)' if failed else ''))


def restore_checkpoint_from_wandb(entity: str, project: str, run_name: str,
                                    local_dir: str, alias: str = "latest") -> bool:
    """Restore ``local_dir/ckpt.pth`` from W&B when the local copy is missing.

    First looks for ``ckpt.pth`` in the Files tab of the run(s) with this display name, which is where
    sync_checkpoint_file() keeps it; then falls back to the ``{run_name}_ckpt:{alias}`` artifact that
    older runs uploaded. Returns True if ``ckpt.pth`` exists afterwards, False otherwise.
    Intended as a fallback when the local checkpoint is absent after SLURM
    preemption cleared the scratch filesystem.
    """
    import wandb
    api = wandb.Api()
    try:
        runs = sorted(api.runs(f"{entity}/{project}", filters={"display_name": run_name}),
                      key=lambda r: r.created_at, reverse=True)
        for run in runs:
            for f in run.files():
                if f.name == "ckpt.pth":
                    f.download(root=local_dir, replace=True)
                    if (Path(local_dir) / "ckpt.pth").exists():
                        print(f"Restored checkpoint from W&B run files: {run.path} → {local_dir}/ckpt.pth")
                        return True
    except Exception as e:
        print(f"W&B run-file restore failed ({run_name}): {e}")
    artifact_id = f"{entity}/{project}/{run_name}_ckpt:{alias}"
    try:
        artifact = api.artifact(artifact_id)
        artifact.download(root=local_dir)
        ckpt = Path(local_dir) / "ckpt.pth"
        if ckpt.exists():
            print(f"Restored checkpoint from W&B: {artifact_id} → {ckpt}")
            return True
        return False
    except Exception as e:
        print(f"W&B checkpoint restore failed ({artifact_id}): {e}")
        return False


# ---------------------------------------------------------------------------------------------
# ONE W&B artifact (and one version of it) per experiment configuration
# ---------------------------------------------------------------------------------------------
# W&B artifacts are versioned and cannot be overwritten in place. "Overwrite" is therefore implemented
# as: log a new version aliased `latest`, wait until the server has committed it, then delete every
# other version of that collection. At any time the collection holds the newest committed version
# (briefly two, between commit and prune). A preemption between the two steps is harmless: the next
# upload prunes everything except its own version. Re-logging identical files is deduplicated by W&B
# to the existing version, which the prune then keeps.

def wandb_safe_id(text: str, max_len: int = 64) -> str:
    """Deterministic W&B run id from a config name: lowercase letters, digits and '-' only."""
    import re
    s = re.sub(r'[^a-z0-9]+', '-', str(text).lower()).strip('-')
    return s[:max_len].rstrip('-')


def prune_artifact_versions(entity: str, project: str, name: str, type_: str,
                            keep_version: str) -> int:
    """Delete every version of `entity/project/name` except `keep_version` (e.g. 'v7'). Returns count."""
    import wandb
    api = wandb.Api(timeout=120)
    deleted = 0
    try:
        versions = list(api.artifacts(type_, f'{entity}/{project}/{name}'))
    except Exception as e:
        print(f'  [wandb] prune skipped for {name}: {e}')
        return 0
    for v in versions:
        if v.version == keep_version:
            continue
        try:
            v.delete(delete_aliases=True)   # versions carry aliases; W&B refuses without this
            deleted += 1
        except Exception as e:
            print(f'  [wandb] could not delete {name}:{v.version}: {e}')
    return deleted


def log_single_version_artifact(name: str, type_: str, files: dict, metadata: dict | None = None,
                                description: str | None = None, run=None) -> bool:
    """Upload `files` ({name_in_artifact: local_path}) as the ONLY version of artifact `name`.

    Missing files are skipped. Never raises: an upload failure must not kill a training run, and the
    next call retries (and prunes) anyway. Returns True if the new version was committed.
    """
    import wandb
    run = run or wandb.run
    if run is None:
        return False
    try:
        art = wandb.Artifact(name=name, type=type_, metadata=metadata or {}, description=description)
        added = 0
        for arcname, path in files.items():
            if path and os.path.exists(str(path)):
                art.add_file(str(path), name=arcname)
                added += 1
        if not added:
            return False
        logged = run.log_artifact(art, aliases=['latest'])
        logged.wait()                       # block until committed, so the prune cannot race it
        n = prune_artifact_versions(run.entity, run.project, name, type_, logged.version)
        print(f'  [wandb] {name}:{logged.version} committed ({added} files); pruned {n} old version(s)')
        return True
    except Exception as e:
        print(f'  [wandb] single-version upload of {name} failed (non-fatal): {e}')
        return False


def restore_single_version_artifact(entity: str, project: str, name: str, local_dir: str,
                                    only: list | None = None) -> bool:
    """Download `name:latest` into local_dir (optionally only the listed files). False if absent."""
    import wandb
    try:
        art = wandb.Api(timeout=120).artifact(f'{entity}/{project}/{name}:latest')
    except Exception as e:
        print(f'  [wandb] no artifact {name}:latest to restore ({str(e).splitlines()[0][:120]})')
        return False
    os.makedirs(local_dir, exist_ok=True)
    if only:
        for fname in only:
            try:
                art.get_entry(fname).download(root=local_dir)
            except Exception:
                pass
    else:
        art.download(root=local_dir)
    print(f'  [wandb] restored {name}:{art.version} -> {local_dir}')
    return True

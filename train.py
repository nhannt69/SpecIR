import os
import subprocess
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from utils.dataset_utils import PromptTrainDataset, DenoiseTestDataset, DerainDehazeDataset
from utils.val_utils import compute_psnr_ssim
from net.model_v0_ablation import WaFIR
from utils.schedulers import LinearWarmupCosineAnnealingLR
import numpy as np
import wandb
from options import options as opt
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger, TensorBoardLogger
from lightning.pytorch.callbacks import ModelCheckpoint


# de_id → human-readable name (matches degradation_utils.py)
DE_NAMES = {
    0: 'denoise_s15',
    1: 'denoise_s25',
    2: 'denoise_s50',
    3: 'rain',
    4: 'haze',
    5: 'blur',       # five-degradation protocol
    6: 'lowlight',
}

# order must match make_val_loaders() below
VAL_LOADER_NAMES = ['denoise_s15', 'denoise_s25', 'denoise_s50', 'derain', 'dehaze']

LB_LOSS_WEIGHT = 0.001  # lambda for load-balance auxiliary loss (reduced from 0.01)


def batch_psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-image PSNR in dB, assumes pixel range [0, 1]. Returns shape [B]."""
    mse = ((pred.float() - target.float()) ** 2).mean(dim=(1, 2, 3))
    return 10.0 * torch.log10(1.0 / (mse + 1e-8))


class _ProfileWrapper(nn.Module):
    """Wraps the net so thop sees a single-tensor forward (works with every thop version)."""
    def __init__(self, net, deg_label=None):
        super().__init__()
        self.net = net
        self.deg_label = deg_label

    def forward(self, x):
        return self.net(x, deg_label=self.deg_label)


def profile_net(net, device, size=128, deg_label=False):
    """MACs of one forward pass at size x size, measured on a float32 copy (training weights untouched).
    thop counts conv / linear / norm layers; torch.fft and grid_sample calls are NOT counted."""
    import copy
    from thop import profile
    m = copy.deepcopy(net).to(device).float().eval()
    x = torch.randn(1, 3, size, size, device=device)
    lbl = torch.zeros(1, device=device, dtype=torch.long) if deg_label else None
    with torch.no_grad():
        macs, _ = profile(_ProfileWrapper(m, lbl), inputs=(x,), verbose=False)
    del m
    return macs


class WaFIRModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = WaFIR(
            decoder                 = True,
            spmoe_layers            = opt.spmoe_layers,
            spmoe_top_k             = getattr(opt, 'spmoe_top_k', 2),
            spmoe_routing_mode      = getattr(opt, 'routing_mode', 'learned'),
            spmoe_use_cross_subband = not getattr(opt, 'no_cross_subband', False),
            spmoe_cross_subband_mode = getattr(opt, 'cross_subband_mode', 'legacy'),
            spmoe_use_haar          = not getattr(opt, 'no_haar', False),
            spmoe_use_phase_mod     = not getattr(opt, 'no_phase_mod', False),
            spmoe_router_use_prompt = not getattr(opt, 'no_router_prompt', False),
            spmoe_router_use_desc   = not getattr(opt, 'no_spectral_desc', False),
            spmoe_num_classes       = getattr(opt, 'num_deg_classes', 6),
            spmoe_encoder           = getattr(opt, 'spmoe_encoder', False),
            # WaFIR-v2
            spmoe_version           = getattr(opt, 'spmoe_version', 1),
            spmoe_replace_dim       = getattr(opt, 'spmoe_replace_dim', False),
            spmoe_replace_dim_levels = getattr(opt, 'spmoe_replace_dim_levels', '123'),
            slim_dim_levels         = getattr(opt, 'slim_dim_levels', ''),
            slim_dim_ratio          = getattr(opt, 'slim_dim_ratio', 4),
            prompt_size_cap         = getattr(opt, 'prompt_size_cap', 0),
            drop_dead_layers        = getattr(opt, 'drop_dead_layers', False),
            no_dim_levels           = getattr(opt, 'no_dim_levels', ''),
            spmoe_affine            = getattr(opt, 'spmoe_affine', False),
            spmoe_desc_energy       = getattr(opt, 'spmoe_desc_energy', False),
            token_mixer             = getattr(opt, 'token_mixer', 'mdta'),
            token_mixer_scope       = getattr(opt, 'token_mixer_scope', 'all'),
            dim                     = getattr(opt, 'dim', 48),
            mixer_experts           = getattr(opt, 'mixer_experts', 4),
            mixer_no_desc           = getattr(opt, 'mixer_no_desc', False),
            mixer_gumbel            = getattr(opt, 'mixer_gumbel', False),
            mixer_gumbel_tau        = getattr(opt, 'mixer_gumbel_tau', 1.0),
            phys_head               = getattr(opt, 'phys_head', False),
            swr_blocks              = getattr(opt, 'swr_blocks', 0),
            swr_rho                 = getattr(opt, 'swr_rho', 0.2),
            swr_ws                  = getattr(opt, 'swr_ws', 8),
            ffn_expansion_factor    = getattr(opt, 'ffn_expansion', 2.66),
            num_blocks              = list(getattr(opt, 'num_blocks', [4, 6, 6, 8])),
            spmoe_route_grid        = getattr(opt, 'spmoe_route_grid', 2),
            spmoe_radial_bins       = getattr(opt, 'spmoe_radial_bins', 8),
            spmoe_angular_bins      = getattr(opt, 'spmoe_angular_bins', 3),
            spmoe_gain_rank         = getattr(opt, 'spmoe_gain_rank', 4),
            spmoe_expert_hidden     = getattr(opt, 'spmoe_expert_hidden', 64),
            spmoe_shared_pool       = not getattr(opt, 'spmoe_per_subband_pool', False),
            spmoe_desc_in_expert    = not getattr(opt, 'spmoe_no_desc_in_expert', False),
        )
        self.loss_fn = nn.L1Loss()
        # A13: whether deg_label routing is active
        self._use_deg_label = (getattr(opt, 'routing_mode', 'learned') == 'deg_label')
        # per-degradation PSNR accumulators (reset each epoch)
        self._psnr_sum = {k: 0.0 for k in DE_NAMES}
        self._psnr_cnt = {k: 0   for k in DE_NAMES}
        # set by main() before training; maps dataloader_idx → metric name / de_id
        self.val_loader_names: list = []
        self.val_loader_de_ids: list = []   # A13: de_id per val loader
        # validation PSNR accumulator for avg (reset each val epoch)
        self._val_psnr_vals: list = []
        self._val_psnr_by_task: dict = {}

    def forward(self, x):
        return self.net(x)

    # ── Model summary (fixes Lightning's FLOPs=0 for custom ops) ─────────────

    def on_train_start(self):
        if self.global_rank != 0:
            return
        trainable     = sum(p.numel() for p in self.parameters() if p.requires_grad)
        non_trainable = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        print()
        print("=" * 60)
        print("  Model: WaFIR  spmoe_layers=%d  spmoe_version=%s  replace_dim=%s"
              % (opt.spmoe_layers, getattr(opt, 'spmoe_version', 1), getattr(opt, 'spmoe_replace_dim', False)))
        print("  Trainable params    : %.2fM" % (trainable / 1e6))
        print("  Non-trainable params: %d" % non_trainable)
        try:
            for s in (128, 256):
                macs = profile_net(self.net, self.device, size=s, deg_label=self._use_deg_label)
                print("  %3dx%-3d : %7.2f GMACs  = %7.2f GFLOPs (MACs x2)" % (s, s, macs / 1e9, 2 * macs / 1e9))
            print("  (thop: FFT / grid_sample ops are not counted)")
        except Exception as e:
            print(f"  [thop profiling skipped: {type(e).__name__}: {e}]  ->  pip install ultralytics-thop")
        print("=" * 60)
        print()

    # ── Training ──────────────────────────────────────────────────────────────

    def training_step(self, batch, batch_idx):
        ([clean_name, de_id], degrad_patch, clean_patch) = batch

        # A13: pass ground-truth degradation label to the router
        deg_label = de_id if self._use_deg_label else None

        use_lb = (self.net.use_spmoe or self.net.use_enc_spmoe) and not getattr(opt, 'no_lb_loss', False)
        if use_lb:
            restored, aux = self.net(degrad_patch, return_aux=True, deg_label=deg_label)
            lb_loss = aux['load_balance_loss'] * LB_LOSS_WEIGHT
        else:
            restored = self.net(degrad_patch, deg_label=deg_label)
            lb_loss  = 0.0

        rec_loss = self.loss_fn(restored, clean_patch)
        loss     = rec_loss + lb_loss

        self.log('train/loss',     loss,     on_step=True,  on_epoch=True,
                 prog_bar=True,  sync_dist=True)
        self.log('train/rec_loss', rec_loss, on_step=False, on_epoch=True,
                 sync_dist=True)
        if self.net.use_spmoe or self.net.use_enc_spmoe:
            self.log('train/lb_loss', lb_loss, on_step=False, on_epoch=True,
                     sync_dist=True)

        with torch.no_grad():
            psnr_vals = batch_psnr(restored, clean_patch)
            for i, did in enumerate(de_id.cpu().tolist()):
                if did in self._psnr_sum:
                    self._psnr_sum[did] += psnr_vals[i].item()
                    self._psnr_cnt[did] += 1

        return loss

    def on_train_epoch_end(self):
        for did, name in DE_NAMES.items():
            if self._psnr_cnt[did] > 0:
                avg_psnr = self._psnr_sum[did] / self._psnr_cnt[did]
                self.log(f'train/psnr_{name}', avg_psnr,
                         on_epoch=True, sync_dist=True)
        self._psnr_sum = {k: 0.0 for k in DE_NAMES}
        self._psnr_cnt = {k: 0   for k in DE_NAMES}

    # ── Validation ────────────────────────────────────────────────────────────

    def validation_step(self, batch, _, dataloader_idx=0):
        names = self.val_loader_names or VAL_LOADER_NAMES
        name  = names[dataloader_idx] if dataloader_idx < len(names) else f'val_{dataloader_idx}'

        ([_], degrad_patch, clean_patch) = batch

        # A13: derive deg_label from the val loader's known de_id
        if self._use_deg_label and self.val_loader_de_ids \
                and dataloader_idx < len(self.val_loader_de_ids):
            de_id_val = self.val_loader_de_ids[dataloader_idx]
            deg_label = torch.full(
                (degrad_patch.shape[0],), de_id_val,
                device=degrad_patch.device, dtype=torch.long,
            )
        else:
            deg_label = None

        restored = self.net(degrad_patch, deg_label=deg_label)
        psnr, ssim, _ = compute_psnr_ssim(restored, clean_patch)

        self.log(f'val/psnr_{name}', psnr, on_step=False, on_epoch=True,
                 prog_bar=True, sync_dist=True, add_dataloader_idx=False)
        self.log(f'val/ssim_{name}', ssim, on_step=False, on_epoch=True,
                 sync_dist=True, add_dataloader_idx=False)

        self._val_psnr_vals.append(psnr)
        self._val_psnr_by_task.setdefault(name.split('_')[0], []).append(psnr)

    def on_validation_epoch_end(self):
        if self._val_psnr_vals:
            avg = sum(self._val_psnr_vals) / len(self._val_psnr_vals)
            self.log('val/psnr_avg', avg, on_epoch=True, prog_bar=True, sync_dist=True)
            # task-balanced average: denoise (all sigma / datasets), derain, dehaze weigh equally,
            # so the "best" checkpoint is not chosen by the 6 denoise loaders alone
            task_means = [sum(v) / len(v) for v in self._val_psnr_by_task.values() if v]
            if task_means:
                self.log('val/psnr_task_avg', sum(task_means) / len(task_means),
                         on_epoch=True, prog_bar=True, sync_dist=True)
        self._val_psnr_vals = []
        self._val_psnr_by_task = {}

    # ── Optimiser ─────────────────────────────────────────────────────────────

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.current_epoch)

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=opt.lr)
        warmup = min(15, max(1, opt.epochs // 10))
        scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer, warmup_epochs=warmup, max_epochs=opt.epochs)
        return [optimizer], [scheduler]


# ---------------------------------------------------------------------------
# Build validation dataloaders (one per degradation type).
# Returns only loaders whose paths actually exist on disk.
# ---------------------------------------------------------------------------

def make_val_loaders(opt):
    loaders = []
    names   = []
    de_ids  = []   # A13: de_id per loader (matches DE_NAMES keys 0-5)

    active = opt.de_type  # only validate tasks being trained

    # ── Denoise ─────────────────────────────────────────────────────────────
    # 'denoise' is stored as 'denoise_15', 'denoise_25', 'denoise_50' in de_type
    if any('denoise' in d for d in active):
        # BSD68: original/ + noise{sigma}/ subdirs
        if os.path.isdir(opt.denoise_path):
            for sigma, de_id in zip([15, 25, 50], [0, 1, 2]):
                ds = DenoiseTestDataset(opt, denoise_dir=opt.denoise_path)
                ds.set_sigma(sigma)
                loaders.append(DataLoader(ds, batch_size=1, pin_memory=True,
                                          shuffle=False, num_workers=0))
                names.append(f'denoise_bsd68_s{sigma}')
                de_ids.append(de_id)
        else:
            print(f"[val] denoise_path not found ({opt.denoise_path}) — skipping BSD68 val.")

        # Urban100: flat clean images, noise added at runtime
        urban100_path = getattr(opt, 'urban100_path', 'test/denoise/urban100/')
        if os.path.isdir(urban100_path):
            for sigma, de_id in zip([15, 25, 50], [0, 1, 2]):
                ds = DenoiseTestDataset(opt, denoise_dir=urban100_path)
                ds.set_sigma(sigma)
                loaders.append(DataLoader(ds, batch_size=1, pin_memory=True,
                                          shuffle=False, num_workers=0))
                names.append(f'denoise_urban100_s{sigma}')
                de_ids.append(de_id)
        else:
            print(f"[val] urban100_path not found ({urban100_path}) — skipping Urban100 val.")

    # ── Derain ──────────────────────────────────────────────────────────────
    if 'derain' in active:
        if os.path.isdir(os.path.join(opt.derain_path, 'input')):
            ds = DerainDehazeDataset(opt, task='derain')
            loaders.append(DataLoader(ds, batch_size=1, pin_memory=True,
                                      shuffle=False, num_workers=0))
            names.append('derain')
            de_ids.append(3)
        else:
            print(f"[val] derain_path/input not found ({opt.derain_path}) — skipping derain val.")

    # ── Dehaze ───────────────────────────────────────────────────────────────
    if 'dehaze' in active:
        if os.path.isdir(os.path.join(opt.dehaze_path, 'input')):
            ds = DerainDehazeDataset(opt, task='dehaze')
            loaders.append(DataLoader(ds, batch_size=1, pin_memory=True,
                                      shuffle=False, num_workers=0))
            names.append('dehaze')
            de_ids.append(4)
        else:
            print(f"[val] dehaze_path/input not found ({opt.dehaze_path}) — skipping dehaze val.")

    return loaders, names, de_ids


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    print("Options")
    print(opt)
    if getattr(opt, 'seed', None) is not None:
        pl.seed_everything(opt.seed, workers=True)
    if opt.wblogger is not None:
        run_name = opt.run_name or opt.wblogger
        logger = WandbLogger(project=opt.wblogger, name=run_name)
    else:
        log_name = opt.run_name or os.path.basename(opt.ckpt_dir.rstrip('/\\')) or "wafir"
        logger = TensorBoardLogger(save_dir="logs/", name=log_name)

    trainset           = PromptTrainDataset(opt)
    # saves every epoch (all checkpoints by default; --save_top_k 1 keeps only the latest + last.ckpt)
    top_k = getattr(opt, 'save_top_k', -1)
    # keeping K>1 checkpoints needs a ranking quantity: rank by epoch -> keeps the K most recent
    rank_kw = dict(monitor='epoch', mode='max') if top_k > 1 else {}
    # save_on_train_epoch_end=True is REQUIRED: with validation off, check_val_every_n_epoch != 1 and
    # Lightning would otherwise defer saving to a validation end that never happens (no ckpt at all).
    checkpoint_callback = ModelCheckpoint(dirpath=opt.ckpt_dir, every_n_epochs=1,
                                          save_top_k=top_k, save_last=True,
                                          save_on_train_epoch_end=True, **rank_kw)
    # saves single best checkpoint by average PSNR across all val tasks
    best_ckpt_callback  = ModelCheckpoint(
        dirpath=opt.ckpt_dir,
        filename='best',
        monitor='val/psnr_task_avg' if getattr(opt, 'ckpt_monitor', 'psnr_avg') == 'task_avg' else 'val/psnr_avg',
        mode='max',
        save_top_k=1,
        verbose=True,
    )
    trainloader        = DataLoader(trainset, batch_size=opt.batch_size, pin_memory=True,
                                    shuffle=True, drop_last=True, num_workers=opt.num_workers)

    if opt.val_freq > 0:
        val_loaders, val_names, val_de_ids = make_val_loaders(opt)
    else:
        print("[val] --val_freq 0: validation disabled (report the final checkpoint, last.ckpt).")
        val_loaders, val_names, val_de_ids = [], [], []

    model = WaFIRModel()
    model.val_loader_names  = val_names    # tell validation_step the name for each loader
    model.val_loader_de_ids = val_de_ids   # A13: de_id per loader for deg_label routing

    strategy = "ddp_find_unused_parameters_true" if opt.num_gpus > 1 else "auto"

    trainer = pl.Trainer(
        max_epochs=opt.epochs,
        accelerator="gpu",
        devices=opt.num_gpus,
        strategy=strategy,
        precision="bf16-mixed",
        logger=logger,
        callbacks=[checkpoint_callback, best_ckpt_callback] if val_loaders else [checkpoint_callback],
        check_val_every_n_epoch=opt.val_freq if val_loaders else opt.epochs + 1,
        gradient_clip_val=1.0,
        accumulate_grad_batches=getattr(opt, 'accum_grad', 1),
    )

    ckpt_path = opt.resume_ckpt if opt.resume_ckpt else None

    if val_loaders:
        trainer.fit(model=model, train_dataloaders=trainloader, val_dataloaders=val_loaders, ckpt_path=ckpt_path)
    else:
        print("[val] No validation datasets found — training without validation.")
        trainer.fit(model=model, train_dataloaders=trainloader, ckpt_path=ckpt_path)


if __name__ == '__main__':
    main()

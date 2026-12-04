import argparse
import csv
import inspect
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

import lightning.pytorch as pl

from net.model_v0_ablation import WaFIR
from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset, CDD11Dataset
from utils.image_io import save_image_tensor


# ---------------------------------------------------------------------------
# Model  (supports spmoe_layers=0 → vanilla PromptIR, 1-3 → WaFIR)
# ---------------------------------------------------------------------------

class WaFIRModel(pl.LightningModule):
    def __init__(self, spmoe_layers=3, spmoe_top_k=2, spmoe_encoder=False,
                 no_router_prompt=False, no_phase_mod=False,
                 no_cross_subband=False, no_haar=False, no_spectral_desc=False,
                 cross_subband_mode='legacy',
                 routing_mode='learned', num_deg_classes=5,
                 spmoe_version=1, spmoe_replace_dim=False, spmoe_replace_dim_levels='123', spmoe_route_grid=2,
                 slim_dim_levels='', slim_dim_ratio=4, prompt_size_cap=0, drop_dead_layers=False,
                 no_dim_levels='', token_mixer='mdta', token_mixer_scope='all',
                 mixer_experts=4, mixer_no_desc=False, mixer_gumbel=False, dim=48,
                 spmoe_affine=False, spmoe_desc_energy=False,
                 ffn_expansion=2.66, num_blocks=(4, 6, 6, 8),
                 spmoe_radial_bins=8, spmoe_angular_bins=3, spmoe_gain_rank=4,
                 spmoe_expert_hidden=64, spmoe_per_subband_pool=False,
                 spmoe_no_desc_in_expert=False, phys_head=False, swr_blocks=0, swr_rho=0.2, swr_ws=8):
        super().__init__()
        valid  = inspect.signature(WaFIR.__init__).parameters
        kwargs = dict(decoder=True, spmoe_layers=spmoe_layers)
        # WaFIR-v2 options (only forwarded when the model class knows them)
        v2 = dict(spmoe_version=spmoe_version, spmoe_replace_dim=spmoe_replace_dim,
                  spmoe_replace_dim_levels=spmoe_replace_dim_levels,
                  slim_dim_levels=slim_dim_levels, slim_dim_ratio=slim_dim_ratio,
                  prompt_size_cap=prompt_size_cap, drop_dead_layers=drop_dead_layers,
                  no_dim_levels=no_dim_levels, token_mixer=token_mixer,
                  spmoe_affine=spmoe_affine, spmoe_desc_energy=spmoe_desc_energy,
                  token_mixer_scope=token_mixer_scope,
                  mixer_experts=mixer_experts, mixer_no_desc=mixer_no_desc, mixer_gumbel=mixer_gumbel, dim=dim, phys_head=phys_head, swr_blocks=swr_blocks, swr_rho=swr_rho, swr_ws=swr_ws,
                  spmoe_route_grid=spmoe_route_grid, spmoe_radial_bins=spmoe_radial_bins,
                  spmoe_angular_bins=spmoe_angular_bins, spmoe_gain_rank=spmoe_gain_rank,
                  spmoe_expert_hidden=spmoe_expert_hidden,
                  spmoe_shared_pool=not spmoe_per_subband_pool,
                  spmoe_desc_in_expert=not spmoe_no_desc_in_expert)
        for k, v in v2.items():
            if k in valid:
                kwargs[k] = v
        if 'spmoe_top_k' in valid:
            kwargs['spmoe_top_k'] = spmoe_top_k
        if 'spmoe_encoder' in valid:
            kwargs['spmoe_encoder'] = spmoe_encoder
        if 'spmoe_router_use_prompt' in valid:
            kwargs['spmoe_router_use_prompt'] = not no_router_prompt
        if 'spmoe_use_phase_mod' in valid:
            kwargs['spmoe_use_phase_mod'] = not no_phase_mod
        if 'spmoe_use_cross_subband' in valid:
            kwargs['spmoe_use_cross_subband'] = not no_cross_subband
        if 'spmoe_cross_subband_mode' in valid:
            kwargs['spmoe_cross_subband_mode'] = cross_subband_mode
        if 'spmoe_use_haar' in valid:
            kwargs['spmoe_use_haar'] = not no_haar
        if 'spmoe_router_use_desc' in valid:
            kwargs['spmoe_router_use_desc'] = not no_spectral_desc
        if 'spmoe_routing_mode' in valid:
            kwargs['spmoe_routing_mode'] = routing_mode
        if 'spmoe_num_classes' in valid:
            kwargs['spmoe_num_classes'] = num_deg_classes
        kwargs['ffn_expansion_factor'] = ffn_expansion
        kwargs['num_blocks'] = list(num_blocks)
        self.net = WaFIR(**kwargs)
        self.loss_fn = nn.L1Loss()

    def forward(self, x, deg_label=None):
        return self.net(x, deg_label=deg_label)


# ---------------------------------------------------------------------------
# PSNR / SSIM  (no val_utils / skvideo dependency)
# ---------------------------------------------------------------------------

class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = self.avg = self.sum = self.count = 0.0

    def update(self, val, n=1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count


def compute_psnr_ssim(restored, clean):
    """restored, clean: Tensor [B,C,H,W] in [0,1]. Returns (psnr, ssim, B)."""
    restored = restored.detach().cpu().numpy().clip(0, 1).transpose(0, 2, 3, 1)
    clean    = clean.detach().cpu().numpy().clip(0, 1).transpose(0, 2, 3, 1)
    psnr = ssim = 0.0
    B = restored.shape[0]
    for i in range(B):
        psnr += peak_signal_noise_ratio(clean[i], restored[i], data_range=1.0)
        ssim += structural_similarity(clean[i], restored[i], data_range=1.0,
                                      channel_axis=2, win_size=7)
    return psnr / B, ssim / B, B


def write_per_image(task, name, psnr, ssim):
    """Append one row to --per_image_csv (no-op when the flag is empty)."""
    path = testopt.per_image_csv
    if not path:
        return
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    new_file = not os.path.isfile(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(['ckpt', 'task', 'name', 'psnr', 'ssim'])
        w.writerow([testopt.ckpt_name, task, name, '%.6f' % psnr, '%.6f' % ssim])


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def test_Denoise(net, dataset, sigma=15, device=None, deg_label_id=None, tag='bsd68'):
    if device is None:
        device = next(net.parameters()).device
    output_path = os.path.join(testopt.output_path, 'denoise', str(sigma))
    os.makedirs(output_path, exist_ok=True)

    dataset.set_sigma(sigma)
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True,
                            shuffle=False, num_workers=0)
    psnr = AverageMeter()
    ssim = AverageMeter()

    with torch.no_grad():
        for ([clean_name], degrad_patch, clean_patch) in tqdm(testloader):
            degrad_patch = degrad_patch.to(device)
            clean_patch  = clean_patch.to(device)
            _, _, H, W = degrad_patch.shape
            pad_h = (16 - H % 16) % 16
            pad_w = (16 - W % 16) % 16
            if pad_h or pad_w:
                degrad_patch = F.pad(degrad_patch, (0, pad_w, 0, pad_h), mode='reflect')
            label = (torch.tensor([deg_label_id], device=device, dtype=torch.long)
                     if deg_label_id is not None else None)
            restored = net(degrad_patch, deg_label=label)
            if pad_h or pad_w:
                restored = restored[:, :, :H, :W]
            restored = torch.clamp(restored, 0, 1)
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)
            psnr.update(temp_psnr, N)
            ssim.update(temp_ssim, N)
            write_per_image('denoise_%s_s%d' % (tag, sigma), clean_name[0], temp_psnr, temp_ssim)
            if not testopt.no_save:
                save_image_tensor(restored, os.path.join(output_path, clean_name[0] + '.png'))

    print("Denoise sigma=%d:  PSNR=%.4f  SSIM=%.4f" % (sigma, psnr.avg, ssim.avg))


def test_Derain_Dehaze(net, dataset, task="derain", device=None, deg_label_id=None):
    if device is None:
        device = next(net.parameters()).device
    output_path = os.path.join(testopt.output_path, task)
    os.makedirs(output_path, exist_ok=True)

    dataset.set_dataset(task)
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True,
                            shuffle=False, num_workers=0)
    psnr = AverageMeter()
    ssim = AverageMeter()

    with torch.no_grad():
        for ([degraded_name], degrad_patch, clean_patch) in tqdm(testloader):
            degrad_patch = degrad_patch.to(device)
            clean_patch  = clean_patch.to(device)
            _, _, H, W = degrad_patch.shape
            pad_h = (16 - H % 16) % 16
            pad_w = (16 - W % 16) % 16
            if pad_h or pad_w:
                degrad_patch = F.pad(degrad_patch, (0, pad_w, 0, pad_h), mode='reflect')
            label = (torch.tensor([deg_label_id], device=device, dtype=torch.long)
                     if deg_label_id is not None else None)
            restored = net(degrad_patch, deg_label=label)
            if pad_h or pad_w:
                restored = restored[:, :, :H, :W]
            restored = torch.clamp(restored, 0, 1)
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)
            psnr.update(temp_psnr, N)
            ssim.update(temp_ssim, N)
            write_per_image(task, degraded_name[0], temp_psnr, temp_ssim)
            if not testopt.no_save:
                save_image_tensor(restored, os.path.join(output_path, degraded_name[0] + '.png'))

    print("%-12s  PSNR=%.4f  SSIM=%.4f" % (task, psnr.avg, ssim.avg))


def test_CDD11(net, root, device=None, max_imgs=0):
    """Blind zero-shot test on CDD-11: every sub-folder of root except clear/ is one condition, GT in clear/.
    No degradation label is passed. Per-image rows go to --per_image_csv with task cdd11_<condition>."""
    if device is None:
        device = next(net.parameters()).device
    conds = sorted(d for d in os.listdir(root) if d != 'clear' and os.path.isdir(os.path.join(root, d)))
    results = {}
    with torch.no_grad():
        for cond in conds:
            ds = CDD11Dataset(root, cond)
            if max_imgs:
                ds.ids = ds.ids[:max_imgs]
            loader = DataLoader(ds, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)
            psnr, ssim = AverageMeter(), AverageMeter()
            for ([name], degrad_patch, clean_patch) in tqdm(loader, desc=cond):
                degrad_patch = degrad_patch.to(device)
                clean_patch = clean_patch.to(device)
                restored = torch.clamp(net(degrad_patch, deg_label=None), 0, 1)
                p_, s_, N = compute_psnr_ssim(restored, clean_patch)
                psnr.update(p_, N)
                ssim.update(s_, N)
                write_per_image('cdd11_' + cond, name[0], p_, s_)
                if not testopt.no_save:
                    out_dir = os.path.join(testopt.output_path, 'cdd11', cond)
                    os.makedirs(out_dir, exist_ok=True)
                    save_image_tensor(restored, os.path.join(out_dir, name[0] + '.png'))
            results[cond] = (psnr.avg, ssim.avg)
            print("CDD11 %-14s  PSNR=%.4f  SSIM=%.4f" % (cond, psnr.avg, ssim.avg))
    allp = np.mean([v[0] for v in results.values()]); alls = np.mean([v[1] for v in results.values()])
    print("CDD11 %-14s  PSNR=%.4f  SSIM=%.4f" % ('mean_all', allp, alls))
    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda',          type=int, default=0)
    parser.add_argument('--mode',          type=int, default=3,
                        help='0=denoise  1=derain  2=dehaze  3=all-in-one (3 degr.)  5=blind  '
                             '6=all-in-one (5 degr.: BSD68, Rain100L, SOTS, GoPro, LOL)  7=GoPro  8=LOL  '
                             '9=CDD-11 zero-shot (blind, all 11 conditions)')
    parser.add_argument('--cdd11_path',    type=str, default='test/Appendix/CDD11/', help='CDD-11 test: clear/ + one folder per condition')
    parser.add_argument('--cdd11_max_imgs', type=int, default=0, help='>0: first N images per condition (quick check)')
    parser.add_argument('--gopro_path',    type=str, default='test/Main/deblur/gopro/', help='GoPro test: input/ + target/')
    parser.add_argument('--lol_path',      type=str, default='test/Main/enhance/lol/',  help='LOL test: input/ + target/')
    parser.add_argument('--blind_path',    type=str, default='test/realnoise/',
                        help='folder of images for blind restoration (mode=5, no GT needed)')
    parser.add_argument('--denoise_path',  type=str, default='test/denoise/bsd68/')
    parser.add_argument('--urban100_path', type=str, default='test/denoise/urban100/')
    parser.add_argument('--derain_path',   type=str, default='test/derain/Rain100L/')
    parser.add_argument('--dehaze_path',   type=str, default='test/dehaze/')
    parser.add_argument('--output_path',   type=str, default='output/')
    parser.add_argument('--ckpt_name',     type=str, default='model.ckpt',
                        help='filename inside ckpt/ or a full path')
    parser.add_argument('--spmoe_layers',  type=int, default=3, choices=[0, 1, 2, 3],
                        help='0=PromptIR baseline  1-3=WaFIR (must match training)')
    parser.add_argument('--spmoe_top_k',   type=int, default=2)
    parser.add_argument('--spmoe_encoder', action='store_true',
                        help='A_enc: encoder SPMoE (must match training)')
    parser.add_argument('--no_router_prompt', action='store_true',
                        help='A14: descriptor-only router (must match training)')
    parser.add_argument('--no_phase_mod', action='store_true',
                        help='A4: magnitude-only FourierExpert (must match training)')
    parser.add_argument('--no_cross_subband', action='store_true',
                        help='A7: disable cross-subband interaction (must match training)')
    parser.add_argument('--no_haar', action='store_true',
                        help='A9: replace Haar DWT with avg-pool (must match training)')
    parser.add_argument('--cross_subband_mode', type=str, default='legacy', choices=['legacy', 'interleave'],
                        help='cross-subband conv wiring (must match training; legacy for pre-2026-09-25 ckpts)')
    parser.add_argument('--no_spectral_desc', action='store_true',
                        help='A12: prompt-only router, no spectral descriptor (must match training)')
    parser.add_argument('--routing_mode', type=str, default='learned',
                        choices=['learned', 'random', 'deg_label'],
                        help='A13: deg_label=oracle one-hot GT label routing')
    parser.add_argument('--num_deg_classes', type=int, default=5,
                        help='A13: number of degradation classes')
    # WaFIR-v2 (must match training)
    parser.add_argument('--spmoe_version', type=int, default=1, choices=[1, 2])
    parser.add_argument('--spmoe_replace_dim', action='store_true')
    parser.add_argument('--spmoe_replace_dim_levels', type=str, default='123')
    parser.add_argument('--slim_dim_levels', type=str, default='')
    parser.add_argument('--slim_dim_ratio', type=int, default=4)
    parser.add_argument('--prompt_size_cap', type=int, default=0)
    parser.add_argument('--drop_dead_layers', action='store_true')
    parser.add_argument('--no_dim_levels', type=str, default='')
    parser.add_argument('--token_mixer', type=str, default='mdta', choices=['mdta', 'spectral', 'none', 'uniform', 'static', 'dwconv', 'pool', 'gfnet'])
    parser.add_argument('--spmoe_affine', action='store_true')
    parser.add_argument('--spmoe_desc_energy', action='store_true')
    parser.add_argument('--token_mixer_scope', type=str, default='all', choices=['all', 'latent'])
    parser.add_argument('--mixer_experts', type=int, default=4)
    parser.add_argument('--mixer_no_desc', action='store_true')
    parser.add_argument('--mixer_gumbel', action='store_true')
    parser.add_argument('--phys_head', action='store_true')
    parser.add_argument('--swr_blocks', type=int, default=0)
    parser.add_argument('--swr_rho', type=float, default=0.2)
    parser.add_argument('--swr_ws', type=int, default=8)
    parser.add_argument('--dim', type=int, default=48)
    parser.add_argument('--ffn_expansion', type=float, default=2.66)
    parser.add_argument('--num_blocks', type=int, nargs=4, default=[4, 6, 6, 8])
    parser.add_argument('--spmoe_route_grid', type=int, default=2)
    parser.add_argument('--spmoe_radial_bins', type=int, default=8)
    parser.add_argument('--spmoe_angular_bins', type=int, default=3)
    parser.add_argument('--spmoe_gain_rank', type=int, default=4)
    parser.add_argument('--spmoe_expert_hidden', type=int, default=64)
    parser.add_argument('--spmoe_per_subband_pool', action='store_true')
    parser.add_argument('--spmoe_no_desc_in_expert', action='store_true')
    parser.add_argument('--per_image_csv', type=str, default='',
                        help='append per-image rows (ckpt,task,name,psnr,ssim) to this CSV')
    parser.add_argument('--no_save', action='store_true',
                        help='do not write restored images')
    testopt = parser.parse_args()

    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.set_device(testopt.cuda)
        device = torch.device(f'cuda:{testopt.cuda}')
    else:
        device = torch.device('cpu')

    ckpt_path = (testopt.ckpt_name if os.path.isabs(testopt.ckpt_name)
                 else os.path.join('ckpt', testopt.ckpt_name))
    print("CKPT         : {}".format(ckpt_path))
    print("spmoe_layers : {}".format(testopt.spmoe_layers))
    print("device       : {}".format(device))

    # ── Load checkpoint ───────────────────────────────────────────────────────
    raw    = torch.load(ckpt_path, map_location=device, weights_only=False)
    net    = WaFIRModel(spmoe_layers=testopt.spmoe_layers,
                           spmoe_top_k=testopt.spmoe_top_k,
                           spmoe_encoder=testopt.spmoe_encoder,
                           no_router_prompt=testopt.no_router_prompt,
                           no_phase_mod=testopt.no_phase_mod,
                           no_cross_subband=testopt.no_cross_subband,
                           cross_subband_mode=testopt.cross_subband_mode,
                           no_haar=testopt.no_haar,
                           no_spectral_desc=testopt.no_spectral_desc,
                           routing_mode=testopt.routing_mode,
                           num_deg_classes=testopt.num_deg_classes,
                           spmoe_version=testopt.spmoe_version,
                           spmoe_replace_dim=testopt.spmoe_replace_dim,
                           spmoe_replace_dim_levels=testopt.spmoe_replace_dim_levels,
                           slim_dim_levels=testopt.slim_dim_levels, slim_dim_ratio=testopt.slim_dim_ratio,
                           prompt_size_cap=testopt.prompt_size_cap, drop_dead_layers=testopt.drop_dead_layers,
                           no_dim_levels=testopt.no_dim_levels,
                           token_mixer=testopt.token_mixer, token_mixer_scope=testopt.token_mixer_scope,
                           mixer_experts=testopt.mixer_experts, mixer_no_desc=testopt.mixer_no_desc, mixer_gumbel=testopt.mixer_gumbel, dim=testopt.dim,
                           spmoe_affine=testopt.spmoe_affine, spmoe_desc_energy=testopt.spmoe_desc_energy,
                           ffn_expansion=testopt.ffn_expansion, num_blocks=testopt.num_blocks,
                           spmoe_route_grid=testopt.spmoe_route_grid,
                           spmoe_radial_bins=testopt.spmoe_radial_bins,
                           spmoe_angular_bins=testopt.spmoe_angular_bins,
                           spmoe_gain_rank=testopt.spmoe_gain_rank,
                           spmoe_expert_hidden=testopt.spmoe_expert_hidden,
                           spmoe_per_subband_pool=testopt.spmoe_per_subband_pool,
                           spmoe_no_desc_in_expert=testopt.spmoe_no_desc_in_expert,
                           phys_head=getattr(testopt, 'phys_head', False), swr_blocks=getattr(testopt, 'swr_blocks', 0), swr_rho=getattr(testopt, 'swr_rho', 0.2), swr_ws=getattr(testopt, 'swr_ws', 8))

    # A13 label map: denoise_15=0, denoise_25=1, denoise_50=2, derain=3, dehaze=4
    _use_deg_label = (testopt.routing_mode == 'deg_label')
    def _label(lid): return lid if _use_deg_label else None
    missing, unexpected = net.load_state_dict(raw['state_dict'], strict=False)
    if unexpected:
        print(f"[ckpt] Ignored {len(unexpected)} unexpected key(s): {unexpected[:3]}{'...' if len(unexpected)>3 else ''}")
    if missing:
        print(f"[ckpt] WARNING: {len(missing)} missing key(s)!")
    net = net.to(device).float()
    net.eval()

    # A13 label map: denoise_15=0, denoise_25=1, denoise_50=2, derain=3, dehaze=4
    SIGMA_LABEL = {15: 0, 25: 1, 50: 2, 60: 2}   # sigma 60 treated as class 2 (closest)

    # ── Mode 0: Denoise BSD68 ────────────────────────────────────────────────
    if testopt.mode == 0:
        denoise_set = DenoiseTestDataset(testopt, denoise_dir=testopt.denoise_path)
        for sigma in [15, 25, 50, 60]:
            print(f'Testing BSD68 sigma={sigma} ...')
            test_Denoise(net, denoise_set, sigma=sigma, device=device,
                         deg_label_id=_label(SIGMA_LABEL[sigma]))

    # ── Mode 1: Derain ────────────────────────────────────────────────────────
    elif testopt.mode == 1:
        derain_set = DerainDehazeDataset(testopt, task='derain')
        print('Testing Rain100L ...')
        test_Derain_Dehaze(net, derain_set, task='derain', device=device,
                           deg_label_id=_label(3))

    # ── Mode 2: Dehaze ────────────────────────────────────────────────────────
    elif testopt.mode == 2:
        dehaze_set = DerainDehazeDataset(testopt, task='dehaze')
        print('Testing dehaze ...')
        test_Derain_Dehaze(net, dehaze_set, task='dehaze', device=device,
                           deg_label_id=_label(4))

    # ── Mode 3: All-in-one ────────────────────────────────────────────────────
    elif testopt.mode == 3:
        # BSD68
        bsd68_set = DenoiseTestDataset(testopt, denoise_dir=testopt.denoise_path)
        for sigma in [15, 25, 50, 60]:
            print(f'Testing BSD68 sigma={sigma} ...')
            test_Denoise(net, bsd68_set, sigma=sigma, device=device,
                         deg_label_id=_label(SIGMA_LABEL[sigma]))

        # Urban100
        if os.path.isdir(testopt.urban100_path):
            urban_set = DenoiseTestDataset(testopt, denoise_dir=testopt.urban100_path)
            for sigma in [15, 25, 50, 60]:
                print(f'Testing Urban100 sigma={sigma} ...')
                test_Denoise(net, urban_set, sigma=sigma, device=device,
                             deg_label_id=_label(SIGMA_LABEL[sigma]), tag='urban100')

        # Derain
        derain_set = DerainDehazeDataset(testopt, task='derain')
        print('Testing derain ...')
        test_Derain_Dehaze(net, derain_set, task='derain', device=device,
                           deg_label_id=_label(3))

        # Dehaze
        dehaze_set = DerainDehazeDataset(testopt, task='dehaze')
        print('Testing dehaze ...')
        test_Derain_Dehaze(net, dehaze_set, task='dehaze', device=device,
                           deg_label_id=_label(4))

    # ── Mode 6: five-degradation all-in-one (IDR / AdaIR / MoCE-IR protocol) ──
    # ── Mode 7 / 8: GoPro / LOL only ──────────────────────────────────────────
    elif testopt.mode in (6, 7, 8):
        if testopt.mode == 6:
            bsd68_set = DenoiseTestDataset(testopt, denoise_dir=testopt.denoise_path)
            for sigma in [15, 25, 50]:
                print(f'Testing BSD68 sigma={sigma} ...')
                test_Denoise(net, bsd68_set, sigma=sigma, device=device,
                             deg_label_id=_label(SIGMA_LABEL[sigma]))
            print('Testing derain ...')
            test_Derain_Dehaze(net, DerainDehazeDataset(testopt, task='derain'), task='derain', device=device,
                               deg_label_id=_label(3))
            print('Testing dehaze ...')
            test_Derain_Dehaze(net, DerainDehazeDataset(testopt, task='dehaze'), task='dehaze', device=device,
                               deg_label_id=_label(4))
        if testopt.mode in (6, 7):
            print('Testing GoPro ...')
            test_Derain_Dehaze(net, DerainDehazeDataset(testopt, task='deblur'), task='deblur', device=device)
        if testopt.mode in (6, 8):
            print('Testing LOL ...')
            test_Derain_Dehaze(net, DerainDehazeDataset(testopt, task='enhance'), task='enhance', device=device)

    # ── Mode 9: CDD-11 zero-shot, blind (no degradation label) ─────────────────
    elif testopt.mode == 9:
        test_CDD11(net, testopt.cdd11_path, device=device, max_imgs=testopt.cdd11_max_imgs)

    # ── Mode 5: Blind restoration (no GT, qualitative only) ──────────────────
    elif testopt.mode == 5:
        IMG_EXTS = ('.png', '.jpg', '.jpeg', '.bmp')
        blind_dir = testopt.blind_path
        if not os.path.isdir(blind_dir):
            print(f'ERROR: blind_path not found: {blind_dir}')
        else:
            output_path = os.path.join(testopt.output_path, 'blind')
            os.makedirs(output_path, exist_ok=True)
            files = sorted([f for f in os.listdir(blind_dir)
                            if f.lower().endswith(IMG_EXTS)])
            print(f'Blind restore: {len(files)} images from {blind_dir}')
            from torchvision.transforms import ToTensor
            to_tensor = ToTensor()
            with torch.no_grad():
                for fname in tqdm(files):
                    from PIL import Image
                    img = np.array(Image.open(os.path.join(blind_dir, fname)).convert('RGB'))
                    degrad = to_tensor(img).unsqueeze(0).to(device).float()
                    _, _, H, W = degrad.shape
                    pad_h = (16 - H % 16) % 16
                    pad_w = (16 - W % 16) % 16
                    if pad_h or pad_w:
                        degrad = F.pad(degrad, (0, pad_w, 0, pad_h), mode='reflect')
                    restored = net(degrad)
                    if pad_h or pad_w:
                        restored = restored[:, :, :H, :W]
                    restored = torch.clamp(restored, 0, 1)
                    out_name = os.path.splitext(fname)[0] + '.png'
                    save_image_tensor(restored, os.path.join(output_path, out_name))
            print(f'Saved to {output_path}/')

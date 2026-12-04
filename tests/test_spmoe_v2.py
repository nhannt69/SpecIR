"""Unit tests for WaFIR-v2 (net/spectral_moe_v2.py + model wiring).

Run: python tests/test_spmoe_v2.py   (or pytest tests/test_spmoe_v2.py)
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from net.spectral_moe_v2 import (SpectralDescriptorV2, SpectralGainExpertPool,
                                 SpectralRouterV2, SpectralMoEBlockV2)
from net.model_v0_ablation import WaFIR

torch.manual_seed(0)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


# ── descriptor ──────────────────────────────────────────────────────────────

def test_descriptor_shape_and_scale_invariance():
    d = SpectralDescriptorV2()
    x = torch.randn(3, 5, 9, 7)                      # odd sizes on purpose
    a = d(x)
    b = d(3.7 * x)
    assert a.shape == (3, 6)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_descriptor_ranges_and_physics():
    d = SpectralDescriptorV2()
    H = W = 32
    noise = torch.randn(1, 3, H, W)
    const = torch.ones(1, 3, H, W) * 0.5
    yy = torch.arange(H).float().view(1, 1, H, 1).expand(1, 3, H, W)
    xx = torch.arange(W).float().view(1, 1, 1, W).expand(1, 3, H, W)
    v_stripes = torch.sin(xx * 2 * math.pi / 4)      # vertical streaks (vary along x)
    h_stripes = torch.sin(yy * 2 * math.pi / 4)      # horizontal streaks (vary along y)
    smooth = torch.sin(xx * 2 * math.pi / W) + torch.cos(yy * 2 * math.pi / W)

    dn, dc, dv, dh, ds = (d(t)[0] for t in (noise, const, v_stripes, h_stripes, smooth))
    for t in (dn, dc, dv, dh, ds):
        assert 0.0 <= t[0] <= 1.0 + 1e-6            # entropy
        assert 0.0 <= t[1] <= 1.0 + 1e-6            # flatness
        assert 0.0 <= t[2] <= 1.0 + 1e-6            # dc ratio
        assert -1.0 - 1e-6 <= t[3] <= 1.0 + 1e-6    # low/high balance
        assert -1.0 - 1e-6 <= t[4] <= 1.0 + 1e-6    # anisotropy
        assert 0.0 <= t[5] <= 1.0 + 1e-6            # centroid
    assert dn[0] > ds[0] > 0                         # noise is spectrally flatter than a smooth image
    assert dn[1] > ds[1]
    assert dc[2] > 0.99                              # constant image is all DC
    assert dv[4] < -0.9 and dh[4] > 0.9              # anisotropy sign convention
    assert ds[3] > dn[3]                             # smooth image is low-frequency dominated
    assert dn[5] > ds[5]                             # noise has a higher radial centroid


def test_descriptor_matches_full_spectrum_entropy():
    """Half-spectrum weighting must reproduce the full-spectrum entropy."""
    d = SpectralDescriptorV2()
    x = torch.randn(2, 1, 8, 6)
    ent = d(x)[:, 0]
    Pf = torch.fft.fft2(x.float(), norm='ortho').abs() ** 2
    p = Pf / Pf.sum(dim=(-2, -1), keepdim=True)
    ref = -(p * torch.log(p + 1e-8)).sum(dim=(-2, -1)) / math.log(8 * 6)
    assert torch.allclose(ent, ref[:, 0], atol=1e-4), (ent, ref)


# ── expert pool ─────────────────────────────────────────────────────────────

def _pool(**kw):
    torch.manual_seed(0)
    args = dict(num_experts=4, channels=6, cond_dim=10, radial_bins=4, angular_bins=3, rank=2, hidden=8)
    args.update(kw)
    return SpectralGainExpertPool(**args)


def test_pool_identity_at_init_and_shapes():
    e = _pool()
    x = torch.randn(2, 6, 9, 7)
    cond = torch.randn(2, 10)
    outs = e(x, cond)
    assert outs.shape == (2, 4, 6, 9, 7)
    for k in range(4):
        assert torch.allclose(outs[:, k], x, atol=1e-5)
    g = e.gain(cond, 9, 7)
    assert g.shape == (2, 4, 6, 9, 4)                # fW = 7//2 + 1
    assert torch.allclose(g, torch.ones_like(g))


def test_pool_gain_bounded_selective_and_expert_specific():
    e = _pool()
    torch.nn.init.normal_(e.w2, std=1.0)
    cond = torch.randn(2, 10)
    g = e.gain(cond, 16, 16)
    assert g.min() > 0 and g.max() < 2
    assert g[0, 0, 0].std() > 1e-3                   # varies over the frequency grid
    assert not torch.allclose(g[:, 0], g[:, 1])      # experts differ


def test_pool_matches_per_expert_reference():
    """Batched einsum == independent per-expert MLPs."""
    e = _pool()
    torch.nn.init.normal_(e.w2, std=0.5); torch.nn.init.normal_(e.b2, std=0.5)
    cond = torch.randn(3, 10)
    prof = e.profile(cond)                           # [3, 4, 6, 4, 3]
    for k in range(4):
        h = torch.nn.functional.gelu(cond @ e.w1[k] + e.b1[k])
        basis = (h @ e.w2[k] + e.b2[k]).view(3, 2, 4, 3)
        ref = torch.einsum('cr,nrkt->nckt', e.mix[k], basis)
        assert torch.allclose(prof[:, k], ref, atol=1e-5)


def test_pool_preserves_phase():
    e = _pool(num_experts=2, channels=2, cond_dim=4)
    torch.nn.init.normal_(e.w2, std=1.0)
    x = torch.randn(1, 2, 16, 16)
    cond = torch.randn(1, 4)
    spec = torch.fft.rfft2(x, norm='ortho')
    g = e.gain(cond, 16, 16)[:, 0]
    out = torch.fft.irfft2(spec * g, s=(16, 16), norm='ortho')
    ph_in, ph_out = torch.angle(spec), torch.angle(torch.fft.rfft2(out, norm='ortho'))
    mask = spec.abs() > 1e-3
    assert torch.allclose(ph_in[mask], ph_out[mask], atol=1e-4)


# ── router ──────────────────────────────────────────────────────────────────

def test_router_topk_and_shared():
    r = SpectralRouterV2(num_experts=4, desc_dim=6, prompt_channels=8, top_k=2).eval()
    desc = torch.randn(5, 6)
    sub = torch.tensor([0, 1, 2, 3, 0])
    p = torch.randn(5, 8)
    w = r(desc, sub, p)
    assert w.shape == (5, 4)
    assert torch.allclose(w.sum(1), torch.ones(5), atol=1e-5)
    assert ((w > 1e-3).sum(1) == 2).all()
    w0 = r(desc[:1], torch.tensor([0]), p[:1])
    w1 = r(desc[:1], torch.tensor([3]), p[:1])
    assert not torch.allclose(w0, w1)                # subband embedding changes the decision


# ── block ───────────────────────────────────────────────────────────────────

def _blk(**kw):
    torch.manual_seed(0)
    args = dict(channels=8, prompt_channels=16, num_experts=4, top_k=2, route_grid=2,
                radial_bins=4, angular_bins=3, gain_rank=2, expert_hidden=8)
    args.update(kw)
    return SpectralMoEBlockV2(**args)


def test_block_identity_at_init_odd_sizes_and_aux():
    blk = _blk().eval()
    for H, W in ((16, 16), (13, 11), (6, 9)):
        x = torch.randn(2, 8, H, W)
        p = torch.randn(2, 16, 5, 5)
        out, aux = blk(x, p, return_aux=True)
        assert out.shape == x.shape
        assert torch.allclose(out, x, atol=1e-6)            # gamma = 0
        assert torch.isfinite(aux['load_balance_loss']).all()
        assert len(aux['expert_weights']) == 4
        assert aux['expert_weights'][0].shape == (2 * 4, 4)  # B*R*R windows


def test_block_backward_and_param_count():
    blk = _blk().train()
    x = torch.randn(2, 8, 16, 16, requires_grad=True)
    p = torch.randn(2, 16, 4, 4)
    out, aux = blk(x, p, return_aux=True)
    (out.mean() + aux['load_balance_loss']).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert blk.gamma.grad is not None and blk.experts.w2.grad is not None
    assert blk.experts.num_experts == 4                      # shared pool: 4 experts, not 16
    blk_sep = _blk(shared_pool=False)
    assert blk_sep.experts.num_experts == 16
    assert n_params(blk_sep) > n_params(blk)


def test_block_blend_equals_manual_reference():
    """Batched subband/expert path == explicit loop over subbands and experts (gamma set to 1)."""
    blk = _blk(route_grid=1).eval()
    torch.nn.init.normal_(blk.experts.w2, std=0.5)
    torch.nn.init.normal_(blk.experts.refine_dw.weight, std=0.1)
    with torch.no_grad():
        blk.gamma.fill_(1.0)
    x = torch.randn(2, 8, 8, 8)
    p = torch.randn(2, 16, 3, 3)
    out, aux = blk(x, p, return_aux=True)
    # manual
    B, C = 2, 8
    sub = blk.dwt(x).split(C, dim=1)
    p_pool = blk.prompt_pool(p).flatten(1)
    rec_bands = []
    for s, band in enumerate(sub):
        desc = blk.descriptor(band)
        w = aux['expert_weights'][s]                                       # [B, E]
        cond = torch.cat([p_pool, desc], 1)
        outs = blk.experts(band, cond)                                     # [B, E, C, h, w]
        rec_bands.append((outs * w[:, :, None, None, None]).sum(1))
    cat = blk._mix_subbands(torch.cat(rec_bands, 1))
    ref = x + blk.proj(blk.idwt(cat))
    assert torch.allclose(out, ref, atol=1e-5), (out - ref).abs().max()


def test_block_per_subband_pool_routes_to_own_slice():
    blk = _blk(shared_pool=False, route_grid=1).eval()
    torch.nn.init.normal_(blk.experts.w2, std=0.5)
    with torch.no_grad():
        blk.gamma.fill_(1.0)
    x = torch.randn(1, 8, 8, 8)
    p = torch.randn(1, 16, 3, 3)
    out = blk(x, p)
    assert out.shape == x.shape and torch.isfinite(out).all()


def test_block_route_grid_one_and_random_routing():
    blk = _blk(route_grid=1).eval()
    x = torch.randn(1, 8, 10, 10)
    out, aux = blk(x, torch.randn(1, 16, 3, 3), return_aux=True)
    assert out.shape == x.shape and aux['expert_weights'][0].shape == (1, 4)
    blk_r = _blk(routing_mode='random').eval()
    assert blk_r(x, torch.randn(1, 16, 3, 3)).shape == x.shape


def test_cross_subband_identity_init_and_mixing():
    blk = _blk()
    z = torch.randn(1, 32, 4, 4)
    assert torch.allclose(blk._mix_subbands(z), z, atol=1e-6)
    torch.nn.init.normal_(blk.cross_subband.weight)
    z.requires_grad_(True)
    blk._mix_subbands(z)[:, 8 + 3].sum().backward()           # LH, channel 3
    g = z.grad.abs().view(4, 8, 4, 4).sum(dim=(2, 3))
    assert [i for i in range(4) if g[i, 3] > 0] == [0, 1, 2, 3]
    assert [c for c in range(8) if g[:, c].sum() > 0] == [3]


# ── model wiring ────────────────────────────────────────────────────────────

def _model(**kw):
    torch.manual_seed(0)
    return WaFIR(decoder=True, **kw).eval()


def test_model_variants_forward_and_params():
    a0 = _model(spmoe_layers=0)
    a3 = _model(spmoe_layers=3, spmoe_cross_subband_mode='interleave')
    v2 = _model(spmoe_layers=3, spmoe_version=2)
    v2r = _model(spmoe_layers=3, spmoe_version=2, spmoe_replace_dim=True)
    counts = {k: n_params(m) for k, m in dict(A0=a0, A3=a3, V2=v2, V2R=v2r).items()}
    print({k: round(v / 1e6, 3) for k, v in counts.items()})
    assert counts['V2R'] < counts['A0'] < counts['V2'] < counts['A3']
    assert not hasattr(v2r, 'noise_level3') and hasattr(v2r, 'reduce_level3')
    assert hasattr(v2, 'noise_level3')
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        for m in (v2, v2r):
            y, aux = m(x, return_aux=True)
            assert y.shape == x.shape and torch.isfinite(y).all()
            assert torch.isfinite(aux['load_balance_loss']).all()
        # at init v2 (DIM kept) equals PromptIR with the same weights elsewhere
        y0 = a0(x)
        missing, unexpected = v2.load_state_dict(a0.state_dict(), strict=False)
        assert not unexpected
        assert torch.allclose(v2(x), y0, atol=1e-5)


def test_model_v1_path_unchanged():
    """The v1 state_dict keys must not change (old checkpoints still load)."""
    a3 = _model(spmoe_layers=3)
    keys = list(a3.state_dict().keys())
    assert any(k.startswith('spmoe3.experts.0.0.mag_proj') for k in keys)
    assert not any('reduce_level3' in k for k in keys)


def test_bad_combos():
    for kw in (dict(spmoe_version=3), dict(spmoe_version=1, spmoe_replace_dim=True),
               dict(spmoe_version=2, spmoe_encoder=True)):
        try:
            WaFIR(decoder=True, spmoe_layers=3, **kw)
        except (ValueError, NotImplementedError):
            continue
        raise AssertionError(f'expected an error for {kw}')


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('PASS', name)


# ── spectral token mixer ────────────────────────────────────────────────────

def test_spectral_mixer_identity_and_coarse_mixing_exact():
    from net.spectral_moe_v2 import SpectralMixer
    import torch.nn.functional as F
    torch.manual_seed(0)
    mx = SpectralMixer(16, num_experts=4).eval()
    x = torch.randn(2, 16, 12, 10)
    assert torch.allclose(mx(x), torch.zeros_like(x))                # LayerScale gamma = 0 at init
    with torch.no_grad():
        mx.gamma.fill_(1.0)
    assert torch.allclose(mx(x), x, atol=1e-5)                       # all-pass filter once gamma = 1
    torch.nn.init.normal_(mx.experts.w2, std=0.5)
    torch.nn.init.normal_(mx.router.weight, std=1.0)
    # mixing experts on the coarse grid == mixing the interpolated full-resolution gains
    spec = torch.fft.rfft2(x, norm='ortho')
    cond = mx.cond_norm(torch.cat([mx.squeeze(x.mean(dim=(2, 3))), mx.descriptor(x, spec)], 1))
    w = F.softmax(mx.router(cond), 1)
    gc = 1 + torch.tanh(mx.experts.profile(cond))                   # [B,E,C,kr,kt]
    grid = mx.experts._grid(12, 10, x.device).expand(2, -1, -1, -1)
    per = torch.stack([F.grid_sample(gc[:, e], grid, mode='bilinear', padding_mode='border',
                                     align_corners=True) for e in range(4)], 1)
    g_ref = (per * w[:, :, None, None, None]).sum(1)
    y_ref = torch.fft.irfft2(spec * g_ref, s=(12, 10), norm='ortho')
    assert torch.allclose(mx(x), y_ref, atol=1e-5)


def test_token_mixer_swap_in_model():
    from net.spectral_moe_v2 import SpectralMixer
    m = WaFIR(decoder=True, spmoe_layers=3, spmoe_version=2, token_mixer='spectral', ffn_expansion_factor=2.0).eval()
    assert sum(isinstance(k, SpectralMixer) for k in m.modules()) > 40
    mlat = WaFIR(decoder=True, spmoe_layers=0, token_mixer='spectral', token_mixer_scope='latent').eval()
    assert sum(isinstance(k, SpectralMixer) for k in mlat.modules()) == 8
    x = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        assert m(x).shape == x.shape and mlat(x).shape == x.shape


def test_token_mixer_none_is_ffn_only_control():
    from net.model_v0_ablation import NoMixer, TransformerBlock
    kw = dict(decoder=True, spmoe_layers=3, spmoe_version=2, spmoe_replace_dim=True, spmoe_replace_dim_levels='3',
              prompt_size_cap=16, drop_dead_layers=True, ffn_expansion_factor=2.0)
    torch.manual_seed(0); n16 = WaFIR(**kw, token_mixer='none').eval()
    torch.manual_seed(0); l17 = WaFIR(**kw, token_mixer='spectral').eval()
    blocks = [b for b in n16.modules() if isinstance(b, TransformerBlock)]
    assert blocks and all(isinstance(b.attn, NoMixer) for b in blocks)
    p16 = sum(p.numel() for p in n16.parameters()); p17 = sum(p.numel() for p in l17.parameters())
    assert p16 < p17 < 17.3e6
    blk = blocks[0]
    c = blk.ffn.project_in.in_channels
    f = torch.rand(2, c, 16, 16)
    with torch.no_grad():
        assert torch.allclose(blk(f), f + blk.ffn(blk.norm2(f)))      # block == FFN-only residual
    x = torch.rand(2, 3, 40, 56)
    out = n16(x)
    assert out.shape == x.shape and torch.isfinite(out).all()
    out.mean().backward()


# ── affine experts / energy descriptor (dehaze fix candidates) ──────────────

def test_energy_descriptor_and_affine_experts():
    d6, d7 = SpectralDescriptorV2(), SpectralDescriptorV2(with_energy=True)
    x = torch.randn(2, 5, 9, 8)
    a, b = d7(x), d7(3.0 * x)
    assert a.shape == (2, 7) and d7.out_dim == 7 and d6.out_dim == 6
    assert torch.allclose(a[:, :6], d6(x), atol=1e-6)                 # first 6 dims unchanged
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-5)              # still scale invariant
    assert torch.allclose(b[:, 6] - a[:, 6], torch.full((2,), math.log(9.0)), atol=1e-4)  # log-energy shifts
    pool = _pool(offset=True)
    xb, cond = torch.randn(2, 6, 9, 7), torch.randn(2, 10)
    outs = pool(xb, cond)
    for k in range(4):
        assert torch.allclose(outs[:, k], xb, atol=1e-5)               # identity at init
    torch.nn.init.normal_(pool.w3, std=0.5)
    outs = pool(xb, cond)
    off = pool.offsets(cond)                                          # [2, 4, 6]
    assert torch.allclose(outs - xb.unsqueeze(1), off[..., None, None].expand_as(outs), atol=1e-4)


def test_block_affine_energy_forward_backward():
    blk = _blk(affine_offset=True, desc_energy=True).train()
    assert blk.router.desc_norm.normalized_shape == (7,)
    x = torch.randn(2, 8, 16, 16, requires_grad=True)
    out, aux = blk(x, torch.randn(2, 16, 4, 4), return_aux=True)
    (out.mean() + aux['load_balance_loss']).backward()
    assert torch.isfinite(x.grad).all() and blk.gamma.grad is not None

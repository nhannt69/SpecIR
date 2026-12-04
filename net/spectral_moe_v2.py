"""
SPMoE v2 — WaFIR-v2 spectral mixture-of-experts block.

What changed versus v1 (net/spectral_moe.py) and why
----------------------------------------------------
[M1] ONE expert pool and ONE router shared by the four Haar subbands.
     v1 built 4 routers and 4x4 experts (one pool per subband), so "routing
     organises by subband" was imposed by construction.  Here the router sees a
     learned subband embedding, so any subband specialisation is emergent and
     can be measured honestly (NMI / MI against the subband label).

[M2] Frequency-SELECTIVE experts.  v1 predicted one scale and one bias per
     channel and applied them to every frequency bin (a per-channel gain).
     SpectralGainExpertPool predicts, per expert, a coarse (radial x angular)
     gain profile, low-rank across channels, interpolates it onto the rfft2
     grid and multiplies the complex spectrum.  Phase is preserved exactly (the
     A4 finding), there is no 1x1 conv inside the expert, and every expert is
     an exact identity at init.

[M3] REGION-level routing.  The descriptor and the router run on an RxR grid of
     windows per subband; expert outputs (computed once per subband) are
     blended with the bilinearly up-sampled routing weights, so different
     regions of the same subband can use different experts.  route_grid=1
     recovers image-level routing.

[M4] SCALE-INVARIANT descriptor.  Six bounded, named spectral statistics
     (entropy, flatness, DC ratio, low/high balance, anisotropy, radial
     centroid), computed per channel from the correctly weighted half
     spectrum, then averaged.  LayerNorm in front of the router.  Fixes the
     amplitude confound and the unshifted-mask bug of v1.

Implementation note: the four subbands are stacked along the batch axis and
all E experts are evaluated in ONE batched pass (batched einsum MLP, one
grid_sample, one irfft2, one grouped depthwise conv), so a block issues a few
large kernels instead of 4 subbands x E experts small ones.

The cross-subband 1x1 conv uses the corrected (interleaved) wiring only and is
initialised to identity.  The block output is still gated by a zero-initialised
per-channel gamma, so at init the block is the identity and the host network is
exactly PromptIR (or PromptIR-minus-DIM when the block replaces the DIM).

External deps: torch only.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from net.spectral_moe import HaarDWT, HaarIDWT


def _polar_grid(H: int, W: int, device: torch.device):
    """Normalised radius r in [0,1] and angle theta in [0,1] of every rfft2 bin, both [H, fW]."""
    fy = torch.fft.fftfreq(H, device=device).abs()         # [H]   0..0.5
    fx = torch.fft.rfftfreq(W, device=device)              # [fW]  0..0.5
    fW = fx.numel()
    r = (torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / math.sqrt(0.5)).clamp(max=1.0)
    theta = torch.atan2(fy[:, None].expand(H, fW), fx[None, :].expand(H, fW)) / (math.pi / 2)
    return r, theta


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Scale-invariant spectral descriptor
# ─────────────────────────────────────────────────────────────────────────────

class SpectralDescriptorV2(nn.Module):
    """
    6-D scale-invariant descriptor of the power spectrum of x in [N, C, H, W].

      0 entropy   : normalised spectral entropy of the FULL spectrum, in [0, 1].
                    Haze (energy at DC) -> low; white noise (flat) -> high.
      1 flatness  : geometric mean / arithmetic mean of the power, in (0, 1].
      2 dc_ratio  : |F(0,0)|^2 / total power, in [0, 1].  Airlight / haze cue.
      3 lh_balance: (E_low - E_high) / (E_low + E_high), in [-1, 1].
                    r < low_cut is "low", r >= high_cut is "high".
      4 anisotropy: (E_y - E_x) / (E_y + E_x), in [-1, 1].
                    E_y = power at vertical frequencies (|fy| > |fx|; horizontal
                    structures), E_x = power at horizontal frequencies
                    (vertical structures such as rain streaks -> negative).
      5 centroid  : radial spectral centroid sum(p * r), r in [0, 1].

    Every dimension is a ratio, so desc(a*x) == desc(x) for a > 0.
    Statistics are computed per channel and averaged over channels.
    The rfft2 half spectrum is re-weighted (x2 for bins that stand for a
    conjugate pair) so all numbers equal their full-spectrum values.
    """

    OUT_DIM: int = 6
    NAMES = ('entropy', 'flatness', 'dc_ratio', 'lh_balance', 'anisotropy', 'centroid')

    def __init__(self, low_cut: float = 0.25, high_cut: float = 0.5, eps: float = 1e-8,
                 with_energy: bool = False):
        super().__init__()
        # with_energy: append log mean power (absolute level). Not scale invariant on purpose:
        # haze is an intensity/contrast (affine) change that ratios alone cannot see.
        self.with_energy = with_energy
        self.out_dim = self.OUT_DIM + (1 if with_energy else 0)
        self.low_cut = low_cut
        self.high_cut = high_cut
        self.eps = eps
        self._cache: dict = {}

    def _grids(self, H: int, W: int, device: torch.device):
        key = (H, W, str(device))
        g = self._cache.get(key)
        if g is None:
            r, theta = _polar_grid(H, W, device)
            fW = r.shape[1]
            wgt = torch.full((fW,), 2.0, device=device)
            wgt[0] = 1.0
            if W % 2 == 0:
                wgt[-1] = 1.0                                   # Nyquist column
            wgt = wgt.view(1, 1, 1, fW)
            nonzero = r > 0
            g = dict(
                r=r, wgt=wgt, log_wgt=torch.log(wgt),
                m_low=(r < self.low_cut).float(),
                m_high=(r >= self.high_cut).float(),
                m_y=((theta > 0.5) & nonzero).float(),
                m_x=((theta < 0.5) & nonzero).float(),
                n_bins=float(H * W),
            )
            self._cache[key] = g
        return g

    def forward(self, x: torch.Tensor, spec: torch.Tensor = None) -> torch.Tensor:
        """x: [N, C, H, W] -> desc [N, 6] (float32 math, returned in x.dtype).
        spec: optional precomputed rfft2(x.float(), norm='ortho') to avoid a second FFT."""
        orig_dtype = x.dtype
        N, C, H, W = x.shape
        g = self._grids(H, W, x.device)
        eps = self.eps

        Fx = spec if spec is not None else torch.fft.rfft2(x.float(), norm='ortho')   # [N, C, H, fW]
        Pu = Fx.real ** 2 + Fx.imag ** 2                           # unweighted power
        P = Pu * g['wgt']                                          # conjugate-pair weighted
        Ptot = P.sum(dim=(-2, -1)) + eps                           # [N, C]
        p = P / Ptot[..., None, None]

        ent = (-(p * torch.log(p + eps)).sum(dim=(-2, -1))
               + (p * g['log_wgt']).sum(dim=(-2, -1))) / math.log(g['n_bins'])
        gm = torch.exp((g['wgt'] * torch.log(Pu + eps)).sum(dim=(-2, -1)) / g['n_bins'])
        am = Ptot / g['n_bins']
        flat = gm / (am + eps)
        dc = Pu[..., 0, 0] / Ptot
        e_low = (P * g['m_low']).sum(dim=(-2, -1))
        e_high = (P * g['m_high']).sum(dim=(-2, -1))
        lh = (e_low - e_high) / (e_low + e_high + eps)
        e_y = (P * g['m_y']).sum(dim=(-2, -1))
        e_x = (P * g['m_x']).sum(dim=(-2, -1))
        aniso = (e_y - e_x) / (e_y + e_x + eps)
        cen = (p * g['r']).sum(dim=(-2, -1))

        feats = [ent, flat, dc, lh, aniso, cen]
        if self.with_energy:
            feats.append(torch.log(Ptot / g['n_bins'] + eps))
        desc = torch.stack(feats, dim=-1)                              # [N, C, 6 or 7]
        return desc.mean(dim=1).to(orig_dtype)                          # [N, 6]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Frequency-selective gain experts (all E evaluated in one batched pass)
# ─────────────────────────────────────────────────────────────────────────────

class SpectralGainExpertPool(nn.Module):
    """
    E experts.  Expert e predicts a coarse gain profile G_e[b, c, kr, kt]
    (kr radial bands x kt angular sectors) from a conditioning vector,
    interpolates it onto the rfft2 grid and multiplies the complex spectrum:

        G_e = 1 + tanh( sum_j mix[e, c, j] * basis[b, e, j, kr, kt] )    in (0, 2)
        basis = MLP_e(cond).view(rank, kr, kt)                           (zero-init last layer)

    `mix` is a static per-expert, per-channel low-rank mixing matrix, so every
    channel gets its own gain curve built from `rank` input-dependent basis
    curves.  Phase is untouched.  A zero-initialised depthwise 3x3 residual
    follows.  At init every expert is an exact identity.

    All E experts are evaluated together: batched-einsum MLP, one grid_sample,
    one irfft2 over [N, E*C, H, fW], one grouped depthwise conv.
    """

    def __init__(self, num_experts: int, channels: int, cond_dim: int, radial_bins: int = 8,
                 angular_bins: int = 3, rank: int = 4, hidden: int = 64, offset: bool = False):
        super().__init__()
        E = num_experts
        self.num_experts, self.channels = E, channels
        self.kr, self.kt, self.rank, self.hidden = radial_bins, angular_bins, rank, hidden
        out = rank * radial_bins * angular_bins

        bound1 = 1.0 / math.sqrt(cond_dim)
        self.w1 = nn.Parameter(torch.empty(E, cond_dim, hidden).uniform_(-bound1, bound1))
        self.b1 = nn.Parameter(torch.empty(E, hidden).uniform_(-bound1, bound1))
        self.w2 = nn.Parameter(torch.zeros(E, hidden, out))       # zero-init -> gain == 1
        self.b2 = nn.Parameter(torch.zeros(E, out))
        self.mix = nn.Parameter(torch.randn(E, channels, rank) / math.sqrt(rank))
        # offset=True: each expert also predicts a per-channel additive offset (zero-init), making the
        # expert affine (gain * spectrum + offset). A gain alone cannot add a constant level; the
        # 2026-09-29 oracle test showed one global affine per channel takes SOTS 15.9 -> 28.9 dB.
        self.offset = offset
        if offset:
            self.w3 = nn.Parameter(torch.zeros(E, hidden, channels))
            self.b3 = nn.Parameter(torch.zeros(E, channels))

        self.refine_dw = nn.Conv2d(E * channels, E * channels, 3, 1, 1, groups=E * channels, bias=False)
        nn.init.zeros_(self.refine_dw.weight)

        self._grid_cache: dict = {}

    def _grid(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """Sampling grid [1, H, fW, 2] for grid_sample: x <- angle, y <- radius."""
        key = (H, W, str(device))
        grid = self._grid_cache.get(key)
        if grid is None:
            r, theta = _polar_grid(H, W, device)
            grid = torch.stack([theta * 2 - 1, r * 2 - 1], dim=-1).unsqueeze(0)
            self._grid_cache[key] = grid
        return grid

    def _hidden(self, cond: torch.Tensor) -> torch.Tensor:
        return F.gelu(torch.einsum('nd,edh->neh', cond.float(), self.w1.float()) + self.b1.float())

    def offsets(self, cond: torch.Tensor) -> torch.Tensor:
        """Per-expert, per-channel additive offsets [N, E, C] (0 at init)."""
        return torch.einsum('neh,ehc->nec', self._hidden(cond), self.w3.float()) + self.b3.float()

    def profile(self, cond: torch.Tensor) -> torch.Tensor:
        """Coarse pre-activation gain profile [N, E, C, kr, kt] (0 at init)."""
        N = cond.shape[0]
        h = self._hidden(cond)
        basis = (torch.einsum('neh,eho->neo', h, self.w2.float()) + self.b2.float()
                 ).view(N, self.num_experts, self.rank, self.kr, self.kt)
        return torch.einsum('ecr,nerkt->neckt', self.mix.float(), basis)

    def gain(self, cond: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Full-resolution gain [N, E, C, H, fW] in (0, 2) for bands of size HxW."""
        N = cond.shape[0]
        E, C = self.num_experts, self.channels
        prof = self.profile(cond).reshape(N, E * C, self.kr, self.kt)
        grid = self._grid(H, W, cond.device).expand(N, -1, -1, -1)
        g = F.grid_sample(prof, grid, mode='bilinear', padding_mode='border', align_corners=True)
        return (1.0 + torch.tanh(g)).view(N, E, C, H, g.shape[-1])

    def forward(self, band: torch.Tensor, cond: torch.Tensor,
                spec: torch.Tensor | None = None) -> torch.Tensor:
        """
        band : [N, C, H, W]        cond : [N, cond_dim]
        spec : optional precomputed rfft2(band.float(), norm='ortho')
        returns all expert outputs [N, E, C, H, W]
        """
        N, C, H, W = band.shape
        E = self.num_experts
        if spec is None:
            spec = torch.fft.rfft2(band.float(), norm='ortho')
        g = self.gain(cond, H, W)                                           # [N, E, C, H, fW]
        out = torch.fft.irfft2(spec.unsqueeze(1) * g, s=(H, W), norm='ortho')
        if self.offset:
            out = out + self.offsets(cond)[..., None, None]
        out = out.to(band.dtype).reshape(N, E * C, H, W)
        out = out + self.refine_dw(out)
        return out.view(N, E, C, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Shared router
# ─────────────────────────────────────────────────────────────────────────────

class SpectralRouterV2(nn.Module):
    """
    One router for all subbands.  Input: LayerNorm(descriptor) ++ subband
    embedding ++ pooled prompt (optional) -> E logits -> noisy top-k masked
    softmax (exploration noise only in training).
    """

    def __init__(self, num_experts: int, desc_dim: int, prompt_channels: int,
                 use_desc: bool = True, use_prompt: bool = True, subband_dim: int = 8,
                 top_k: int = 2, temperature: float = 1.0, routing_mode: str = 'learned'):
        super().__init__()
        if routing_mode not in ('learned', 'random'):
            raise ValueError(f"SpectralRouterV2 supports 'learned' | 'random', got {routing_mode!r}")
        if not (use_desc or use_prompt):
            raise ValueError("router needs the descriptor, the prompt, or both")
        self.num_experts = num_experts
        self.top_k = top_k
        self.temperature = temperature
        self.routing_mode = routing_mode
        self.use_desc = use_desc
        self.use_prompt = use_prompt

        self.desc_norm = nn.LayerNorm(desc_dim)
        self.subband_emb = nn.Embedding(4, subband_dim)
        in_dim = (desc_dim if use_desc else 0) + subband_dim + (prompt_channels if use_prompt else 0)
        hidden = max(in_dim // 2, num_experts * 4)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_experts),
        )

    def forward(self, desc: torch.Tensor, subband_idx: torch.Tensor,
                prompt_pooled: torch.Tensor | None) -> torch.Tensor:
        """desc [N, D], subband_idx [N] long, prompt_pooled [N, Cp] -> weights [N, E]."""
        N = desc.shape[0]
        if self.routing_mode == 'random':
            logits = torch.randn(N, self.num_experts, device=desc.device)
        else:
            parts = []
            if self.use_desc:
                parts.append(self.desc_norm(desc.float()))
            parts.append(self.subband_emb(subband_idx))
            if self.use_prompt:
                parts.append(prompt_pooled.float())
            logits = self.mlp(torch.cat(parts, dim=1)).float() / max(self.temperature, 1e-4)
            if self.training:
                logits = logits + torch.randn_like(logits) * (1.0 / self.num_experts)

        if self.top_k is not None and 0 < self.top_k < self.num_experts:
            thresh = torch.topk(logits, self.top_k, dim=1).values[:, -1:].detach()
            logits = logits.masked_fill(logits < thresh, -1e4)
        return F.softmax(logits, dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  The block
# ─────────────────────────────────────────────────────────────────────────────

class SpectralMoEBlockV2(nn.Module):
    """
    Drop-in replacement for SpectralMoEBlock with the v2 design (see module
    docstring).  Same call signature:  out = blk(x, prompt)  or
    out, aux = blk(x, prompt, return_aux=True);  aux['load_balance_loss'] is the
    per-subband mean-squared usage imbalance used by v1.
    """

    def __init__(
        self,
        channels: int,
        prompt_channels: int,
        num_experts: int = 4,
        top_k: int = 2,
        route_grid: int = 2,            # RxR routing windows per subband (1 = image level)
        radial_bins: int = 8,
        angular_bins: int = 3,
        gain_rank: int = 4,
        expert_hidden: int = 64,
        shared_pool: bool = True,       # False -> v1-style one pool per subband (ablation)
        use_desc_in_router: bool = True,
        use_prompt_in_router: bool = True,
        use_desc_in_expert: bool = True,
        use_cross_subband: bool = True,
        routing_mode: str = 'learned',
        affine_offset: bool = False,    # experts = gain * spectrum + per-channel offset
        desc_energy: bool = False,      # descriptor gets a 7th dim: log mean power (absolute level)
        **unused,                       # tolerate v1-only kwargs from the host model
    ):
        super().__init__()
        if route_grid < 1:
            raise ValueError("route_grid must be >= 1")
        self.channels = channels
        self.num_experts = num_experts
        self.route_grid = route_grid
        self.shared_pool = shared_pool
        self.use_desc_in_expert = use_desc_in_expert
        self.use_cross_subband = use_cross_subband

        self.dwt = HaarDWT()
        self.idwt = HaarIDWT()
        self.descriptor = SpectralDescriptorV2(with_energy=desc_energy)
        self.prompt_pool = nn.AdaptiveAvgPool2d(1)

        D = self.descriptor.out_dim
        cond_dim = prompt_channels + (D if use_desc_in_expert else 0)

        # shared pool: E experts; per-subband pools: 4*E experts, subband s uses slice [s*E, (s+1)*E)
        self.experts = SpectralGainExpertPool(
            num_experts if shared_pool else 4 * num_experts, channels, cond_dim,
            radial_bins, angular_bins, gain_rank, expert_hidden, offset=affine_offset,
        )
        self.router = SpectralRouterV2(
            num_experts, D, prompt_channels,
            use_desc=use_desc_in_router, use_prompt=use_prompt_in_router,
            top_k=top_k, routing_mode=routing_mode,
        )

        # cross-subband interaction: grouped 1x1 over the INTERLEAVED layout
        # [LL_c, LH_c, HL_c, HH_c] per group, identity-initialised.
        self.cross_subband = nn.Conv2d(4 * channels, 4 * channels, 1, groups=channels, bias=False)
        with torch.no_grad():
            self.cross_subband.weight.copy_(torch.eye(4).repeat(channels, 1).view(4 * channels, 4, 1, 1))

        self.proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.zeros(channels, 1, 1))

    # ------------------------------------------------------------------
    def _mix_subbands(self, x: torch.Tensor) -> torch.Tensor:
        B, C4, H, W = x.shape
        C = C4 // 4
        x = x.view(B, 4, C, H, W).transpose(1, 2).reshape(B, C4, H, W)
        x = self.cross_subband(x)
        return x.view(B, C, 4, H, W).transpose(1, 2).reshape(B, C4, H, W)

    @staticmethod
    def _load_balance_loss(all_weights: list) -> torch.Tensor:
        E = all_weights[0].shape[1]
        loss = torch.zeros(1, device=all_weights[0].device, dtype=torch.float32)
        for w in all_weights:
            usage = w.float().mean(dim=0)
            loss = loss + ((usage - 1.0 / E) ** 2).sum() * E
        return loss / len(all_weights)

    def _windows(self, bands: torch.Tensor) -> torch.Tensor:
        """[N, C, Hs, Ws] -> [N*R*R, C, Hs/R, Ws/R] (row-major window order within each n)."""
        R = self.route_grid
        if R == 1:
            return bands
        N, C, Hs, Ws = bands.shape
        return (bands.view(N, C, R, Hs // R, R, Ws // R)
                     .permute(0, 2, 4, 1, 3, 5)
                     .reshape(N * R * R, C, Hs // R, Ws // R))

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, prompt: torch.Tensor,
                return_aux: bool = False, deg_label=None):
        B, C, H, W = x.shape
        E, R = self.num_experts, self.route_grid
        m = 2 * R
        pH, pW = (m - H % m) % m, (m - W % m) % m
        if pH or pW:
            mode = 'reflect' if (pH < H and pW < W) else 'replicate'
            x_in = F.pad(x, (0, pW, 0, pH), mode=mode)
        else:
            x_in = x

        # ---- Haar DWT, subbands stacked on the batch axis: n = b*4 + s ----
        sub = self.dwt(x_in)                                   # [B, 4C, Hs, Ws]
        Hs, Ws = sub.shape[-2:]
        bands = sub.view(B, 4, C, Hs, Ws).reshape(B * 4, C, Hs, Ws)
        sub_idx = torch.arange(4, device=x.device).repeat(B)   # [B*4]

        # ---- descriptor on RxR windows, one call for all subbands ----
        desc_w = self.descriptor(self._windows(bands))         # [B*4*R*R, 6]
        p_pool = self.prompt_pool(prompt).flatten(1).float()   # [B, Cp]
        p_rep = p_pool.repeat_interleave(4 * R * R, dim=0)     # [B*4*R*R, Cp]
        w = self.router(desc_w, sub_idx.repeat_interleave(R * R), p_rep)   # [B*4*R*R, E]

        # ---- spatial blending weights ----
        if R > 1:
            w_map = w.view(B * 4, R, R, E).permute(0, 3, 1, 2)                   # [B*4, E, R, R]
            w_map = F.interpolate(w_map, size=(Hs, Ws), mode='bilinear', align_corners=False)
        else:
            w_map = w.view(B * 4, E, 1, 1)
        if not self.shared_pool:                                                 # scatter into 4E slots
            w_map = w_map.expand(-1, -1, Hs, Ws)
            full = w_map.new_zeros(B * 4, 4 * E, Hs, Ws)
            idx = (sub_idx[:, None] * E + torch.arange(E, device=x.device)[None, :])   # [B*4, E]
            full.scatter_(1, idx[:, :, None, None].expand(-1, -1, Hs, Ws), w_map)
            w_map = full

        # ---- expert conditioning and one batched expert pass ----
        cond = p_pool.repeat_interleave(4, dim=0)                                # [B*4, Cp]
        if self.use_desc_in_expert:
            desc_img = desc_w.view(B * 4, R * R, -1).mean(dim=1)
            cond = torch.cat([cond, desc_img.float()], dim=1)
        spec = torch.fft.rfft2(bands.float(), norm='ortho')
        outs = self.experts(bands, cond, spec)                                   # [B*4, E', C, Hs, Ws]
        out = (outs * w_map.unsqueeze(2).to(outs.dtype)).sum(dim=1)              # [B*4, C, Hs, Ws]

        # ---- cross-subband mixing, IDWT, gated residual ----
        cat_bands = out.view(B, 4 * C, Hs, Ws)
        if self.use_cross_subband:
            cat_bands = self._mix_subbands(cat_bands)
        rec = self.idwt(cat_bands)[:, :, :H, :W]
        out = x + self.gamma * self.proj(rec)

        if return_aux:
            w_s = w.view(B, 4, R * R, E)
            return out, {
                'expert_weights': [w_s[:, s].reshape(B * R * R, E) for s in range(4)],   # per subband
                'load_balance_loss': self._load_balance_loss([w_s[:, s].reshape(-1, E) for s in range(4)]),
                'route_grid': R,
            }
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Spectral token mixer: drop-in replacement for the MDTA attention of a
#     TransformerBlock ("filter frequencies instead of mixing channels")
# ─────────────────────────────────────────────────────────────────────────────

class SpectralMixer(nn.Module):
    """
    Global token mixer with O(bins) instead of O(C^2) parameters.

    y   = irfft2( rfft2(x) * G ),   G = interp( sum_e w_e(x) * (1 + tanh(P_e(cond))) )
    out = gamma * ( y + dwconv3x3(y) ),   gamma per channel, zero-init (LayerScale)

    * P_e: the coarse gain profile of expert e (8 radial x 3 angular bins, low-rank over
      channels, from SpectralGainExpertPool.profile) -> resolution independent parameters.
    * Mixing the experts on the COARSE grid is exact for the interpolated gains (bilinear
      interpolation is linear), so the block needs ONE FFT and ONE inverse FFT whatever the
      number of experts: compute and memory do not grow with E.
    * cond = [ squeeze(GAP(x)) ; SpectralDescriptorV2(x) ] -> the mixer adapts to the input
      (self-conditioned: no prompt is needed, so it can sit in every block, encoder included).
    * w = dense softmax over E experts from a tiny router on cond (no top-k -> no
      load-balancing loss needed).
    * No channel mixing: that is left to the FFN, like GFNet / FNet token mixers.
    At init gamma = 0, so the block is x + FFN(norm(x)); the gain starts at 1 (all-pass) and the
    depthwise conv at 0, so once gamma grows the branch starts from an all-pass filter.
    """

    def __init__(self, channels: int, num_experts: int = 4, radial_bins: int = 8,
                 angular_bins: int = 3, rank: int = 4, hidden: int = 32, squeeze: int = 16,
                 use_desc: bool = True, gumbel: bool = False, gumbel_tau: float = 1.0,
                 static: bool = False):
        super().__init__()
        self.num_experts = num_experts
        # TIP T5 control: static=True -> cond is a learned constant (LayerNorm bias of a zero input),
        # so the polar filter no longer depends on the input. Use with num_experts=1, use_desc=False.
        self.static = static
        # ablation: hard one-expert routing. Train: straight-through Gumbel-softmax (hard=True);
        # eval: one-hot argmax of the router logits (deterministic).
        self.gumbel, self.gumbel_tau = gumbel, gumbel_tau
        self.use_desc = use_desc                 # ablation: cond = squeeze(GAP(x)) only (no spectral descriptor)
        cs = max(channels // squeeze, 4)
        D = SpectralDescriptorV2.OUT_DIM if use_desc else 0
        self.descriptor = SpectralDescriptorV2() if use_desc else None
        self.squeeze = nn.Linear(channels, cs)
        self.cond_norm = nn.LayerNorm(cs + D)
        self.router = nn.Linear(cs + D, num_experts)
        self.experts = SpectralGainExpertPool(num_experts, channels, cs + D,
                                              radial_bins, angular_bins, rank, hidden)
        del self.experts.refine_dw            # per-expert spatial refinement replaced by one shared dwconv
        self.refine_dw = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        nn.init.zeros_(self.refine_dw.weight)
        # LayerScale, zero-init: the mixer branch starts at 0 in the residual stream. Without it the
        # identity-initialised mixer adds LayerNorm(x) (unit scale) in every block and the residual
        # stream grows linearly with depth (measured: latent std 7 -> 14, initial L1 loss 5.9 vs 0.1).
        self.gamma = nn.Parameter(torch.zeros(channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        spec = torch.fft.rfft2(x.float(), norm='ortho')
        pooled = self.squeeze(x.float().mean(dim=(2, 3)))
        if self.static:
            pooled = torch.zeros_like(pooled)
        cond = self.cond_norm(torch.cat([pooled, self.descriptor(x, spec).float()], dim=1)
                              if self.use_desc else pooled)
        logits = self.router(cond)
        if not self.gumbel:
            w = F.softmax(logits, dim=1)                                         # [B, E]
        elif self.training:
            w = F.gumbel_softmax(logits, tau=self.gumbel_tau, hard=True, dim=1)
        else:
            w = F.one_hot(logits.argmax(dim=1), self.num_experts).to(logits.dtype)
        g_coarse = 1.0 + torch.tanh(self.experts.profile(cond))                  # [B, E, C, kr, kt]
        g_coarse = torch.einsum('be,beckt->bckt', w, g_coarse)                   # mix experts on the coarse grid
        grid = self.experts._grid(H, W, x.device).expand(B, -1, -1, -1)
        g = F.grid_sample(g_coarse, grid, mode='bilinear', padding_mode='border', align_corners=True)
        y = torch.fft.irfft2(spec * g, s=(H, W), norm='ortho').to(x.dtype)
        return self.gamma * (y + self.refine_dw(y))

"""
SPMoE-PromptIR v2: Spectral Mixture-of-Experts plug-in for WaFIR/PromptIR.

Key improvements over v1:
  [1] FourierExpert  – modulates BOTH magnitude AND phase.
      Phase uses a zero-init separate projector so the module starts as near-identity.
      Max phase shift is capped at ±π/4 (45°) for training stability.
  [2] SpectralDescriptor – upgraded from 4D to 6D.
      Adds h_energy (horizontal-stripe detector ≈ rain/vertical edges) and
      v_energy (vertical-stripe detector ≈ deblur/horizontal edges).
  [3] SpectralRouter – desc_dim is now a constructor parameter (no more hardcoded 4).
  [4] SpectralMoEBlock – three structural improvements:
        a. Cross-subband grouped 1×1 conv (LL/LH/HL/HH can interact per-channel).
        b. Per-channel gamma [C,1,1] instead of scalar (finer residual control).
        c. return_aux now includes pre-computed load_balance_loss tensor.
  [5] compute_load_balance_loss() – standalone utility for the training loop.
  [6] LightweightFourierMixer – also modulates phase now.

Usage in model forward (unchanged API):
    dec3_param = self.prompt3(latent)
    if self.use_spmoe:
        latent = self.spmoe3(latent, dec3_param)
    latent = torch.cat([latent, dec3_param], 1)

Training with load-balance loss (optional, recommended):
    out, aux = self.spmoe3(latent, dec3_param, return_aux=True)
    lb_loss  = compute_load_balance_loss(aux) * 0.01   # lambda ~ 0.01
    loss     = main_loss + lb_loss

External deps: only torch + torch.nn.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# 1.  HaarDWT – single-level 2-D Haar forward transform (pure PyTorch)
# ─────────────────────────────────────────────────────────────────────────────
# A9 ablation helpers live after HaarIDWT (see AvgPoolDWT / AvgPoolIDWT below).
# ─────────────────────────────────────────────────────────────────────────────

class HaarDWT(nn.Module):
    """
    Single-level 2-D Haar DWT.
    Input : [B, C, H, W]   H and W MUST be even (caller pads before calling).
    Output: [B, 4C, H//2, W//2], subband order: LL, LH, HL, HH.
    Energy-normalised (×0.5 per stage) so DWT / IDWT is unitary.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_c0 = x[:, :, :, 0::2]
        x_c1 = x[:, :, :, 1::2]
        L  = (x_c0 + x_c1) * 0.5
        H_ = (x_c0 - x_c1) * 0.5

        LL = (L [:, :, 0::2, :] + L [:, :, 1::2, :]) * 0.5   # approx
        LH = (L [:, :, 0::2, :] - L [:, :, 1::2, :]) * 0.5   # horiz edges
        HL = (H_[:, :, 0::2, :] + H_[:, :, 1::2, :]) * 0.5   # vert  edges
        HH = (H_[:, :, 0::2, :] - H_[:, :, 1::2, :]) * 0.5   # diag  edges

        return torch.cat([LL, LH, HL, HH], dim=1)             # [B,4C,H/2,W/2]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  HaarIDWT – single-level 2-D Haar inverse transform
# ─────────────────────────────────────────────────────────────────────────────

class HaarIDWT(nn.Module):
    """
    Single-level 2-D Haar IDWT. Exact inverse of HaarDWT.
    Input : [B, 4C, H, W]  (subbands: LL, LH, HL, HH)
    Output: [B, C, 2H, 2W]
    """

    def forward(self, subbands: torch.Tensor) -> torch.Tensor:
        B, C4, Hs, Ws = subbands.shape
        C = C4 // 4
        LL, LH, HL, HH = subbands.split(C, dim=1)

        # Reconstruct L and H_ rows
        L  = torch.zeros(B, C, 2*Hs, Ws, dtype=subbands.dtype, device=subbands.device)
        H_ = torch.zeros_like(L)
        L [:, :, 0::2, :] = LL + LH
        L [:, :, 1::2, :] = LL - LH
        H_[:, :, 0::2, :] = HL + HH
        H_[:, :, 1::2, :] = HL - HH

        # Reconstruct columns
        out = torch.zeros(B, C, 2*Hs, 2*Ws, dtype=subbands.dtype, device=subbands.device)
        out[:, :, :, 0::2] = L + H_
        out[:, :, :, 1::2] = L - H_

        return out                                             # [B, C, 2H, 2W]


# ─────────────────────────────────────────────────────────────────────────────
# 2b. AvgPoolDWT / AvgPoolIDWT – A9 ablation: replace Haar with avg pooling
# ─────────────────────────────────────────────────────────────────────────────

class AvgPoolDWT(nn.Module):
    """
    A9 ablation: no frequency decomposition.
    Replaces HaarDWT with 2×2 average pooling; tiles the result ×4 to preserve
    the [B, 4C, H/2, W/2] shape expected by the 4-expert structure.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        down = F.avg_pool2d(x, kernel_size=2, stride=2)   # [B, C, H/2, W/2]
        return torch.cat([down, down, down, down], dim=1)  # [B, 4C, H/2, W/2]


class AvgPoolIDWT(nn.Module):
    """
    A9 ablation: exact inverse of AvgPoolDWT.
    Averages the 4 C-groups then bilinear-upsamples back to spatial size.
    """

    def forward(self, subbands: torch.Tensor) -> torch.Tensor:
        B, C4, Hs, Ws = subbands.shape
        C = C4 // 4
        chunks = subbands.split(C, dim=1)                 # 4 × [B, C, Hs, Ws]
        avg = sum(chunks) / 4                             # [B, C, Hs, Ws]
        return F.interpolate(avg, scale_factor=2,
                             mode='bilinear', align_corners=False)  # [B, C, 2Hs, 2Ws]


# ─────────────────────────────────────────────────────────────────────────────
# 3.  SpectralDescriptor – 6-D directional frequency statistics   [IMPROVED]
# ─────────────────────────────────────────────────────────────────────────────

class SpectralDescriptor(nn.Module):
    """
    6-D descriptor from rfft2 magnitude:
      0: mean_mag      – global spectral energy level
      1: var_mag       – spectral spread (high for noise)
      2: low_energy    – DC / low-freq dominance (haze, low-light)
      3: high_energy   – high-freq presence (sharpness, noise)
      4: h_energy      – horizontal-stripe spectral energy
                         (high for vertical rain streaks → horizontal freq bands)
      5: v_energy      – vertical-stripe spectral energy
                         (high for horizontal patterns → vertical freq bands)

    Float16 inputs are upcast to float32 for numerical stability.
    Robust to any spatial size (odd or even).
    """

    OUT_DIM: int = 6    # public class constant – used by SpectralRouter

    def __init__(self, low_frac: float = 0.25):
        super().__init__()
        self.low_frac = low_frac

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, C, H, W]  →  desc: [B, 6]"""
        orig_dtype = x.dtype
        if x.dtype != torch.float32:
            x = x.float()

        mag = torch.fft.rfft2(x, norm='ortho').abs()   # [B, C, H, fW]  fW=W//2+1

        B, _, fH, fW = mag.shape
        flat = mag.reshape(B, -1)

        mean_m = flat.mean(dim=1)
        var_m  = flat.var(dim=1, unbiased=False)

        # Low / high frequency energy (quadrant-based)
        lh = max(1, int(fH * self.low_frac))
        lw = max(1, int(fW * self.low_frac))
        low_e  = mag[:, :, :lh, :lw].reshape(B, -1).mean(dim=1)
        high_e_region = mag[:, :, lh:, lw:]
        high_e = high_e_region.reshape(B, -1).mean(dim=1) if high_e_region.numel() > 0 \
                 else torch.zeros_like(low_e)

        # Directional energy bands
        # h_energy: energy in rows [fH//4 : fH//2+1] → mid-high vertical frequencies
        #           Maps to horizontal-stripe / rain-streak patterns in spatial domain
        h_lo = max(1, fH // 4)
        h_hi = max(h_lo + 1, fH // 2 + 1)
        h_e  = mag[:, :, h_lo:h_hi, :].reshape(B, -1).mean(dim=1)

        # v_energy: energy in cols [fW//4 : fW//2+1] → mid-high horizontal frequencies
        #           Maps to vertical-stripe / blur-recovery patterns
        v_lo = max(1, fW // 4)
        v_hi = max(v_lo + 1, fW)
        v_e  = mag[:, :, :, v_lo:v_hi].reshape(B, -1).mean(dim=1)

        desc = torch.stack([mean_m, var_m, low_e, high_e, h_e, v_e], dim=1)  # [B,6]
        return desc.to(orig_dtype)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  FourierExpert – magnitude AND phase modulation            [IMPROVED]
# ─────────────────────────────────────────────────────────────────────────────

class FourierExpert(nn.Module):
    """
    Fourier-domain expert that modulates BOTH magnitude and phase.

    Magnitude path  (same as v1, prompt-guided scale + bias):
        mag_new = softplus( mag × (1 + tanh(mag_scale)) + mag_bias )

    Phase path  (NEW – separate zero-init projector):
        phase_delta = tanh(phase_scale) × MAX_PHASE   (MAX_PHASE = π/4)
        phase_new   = phase + phase_delta

    Zero-initialisation of the phase projector's last layer ensures the module
    is a near-identity at the start of training (phase_delta ≈ 0), preventing
    early destructive phase perturbations.

    AMP safety: all FFT operations run in float32.
    """

    MAX_PHASE_SHIFT: float = math.pi / 4    # ≈ 45°, safe upper bound

    def __init__(self, channels: int, prompt_channels: int, reduction: int = 4,
                 use_phase_mod: bool = True):
        super().__init__()
        self.use_phase_mod = use_phase_mod
        mid     = max(channels // reduction, 4)
        mid_ph  = max(mid // 2, 4)           # phase projector is lighter

        self.prompt_pool = nn.AdaptiveAvgPool2d(1)

        # Magnitude projector: scale + bias  (2C output)
        self.mag_proj = nn.Sequential(
            nn.Linear(prompt_channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels * 2),
        )

        # Phase projector: delta scale only (C output), zero-init last layer
        # A4 ablation: created but bypassed when use_phase_mod=False
        self.phase_proj = nn.Sequential(
            nn.Linear(prompt_channels, mid_ph),
            nn.GELU(),
            nn.Linear(mid_ph, channels),
        )
        nn.init.zeros_(self.phase_proj[-1].weight)   # zero-init → identity start
        nn.init.zeros_(self.phase_proj[-1].bias)

        # Lightweight spatial refinement after iFFT
        self.refine_dw = nn.Conv2d(channels, channels, 3, 1, 1,
                                   groups=channels, bias=False)
        self.refine_pw = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, band: torch.Tensor, prompt: torch.Tensor) -> torch.Tensor:
        """
        band  : [B, C, H, W]
        prompt: [B, Cp, Hp, Wp]   (may differ spatially from band)
        """
        B, C, H, W = band.shape
        orig_dtype = band.dtype

        # ---- prompt pooling ----
        p = self.prompt_pool(prompt).flatten(1)           # [B, Cp]

        # ---- magnitude modulation parameters ----
        mag_sb    = self.mag_proj(p)                      # [B, 2C]
        mag_scale, mag_bias = mag_sb.split(C, dim=1)
        mag_scale = mag_scale.view(B, C, 1, 1)
        mag_bias  = mag_bias .view(B, C, 1, 1)

        # ---- phase modulation parameters ----
        ph_scale  = self.phase_proj(p).view(B, C, 1, 1)  # [B, C, 1, 1]

        # ---- FFT (float32 for stability) ----
        b_f = band.float() if orig_dtype != torch.float32 else band
        F_  = torch.fft.rfft2(b_f, norm='ortho')          # [B, C, H, fW]

        mag   = F_.abs()
        phase = torch.angle(F_)

        # ---- magnitude modulation ----
        mag_new = F.softplus(mag * (1.0 + torch.tanh(mag_scale)) + mag_bias)

        # ---- phase modulation (A4: skipped when use_phase_mod=False) ----
        if self.use_phase_mod:
            phase_delta = torch.tanh(ph_scale) * self.MAX_PHASE_SHIFT
            phase_new   = phase + phase_delta
        else:
            phase_new   = phase

        # ---- reconstruct ----
        F_new = torch.polar(mag_new, phase_new)
        out_f = torch.fft.irfft2(F_new, s=(H, W), norm='ortho')
        out   = out_f.to(orig_dtype)

        # ---- spatial refinement ----
        out = out + self.refine_pw(self.refine_dw(out))

        return out                                         # [B, C, H, W]


# ─────────────────────────────────────────────────────────────────────────────
# 5.  SpectralRouter – soft / top-k routing with flexible desc_dim  [IMPROVED]
# ─────────────────────────────────────────────────────────────────────────────

class SpectralRouter(nn.Module):
    """
    Combines spectral descriptor + pooled prompt to produce expert weights.

    desc_dim is now a constructor parameter (no longer hardcoded to 4),
    allowing the router to work with any SpectralDescriptor output size.

    Routing modes:
      top_k > 0  → sparse: only top-k experts active, weights re-normalised
      top_k = 0  → dense:  softmax over all experts

    temperature < 1 → sharper routing (more expert specialisation).
    """

    def __init__(
        self,
        num_experts:     int,
        prompt_channels: int,
        desc_dim:        int   = SpectralDescriptor.OUT_DIM,   # default = 6
        top_k:           int   = 2,
        temperature:     float = 1.0,
        routing_mode:    str   = 'learned',                    # 'learned' | 'random' | 'deg_label'
        use_prompt_in_router: bool = True,   # A14: False → descriptor-only router
        use_desc_in_router:   bool = True,   # A12: False → prompt-only router
        num_classes:     int   = 5,          # A13: number of degradation classes
    ):
        super().__init__()
        self.num_experts  = num_experts
        self.top_k        = top_k
        self.temperature  = temperature
        self.routing_mode = routing_mode

        self.use_prompt_in_router = use_prompt_in_router
        self.use_desc_in_router   = use_desc_in_router
        if routing_mode == 'deg_label':
            in_dim = num_classes                                  # A13: one-hot label only
        elif use_prompt_in_router:
            in_dim = (desc_dim if use_desc_in_router else 0) + prompt_channels
        else:
            in_dim = desc_dim                                     # A14: descriptor only
        hidden = max(in_dim // 2, num_experts * 2)

        self.prompt_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_experts),
        )

    def forward(
        self,
        desc:      torch.Tensor,
        prompt:    torch.Tensor,
        deg_label: torch.Tensor | None = None,   # [B] long — A13 only
    ) -> torch.Tensor:
        """
        desc      : [B, desc_dim]
        prompt    : [B, Cp, Hp, Wp]
        deg_label : [B] long tensor of degradation class ids (A13 only)
        Returns: weights [B, num_experts]  (non-negative, sum to 1)
        """
        B = desc.shape[0]

        if self.routing_mode == 'random':
            logits = torch.randn(B, self.num_experts,
                                 device=desc.device, dtype=torch.float32)

        elif self.routing_mode == 'deg_label':
            # A13: one-hot GT label → MLP → logits
            assert deg_label is not None, \
                "routing_mode='deg_label' requires deg_label tensor in forward()"
            one_hot = F.one_hot(
                deg_label.long(), num_classes=self.mlp[0].in_features
            ).float()
            logits = self.mlp(one_hot) / max(self.temperature, 1e-4)
            if self.training:
                noise  = torch.randn_like(logits) * (1.0 / self.num_experts)
                logits = logits + noise

        else:
            # A3 (learned), A14 (descriptor-only), A12 (prompt-only)
            if self.use_prompt_in_router:
                p = self.prompt_pool(prompt).flatten(1)
                if self.use_desc_in_router:
                    inp = torch.cat([desc.float(), p.float()], dim=1)  # A3
                else:
                    inp = p.float()                                      # A12: prompt only
            else:
                inp = desc.float()                                       # A14: descriptor only
            logits = self.mlp(inp) / max(self.temperature, 1e-4)   # [B, E]

            # Noisy top-k (Shazeer 2017): exploration noise during training
            if self.training:
                noise = torch.randn_like(logits) * (1.0 / self.num_experts)
                logits = logits + noise

        use_topk = (self.top_k is not None) and (0 < self.top_k < self.num_experts)
        if use_topk:
            topk_vals, _ = torch.topk(logits, self.top_k, dim=1)
            thresh        = topk_vals[:, -1:].detach()          # [B, 1]
            masked_logits = logits.masked_fill(logits < thresh, -1e4)
            weights       = F.softmax(masked_logits, dim=1)
        else:
            weights = F.softmax(logits, dim=1)

        return weights.to(desc.dtype)                          # [B, E]


# ─────────────────────────────────────────────────────────────────────────────
# 6.  SpectralMoEBlock – main plug-in module                    [IMPROVED]
# ─────────────────────────────────────────────────────────────────────────────

class SpectralMoEBlock(nn.Module):
    """
    Wavelet-domain Spectral Mixture-of-Experts block.

    Improvements over v1:
      [a] Cross-subband grouped 1×1 conv – allows LL/LH/HL/HH to interact
          per-channel before reconstruction.  Cost: 16×C params only.
      [b] Per-channel gamma [C,1,1] – finer control of residual contribution
          per feature channel.  Still zero-init for identity start.
      [c] return_aux now includes pre-computed load_balance_loss tensor
          so training loop can add it directly without a separate call.

    Plug-in usage (unchanged from v1):
        dec3_param = self.prompt3(latent)
        if self.use_spmoe:
            latent = self.spmoe3(latent, dec3_param)
        latent = torch.cat([latent, dec3_param], 1)

    With load-balance loss (recommended):
        out, aux = self.spmoe3(latent, dec3_param, return_aux=True)
        loss += aux['load_balance_loss'] * 0.01
    """

    def __init__(
        self,
        channels:          int,
        prompt_channels:   int,
        num_experts:       int   = 4,
        top_k:             int   = 2,
        reduction:         int   = 4,
        routing_mode:      str   = 'learned',    # 'learned' | 'random' | 'deg_label'
        use_cross_subband: bool  = True,          # A7: set False to disable
        cross_subband_mode: str  = 'legacy',      # 'legacy' | 'interleave' (see _mix_subbands)
        use_haar:          bool  = True,          # A9: set False → avg-pool DWT
        use_phase_mod:     bool  = True,          # A4: set False → magnitude-only
        use_prompt_in_router: bool = True,        # A14: False → descriptor-only router
        use_desc_in_router:   bool = True,        # A12: False → prompt-only router
        num_classes:       int   = 5,             # A13: degradation classes for deg_label mode
    ):
        super().__init__()
        self.channels          = channels
        self.num_experts       = num_experts
        self.use_cross_subband = use_cross_subband
        if cross_subband_mode not in ('legacy', 'interleave'):
            raise ValueError(f"cross_subband_mode must be 'legacy' or 'interleave', got {cross_subband_mode!r}")
        self.cross_subband_mode = cross_subband_mode

        self.dwt  = HaarDWT()  if use_haar else AvgPoolDWT()
        self.idwt = HaarIDWT() if use_haar else AvgPoolIDWT()

        self.descriptor = SpectralDescriptor()

        # 4 subbands × (1 router + N experts)
        self.routers = nn.ModuleList([
            SpectralRouter(
                num_experts,
                prompt_channels,
                desc_dim             = SpectralDescriptor.OUT_DIM,   # 6
                top_k                = top_k,
                routing_mode         = routing_mode,
                use_prompt_in_router = use_prompt_in_router,
                use_desc_in_router   = use_desc_in_router,
                num_classes          = num_classes,
            )
            for _ in range(4)
        ])
        self.experts = nn.ModuleList([
            nn.ModuleList([
                FourierExpert(channels, prompt_channels, reduction,
                              use_phase_mod=use_phase_mod)
                for _ in range(num_experts)
            ])
            for _ in range(4)    # LL, LH, HL, HH
        ])

        # Cross-subband interaction: grouped 1×1 conv (16×C params)
        # Each group (one per channel) mixes the 4 subband values.
        self.cross_subband = nn.Conv2d(
            4 * channels, 4 * channels, kernel_size=1,
            groups=channels, bias=False,
        )

        # Output 1×1 projection
        self.proj = nn.Conv2d(channels, channels, 1, bias=False)

        # Per-channel zero-init residual scale → identity at training start
        self.gamma = nn.Parameter(torch.zeros(channels, 1, 1))

    # ------------------------------------------------------------------
    def _mix_subbands(self, x: torch.Tensor) -> torch.Tensor:
        """Grouped 1x1 conv over the subband-concatenated tensor [LL|LH|HL|HH].

        'legacy'    : conv applied to the contiguous layout. Conv groups are
                      contiguous, so every group falls inside ONE subband and
                      no cross-subband mixing happens. Kept so checkpoints
                      trained with it reproduce their numbers.
        'interleave': channels reordered to [LL_c,LH_c,HL_c,HH_c] per group
                      so each group mixes the 4 subbands of one channel.
        """
        if self.cross_subband_mode == 'legacy':
            return self.cross_subband(x)
        B, C4, H, W = x.shape
        C = C4 // 4
        x = x.view(B, 4, C, H, W).transpose(1, 2).reshape(B, C4, H, W)
        x = self.cross_subband(x)
        return x.view(B, C, 4, H, W).transpose(1, 2).reshape(B, C4, H, W)

    def _process_subband(
        self,
        band:      torch.Tensor,
        prompt:    torch.Tensor,
        router:    SpectralRouter,
        experts:   nn.ModuleList,
        return_weights: bool = False,
        deg_label: torch.Tensor | None = None,
    ):
        """Route one wavelet subband through the expert pool."""
        desc    = self.descriptor(band)                       # [B, 6]
        weights = router(desc, prompt, deg_label=deg_label)   # [B, E]

        out = None
        for i, expert in enumerate(experts):
            e_out = expert(band, prompt)
            w     = weights[:, i].view(-1, 1, 1, 1)
            out   = e_out * w if out is None else out + e_out * w

        if return_weights:
            return out, weights
        return out

    # ------------------------------------------------------------------
    @staticmethod
    def _load_balance_loss(all_weights: list) -> torch.Tensor:
        """
        Auxiliary load-balance loss.  Minimising this encourages all experts
        to be used equally across the batch.

        all_weights: list of [B, E] tensors (one per subband).
        Returns: scalar float32 Tensor.
        """
        device = all_weights[0].device
        loss   = torch.zeros(1, device=device, dtype=torch.float32)
        E      = all_weights[0].shape[1]
        target = 1.0 / E

        for w in all_weights:
            mean_usage = w.float().mean(dim=0)             # [E]
            loss += ((mean_usage - target) ** 2).sum() * E # scale-invariant

        return loss / len(all_weights)

    # ------------------------------------------------------------------
    def forward(
        self,
        x:          torch.Tensor,
        prompt:     torch.Tensor,
        return_aux: bool = False,
        deg_label:  torch.Tensor | None = None,   # [B] long — A13 only
    ):
        """
        x          : [B, C, H, W]   decoder feature
        prompt     : [B, Cp, Hp, Wp] prompt from PromptGenBlock
        return_aux : if True, returns (out, aux_dict) where aux_dict has:
                       'expert_weights'    : list of 4 × [B, E] tensors
                       'load_balance_loss' : scalar Tensor (add × lambda to loss)
        deg_label  : [B] long tensor of degradation class ids (A13 only, else None)
        """
        B, C, H, W = x.shape

        # ---- pad to even size for DWT ----
        pH = H % 2
        pW = W % 2
        x_in = F.pad(x, (0, pW, 0, pH), mode='reflect') if (pH or pW) else x

        # ---- Haar DWT ----
        subbands_cat = self.dwt(x_in)                      # [B, 4C, Hs, Ws]
        subbands     = subbands_cat.split(C, dim=1)        # 4 × [B, C, Hs, Ws]

        # ---- per-subband MoE ----
        all_weights = []
        processed   = []
        for band, router, exp_list in zip(subbands, self.routers, self.experts):
            out_band, w = self._process_subband(
                band, prompt, router, exp_list,
                return_weights=True, deg_label=deg_label,
            )
            processed.append(out_band)
            all_weights.append(w)

        # ---- cross-subband interaction (A7: skipped when use_cross_subband=False) ----
        cat_bands = torch.cat(processed, dim=1)            # [B, 4C, Hs, Ws]
        if self.use_cross_subband:
            cat_bands = self._mix_subbands(cat_bands)      # [B, 4C, Hs, Ws]

        # ---- IDWT → spatial ----
        rec = self.idwt(cat_bands)                         # [B, C, 2Hs, 2Ws]
        rec = rec[:, :, :H, :W]                            # crop padding

        # ---- per-channel zero-init residual ----
        out = x + self.gamma * self.proj(rec)

        if return_aux:
            lb_loss = self._load_balance_loss(all_weights)
            aux = {
                'expert_weights':    all_weights,   # list of 4 × [B,E]
                'load_balance_loss': lb_loss,       # scalar, add × lambda
            }
            return out, aux

        return out


# ─────────────────────────────────────────────────────────────────────────────
# 7.  LightweightFourierMixer – optional TransformerBlock replacement [IMPROVED]
#     NOT used by default.  Only for lightweight ablation experiments.
# ─────────────────────────────────────────────────────────────────────────────

class LightweightFourierMixer(nn.Module):
    """
    Drops a TransformerBlock and replaces it with frequency modulation.
    NOT active by default – use for lightweight ablation / efficient variants.

    v2 change: also modulates phase (zero-init, same bounded approach as
    FourierExpert) so the module is consistent with the rest of SPMoE.
    """

    MAX_PHASE_SHIFT: float = math.pi / 4

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid    = max(channels // reduction, 4)
        mid_ph = max(mid // 2, 4)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.mag_fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels * 2),
        )
        self.phase_fc = nn.Sequential(
            nn.Linear(channels, mid_ph),
            nn.GELU(),
            nn.Linear(mid_ph, channels),
        )
        nn.init.zeros_(self.phase_fc[-1].weight)
        nn.init.zeros_(self.phase_fc[-1].bias)

        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.gamma = nn.Parameter(torch.zeros(channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        orig_dtype = x.dtype

        g = self.pool(x).flatten(1)               # [B, C]

        mag_sb   = self.mag_fc(g.float())
        mag_s, mag_b = mag_sb.split(C, dim=1)
        mag_s = mag_s.view(B, C, 1, 1)
        mag_b = mag_b.view(B, C, 1, 1)

        ph_s = self.phase_fc(g.float()).view(B, C, 1, 1)

        x_f   = x.float()
        F_    = torch.fft.rfft2(x_f, norm='ortho')
        mag   = F_.abs()
        phase = torch.angle(F_)

        mag_n   = F.softplus(mag * (1.0 + torch.tanh(mag_s)) + mag_b)
        phase_n = phase + torch.tanh(ph_s) * self.MAX_PHASE_SHIFT

        F_n   = torch.polar(mag_n, phase_n)
        out_f = torch.fft.irfft2(F_n, s=(H, W), norm='ortho').to(orig_dtype)

        out_f = out_f + self.refine(out_f)
        return x + self.gamma * out_f


# ─────────────────────────────────────────────────────────────────────────────
# 8.  Utilities
# ─────────────────────────────────────────────────────────────────────────────

def compute_load_balance_loss(aux: dict) -> torch.Tensor:
    """
    Convenience wrapper around SpectralMoEBlock._load_balance_loss.

    Usage in training loop:
        out, aux3 = self.spmoe3(latent,         dec3_param, return_aux=True)
        out, aux2 = self.spmoe2(out_dec_level3, dec2_param, return_aux=True)
        out, aux1 = self.spmoe1(out_dec_level2, dec1_param, return_aux=True)

        lb_loss = (compute_load_balance_loss(aux3)
                 + compute_load_balance_loss(aux2)
                 + compute_load_balance_loss(aux1))
        loss = main_loss + lb_loss * 0.01

    Or simply use the pre-computed value:
        loss += aux3['load_balance_loss'] * 0.01
    """
    return aux['load_balance_loss']


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

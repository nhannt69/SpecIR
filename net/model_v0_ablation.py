## Original PromptIR + SPMoE-PromptIR plug-in
## SPMoE module lives in net/spectral_moe.py
## Set use_spmoe=False to recover vanilla PromptIR behaviour.

import torch
import torch.nn as nn
import torch.nn.functional as F
from pdb import set_trace as stx
import numbers

from einops import rearrange
from einops.layers.torch import Rearrange
import time

from net.spectral_moe_ablation import SpectralMoEBlock
from net.spectral_moe_v2 import SpectralMoEBlockV2, SpectralMixer


##########################################################################
## Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)



##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x



##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)



    def forward(self, x):
        b,c,h,w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out



class resblock(nn.Module):
    def __init__(self, dim):

        super(resblock, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PReLU(),
                                  nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False))

    def forward(self, x):
        res = self.body((x))
        res += x
        return res


##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


##########################################################################
## Transformer Block
class NoMixer(nn.Module):
    """CONTROL token mixer (--token_mixer none): contributes nothing, so a TransformerBlock reduces to
    x + FFN(norm(x)). Used to test whether any token mixer (MDTA or spectral) is needed at all."""

    def forward(self, x):
        return torch.zeros((), dtype=x.dtype, device=x.device)


class UniformAttention(Attention):
    """CONTROL (--token_mixer uniform, TIP T3): MDTA with the map frozen at uniform (tau := 0).
    softmax(0) = 1/C_h, so attn @ v = the per-head channel mean of V at each pixel (the U*V term).
    Same parameters as MDTA (q/k convs kept but unused, temperature unused)."""

    def forward(self, x):
        b, c, h, w = x.shape
        v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)[2]
        v = rearrange(v, 'b (head c) h w -> b head c h w', head=self.num_heads)
        out = v.mean(dim=2, keepdim=True).expand_as(v)
        out = rearrange(out, 'b head c h w -> b (head c) h w')
        return self.project_out(out)


class _ScaledMixer(nn.Module):
    """Base for the cheap same-position token-mixer controls (TIP T5): out = gamma * mix(x),
    gamma per channel, zero-init (LayerScale), exactly like SpectralMixer. No channel mixing."""

    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(channels, 1, 1))

    def forward(self, x):
        return self.gamma * self.mix(x)


class DWConvMixer(_ScaledMixer):
    """--token_mixer dwconv: depthwise 7x7 convolution (local, static)."""

    def __init__(self, channels, k=7):
        super().__init__(channels)
        self.dw = nn.Conv2d(channels, channels, k, 1, k // 2, groups=channels, bias=False)

    def mix(self, x):
        return self.dw(x)


class PoolMixer(_ScaledMixer):
    """--token_mixer pool: PoolFormer mixer avgpool3x3(x) - x (local, parameter free)."""

    def mix(self, x):
        return F.avg_pool2d(x, 3, 1, 1, count_include_pad=False) - x


class GlobalFilterMixer(_ScaledMixer):
    """--token_mixer gfnet: GFNet global filter, a free-form complex filter per channel on a coarse
    (gh x gw) rfft grid, bilinearly resized to the input spectrum (resolution independent, static)."""

    def __init__(self, channels, gh=16, gw=9):
        super().__init__(channels)
        w = torch.zeros(1, channels * 2, gh, gw)
        w[:, :channels] = 1.0                           # real part 1, imag 0 -> all-pass at init
        self.weight = nn.Parameter(w)

    def mix(self, x):
        B, C, H, W = x.shape
        spec = torch.fft.rfft2(x.float(), norm='ortho')
        g = F.interpolate(self.weight, size=spec.shape[-2:], mode='bilinear', align_corners=True)
        g = torch.complex(g[:, :C], g[:, C:])
        return torch.fft.irfft2(spec * g, s=(H, W), norm='ortho').to(x.dtype)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


class SparseWindowRefine(nn.Module):
    """Round-4 spatial-sparsity path (P4, analysis/tip/arch_proposal_v2.md). A scorer rates every ws x ws window of the
    full-resolution decoder features; only the top-rho windows (with a halo of `halo` px of context) are processed by
    `nblocks` extra blocks; their residual update, gated by sigmoid(score), is written back. P4: if the base error is
    concentrated (E_e(rho) >> rho, measured for L17: rain 0.84, SOTS 0.61, noise 0.42 at rho=0.2) a sparse path can
    reach most of the error at rho of the dense cost. The gate gives the scorer a gradient (selection is learned)."""
    def __init__(self, dim, nblocks=2, rho=0.2, ws=8, halo=4, ffn_expansion_factor=2.0, bias=False, LayerNorm_type='WithBias'):
        super().__init__()
        self.rho, self.ws, self.halo = rho, ws, halo
        self.scorer = nn.Sequential(nn.Conv2d(dim, 16, 3, 1, 1), nn.GELU(), nn.Conv2d(16, 1, 1))
        nn.init.normal_(self.scorer[-1].weight, std=1e-3); nn.init.zeros_(self.scorer[-1].bias)   # ~0 score: gate ~0.5, no ties
        self.blocks = nn.Sequential(*[TransformerBlock(dim, 1, ffn_expansion_factor, bias, LayerNorm_type) for _ in range(nblocks)])
        self.last_idx = None

    def forward(self, x):
        B, C, H, W = x.shape; ws, h = self.ws, self.halo
        ph, pw = (-H) % ws, (-W) % ws
        xp = F.pad(x, (0, pw, 0, ph), mode='replicate') if (ph or pw) else x
        Hp, Wp = xp.shape[-2:]; nh, nw = Hp // ws, Wp // ws; Nw = nh * nw
        score = F.avg_pool2d(self.scorer(xp), ws).flatten(1)                     # B x Nw
        k = max(1, int(round(self.rho * Nw)))
        sc, idx = score.topk(k, dim=1)                                           # B x k
        self.last_idx = idx
        K = ws + 2 * h
        cols = F.unfold(F.pad(xp, (h, h, h, h), mode='replicate'), K, stride=ws)  # B x C*K*K x Nw
        win = torch.gather(cols, 2, idx.unsqueeze(1).expand(-1, cols.shape[1], -1))  # B x C*K*K x k
        win = win.transpose(1, 2).reshape(B * k, C, K, K)
        d = self.blocks(win) - win
        d = d[:, :, h:h + ws, h:h + ws] * torch.sigmoid(sc).reshape(B * k, 1, 1, 1)
        d = d.reshape(B, k, C * ws * ws).transpose(1, 2)                         # B x C*ws*ws x k
        full = torch.zeros(B, C * ws * ws, Nw, device=x.device, dtype=d.dtype)
        full = full.scatter(2, idx.unsqueeze(1).expand(-1, d.shape[1], -1), d)
        delta = F.fold(full, (Hp, Wp), ws, stride=ws)
        return x + delta[:, :, :H, :W].to(x.dtype)



##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x




##########################################################################
##---------- Prompt Gen Module -----------------------
class PromptGenBlock(nn.Module):
    def __init__(self,prompt_dim=128,prompt_len=5,prompt_size = 96,lin_dim = 192):
        super(PromptGenBlock,self).__init__()
        self.prompt_param = nn.Parameter(torch.rand(1,prompt_len,prompt_dim,prompt_size,prompt_size))
        self.linear_layer = nn.Linear(lin_dim,prompt_len)
        self.conv3x3 = nn.Conv2d(prompt_dim,prompt_dim,kernel_size=3,stride=1,padding=1,bias=False)


    def forward(self,x):
        B,C,H,W = x.shape
        emb = x.mean(dim=(-2,-1))
        prompt_weights = F.softmax(self.linear_layer(emb),dim=1)
        prompt = prompt_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * self.prompt_param.unsqueeze(0).repeat(B,1,1,1,1,1).squeeze(1)
        prompt = torch.sum(prompt,dim=1)
        prompt = F.interpolate(prompt,(H,W),mode="bilinear")
        prompt = self.conv3x3(prompt)

        return prompt


##########################################################################
##---------- PromptIR + optional SPMoE-PromptIR -----------------------
#
#  Channel map (default dim=48):
#    latent          → int(dim*2**3) = 384   prompt3 → 320ch  (lin_dim=384)
#    out_dec_level3  → int(dim*2**2) = 192   prompt2 → 128ch  (lin_dim=192)
#    out_dec_level2  → int(dim*2**1) =  96   prompt1 →  64ch  (lin_dim= 96)

def _dim_block(in_ch, out_ch, slim, ratio, heads, ffn_expansion_factor, bias, LayerNorm_type):
    """PromptIR DIM (prompt interaction): TransformerBlock(in_ch) + 1x1 reduce to out_ch.
    slim=True: 1x1 in_ch -> w, TransformerBlock(w), 1x1 w -> out_ch, with w ~= in_ch / ratio
    (rounded to a multiple of heads). Same call pattern, so forward() is unchanged."""
    if not slim:
        return (TransformerBlock(dim=in_ch, num_heads=heads, ffn_expansion_factor=ffn_expansion_factor,
                                 bias=bias, LayerNorm_type=LayerNorm_type),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias))
    w = max(heads * 8, int(round(in_ch / ratio / heads)) * heads)
    return (nn.Sequential(nn.Conv2d(in_ch, w, kernel_size=1, bias=bias),
                          TransformerBlock(dim=w, num_heads=heads, ffn_expansion_factor=ffn_expansion_factor,
                                           bias=bias, LayerNorm_type=LayerNorm_type)),
            nn.Conv2d(w, out_ch, kernel_size=1, bias=bias))


class WaFIR(nn.Module):
    def __init__(self,
        inp_channels=3,
        out_channels=3,
        dim = 48,
        num_blocks = [4,6,6,8],
        num_refinement_blocks = 4,
        heads = [1,2,4,8],
        ffn_expansion_factor = 2.66,
        bias = False,
        LayerNorm_type = 'WithBias',   ## Other option 'BiasFree'
        decoder = False,
        # ---- SPMoE options ------------------------------------------------
        # spmoe_layers controls which decoder levels receive SPMoE:
        #   0 → A0: vanilla PromptIR (no SPMoE)
        #   1 → A1: only deepest decoder level (spmoe3, 384ch at latent)
        #   2 → A2: two deepest levels (spmoe3 + spmoe2)
        #   3 → A3: all three levels — full SPMoE-PromptIR (default)
        spmoe_layers = 3,
        spmoe_num_experts = 4,
        spmoe_top_k = 2,
        spmoe_reduction = 4,
        spmoe_routing_mode = 'learned',    # 'learned' | 'random' | 'deg_label'
        spmoe_use_cross_subband = True,    # A7: False → disable cross-subband conv
        spmoe_cross_subband_mode = 'legacy',  # 'interleave' = correct cross-subband mixing
        spmoe_use_haar = True,             # A9: False → replace Haar with avg pool
        spmoe_use_phase_mod = True,        # A4: False → magnitude-only FourierExpert
        spmoe_router_use_prompt = True,    # A14: False → descriptor-only router (no prompt in MLP)
        spmoe_router_use_desc   = True,    # A12: False → prompt-only router (no spectral descriptor)
        spmoe_num_classes = 5,             # A13: number of degradation classes for deg_label routing
        spmoe_encoder = False,             # A15: also apply SPMoE on encoder levels 1/2/3
        # ---- WaFIR-v2 options (net/spectral_moe_v2.py) --------------------
        spmoe_version = 1,                 # 1 = original SPMoE, 2 = SpectralMoEBlockV2
        spmoe_replace_dim = False,         # v2: SPMoE REPLACES PromptIR's DIM block at each SPMoE level
        spmoe_replace_dim_levels = '123',  # v2: which levels lose their DIM when replace_dim is on ('3' = deepest only)
        # ---- parameter-efficiency options (any spmoe_version, incl. the PromptIR baseline) ----
        slim_dim_levels = '',              # decoder levels whose DIM is slimmed, e.g. '3' or '23' ('' = none)
        slim_dim_ratio = 4,                # slim DIM width ~= DIM input channels / ratio
        prompt_size_cap = 0,               # cap the spatial size of the learnable prompts (0 = PromptIR 64/32/16)
        drop_dead_layers = False,          # do not build the 6 PromptIR layers that forward() never uses (0.22M)
        no_dim_levels = '',                # remove the DIM at these levels even WITHOUT SPMoE (control for replace_dim)
        spmoe_affine = False,              # v2: affine experts (gain * spectrum + per-channel offset)
        spmoe_desc_energy = False,         # v2: descriptor + log mean power (absolute level)
        token_mixer = 'mdta',              # 'mdta' (Restormer/PromptIR attention) | 'spectral' (SpectralMixer)
        token_mixer_scope = 'all',         # 'all' TransformerBlocks | 'latent' only
        mixer_experts = 4,                 # ablation: experts in the SpectralMixer (1 = single conditioned filter)
        mixer_no_desc = False,             # ablation: SpectralMixer conditioned on GAP only (no spectral descriptor)
        mixer_gumbel = False,              # ablation: hard Gumbel-softmax routing in the SpectralMixer (argmax at eval)
        mixer_gumbel_tau = 1.0,
        swr_blocks = 0,                    # round 4: SparseWindowRefine blocks after refinement (0 = off)
        swr_rho = 0.2,
        swr_ws = 8,
        phys_head = False,                 # TIP D3 option A: (t, A) from latent features + analytic ASM inversion as the skip
        spmoe_route_grid = 2,              # v2: RxR routing windows per subband (1 = image-level)
        spmoe_radial_bins = 8,             # v2: radial bins of the expert gain profile
        spmoe_angular_bins = 3,            # v2: angular sectors of the expert gain profile
        spmoe_gain_rank = 4,               # v2: low-rank channel mixing of the gain profile
        spmoe_expert_hidden = 64,          # v2: hidden width of the expert MLP
        spmoe_shared_pool = True,          # v2: one expert pool for all subbands (False = v1-style pools)
        spmoe_desc_in_expert = True,       # v2: expert conditioning = [prompt ; descriptor]
    ):

        super(WaFIR, self).__init__()
        if spmoe_version not in (1, 2):
            raise ValueError(f"spmoe_version must be 1 or 2, got {spmoe_version!r}")
        if spmoe_version == 2 and spmoe_encoder:
            raise NotImplementedError("spmoe_encoder (A15) is only implemented for spmoe_version=1")
        if spmoe_replace_dim and spmoe_version != 2:
            raise ValueError("spmoe_replace_dim requires spmoe_version=2")
        self.spmoe_version = spmoe_version

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.decoder    = decoder
        self.use_spmoe  = (spmoe_layers > 0) and decoder   # any SPMoE active?
        self.use_spmoe3 = (spmoe_layers >= 1) and decoder  # deepest level (latent, 384ch)
        self.use_spmoe2 = (spmoe_layers >= 2) and decoder  # mid level (192ch)
        self.use_spmoe1 = (spmoe_layers >= 3) and decoder  # shallow level (96ch)
        self.use_enc_spmoe = spmoe_encoder   # encoder SPMoE (A15)

        if self.decoder:
            self.prompt1 = PromptGenBlock(prompt_dim=64,  prompt_len=5, prompt_size=(min(64, prompt_size_cap) if prompt_size_cap else 64), lin_dim=int(dim*2**1))
            self.prompt2 = PromptGenBlock(prompt_dim=128, prompt_len=5, prompt_size=(min(32, prompt_size_cap) if prompt_size_cap else 32), lin_dim=int(dim*2**2))
            self.prompt3 = PromptGenBlock(prompt_dim=320, prompt_len=5, prompt_size=(min(16, prompt_size_cap) if prompt_size_cap else 16), lin_dim=int(dim*2**3))

        # ---- SPMoE blocks (created only for active levels) ----------------
        def make_spmoe(channels, prompt_channels):
            if spmoe_version == 2:
                return SpectralMoEBlockV2(
                    channels             = channels,
                    prompt_channels      = prompt_channels,
                    num_experts          = spmoe_num_experts,
                    top_k                = spmoe_top_k,
                    route_grid           = spmoe_route_grid,
                    radial_bins          = spmoe_radial_bins,
                    angular_bins         = spmoe_angular_bins,
                    gain_rank            = spmoe_gain_rank,
                    expert_hidden        = spmoe_expert_hidden,
                    shared_pool          = spmoe_shared_pool,
                    use_desc_in_router   = spmoe_router_use_desc,
                    use_prompt_in_router = spmoe_router_use_prompt,
                    use_desc_in_expert   = spmoe_desc_in_expert,
                    use_cross_subband    = spmoe_use_cross_subband,
                    routing_mode         = spmoe_routing_mode,
                    affine_offset        = spmoe_affine,
                    desc_energy          = spmoe_desc_energy,
                )
            return SpectralMoEBlock(
                channels           = channels,
                prompt_channels    = prompt_channels,
                num_experts        = spmoe_num_experts,
                top_k              = spmoe_top_k,
                reduction          = spmoe_reduction,
                routing_mode       = spmoe_routing_mode,
                use_cross_subband  = spmoe_use_cross_subband,
                cross_subband_mode = spmoe_cross_subband_mode,
                use_haar           = spmoe_use_haar,
                use_phase_mod      = spmoe_use_phase_mod,
                use_prompt_in_router = spmoe_router_use_prompt,
                use_desc_in_router   = spmoe_router_use_desc,
                num_classes        = spmoe_num_classes,
            )

        if self.use_spmoe3:
            self.spmoe3 = make_spmoe(int(dim * 2**3), 320)   # latent 384ch, prompt3 320ch
        if self.use_spmoe2:
            self.spmoe2 = make_spmoe(int(dim * 2**2), 128)   # out_dec_level3 192ch, prompt2 128ch
        if self.use_spmoe1:
            self.spmoe1 = make_spmoe(int(dim * 2**1), 64)    # out_dec_level2 96ch, prompt1 64ch

        # ---- v2 option: SPMoE replaces the DIM (prompt-interaction) block ----
        # PromptIR's DIM = cat([feat, prompt]) -> TransformerBlock -> 1x1 reduce.
        # With replace_dim the prompt reaches the features only through SPMoE
        # (routing + gain conditioning) and the DIM block is not built at all.
        # Level 3 DIM also reduces 384 -> 192 channels, so a 1x1 conv keeps that.
        self.replace_dim3 = (bool(spmoe_replace_dim) and self.use_spmoe3 and '3' in str(spmoe_replace_dim_levels)) \
            or (self.decoder and '3' in str(no_dim_levels))
        self.replace_dim2 = (bool(spmoe_replace_dim) and self.use_spmoe2 and '2' in str(spmoe_replace_dim_levels)) \
            or (self.decoder and '2' in str(no_dim_levels))
        self.replace_dim1 = (bool(spmoe_replace_dim) and self.use_spmoe1 and '1' in str(spmoe_replace_dim_levels)) \
            or (self.decoder and '1' in str(no_dim_levels))
        if self.replace_dim3:
            self.reduce_level3 = nn.Conv2d(int(dim*2**3), int(dim*2**2), kernel_size=1, bias=bias)

        # ---- Encoder SPMoE blocks (A15: spmoe_encoder=True) ------------------
        # Each encoder level gets a lightweight 1x1 conv to project features to
        # a 64-ch self-prompt, then a SpectralMoEBlock (always routing_mode='learned').
        # prompt_channels=64 is consistent with decoder spmoe1 (prompt1 = 64ch).
        if self.use_enc_spmoe:
            self.enc_prompt_proj1 = nn.Conv2d(dim,           64, kernel_size=1, bias=bias)
            self.enc_prompt_proj2 = nn.Conv2d(int(dim*2**1), 64, kernel_size=1, bias=bias)
            self.enc_prompt_proj3 = nn.Conv2d(int(dim*2**2), 64, kernel_size=1, bias=bias)
            self.enc_spmoe_e1 = SpectralMoEBlock(
                channels             = dim,              # 48
                prompt_channels      = 64,
                num_experts          = spmoe_num_experts,
                top_k                = spmoe_top_k,
                reduction            = spmoe_reduction,
                routing_mode         = 'learned',        # always learned for encoder
                use_cross_subband    = spmoe_use_cross_subband,
                cross_subband_mode   = spmoe_cross_subband_mode,
                use_haar             = spmoe_use_haar,
                use_phase_mod        = spmoe_use_phase_mod,
                use_prompt_in_router = spmoe_router_use_prompt,
                num_classes          = spmoe_num_classes,
            )
            self.enc_spmoe_e2 = SpectralMoEBlock(
                channels             = int(dim*2**1),    # 96
                prompt_channels      = 64,
                num_experts          = spmoe_num_experts,
                top_k                = spmoe_top_k,
                reduction            = spmoe_reduction,
                routing_mode         = 'learned',
                use_cross_subband    = spmoe_use_cross_subband,
                cross_subband_mode   = spmoe_cross_subband_mode,
                use_haar             = spmoe_use_haar,
                use_phase_mod        = spmoe_use_phase_mod,
                use_prompt_in_router = spmoe_router_use_prompt,
                num_classes          = spmoe_num_classes,
            )
            self.enc_spmoe_e3 = SpectralMoEBlock(
                channels             = int(dim*2**2),    # 192
                prompt_channels      = 64,
                num_experts          = spmoe_num_experts,
                top_k                = spmoe_top_k,
                reduction            = spmoe_reduction,
                routing_mode         = 'learned',
                use_cross_subband    = spmoe_use_cross_subband,
                cross_subband_mode   = spmoe_cross_subband_mode,
                use_haar             = spmoe_use_haar,
                use_phase_mod        = spmoe_use_phase_mod,
                use_prompt_in_router = spmoe_router_use_prompt,
                num_classes          = spmoe_num_classes,
            )

        if not drop_dead_layers:
            self.chnl_reduce1 = nn.Conv2d(64,64,kernel_size=1,bias=bias)
        if not drop_dead_layers:
            self.chnl_reduce2 = nn.Conv2d(128,128,kernel_size=1,bias=bias)
        if not drop_dead_layers:
            self.chnl_reduce3 = nn.Conv2d(320,256,kernel_size=1,bias=bias)

        if not drop_dead_layers:
            self.reduce_noise_channel_1 = nn.Conv2d(dim + 64, dim, kernel_size=1, bias=bias)
        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)

        if not drop_dead_layers:
            self.reduce_noise_channel_2 = nn.Conv2d(int(dim*2**1) + 128, int(dim*2**1), kernel_size=1, bias=bias)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim*2**1))

        if not drop_dead_layers:
            self.reduce_noise_channel_3 = nn.Conv2d(int(dim*2**2) + 256, int(dim*2**2), kernel_size=1, bias=bias)
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim*2**2))
        self.latent = nn.Sequential(*[TransformerBlock(dim=int(dim*2**3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])

        self.up4_3 = Upsample(int(dim*2**2))
        self.reduce_chan_level3 = nn.Conv2d(int(dim*2**1)+int(dim*2**2), int(dim*2**2), kernel_size=1, bias=bias)  # 96+192 -> 192 at dim 48
        if not self.replace_dim3:
            self.noise_level3, self.reduce_noise_level3 = _dim_block(
                int(dim*2**3) + 320, int(dim*2**2), '3' in str(slim_dim_levels), slim_dim_ratio, heads[2], ffn_expansion_factor, bias, LayerNorm_type)

        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.up3_2 = Upsample(int(dim*2**2))
        self.reduce_chan_level2 = nn.Conv2d(int(dim*2**2), int(dim*2**1), kernel_size=1, bias=bias)
        if not self.replace_dim2:
            self.noise_level2, self.reduce_noise_level2 = _dim_block(
                int(dim*2**2) + 128, int(dim*2**2), '2' in str(slim_dim_levels), slim_dim_ratio, heads[2], ffn_expansion_factor, bias, LayerNorm_type)

        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])

        self.up2_1 = Upsample(int(dim*2**1))

        if not self.replace_dim1:
            self.noise_level1, self.reduce_noise_level1 = _dim_block(
                int(dim*2**1) + 64, int(dim*2**1), '1' in str(slim_dim_levels), slim_dim_ratio, heads[2], ffn_expansion_factor, bias, LayerNorm_type)

        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])

        self.refinement = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim*2**1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

        # ---- D3 option A: physics skip. y = t x + (1 - t) A  =>  x_phys = (y - (1 - t) A) / t, t on the 1/8 grid.
        # t is initialised near 1 (identity skip = PromptIR's '+ inp_img'), so non-haze inputs start unchanged.
        self.phys_head = phys_head
        if phys_head:
            c8 = int(dim*2**3)
            self.phys_t = nn.Sequential(nn.Conv2d(c8, 32, 1), nn.GELU(), nn.Conv2d(32, 1, 3, 1, 1))
            nn.init.zeros_(self.phys_t[-1].weight); nn.init.constant_(self.phys_t[-1].bias, 6.0)
            self.phys_A = nn.Sequential(nn.Linear(c8, 32), nn.GELU(), nn.Linear(32, 3))

        self.swr = SparseWindowRefine(int(dim*2**1), swr_blocks, swr_rho, swr_ws, ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) if swr_blocks > 0 else None

        # ---- token mixer swap: replace MDTA by a SpectralMixer in the chosen TransformerBlocks ----
        MIXERS = ('mdta', 'spectral', 'none', 'uniform', 'static', 'dwconv', 'pool', 'gfnet')
        if token_mixer not in MIXERS:
            raise ValueError(f"token_mixer must be one of {MIXERS}, got {token_mixer!r}")
        self.token_mixer = token_mixer
        if token_mixer != 'mdta':
            root_mod = self.latent if token_mixer_scope == 'latent' else self
            for blk in [m for m in root_mod.modules() if isinstance(m, TransformerBlock)]:
                if token_mixer == 'spectral':
                    blk.attn = SpectralMixer(blk.attn.project_out.out_channels,
                                             num_experts=mixer_experts, use_desc=not mixer_no_desc,
                                             gumbel=mixer_gumbel, gumbel_tau=mixer_gumbel_tau)
                elif token_mixer == 'none':  # CONTROL: no token mixer at all, block = x + FFN(norm(x))
                    blk.attn = NoMixer()
                else:                        # TIP T3/T5 controls at the same position
                    C = blk.attn.project_out.out_channels
                    if token_mixer == 'uniform':
                        u = UniformAttention(C, blk.attn.num_heads, blk.attn.project_out.bias is not None)
                        blk.attn = u
                    elif token_mixer == 'static':
                        blk.attn = SpectralMixer(C, num_experts=1, use_desc=False, static=True)
                    elif token_mixer == 'dwconv':
                        blk.attn = DWConvMixer(C)
                    elif token_mixer == 'pool':
                        blk.attn = PoolMixer(C)
                    elif token_mixer == 'gfnet':
                        blk.attn = GlobalFilterMixer(C)

    def forward(self, inp_img, noise_emb=None, return_aux=False, deg_label=None):
        """
        deg_label: [B] long tensor of degradation class ids.
                   Required when routing_mode='deg_label' (A13); None otherwise.
                   Flows only to SpectralRouter — never to encoder, decoder, or experts.
        """
        inp_enc_level1 = self.patch_embed(inp_img)

        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        if self.use_enc_spmoe:
            enc_p1 = self.enc_prompt_proj1(out_enc_level1)
            out_enc_level1 = self.enc_spmoe_e1(out_enc_level1, enc_p1)

        inp_enc_level2 = self.down1_2(out_enc_level1)

        out_enc_level2 = self.encoder_level2(inp_enc_level2)
        if self.use_enc_spmoe:
            enc_p2 = self.enc_prompt_proj2(out_enc_level2)
            out_enc_level2 = self.enc_spmoe_e2(out_enc_level2, enc_p2)

        inp_enc_level3 = self.down2_3(out_enc_level2)

        out_enc_level3 = self.encoder_level3(inp_enc_level3)
        if self.use_enc_spmoe:
            enc_p3 = self.enc_prompt_proj3(out_enc_level3)
            out_enc_level3 = self.enc_spmoe_e3(out_enc_level3, enc_p3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)
        if self.phys_head:
            t_phys = 0.05 + 0.95 * torch.sigmoid(self.phys_t(latent))
            A_phys = torch.sigmoid(self.phys_A(latent.mean((2, 3))))[..., None, None]
            t_up = F.interpolate(t_phys, size=inp_img.shape[-2:], mode='bilinear', align_corners=False)
            skip = ((inp_img - (1 - t_up) * A_phys) / t_up).clamp(-0.5, 1.5)
        else:
            skip = inp_img

        aux3 = aux2 = aux1 = None

        if self.decoder:
            dec3_param = self.prompt3(latent)   # latent: [B,384,H,W], dec3_param: [B,320,H,W]

            # SPMoE: spectral frequency modulation guided by degradation prompt
            if self.use_spmoe3:
                if return_aux:
                    latent, aux3 = self.spmoe3(latent, dec3_param, return_aux=True, deg_label=deg_label)
                else:
                    latent = self.spmoe3(latent, dec3_param, deg_label=deg_label)

            if self.replace_dim3:
                latent = self.reduce_level3(latent)          # 384 -> 192, no DIM
            else:
                latent = torch.cat([latent, dec3_param], 1)
                latent = self.noise_level3(latent)
                latent = self.reduce_noise_level3(latent)

        inp_dec_level3 = self.up4_3(latent)

        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)

        out_dec_level3 = self.decoder_level3(inp_dec_level3)

        if self.decoder:
            dec2_param = self.prompt2(out_dec_level3)   # [B,128,H,W]

            if self.use_spmoe2:
                if return_aux:
                    out_dec_level3, aux2 = self.spmoe2(out_dec_level3, dec2_param, return_aux=True, deg_label=deg_label)
                else:
                    out_dec_level3 = self.spmoe2(out_dec_level3, dec2_param, deg_label=deg_label)

            if not self.replace_dim2:
                out_dec_level3 = torch.cat([out_dec_level3, dec2_param], 1)
                out_dec_level3 = self.noise_level2(out_dec_level3)
                out_dec_level3 = self.reduce_noise_level2(out_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)

        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        if self.decoder:
            dec1_param = self.prompt1(out_dec_level2)   # [B,64,H,W]

            if self.use_spmoe1:
                if return_aux:
                    out_dec_level2, aux1 = self.spmoe1(out_dec_level2, dec1_param, return_aux=True, deg_label=deg_label)
                else:
                    out_dec_level2 = self.spmoe1(out_dec_level2, dec1_param, deg_label=deg_label)

            if not self.replace_dim1:
                out_dec_level2 = torch.cat([out_dec_level2, dec1_param], 1)
                out_dec_level2 = self.noise_level1(out_dec_level2)
                out_dec_level2 = self.reduce_noise_level1(out_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)

        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        out_dec_level1 = self.refinement(out_dec_level1)
        if self.swr is not None:
            out_dec_level1 = self.swr(out_dec_level1)

        out_dec_level1 = self.output(out_dec_level1) + skip

        if return_aux and self.use_spmoe:
            active = [a for a in [aux3, aux2, aux1] if a is not None]
            lb = sum(a['load_balance_loss'] for a in active) / len(active)
            return out_dec_level1, {'load_balance_loss': lb}

        return out_dec_level1























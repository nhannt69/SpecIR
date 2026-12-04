import argparse

parser = argparse.ArgumentParser()

# Input Parameters
parser.add_argument('--cuda', type=int, default=0)

parser.add_argument('--epochs', type=int, default=5, help='maximum number of epochs to train the total model.')
parser.add_argument('--batch_size', type=int,default=8,help="Batch size to use per GPU")
parser.add_argument('--lr', type=float, default=2e-4, help='learning rate of encoder.')

parser.add_argument('--de_type', nargs='+', default=['denoise_15', 'denoise_25', 'denoise_50', 'derain', 'dehaze'],
                    help='which type of degradations is training and testing for.')

parser.add_argument('--patch_size', type=int, default=128, help='patchsize of input.')
parser.add_argument('--num_workers', type=int, default=16, help='number of workers.')

# path
parser.add_argument('--denoise_dir', type=str, default='data/Train/Denoise/',
                    help='where clean images of denoising saves.')
parser.add_argument('--derain_dir', type=str, default='data/Train/Derain/',
                    help='where training images of deraining saves.')
parser.add_argument('--dehaze_dir', type=str, default='data/Train/Dehaze/',
                    help='where training images of dehazing saves.')
parser.add_argument('--rain_repeat', type=int, default=120, help='Repeat factor for rainy training samples')
# five-degradation protocol (IDR / AdaIR / MoCE-IR): add 'deblur' and 'enhance' to --de_type
parser.add_argument('--deblur_dir', type=str, default='data/Train/Deblur/',
                    help='GoPro train set: blur/ + sharp/ (flat, AdaIR layout) or GOPR*/blur + GOPR*/sharp')
parser.add_argument('--enhance_dir', type=str, default='data/Train/Enhance/',
                    help='LOL train set: low/ + gt/ (AdaIR layout) or low/ + high/ (original LOL)')
parser.add_argument('--deblur_repeat', type=int, default=5, help='Repeat factor for GoPro training pairs (AdaIR: 5)')
parser.add_argument('--enhance_repeat', type=int, default=20, help='Repeat factor for LOL training pairs (AdaIR: 20)')
parser.add_argument('--gopro_path', type=str, default='test/Main/deblur/gopro/', help='GoPro test dir: input/ + target/')
parser.add_argument('--lol_path', type=str, default='test/Main/enhance/lol/', help='LOL test dir: input/ + target/')
parser.add_argument('--denoise_max_imgs', type=int, default=-1, help='Max clean images for denoise training (-1 = all)')
parser.add_argument('--dehaze_max_imgs', type=int, default=-1, help='Max hazy images for dehaze training (-1 = all)')
parser.add_argument('--output_path', type=str, default="output/", help='output save path')
parser.add_argument('--ckpt_path', type=str, default="ckpt", help='checkpoint save path')
parser.add_argument("--wblogger",type=str,default="promptir",help = "Determine to log to wandb or not and the project name")
parser.add_argument("--ckpt_dir",type=str,default="train_ckpt",help = "Name of the Directory where the checkpoint is to be saved")
parser.add_argument("--num_gpus",type=int,default= 1,help = "Number of GPUs to use for training")

# Validation dataset paths (used during training to track per-degradation PSNR/SSIM)
parser.add_argument('--denoise_path',   type=str, default='test/Main/denoise/bsd68/',     help='BSD68 test dir (expects original/ + noise{sigma}/ subdirs)')
parser.add_argument('--urban100_path',  type=str, default='test/Main/denoise/urban100/',  help='Urban100 test dir (flat clean images, noise added at runtime)')
parser.add_argument('--derain_path',    type=str, default='test/Main/derain/Rain100L/', help='test derain image dir')
parser.add_argument('--dehaze_path',    type=str, default='test/Main/dehaze/',          help='test dehaze image dir')
parser.add_argument('--val_freq',     type=int, default=1, help='run validation every N epochs; 0 = no validation (no best.ckpt, report last.ckpt)')
parser.add_argument('--resume_ckpt',  type=str, default=None, help='path to checkpoint to resume training from')

# Ablation control
parser.add_argument('--spmoe_layers', type=int, default=3, choices=[0, 1, 2, 3],
                    help='Number of decoder levels with SPMoE: 0=baseline, 1=deepest only, 2=two deepest, 3=all (default)')
parser.add_argument('--spmoe_top_k', type=int, default=2,
                    help='Top-k experts per routing decision: 2=default(A3), 1=top-1(A6)')
parser.add_argument('--routing_mode', type=str, default='learned',
                    choices=['learned', 'random', 'deg_label'],
                    help='Routing strategy: learned=normal MLP routing (default), random=A5 ablation, deg_label=A13 oracle')
parser.add_argument('--num_deg_classes', type=int, default=5,
                    help='A13: number of degradation classes for deg_label routing')
parser.add_argument('--no_phase_mod', action='store_true',
                    help='A4: disable phase modulation in FourierExpert (magnitude-only)')
parser.add_argument('--cross_subband_mode', type=str, default='legacy', choices=['legacy', 'interleave'],
                    help="legacy: original wiring (groups stay inside one subband, no mixing; use for old ckpts). "
                         "interleave: fixed, each group mixes LL/LH/HL/HH of one channel")
parser.add_argument('--no_cross_subband', action='store_true',
                    help='A7: disable cross-subband grouped 1×1 conv inside SpectralMoEBlock')
parser.add_argument('--no_haar', action='store_true',
                    help='A9: replace Haar DWT/IDWT with simple 2×2 average pooling')
parser.add_argument('--no_router_prompt', action='store_true',
                    help='A14: descriptor-only router — remove prompt from routing MLP input')
parser.add_argument('--no_spectral_desc', action='store_true',
                    help='A12: prompt-only router — remove spectral descriptor from routing MLP input')
parser.add_argument('--spmoe_encoder', action='store_true',
                    help='A15: also apply SPMoE on encoder levels 1/2/3 (always learned routing)')

# WaFIR-v2 (net/spectral_moe_v2.py)
parser.add_argument('--spmoe_version', type=int, default=1, choices=[1, 2],
                    help='1 = original SPMoE (default, old ckpts); 2 = WaFIR-v2 block: shared expert pool, '
                         'frequency-selective gain experts, region-level routing, scale-invariant descriptor')
parser.add_argument('--spmoe_replace_dim', action='store_true',
                    help='v2: SPMoE replaces PromptIR\'s DIM block at each SPMoE level (fewer params than PromptIR)')
parser.add_argument('--spmoe_replace_dim_levels', type=str, default='123',
                    help="v2 + --spmoe_replace_dim: decoder levels whose DIM is replaced, e.g. '3' = deepest only (default all)")
parser.add_argument('--slim_dim_levels', type=str, default='',
                    help="decoder levels whose PromptIR DIM block is slimmed (1x1 -> narrow TransformerBlock -> 1x1), e.g. '3' or '23'")
parser.add_argument('--slim_dim_ratio', type=int, default=4, help='slim DIM width ~= DIM input channels / ratio')
parser.add_argument('--prompt_size_cap', type=int, default=0,
                    help='cap the spatial size of the learnable prompts (0 = PromptIR 64/32/16; 16 saves ~1.7M params)')
parser.add_argument('--spmoe_affine', action='store_true',
                    help='v2: affine experts (gain * spectrum + per-channel additive offset, zero-init)')
parser.add_argument('--spmoe_desc_energy', action='store_true',
                    help='v2: add log mean power (absolute level) as a 7th descriptor dim')
parser.add_argument('--token_mixer', type=str, default='mdta', choices=['mdta', 'spectral', 'none', 'uniform', 'static', 'dwconv', 'pool', 'gfnet'],
                    help='mdta = PromptIR attention; spectral = routed frequency-gain mixer (O(bins) params); '
                         'none = CONTROL without any token mixer (block = FFN only)')
parser.add_argument('--token_mixer_scope', type=str, default='all', choices=['all', 'latent'])
parser.add_argument('--accum_grad', type=int, default=1, help='gradient accumulation steps (effective batch = batch_size x accum_grad x GPUs)')
parser.add_argument('--dim', type=int, default=48, help='base channel width of the U-Net (PromptIR 48; 64 gives a ~35M WaFIR)')
parser.add_argument('--mixer_experts', type=int, default=4, help='experts in the spectral token mixer (1 = single conditioned filter)')
parser.add_argument('--mixer_no_desc', action='store_true', help='spectral token mixer conditioned on GAP only (no spectral descriptor)')
parser.add_argument('--mixer_gumbel', action='store_true', help='hard Gumbel-softmax routing in the spectral token mixer (argmax at eval)')
parser.add_argument('--mixer_gumbel_tau', type=float, default=1.0, help='Gumbel-softmax temperature')
parser.add_argument('--swr_blocks', type=int, default=0, help='round 4: SparseWindowRefine blocks on top-rho full-res windows (0 = off)')
parser.add_argument('--swr_rho', type=float, default=0.2)
parser.add_argument('--swr_ws', type=int, default=8)
parser.add_argument('--phys_head', action='store_true', help='D3 option A: predict (t, A) from latent features; skip = analytic ASM inversion of the input')
parser.add_argument('--ffn_expansion', type=float, default=2.66, help='GDFN expansion factor (PromptIR 2.66)')
parser.add_argument('--num_blocks', type=int, nargs=4, default=[4, 6, 6, 8],
                    help='TransformerBlocks per level: enc1/dec1, enc2/dec2, enc3/dec3, latent (PromptIR 4 6 6 8)')
parser.add_argument('--no_dim_levels', type=str, default='',
                    help="remove the PromptIR DIM at these levels even without SPMoE, e.g. '3' (control for --spmoe_replace_dim)")
parser.add_argument('--drop_dead_layers', action='store_true',
                    help='do not build the 6 PromptIR layers that forward() never uses (-0.22M params)')
parser.add_argument('--spmoe_route_grid', type=int, default=2,
                    help='v2: RxR routing windows per subband (1 = image-level routing)')
parser.add_argument('--spmoe_radial_bins', type=int, default=8, help='v2: radial bins of the expert gain profile')
parser.add_argument('--spmoe_angular_bins', type=int, default=3, help='v2: angular sectors of the expert gain profile')
parser.add_argument('--spmoe_gain_rank', type=int, default=4, help='v2: low-rank channel mixing of the gain profile')
parser.add_argument('--spmoe_expert_hidden', type=int, default=64, help='v2: hidden width of the expert MLP')
parser.add_argument('--spmoe_per_subband_pool', action='store_true',
                    help='v2 ablation: one expert pool per subband (v1 style) instead of a shared pool')
parser.add_argument('--spmoe_no_desc_in_expert', action='store_true',
                    help='v2 ablation: condition experts on the prompt only (no descriptor)')

# Reproducibility / checkpointing
parser.add_argument('--seed', type=int, default=None, help='seed everything (python, numpy, torch); None = unseeded')
parser.add_argument('--ckpt_monitor', type=str, default='psnr_avg', choices=['psnr_avg', 'task_avg'],
                    help='best.ckpt criterion: psnr_avg = raw mean over all val loaders (PromptIR default, '
                         'denoise-dominated); task_avg = equal weight per task (denoise / derain / dehaze)')
parser.add_argument('--save_top_k', type=int, default=-1,
                    help='per-epoch checkpoints to keep (-1 = every epoch, 1 = only the latest); best.ckpt is always kept')
parser.add_argument('--run_name', type=str, default=None, help='WandB run name (defaults to project name)')

options = parser.parse_args()

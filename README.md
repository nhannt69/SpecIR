# SpecIR: Degradation-Aware Spectral Filtering for All-in-One Image Restoration

Official code of SpecIR (17.2M parameters). SpecIR keeps the PromptIR macro-architecture but
replaces the transposed attention (MDTA) of every Transformer block by an **input-conditioned polar
spectral filter**, and adds a **wavelet spectral block** (Haar DWT, filters routed per subband and
region) at the 1/2, 1/4 and 1/8 decoder scales. One network removes noise, rain and haze
(three-degradation setting) or additionally blur and low light (five-degradation setting) without
knowing which degradation is present.

## Environment
```bash
conda env create -f environment.yml      # env "wafir": Python 3.10, PyTorch 2.9.1 + CUDA 12.8
conda activate wafir
PYTHONPATH=. python tests/test_spmoe_v2.py  # unit tests of the filter and the wavelet spectral block
```

## Data
Training (`data/Train/`):
```
data/Train/Denoise/            # BSD400 + WED
data/Train/Derain/{rainy,gt}/  # Rain100L
data/Train/Dehaze/{hazy,GT}/   # RESIDE OTS
data/Train/GOPRO_Large/train/  # GoPro (five-degradation setting only)
data/Train/LOL/our485/         # LOL (five-degradation setting only)
```
Test:
```
test/Main/denoise/bsd68/           # CBSD68, noise added at test time (seed per image)
test/Main/denoise/urban100/
test/Main/derain/Rain100L/{input,target}/
test/Main/dehaze/{input,target}/   # SOTS-outdoor, 500 pairs
test/Main/deblur/gopro/{input,target}/
test/Main/enhance/lol/{input,target}/
```

## Training
Three degradations (noise sigma 15/25/50, rain, haze), 150 epochs:
```bash
bash scripts/run_L17_full.sh            # env vars: NUM_GPUS, BS (default 32), EPOCHS, SEED
```
Five degradations (+ GoPro deblurring, LOL low-light):
```bash
DEBLUR_DIR=data/Train/GOPRO_Large/train ENHANCE_DIR=data/Train/LOL/our485 bash scripts/run_L17_5d.sh
```
The SpecIR configuration is
`--spmoe_layers 3 --spmoe_version 2 --spmoe_replace_dim --spmoe_replace_dim_levels 3 --prompt_size_cap 16 --drop_dead_layers --token_mixer spectral --ffn_expansion 2.0`.
The small versions only change `--num_blocks`.

## Testing
```bash
# three degradations: CBSD68 (15/25/50), Urban100 (15/25/50), Rain100L, SOTS
python test.py --mode 3 --ckpt_name <ckpt> \
  --spmoe_layers 3 --spmoe_version 2 --spmoe_replace_dim --spmoe_replace_dim_levels 3 \
  --prompt_size_cap 16 --drop_dead_layers --token_mixer spectral --ffn_expansion 2.0 \
  --denoise_path test/Main/denoise/bsd68/ --urban100_path test/Main/denoise/urban100/ \
  --derain_path test/Main/derain/Rain100L/ --dehaze_path test/Main/dehaze/
# five degradations: --mode 6 (adds --gopro_path, --lol_path)
```

## Pretrained models
Download from the [v1.0 release](https://github.com/nhannt69/SpecIR/releases/tag/v1.0) (network weights only; SHA-256 in `SHA256SUMS.txt`).

| File | Setting | Blocks (`--num_blocks`) | Params | Result in the paper (PSNR, dB) |
|---|---|---|---|---|
| `SpecIR_NHR.pth` | noise + haze + rain | 4 6 6 8 | 17.23M | 32.71 average (Table II) |
| `SpecIR-S_NHR.pth` | noise + haze + rain | 6 6 3 1 | 9.38M | 32.59 average (Table II) |
| `SpecIR-S2_NHR.pth` | noise + haze + rain | 4 6 2 2 | 9.60M | 32.58 average (Table II) |
| `SpecIR_NHRBL.pth` | + blur + low light | 4 6 6 8 | 17.23M | 30.48 average (Table III) |
| `SpecIR_single_denoise.pth` | denoising only | 4 6 6 8 | 17.23M | One-by-One table (supplementary) |
| `SpecIR_single_derain.pth` | deraining only | 4 6 6 8 | 17.23M | One-by-One table (supplementary) |
| `SpecIR_single_dehaze.pth` | dehazing only | 4 6 6 8 | 17.23M | One-by-One table (supplementary) |

Pass the file with `--ckpt_name <path>` to `test.py` together with the SpecIR flags above; for the small
versions add `--num_blocks 6 6 3 1` (SpecIR-S) or `--num_blocks 4 6 2 2` (SpecIR-S2).

## Acknowledgement
Built on [PromptIR](https://github.com/va1shn9v/PromptIR) and [Restormer](https://github.com/swz30/Restormer).

## License
See [LICENSE.md](LICENSE.md) (academic, non-commercial use).

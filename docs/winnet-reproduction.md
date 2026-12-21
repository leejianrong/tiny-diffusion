# WINNet reproduction: CPU-scale results and GPU plan

Status: **the paper's numbers are not reproduced.** What exists is a faithful model, a training
and evaluation pipeline, and a CPU-scale comparison that is far too short to say anything about
the paper's claims. Source paper: `docs/papers/winnet.md`.

## What was verified

- `models/winnet/winnet.py` matches the paper's size: 173,440 parameters at 1 scale and 346,880
  at 2 scales (paper: 173k, 347k), with bias-free SepConvs, `M = 4`, `J = 4`, 32 channels, `q = 5`,
  CLISTA 64 channels and `T = 3`. The backward pass inverts the forward pass to about 1e-6 when
  CLISTA is bypassed (tests/test_winnet.py).
- The evaluation pipeline is consistent: an identity denoiser scores the expected noisy-input
  PSNR (20.17 dB at sigma = 25, tests/test_train_winnet.py). Not cross-checked against a published
  baseline on the same noise draw (a BM3D check was not run).

## CPU-scale experiment

Protocol (`train_winnet.py`): BSD400 patches 40x40, images in [0, 255], Gaussian noise sigma = 25
(non-blind), loss eq. 19 plus 10 x orthogonal loss, Adam 1e-3 dropping to 1e-4 at 60% of the steps,
batch 16, seed 0. Test: mean PSNR on full Set12 (12 images) and BSD68 (68 images), fixed-seed noise.
One run per row, no repeated seeds.

| Model | Params | Steps (x16 patches) | Set12 PSNR | BSD68 PSNR | Train speed (patches/s, shared CPU) |
|---|---|---|---|---|---|
| noisy input | - | - | 20.18 | 20.17 | - |
| DnCNN 8 layers x 32 ch | 56,289 | 800 | 29.13 | 28.34 | ~50-60 |
| DnCNN 8 layers x 32 ch | 56,289 | 2000 | 29.39 | 28.51 | ~30-40 |
| WINNet small (M=2, J=2, 16 ch, CLISTA 32 ch) | 28,800 | 800 | 26.66 | 26.40 | ~9-13 |
| CLISTA only, no lifting (`--pairs 0`, 32 ch), seed 0 | 8,736 | 800 | 28.89 | 28.14 | ~360 |
| CLISTA only, no lifting (`--pairs 0`, 32 ch), seed 1 | 8,736 | 800 | 28.84 | 28.12 | ~360 |
| CLISTA only, no lifting (`--pairs 0`, 64 ch) | 17,472 | 800 | 28.99 | 28.22 | ~360 |
| WINNet small, PUNet output convs zero-initialised (`--zero-init-lifting`), seed 0 | 28,800 | 800 | 29.04 | 28.28 | ~40-50 |
| Same, seed 1 | 28,800 | 800 | 29.06 | 28.31 | ~40-50 |
| *Paper, full-size WINNet 1-scale (173k)* | 173k | 1.15e7 patches | 29.22 (BSD68) | | |
| *Paper, DnCNN-S (556k)* | 556k | | 29.20 (BSD68) | | |

Paper values are from Table I of the paper (BSD68, sigma = 25; Set12: WINNet 1-scale 30.43).

**Reading.** At this tiny budget (12.8k patches, about 0.1% of the paper's 1.15e7) the small DnCNN
was about 2.7-3 dB ahead of the small WINNet at equal steps with default init (this gap is closed by
the zero-init fix below), and WINNet is 5x slower per patch on CPU. This does not contradict the paper: the models, budget and training length are all far from
the paper's, and the WINNet here is a quarter of the paper's size. It also does not support it.

### CLISTA ablation

Bypassing CLISTA is not a useful ablation: with the denoiser skipped the invertible network
returns its input exactly (the test `test_backward_pass_inverts_forward_pass...`), so it scores
the noisy PSNR whatever the PUNets learn. The informative variant is the opposite one: remove the
lifting steps and keep CLISTA (`train_winnet.py --pairs 0`, i.e. a DCT split, CLISTA on the 15
detail channels, merge). Same protocol and 800 steps:

- That 8.7k-parameter model reaches 28.89 / 28.14 dB (Set12 / BSD68), 2.2 dB above the small WINNet
  with lifting (26.66 / 26.40), within 0.25 dB of the 56k-parameter DnCNN (29.13 / 28.34), and
  about 7x faster to train. A second seed gives 28.84 / 28.12; 64 CLISTA channels give 28.99 / 28.22.
- So the CLISTA implementation does denoise. At this budget the PUNet lifting steps slow
  convergence instead of helping. This does not contradict the paper (long training, 173k
  parameters), but it is the first thing to examine in a GPU run.

### Why lifting slowed training: initialisation

With the default (Kaiming) init, the randomly initialised PUNets add large random predict/update
terms to the detail channels on images in [0, 255], so CLISTA starts from corrupted coefficients.
Starting the PUNet output convolutions at zero (lifting is the identity at init, so the model begins
as CLISTA-only) removes the gap: 29.04 / 28.28 dB (seed 0) and 29.06 / 28.31 (seed 1), up from
26.66 / 26.40, and level with the 56k-parameter DnCNN (29.13 / 28.34) at equal steps with half the
parameters. The cause is shown by the effect of the fix (two seeds, a 2.4 dB change, seed spread
about 0.05 dB), not by inspecting activations. Whether lifting helps beyond CLISTA-only needs a
longer run: at 800 steps it is +0.15 dB on Set12 over CLISTA-only (28.89), within what one more seed
or a few hundred steps could change. The paper's init is Kaiming throughout; its images may also be
scaled differently, so this is a finding about this reproduction, to try first on GPU.

### Spectral-norm loss

`WINNet.spectral_norm_loss` implements eq. 15: for each residual block of every PUNet, the
spectral norm of its linear part `I + S2 S1` (thresholds at zero), estimated on a 16x16 FFT grid and
summed over predict and update nets (`models/winnet/winnet.py`). The estimate equals the dense
periodic operator's norm to 1e-4 in the tests, including dilation. With `--lambda-s 0.1` every 10
steps (paper values) the small WINNet scores 26.66 / 26.40 dB, the same as without it to three
decimals. This is expected here: the loss is about 2.6 at init against a reconstruction loss of order 1e5 in
our units (eq. 19 summed over pixels), so its gradient is negligible; the paper's loss scale may
differ. Not a test of whether the loss helps at full scale.

Possible reasons the WINNet with lifting lags (hypotheses, not tested): much slower early convergence of a deep
invertible stack with thresholds initialised near zero; the `lambda_2 = 10` orthogonal term weighed
against a loss in [0, 255] units; no spectral-norm loss or learning-rate warm-up; the PUNet details
the paper does not state (Conv_i/Conv_o sizes, bias use) chosen by us.

Not implemented: the spectral-norm loss (eq. 15), NENet (blind denoising), the 2-scale model
training, blind training. The BSD400 images in `data/` come from public GitHub repos
(`scripts/fetch_denoise_data.sh`) and are not committed.

## GPU plan (not approved, no spend)

Estimated from FLOPs, not measured on a GPU. One 1-scale WINNet is about 224k multiply-adds per
pixel, so a 40x40 patch costs about 2.2 GFLOP forward + backward, and the paper's 1.15e7 patch
iterations are about 2.5e16 FLOP per model. At 1.5-3 TFLOPs effective (small channel counts and
depthwise convolutions run far below peak) that is roughly 2-5 hours per 1-scale model, double for
2 scales. The paper's full set (3 noise levels x 1 and 2 scales, plus a blind model) is about
20-50 GPU-hours, roughly $10-50 at $0.5-1 per hour.

Proposed first step, cap $15: the 1-scale model at sigma = 25 and a DnCNN-S baseline under the
identical protocol, target BSD68 about 29.2 dB (paper: 29.22). Measure real GPU throughput in the
first minutes and stop if the estimate is off by more than 2x. Nothing further without a new
approval.

# WINNet: Wavelet-inspired Invertible Network for Image Denoising

Reading notes, not a transcription: equations, architecture, hyperparameters and result
tables follow the paper; the prose is paraphrased. Section "Notes for this repo" at the end is
ours, not the paper's.

- **Citation:** J.-J. Huang and P. L. Dragotti, "WINNet: Wavelet-inspired Invertible Network
  for Image Denoising", arXiv:2109.06381v1 [eess.IV], 14 Sep 2021 (IEEE Transactions on Image
  Processing). Builds on LINN (`docs/papers/linn.md`).
- **Source of these notes:** local PDF, 14 pages, read in full (pages 1-4, 5-8, 9-11, 12-14).
- Where a table entry was hard to read in the PDF it is marked `(?)`.

## 1. Overview

WINNet = `K` scales of lifting-inspired invertible networks (LINNs) + a sparsity-driven
denoising network per scale + a noise-estimation network (NENet). Forward transform: noisy
image to a coarse part and detail parts; denoise the detail part only; decompose the coarse
part again with the next scale; backward transforms reconstruct. Noise level `sigma` is
estimated by NENet and used to scale the soft-thresholds, which gives generalisation to unseen
noise levels. Observation model: `y = x + n`, `n ~ N(0, sigma^2)` (eq. 1).

Multi-scale (a trous): at scale `k` the convolutions use dilation `2^(k-1)` (Fig. 5), so larger
scales have larger receptive fields even though redundancy stays fixed.

## 2. LINN building blocks (Section IV)

**Splitting operator `S`.** Input `y^k` in `R^{1 x N1 x N2}` at scale `k`, convolutional
kernel `K_s in R^{c x 1 x p x p}`:

```
f^k = K_s (x) y^k                       (2)   c-channel features (undecimated, stride 1)
S(y^k, K_s) = (c^k, d^k)                (3)   first h channels = coarse c^k, remaining c-h = detail d^k
```

The paper sets `h = 1` (one coarse channel).

**Merging operator `M`.** Concatenate `c^k` and `d^k` into `f_hat^k`, then convolve with
`K_m`:

```
y^k = K_m (x) f_hat^k                   (4)
M(f_hat^k, K_m) = y^k                   (5)
```

For perfect reconstruction, choose `K_s` so that it reshapes to a **tight frame** with
`c >= p^2`; the merging kernel is then simply the *transpose* of the splitting kernel. Tight
frames come from `p^2` columns of an `c x c` orthogonal matrix (orthogonal wavelets, DCT, ...).
Alternatively learn the orthogonal matrix with the Cayley transform of a skew-symmetric matrix:

```
K = (I - (Theta - Theta^T)) (I + (Theta - Theta^T))^(-1)           (6)
```

with learnable `Theta in R^{c x c}`; `K_s` is a sub-matrix (`p^2` columns) of `K`.

**Lifting steps (shared P/U networks across forward and inverse).** Start from
`(c_0^k, d_0^k) = (c^k, d^k)`. For `m = 1..M`:

```
d_m^k = d_{m-1}^k - P_m^k( c_{m-1}^k )          (7)
c_m^k = c_{m-1}^k + U_m^k( d_m^k )              (8)
```

Inverse (`m` from `M` down to 1):

```
c_{m-1}^k = c_m^k - U_m^k( d_m^k )              (9)
d_{m-1}^k = d_m^k + P_m^k( c_{m-1}^k )          (10)
```

**PUNet (predict / update network, Fig. 4).** Input conv `Conv_i`, then `J` residual blocks,
then output conv `Conv_o`. Each residual block: SepConv, soft-threshold, SepConv, soft-threshold,
plus the skip connection. SepConv = depth-wise conv followed by 1x1 conv (parameters
`c_in q^2 + c_out c_in` instead of `c_out c_in q^2`). Soft-thresholding (eq. 11):

```
T_lambda(x) = sgn(x) max(|x| - lambda, 0)       (11)
```

with `lambda >= 0` enforced by a Softplus, `softplus(x) = (1/beta) log(1 + exp(beta x))`.

## 3. Sparsity-driven denoising network: CLISTA (Section V-A)

Basis-pursuit view with a convolutional dictionary, detail part `d_M^k` (eq. 12):

```
g = argmin_g (1/2) || d_M^k - sum_i D_i (x) g_i ||_2^2 + sum_i lambda_i || g_i ||_1
```

ISTA step with step size `mu` (eq. 13):

```
g_t = T_{lambda/mu}( g_{t-1} + (1/mu) D^T (x) ( d_M^k - D (x) g_{t-1} ) )
```

**CLISTA** (convolutional LISTA, eq. 14, Fig. 6): dictionaries become learned kernels shared
across layers.

```
g_t = T_{lambda_t}( g_{t-1} + W_a (x) ( d_M^k - W_s (x) g_{t-1} ) )      (14)

W_a in R^{N x (c-h) x r x r}    analysis convolutional dictionary
W_s in R^{(c-h) x N x r x r}    synthesis convolutional dictionary
lambda_t in R^N                 per-layer soft-threshold vector (N = number of sparse channels)
g_0 = W_a (x) d_M^k             initialisation (first layer)
d_hat_M^k = W_s (x) g_T         output: denoised detail channels (last layer)
```

So per scale: `T` thresholding layers, `W_a` and `W_s` are **shared** across layers, thresholds
are per layer, the output is the synthesis of the final sparse code.

## 4. Noise adaptation, regularisers, NENet

**Noise-adaptive thresholds (V-B).** Soft-thresholds in the PUNets and CLISTA are scaled with the
noise level. Trained at `sigma_N`, tested at `sigma_T` (Section VI-C): if `sigma_T >= sigma_N`,
rescale all thresholds in PUNets and CLISTA by `sigma_T / sigma_N`; if `sigma_T < sigma_N`, rescale
only the CLISTA thresholds by `sigma_T / sigma_N`.

**Spectral norm loss (15).** Keeps the PUNets contractive-ish when thresholds go to zero (they
become linear maps `P_{m,j}^k`, `U_{m,j}^k` = effective linear filter of residual block `j`):

```
L_s = 1/(K M J) sum_{k=1..K} sum_{m=1..M} sum_{j=1..J} ( || P_{m,j}^k ||_S + || U_{m,j}^k ||_S )
```

with `|| . ||_S` the spectral norm.

**Orthogonal loss (16).** Makes CLISTA close to the identity at zero noise, by making the
synthesis and analysis dictionaries orthogonal *as convolutions*:

```
L_o = || W_s (x) W_a - delta ||_F^2
```

where `delta in R^{(c-h) x (c-h) x (2r-1) x (2r-1)}` is the Kronecker delta: value 1 at
coordinate `(i, i, r, r)` for all `i in [1, c-h]`, else 0. (The convolution `W_s (x) W_a` is
the composite kernel, hence size `2r - 1`.)

**Noise estimation network, NENet (V-C, Fig. 7).** Split the noisy image into `N_p` patches of
size `s x s` (columns of `P in R^{s^2 x N_p}`). A selection network SENet (1-D convs + ReLU, no
biases, global average pooling, Sigmoid) assigns each patch a weight `w_i in [0, 1]` (soft
selection of low-rank patches). The noise variance is the smallest singular value of the
weighted covariance matrix (eq. 17), SVD done with PyTorch back-propagation:

```
sigma_hat^2 = (1 / sum_i w_i) * sigma_min( P diag(w) P^T )        (17)
```

Noise loss (18): `L_n = (1/2N) sum_i (sigma_i - sigma_hat_i)^2`. NENet has about 6x10^3
parameters.

**Training objective.**

```
L_r   = (1/2N) sum_i || x_i - x_hat_i ||_2^2          (19)   reconstruction
L_all = L_r + lambda_1 L_s + lambda_2 L_o              (20)
```

## 5. Hyperparameters (Section VI-A)

| Item | Value |
|---|---|
| Image range | normalised to [0, 255] (before training and testing) |
| Splitting kernel `K_s` | reshaped DCT matrix `T in R^{p^2 x p^2}`, `c = p^2`, `p = 4` (so 1 coarse + 15 detail channels) |
| Lifting pairs per LINN `M` | 4 |
| Residual blocks per PUNet `J` | 4 |
| PUNet feature channels | 32 |
| SepConv spatial filter `q` | 5 |
| CLISTA | `T = 3` layers, 64 channels (`N`), `W_a`/`W_s` support `r = 3` |
| Scales `K` | 1 or 2 (1-scale 173k parameters, 2-scale 347k) |
| Training data | 400 BSD images 180x180; 40x40 patches, 2.3x10^5 patches |
| Noise (non-blind) | sigma_N = 15, 25, 50, one model each |
| Noise (blind) | sigma_N ~ U[0, 55], trained on BSD400 |
| Loss weights | lambda_1 = 0.1 (spectral norm), lambda_2 = 10 (orthogonal) |
| Spectral norm loss | recomputed once every 10 iterations |
| Blind models | all soft-thresholds rescaled w.r.t. training noise level |
| Init | Kaiming (He et al. 2015) |
| Optimiser | Adam, lr 1e-3 decayed to 1e-4 at epoch 30, betas (0.9, 0.999) |
| Epochs / batch size | 50 / 32 |
| Test sets | Set12 (12 images), BSD68 (68 images); metric PSNR |
| Deblurring | half-quadratic splitting, lambda = 0.23 (Algorithm 1 below), kernels from Levin et al. 2009 |

## 6. Results

### Table I. Non-blind PSNR (dB). Best/second best in the paper: bold/underline.

| Dataset | Method | Params | sigma=15 | sigma=25 | sigma=50 |
|---|---|---|---|---|---|
| BSD68 | BM3D | - | 31.07 | 28.57 | 25.63 |
| | WNNM | - | 31.37 | 28.83 | 25.87 |
| | EPLL | - | 31.21 | 28.68 | 25.67 |
| | TNRD | 27k | 31.42 | 28.92 | 25.97 |
| | DnCNN-S | 556k | 31.71 | 29.20 | 26.22 |
| | BF-CNN | 556k | 31.58 | 29.08 | 26.12 |
| | FFDNet | 556k | 31.63 (?) | 29.19 | 26.29 |
| | WINNet (1-scale) | 173k | 31.69 | 29.22 | 26.29 |
| | WINNet (2-scale) | 347k | 31.70 | 29.24 | 26.31 |
| Set12 | BM3D | - | 32.37 | 29.97 | 26.72 |
| | WNNM | - | 32.70 | 30.26 | 27.05 |
| | EPLL | - | 32.14 | 29.69 | 26.47 |
| | TNRD | 27k | 32.50 | 30.06 | 26.81 |
| | DnCNN-S | 556k | 32.83 | 30.40 | 27.16 |
| | BF-CNN | 556k | 32.67 | 30.25 | 27.03 |
| | FFDNet | 556k | 32.75 | 30.43 | 27.32 |
| | WINNet (1-scale) | 173k | 32.82 | 30.43 | 27.25 |
| | WINNet (2-scale) | 347k | 32.83 | 30.47 | 27.29 |

(The FFDNet BSD68 sigma=15 cell is ambiguous in the PDF image.)

### Table II. Blind PSNR (dB). Trained on BSD400 with sigma in [0, 55], tested at sigma in [5, 145].

| Dataset | Method | 5 | 25 | 45 | 65 | 85 | 105 | 125 | 145 |
|---|---|---|---|---|---|---|---|---|---|
| BSD68 | DnCNN-B | 37.75 | 29.15 | 26.62 | 23.00 | 16.07 | 13.19 | 11.68 | 10.79 |
| | BUIFD | 37.41 | 28.76 | 25.61 | 23.07 | 18.81 | 15.98 | 14.45 | 13.52 |
| | BF-CNN | 37.73 | 29.11 | 26.58 | 25.12 | 24.10 | 23.33 | 22.70 | 22.18 |
| | WINNet (1-scale) | 37.82 | 29.13 | 26.66 | 25.23 | 24.23 | 23.46 | 22.81 | 22.23 |
| Set12 | DnCNN-B | 37.88 | 30.38 | 27.68 | 23.52 | 15.95 | 13.18 | 11.78 | 10.92 |
| | BUIFD | 37.34 | 30.18 | 27.01 | 24.27 | 19.41 | 16.28 | 14.66 | 13.73 |
| | BF-CNN | 37.81 | 30.33 | 27.58 | 25.83 | 24.54 | 23.55 | 22.74 | 22.07 |
| | WINNet (1-scale) | 38.22 | 30.33 | 27.72 | 26.03 | 24.77 | 23.76 | 22.94 | 22.24 |

For the blind comparison the paper uses the 1-scale WINNet (about 173k parameters) against
DnCNN-B, BF-CNN (both about 660k) and BUIFD (about 1186k).

### Table III. Deblurring PSNR (dB), Set12, noise 2.55 (1%), 8 kernels from Levin et al.

| Method | k1 | k2 | k3 | k4 | k5 | k6 | k7 | k8 |
|---|---|---|---|---|---|---|---|---|
| EPLL | 31.47 | 31.00 | 31.23 | 29.80 | 32.47 | 32.28 | 31.12 | 30.53 |
| IRCNN | 32.26 | 31.65 | 30.87 | 31.76 | 31.82 | 31.99 | 31.10 | 31.07 |
| Proposed | 32.37 | 32.04 | 32.03 | 31.52 | 32.47 | 33.17 | 32.02 | 31.87 |

### Algorithm 1. Plug-and-play deblurring with blind WINNet

```
Input: blurred image y, kernel k, parameter lambda
Init:  z_0 = y, beta_0 = NENet(z_0), beta_1 = 10 * beta_0, k = 1
while beta_k > beta_0:
    x_k     = argmin_x ||y - k (x) x||_2^2 + (lambda beta_0^2 / beta_k^2) ||x - z_{k-1}||_2^2   # closed form
    beta_{k+1} = NENet(x_k)
    z_k     = WINNet(x_k, 2 * beta_{k+1})          # blind denoising at a stronger level
    k = k + 1
Output: x = z_{k-1}
```

(Eq. 22 writes the weight as `lambda sigma^2 / beta^2`, with `beta = sqrt(lambda/mu)` read as a
noise level; Algorithm 1 uses `beta_0` in the numerator. Check the PDF before relying on it.)

### Other claims

- Fig. 11: trained at sigma_N = 25, tested on Set12 at sigma_T in [5, 200]; WINNet and BF-CNN
  generalise, DnCNN does not. At sigma_T = 5 WINNet is about 0.8 dB above BF-CNN; at sigma_T = 15
  it is below BF-CNN.
- Fig. 10: NENet trained on sigma in [0, 55] still estimates noise accurately up to about 100.

## Intuition (our paraphrase)

- Wavelet denoising = transform, shrink small coefficients, invert. WINNet keeps that recipe but
  makes the transform learned, redundant and non-linear while keeping it exactly invertible, so
  the *only* lossy step is the shrinkage on the detail channels.
- The lifting scheme is the template: "predict" the detail from the coarse part so the detail
  becomes sparse (mostly noise plus a few edges), "update" the coarse part from the new detail so
  it stays a good smooth version. Any predict/update functions keep the structure invertible
  (eqs. 7-10), so they can be arbitrary CNNs (PUNets).
- Training on noisy/clean pairs pushes the LINN to put the clean signal into few large
  coefficients and the noise into many small ones, because the CLISTA shrinkage after it only
  removes small values.
- Thresholds are multiples of the noise level, so one network covers many noise levels; NENet
  supplies the level when it is unknown.
- Larger scales reuse the same machinery on the coarse channel with dilated filters, mimicking
  the a trous (undecimated) wavelet transform: bigger receptive field, same redundancy.

## Diagrams (redrawn; see Figs. 2-4, 6, 7 of the paper)

WINNet with `K = 2` scales (Fig. 2). The coarse channel of each scale feeds the next scale;
the backward passes use the denoised detail and the untouched coarse channel of the deepest scale.

```mermaid
flowchart LR
  y[noisy y] --> NE[NENet]
  NE -. sigma_hat scales all thresholds .-> CL1 & CL2 & PU1 & PU2
  y --> F1[LINN 1 forward: split + M lifting pairs]
  F1 -- detail d1 --> CL1[CLISTA 1] --> d1h[denoised d1]
  F1 -- coarse c1 --> F2[LINN 2 forward, dilation 2]
  F2 -- detail d2 --> CL2[CLISTA 2] --> d2h[denoised d2]
  F2 -- coarse c2 --> B2[LINN 2 backward]
  d2h --> B2 --> B1[LINN 1 backward]
  d1h --> B1 --> x[denoised image]
  PU1[PUNets in LINN 1]:::note
  PU2[PUNets in LINN 2]:::note
  classDef note fill:#eee,stroke:#999
```

One LINN scale (Fig. 3), `M` lifting pairs between the splitting and merging operators:

```
forward:  y --S(K_s)--> (c_0, d_0)
              d_m = d_{m-1} - P_m(c_{m-1})      m = 1..M    (predict)
              c_m = c_{m-1} + U_m(d_m)                      (update)
          --> (c_M, d_M)      c_M passes on; d_M goes to CLISTA

backward: (c_M, d_hat_M)
              c_{m-1} = c_m - U_m(d_m)          m = M..1
              d_{m-1} = d_m + P_m(c_{m-1})
          --> (c_0, d_hat_0) --M(K_m)--> y_hat (the scale's input, denoised)
```

CLISTA (Fig. 6), `T = 3`, `W_a`, `W_s` shared:

```
d --W_a--> g_0 --+--> (+) --T_lambda_1--> g_1 --+--> (+) --T_lambda_2--> g_2 ... g_T --W_s--> d_hat
                 |     ^                        |     ^
                 |     +-- W_a(d - W_s g_0) ----+     +-- W_a(d - W_s g_1)
```

NENet (Fig. 7): `image -> patches P (s^2 x N_p) -> SENet -> weights w (N_p) -> sigma_min(P diag(w) P^T) / sum(w) -> sigma_hat^2`.

## Architecture, layer by layer (default configuration, Section VI-A)

Shapes for a grayscale input `1 x H x W` (the paper trains on grayscale BSD images); `p = 4`,
`c = 16`, `h = 1`, `M = 4`, `J = 4`.

| Stage | Operation | In -> out channels | Notes |
|---|---|---|---|
| Split `S` | conv, `K_s in R^{16 x 1 x 4 x 4}`, stride 1 (undecimated), rows of a DCT matrix | 1 -> 16 | first channel = coarse `c` (1), remaining 15 = detail `d` |
| Lifting pair `m = 1..4` | predict `P_m`: `d <- d - P_m(c)` | `P_m`: 1 -> 15 | PUNet, below |
| | update `U_m`: `c <- c + U_m(d)` | `U_m`: 15 -> 1 | PUNet, below |
| Denoise (CLISTA) | `g_0 = W_a d` | 15 -> 64 | `r = 3`, linear |
| | 3 x (`g <- T_lambda_t(g + W_a(d - W_s g))`) | 64 -> 64 | `W_s`: 64 -> 15, `r = 3`, shared across the 3 layers; `lambda_t in R^64` per layer, Softplus >= 0, scaled by noise level |
| | `d_hat = W_s g_T` | 64 -> 15 | |
| Lifting inverse | `M` pairs in reverse | as above | same `P_m`, `U_m` weights (shared with forward) |
| Merge `M` | transposed conv of `K_s` (`K_m = K_s^T`) | 16 -> 1 | exact inverse when the frame is tight |

Scale `k > 1`: same stack applied to the 1-channel coarse output of scale `k-1`, with every
convolution dilated by `2^(k-1)` (a trous). Each scale has its own `K_s`, PUNets and CLISTA
(1-scale model about 173k parameters, 2-scale about 347k).

**PUNet** (the same structure for every `P_m^k` and `U_m^k`, Fig. 4):

```
input -> Conv_i -> [ResBlock] x J -> Conv_o -> output
ResBlock(x) = x + SepConv -> T_lambda -> SepConv -> T_lambda     (soft-threshold after each SepConv)
SepConv     = depth-wise conv (q x q) -> 1x1 conv
```

- Feature width 32 channels, `q = 5` for the SepConv spatial size, `J = 4` residual blocks.
- Not specified in the paper: kernel sizes of `Conv_i` / `Conv_o`, bias use, and where exactly the
  soft-threshold sits relative to the skip addition (Fig. 4(b) shows both thresholds inside the
  residual branch). Choose and document when implementing.
- `lambda >= 0` through Softplus on each learned threshold; thresholds scale with the noise level
  (Section V-B), as above.

**NENet**: SENet = blocks of 1-D convolution + ReLU without bias, global average pooling, Sigmoid
to a per-patch weight in `[0, 1]`; patch size `s` and block counts are not given in the notes
we read. About 6x10^3 parameters.

## Notes for this repo (ours, not the paper's)

- CLISTA (TDF-21, done): `models/winnet/clista_denoise.py` now follows eq. 14 (bias-free linear
  `W_a`, `W_s` shared across `T` iterations, per-iteration thresholds scaled by the noise level)
  and the orthogonality loss (16) is computed on the composite convolution against the Kronecker
  delta. The earlier version used SiLU residual blocks as dictionaries and a flattened-matrix
  orthogonality term that only type-checked for `latent_channels == detail_channels`. The loss is
  a sum, as in the paper; weights in `denoising/loss.py` were chosen for the old mean-based term.
- The paper's splitting kernel is a DCT tight frame with `p = 4`, `c = 16`, and the merge is the
  transpose. In this repo `DCTSplitMerge` round-trips with gain `p` for odd `p`
  (`docs/splitmerge-invertibility.md`): the paper's perfect-reconstruction claim needs the
  filters/scale chosen so the frame bound is 1 (card TDF-14).
- Paper uses image-restoration data (BSD400/BSD68/Set12, [0,255] range); this
  repo's experiments use CIFAR-10 / Fashion-MNIST in [0, 1].

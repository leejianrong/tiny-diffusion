# LINN: Lifting Inspired Invertible Neural Network for Image Denoising

Reading notes, not a transcription: equations, architecture, hyperparameters and result
tables follow the paper; the prose is paraphrased.

- **Citation:** J.-J. Huang and P. L. Dragotti, "LINN: Lifting Inspired Invertible Neural
  Network for Image Denoising", arXiv:2105.03303v1 [eess.IV], 7 May 2021 (Imperial College
  London). Published at EUSIPCO 2021. Code: https://github.com/JunjieHuangICL/LINN
- **Source of these notes:** local PDF, 5 pages, read in full.
- Notation: the paper says "DnINN" for the whole denoiser (LINN + denoising network).

## 1. Idea

Transform-based denoising (transform, threshold, invert) with a *learned, redundant,
non-linear, perfectly invertible* transform. The only non-invertible part is a small
sparsity-driven denoising network acting on the detail channels.

Model: `y = x + e`, `e` white Gaussian noise (eq. 1).

Pipeline: undecimated Haar DWT of `y` gives 3 detail channels `z_d^(0)` and 1 coarse channel
`z_c^(0)`; `I` lifting steps (predict, update) refine them; the denoising network acts on the
detail part `z_d^(I)`; the backward pass (lifting inverse, then inverse DWT) reconstructs.
The coarse channel is passed through untouched. Decomposition can be iterated on the coarse
channel for a multi-scale version ("2-scale" in the results).

## 2. Lifting network (forward / backward)

Forward, for step `i = 1..I`, with P-Net `P_i` and U-Net `U_i`:

```
z_d^(i)   = z_d^(i-1) - P_i( z_c^(i-1) )          (2)   predict: detail minus prediction from coarse
z_c^(i)   = z_c^(i-1) + U_i( z_d^(i) )            (3)   update: coarse plus function of new detail
```

Backward (exact inverse, for any `P_i`, `U_i`):

```
z_c^(i-1) = z_c^(i) - U_i( z_d^(i) )              (4)
z_d^(i-1) = z_d^(i) + P_i( z_c^(i-1) )            (5)
```

With no operation between forward and backward the output equals the input. P-Net and U-Net
are convolution layers with soft-thresholding non-linearities (`K` layers each, `f x f`
kernels, `M` kernels per layer). Soft-thresholding: `S_lambda(a) = sgn(a) max(|a| - lambda, 0)`.

## 2b. Diagram and shapes (redrawn; see Figs. 1-3 of the paper)

```
y (1 x m x n) --undecimated Haar--> coarse z_c (1 ch) + detail z_d (3 ch)
   I = 4 times: z_d <- z_d - P_i(z_c);  z_c <- z_c + U_i(z_d)
   z_d --denoising network--> g          (z_c untouched)
   I times in reverse: z_c <- z_c - U_i(z_d);  z_d <- z_d + P_i(z_c)
   inverse undecimated Haar --> x_hat
```

Per-network layers (Section II-B/C and III-A): P-Net `3 <- 1` channels (coarse to detail), U-Net
`1 <- 3` (detail to coarse), each `K = 8` layers of `f x f = 3 x 3` convolution with `M = 16`
kernels and soft-thresholding; LISTA denoiser with `T = 3` layers, `3 x 3` kernels and a final
synthesis convolution. The wavelet is the undecimated Haar transform.

## 3. Denoising networks

Detail denoising as an l1 problem:

```
g = argmin_g || z_d^I - g ||_2^2 + lambda ||g||_1        (6)
```

1. **Soft-thresholding network (DnINN_ST):** closed-form solution, one layer,
   `g = S_lambda(z_d^I)` (7), with a learned threshold vector `lambda in R^3`
   (3 learnable parameters for the whole denoising operation).
2. **LISTA network (DnINN_LISTA):** over-parameterise with a convolutional dictionary `D`:

   ```
   g = argmin_g || z_d^I - D * g ||_2^2 + lambda ||g||_1                   (8)
   ISTA:  g_{t+1} = S_{lambda/mu}( (I - D^T*D/mu) * g_t + D^T * z_d^I / mu )   (9)
   LISTA: g_{t+1} = S_{lambda_t}( W_{et} * g_t + W_{gt} * z_d^I )          (10)
   ```

   `W_et`, `W_gt` are convolution kernels learned per layer, `lambda_t` per-layer thresholds,
   `T` layers; a final synthesis convolution `W_s` is added after the last layer.
   Learnable parameters controlling denoising: 495.

## 4. Training

Noisy image in, noise-free image as target, end to end, MSE loss over a mini-batch of `N`
images: `L = (1/N) sum_j || x_j - x_hat_j ||_2^2` (11).

## 5. Hyperparameters

| Item | Value |
|---|---|
| Data | follows DnCNN: 400 training images of 180x180, 40x40 patches, 9x10^4 patches |
| Noise levels (one model per level) | sigma_N = 15, 25, 50 |
| Test set | BSD68 |
| Optimiser | Adam, lr 1e-3 (decayed to 1e-4 at epoch 20), betas (0.9, 0.999) |
| Epochs / batch size | 30 / 32 |
| P-Net / U-Net | K = 8 layers, f = 3, M = 16 kernels per layer |
| Lifting steps | I = 4 pairs |
| Wavelet | undecimated Haar |
| LISTA | T = 3 layers, 3x3 kernels |

## 6. Results (PSNR dB, BSD68; paper's Table I)

| Method | Params | sigma=15 | sigma=25 | sigma=50 |
|---|---|---|---|---|
| BM3D | - | 31.07 | 28.57 | 25.63 |
| WNNM | - | 31.37 | 28.83 | 25.87 |
| EPLL | - | 31.21 | 28.68 | 25.67 |
| TNRD | 26.6k | 31.42 | 28.92 | 25.97 |
| DnCNN | 556.0k | 31.70 | 29.19 | 26.20 |
| DnINN_ST | 134.7k | 31.58 | 29.08 | 26.14 |
| DnINN_LISTA | 135.2k | 31.59 | 29.09 | 26.14 |
| DnINN_ST (2-scale) | 269.3k | 31.62 | 29.14 | 26.19 |
| DnINN_LISTA (2-scale) | 270.3k | 31.63 | 29.14 | 26.20 |

Takeaways stated by the paper: comparable to DnCNN with about 1/4 of the parameters; LISTA is
slightly better than a single soft-threshold; two scales help a little.

**Noise adaptation (Section III-D, Fig. 5):** for DnINN_ST trained at `sigma_N`, rescaling the
thresholds by `sigma_T^2 / sigma_N^2` for a test noise level `sigma_T` lets it generalise to
unseen levels (trained at 50, tested over sigma in [5, 95]); DnCNN degrades when the test noise
is lower than the training noise, DnINN does not.

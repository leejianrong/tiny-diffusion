# Thesis audit: which results depend on the pre-PR #19 operators

Scope: every table and figure with a number or image produced by a model, checked against the
operator bug list in [splitmerge-invertibility.md](splitmerge-invertibility.md). Nothing was
retrained. "Affected" means the model ran with an operator that did not reconstruct exactly, so the
number measures the architecture as it was run, not the exact tight frame the text describes.

Operator names in the thesis map to code as follows. The mapping comes from the thesis text and the
audit, not from the original checkpoints (none are in the repo).

| Thesis name | Code (`split_merge_type`) | State when the thesis experiments ran |
|---|---|---|
| Decimated Haar / Haar DWT | `haar` | Exact. Unaffected. |
| Stationary Haar / Haar SWT | `haar_redundant` | Lossy: interior gain 0.29-0.33 plus a 0.23-0.27 residual. Affected. |
| DCT | `dct` | Broken filter bank: only p of p^2 filters filled in, unscaled. Affected. |
| Learnable filters (section 3.2.2) | `learnable` | Lossy. No result in the thesis uses it. The code is now the Cayley operator, so the section 3.2.2 description no longer matches the code. |

## Chapter 4 (supervised denoising, CIFAR-10)

| Item | Operator(s) | Verdict |
|---|---|---|
| Table 4.1, rows with Haar DWT (9 detail: no lifting 19.11 dB, RevNet 23.30, PUNet 18.21) | `haar` | Operator unaffected. |
| Table 4.1, rows with DCT (700k/144 ch 22.69; 170k/9 ch 11.10; 3.42M/144 ch 16.63; 1.60M/9 ch 23.49; 2.66M PUNet 15.24) | `dct` | Affected. The 11.10 dB no-lifting row is consistent with a broken filter bank. |
| Table 4.1, rows with Haar SWT (no lifting 22.40; RevNet CLISTA 24.00; RevNet UNet 23.94) | `haar_redundant` | Affected. |
| Fig 4.1, 4.2 (detail channels 144 vs 9, lifting vs none) | DCT | Affected. The "144 channels hurts lifting" explanation in 4.5.1 rests on DCT runs only. |
| Fig 4.3, 4.4 (operator comparison) | DCT, DWT, SWT | Affected for DCT and SWT, so the comparison itself is affected. Section 4.5.3 credits SWT's redundancy; the CPU rerun supports the direction at t=250 (see below). |
| Fig 4.5, 4.6, 4.7 and Table 4.1 times (RevNet vs PUNet lifting) | DWT (Fig 4.6), DCT, DWT | Mixed. The DWT part is operator-unaffected. Separately, TDF-35 found that default-initialised PUNet lifting slows convergence (zero-init removes the gap in WINNet). The thesis PUNet is a different network. A CPU rerun (TDF-42) found that near-zero init lifts soft-threshold lifting by 5-6 dB at t=250 and 750, to roughly RevNet level, so the thesis RevNet > PUNet gap may largely be initialisation: [ablation_lifting_denoiser.md](ablation_lifting_denoiser.md). |
| Fig 4.8, 4.9 (CLISTA vs UNet detail denoiser; lifting vs UNet baselines) | SWT | Affected. UNet baselines unaffected. |

## Chapter 5 (diffusion, Fashion-MNIST)

| Item | Operator | Verdict |
|---|---|---|
| Table 5.1 and 5.2, UNet-Large and UNet-Small columns/rows | none | Unaffected. |
| Table 5.1 and 5.2, both TinyDiffusion columns/rows (FID 18.054 CLISTA, 6.600 UNet) | Haar SWT | Affected. |
| Fig 5.1, 5.2 (UNet samples) | none | Unaffected. |
| Fig 5.3, 5.4 (TinyDiffusion samples) | Haar SWT | Affected. |

## Chapters 1-3, 6-9 and the appendix

- No model results in chapters 1-3, 6-9 or the bibliography.
- Section 3.2.2 describes the DCT and stationary Haar operators as exactly invertible. The code at
  the time was not. It also describes a learnable over-complete frame that has since been replaced.
- The appendix image grids are samples or denoised images from models of the kinds above. Their
  affected status follows the figure they illustrate, but the appendix has no captions to say which.

## What the CPU rerun says (does not replace the thesis numbers)

[ablation_splitmerge.md](ablation_splitmerge.md) reran the operator comparison on Fashion-MNIST
(not CIFAR-10, not thesis scale, 3 seeds) with exact operators. At t=250, redundant Haar is still
the best (20.35 dB vs 18.06 for Haar), but the margin is about 2.2 dB instead of about 3.2. At t=0
plain Haar wins (23.39). So the direction of the SWT claim holds in this setup and its size shrinks.
That is evidence about the claim, not a measurement of the thesis tables.

## Consequence for retraining

The unaffected results are the UNet baselines and the Haar DWT rows. Everything that uses DCT or
Haar SWT, including both TinyDiffusion rows in chapter 5, would need a rerun to be restated.
The decision on that is TDF-43 and needs a go-ahead because it means GPU time.

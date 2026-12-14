# Split-merge ablation (CPU scale)

Setup (`configs/ablation_splitmerge.json`, `ablate.py`): Fashion-MNIST, 1500 train / 500 val images,
3 epochs, batch 32, lifting_type revnet, CLISTA detail denoiser, 2 lifting steps, 3 seeds; PSNR/SSIM
of one-step denoising from noise level t, on 500 test images. Results: `ablation_splitmerge.csv`
(mean and std over seeds).

## Superseded results

`ablation_splitmerge_SUPERSEDED_old_operators.csv` was produced before the operator fix (PR #19,
`docs/splitmerge-invertibility.md`). Its `haar_redundant` and `learnable` operators did not
reconstruct (about 0.33x gain plus a residual), so **those numbers do not stand**. The old claim
"haar_redundant and learnable beat haar by about 3 dB at t=250" is withdrawn.

## Rerun with exact tight-frame operators

Mean PSNR (dB), 3 seeds, std in brackets:

| t | haar | haar_redundant | learnable (Cayley) |
|---|---|---|---|
| 0 | 23.39 (0.49) | 20.58 (0.76) | 19.53 (0.83) |
| 250 | 18.06 (0.35) | 20.35 (0.55) | 20.13 (0.68) |
| 750 | 10.09 (0.25) | 14.09 (0.28) | 14.82 (0.18) |

SSIM follows the same ordering at t=250 and t=750 (haar 0.47 / 0.19, redundant 0.50 / 0.33,
learnable 0.46 / 0.34).

## Reading

- At t >= 250 the redundant operators still beat plain Haar (about +2.1 to +2.3 dB at t=250, +4 to
  +4.7 dB at t=750), more than the seed spread. The direction of the earlier finding holds; the
  margin at t=250 shrinks from about 3.2 to about 2.2 dB.
- At t=0 (almost no noise) the order flips: plain Haar is best (+2.8 to +3.9 dB), probably because
  the undecimated operators spread the identity map over more coefficients that 3 epochs do not
  learn to pass through. This is a hypothesis, not tested.
- haar_redundant and learnable are within noise of each other at t=250; learnable is ahead at
  t=750 by 0.7 dB (std about 0.2-0.3).
- Scale caveat: 3 epochs on 1500 images, 3 seeds, one dataset. Not evidence about the thesis-scale
  setting or about the WINNet model (`docs/winnet-reproduction.md`).

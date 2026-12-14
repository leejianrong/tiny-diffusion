# Split-merge operators: round-trip audit

Measured with `inverse(*split(x))` on random `(2, 3, 32, 32)` input and default
initialisation (interior pixels, 4 px border dropped). Only `HaarSplitMerge` is an
exact round trip.

| Operator | Used in | Interior gain | Residual after best gain | Cause |
|---|---|---|---|---|
| `HaarSplitMerge` (`haar`) | — | 1.000 | 0 (max err 4e-7) | exact |
| `StationaryHaarSplitMerge` (`haar_redundant`) | `lifting_denoiser_diffusion`, `new_lifting` | 0.33 | 0.27 | resize, see below |
| `MultiScaleStationaryHaar` | `splitmerge_testing` | 0.29 | 0.23 | resize |
| `LearnableHaarSplitMerge` (`learnable`) | `train_eval_denoiser` | 0.33 | 0.27 | resize (at init) |
| `DCTSplitMerge` (`dct`, p=3 / p=5) | report diagrams, `splitmerge_testing` | 3.0 / 5.0 | 0 | pure gain of p |

**Haar family.** A 2x2 filter with `padding=1` produces a 33x33 map; `match_spatial_dims`
bilinearly resizes it to 32x32, and the same happens on the way back. The resize is not
invertible, so this is not even a scalar error. With periodic padding `(0, 1, 0, 1)` on
analysis and folding the extra row/column back on synthesis, the same filters reconstruct
to 2e-7 (checked in a scratch script, not committed), so the fix is small.

**DCT.** Odd `p` gives an exact gain of `p`, so dividing the synthesis by `p` would fix it.
Even `p` (the default 4) pads asymmetrically and was not characterised here.

**Thesis impact.** Reported experiments used `haar_redundant` and `learnable`, so their
analysis/synthesis is lossy even with a perfect denoiser. Open questions: does the thesis
claim invertibility, and does training absorb the loss? Fixing the operators changes what
trained checkpoints mean, so they would need retraining; this audit changes no operator.

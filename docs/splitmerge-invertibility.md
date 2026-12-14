# Split-merge operators: round-trip audit and fix

Round trip `inverse(*split(x))` on random `(2, 3, 32, 32)` input.

## Before (audit, TDF-11)

| Operator | Interior gain | Cause |
|---|---|---|
| `HaarSplitMerge` | 1.00 | exact |
| `StationaryHaarSplitMerge`, `MultiScaleStationaryHaar`, `LearnableHaarSplitMerge` | 0.29-0.33 (plus 0.23-0.27 residual) | 2x2 filters with `padding=1` give 33x33 maps that were bilinearly resized to 32x32 |
| `DCTSplitMerge` | p (3 for p=3, 5 for p=5) | `_build_dct_filters` returned inside its loop, so only p of the p^2 filters were filled in; unscaled |

The experiments in `notebooks/` that used `haar_redundant` or `learnable` ran with these lossy
operators, so their checkpoints and numbers are not comparable to the fixed code.

## After (TDF-14)

- `splitmerge_utils.circular_analysis` / `circular_synthesis`: stride-1 convolution with periodic
  boundaries (any kernel size and dilation, output the same size as the input) and its exact
  adjoint. With filters forming a tight frame of bound 1 the adjoint is the inverse, so no
  resizing is needed.
- `_build_dct_filters`: the `return` and the filter counter were mis-indented; it now returns the
  orthonormal DCT-II basis. `DCTSplitMerge` scales it by `1/p` (frame bound 1, as for Haar, whose
  filters are `+-1/2`).
- `CayleySplitMerge` replaces `LearnableHaarSplitMerge` as `split_merge_type="learnable"` (WINNet
  eq. 6): a `c x c` orthogonal matrix from the Cayley transform, first `p^2` columns as filters,
  initialised at the DCT basis. Any parameter values give a tight frame, so the round trip is
  exact throughout training and the old split-merge orthogonality loss term is gone.
- Tests: `tests/test_models.py::test_split_merge_round_trip_is_exact` covers every operator
  (error about 2e-7), including a Cayley matrix with random parameters.
- DCT/Cayley with fewer than `p^2` filters (`out_channels < p^2`) is still lossy by construction.

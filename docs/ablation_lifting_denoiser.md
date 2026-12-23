# Lifting type, detail denoiser and zero-init ablations (CPU scale, exact operators)

Reruns of the thesis chapter 4 comparisons on the fixed code (TDF-40, TDF-41, TDF-42). Setup is the
same as [ablation_splitmerge.md](ablation_splitmerge.md): Fashion-MNIST, 1500 train / 500 val
images, 3 epochs, batch 32, 2 lifting steps, Haar split-merge, one-step denoising PSNR from noise
level t on 500 test images, 3 seeds. Configs: `configs/ablation_lifting_type.json`,
`configs/ablation_detail_denoiser_unet.json`, `configs/ablation_zero_init.json`. The CLISTA row
of the detail-denoiser table is the same run as `revnet` / default init below. Raw tables:
`ablation_lifting_type.csv`, `ablation_detail_denoiser.csv`, `ablation_zero_init.csv`.
This is not the thesis setting (CIFAR-10 for chapter 4, 100k iterations for chapter 5).

## Lifting type (default init), PSNR dB, std in brackets

| t | revnet | soft_threshold (PU) | fixed (analytic) |
|---|---|---|---|
| 0 | 23.39 (0.49) | 15.54 (1.38) | 14.37 (3.11) |
| 250 | 18.06 (0.35) | 13.12 (0.89) | 10.99 (2.09) |
| 750 | 10.09 (0.25) | 6.68 (0.50) | 4.27 (1.35) |

RevNet is far ahead of the other two, as in the thesis (Fig 4.5). The fixed analytic pair is unstable
across seeds (std 2-3 dB) and worse than the learned ones.

## Detail denoiser

| t | CLISTA (28.6k params total) | UNet (273.9k params total) |
|---|---|---|
| 0 | 23.39 (0.49) | 21.69 (0.24) |
| 250 | 18.06 (0.35) | 18.48 (0.15) |
| 750 | 10.09 (0.25) | 11.79 (0.19) |

The thesis reports the two as comparable. Here CLISTA wins at t=0 by 1.7 dB, the UNet is 0.4 dB ahead at
t=250 (about one seed std) and 1.7 dB ahead at t=750, with about ten times the parameters. In
this setup CLISTA is competitive at low noise and the UNet is better at high noise.

## Zero-init lifting (TDF-42)

`LiftingDenoiser(zero_init_lifting=True)` starts every lifting step as the identity. RevNet: the last
FiLM layer of each conditioner is zeroed, so it outputs exactly 0. Soft-threshold PU nets: the output
scale is set to 1% of its value, because the output soft-threshold has zero gradient at exactly 0.
This is the same idea that closed the WINNet gap ([winnet-reproduction.md](winnet-reproduction.md)).

| lifting | t | default init | zero init |
|---|---|---|---|
| revnet | 0 | 23.39 (0.49) | 23.26 (0.02) |
| revnet | 250 | 18.06 (0.35) | 18.62 (0.06) |
| revnet | 750 | 10.09 (0.25) | 11.08 (0.36) |
| soft_threshold | 0 | 15.54 (1.38) | 22.29 (0.64) |
| soft_threshold | 250 | 13.12 (0.89) | 18.46 (0.28) |
| soft_threshold | 750 | 6.68 (0.50) | 12.14 (0.30) |

## Reading

- **The PU deficit in the thesis may be an initialisation effect.** With zero init, soft-threshold lifting
  goes from 3-8 dB behind RevNet (default init) to within 0.2 dB of it at t=250 and ahead of it at t=750
  (12.14 vs 11.08, std about 0.3). The thesis' RevNet > PUNet conclusion (section 4.5.4, Table 4.1) used
  default init. This is one CPU-scale dataset and 3 epochs, so it shows the init matters here, not that
  the thesis conclusion is wrong at its scale. Testing it at thesis scale would need a CIFAR-10 run
  (TDF-43).
- RevNet also gains from zero init at t >= 250 (+0.6 and +1.0 dB, beyond the seed std) and its seed
  variance drops sharply.
- At t=0 zero init does not help RevNet (23.26 vs 23.39, within noise).
- Zero init is off by default, so existing configs and checkpoints are unchanged.

# tiny-diffusion

Diffusion models whose denoiser works in a wavelet-like domain. An image is split into a
coarse part and detail channels (Haar, redundant Haar, DCT or learnable filters), passed
through invertible lifting steps, denoised on the detail channels (CLISTA or a small UNet),
and merged back. Research code from a master's thesis, trained on CIFAR-10 and Fashion-MNIST: expect rough edges, and
open an issue on GitHub for problems.

![Coarse/detail split of an image](docs/figures/diagrams_for_report/cell05_1.png)

## Quick start

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra cpu        # or --extra gpu for CUDA wheels
uv run --extra cpu pytest -q
```

## Usage

Plug the denoiser into a (vendored) DDPM and take a training step and samples:

```python
import torch
from diffusion.denoising_diffusion_pytorch import GaussianDiffusion
from models.lifting_denoiser import LiftingDenoiser

model = LiftingDenoiser(
    split_merge_type="haar", lifting_type="revnet", detail_denoiser="clista",
    hidden_channels=32, num_lifting_steps=2, latent_channels=32,
)
diffusion = GaussianDiffusion(model, image_size=32, timesteps=100, sampling_timesteps=100)
loss = diffusion(torch.rand(4, 3, 32, 32))   # images in [0, 1]
loss.backward()
samples = diffusion.sample(batch_size=2)     # (2, 3, 32, 32)
```

Options: `split_merge_type` in `haar | haar_redundant | dct | learnable`,
`lifting_type` in `revnet | soft_threshold | fixed`, `detail_denoiser` in `clista | unet`.
See `models/lifting_denoiser.py` for the rest.

Train from a JSON config (sections `LiftingDenoiser`, `GaussianDiffusion`, `Trainer`):

```bash
uv run --extra cpu python scripts/export_fashion_mnist.py data/fashion_mnist
uv run --extra cpu python train.py configs/fashion_mnist_haar_redundant.json --seed 0
# CPU smoke run (2 steps) on any folder of at least 100 images:
uv run --extra cpu python train.py configs/smoke.json --set Trainer.folder=data/fashion_mnist
```

Evaluate a denoiser checkpoint (PSNR/SSIM/MSE at seven noise levels, CSV next to it):
`uv run --extra cpu python eval.py model.pt --dataset FashionMNIST`.

Ablations (CPU, small Fashion-MNIST subset): `train_denoiser.py` trains a plain denoiser and
`ablate.py configs/ablation_smoke.json --out runs/abl` runs a config grid x seeds, evaluates each
run and appends to one `results.csv` (finished runs are skipped on re-run).
Results of the split-merge grid: `docs/ablation_splitmerge.md`.

WINNet (paper reproduction, grayscale denoising on BSD400 patches, PSNR on Set12/BSD68):
`sh scripts/fetch_denoise_data.sh` then
`uv run --extra cpu python train_winnet.py --out runs/winnet --sigma 25 --steps 2000`
(`--model dncnn` for the baseline). See `docs/winnet-reproduction.md`.

`configs/fashion_mnist_haar_redundant.json` is the notebook setup (100k steps with FID); it needs a
GPU in practice. The notebooks in `notebooks/` hold the original experiments (outputs stripped;
figures in `docs/figures/`).

## Layout

- `models/`: `LiftingDenoiser`, wavelet/lifting/CLISTA blocks (`winnet/`), UNet
- `train.py`, `configs/`: train from a JSON config; `eval.py`, `ablate.py`, `train_denoiser.py`: evaluate and ablate
- `models/winnet/winnet.py`, `train_winnet.py`: WINNet and its denoising benchmark
- `denoising/`: noisy-image dataset, training loop, losses, PSNR/SSIM
- `diffusion/`: vendored DDPM from lucidrains, see `diffusion/UPSTREAM.md`
- `notebooks/`: experiments and report figures
- `docs/`: [thesis (markdown)](docs/thesis.md), [split-merge round-trip audit](docs/splitmerge-invertibility.md), [WINNet reproduction](docs/winnet-reproduction.md),
  paper notes in `docs/papers/`

## Known limitations

- All split-merge operators now reconstruct exactly (`docs/splitmerge-invertibility.md`), so checkpoints
  trained with `haar_redundant`, `learnable` or `dct` before that fix are invalid.
- The WINNet paper's numbers are not reproduced; see `docs/winnet-reproduction.md`.
- `diffusion/` and the notebooks are not part of the CI-tested surface; some notebooks are stale.

## Contributing

`scripts/pre-push` mirrors CI (ruff, notebook-output check, pytest); install it with
`ln -sf ../../scripts/pre-push .git/hooks/pre-push`.

## License

MIT, see [LICENSE](LICENSE). `diffusion/` is derived from MIT-licensed
[lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch).

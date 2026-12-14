# Vendored diffusion code

Copied from [lucidrains/denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch)
v2.1.1 (MIT). Only what the notebooks use is kept: `GaussianDiffusion` and `Trainer`
(`denoising_diffusion_pytorch.py`), plus `attend.py`, `fid_evaluation.py` and `version.py`.
The other upstream modules (1D/3D, Karras, elucidated, guided, repaint, ...) were removed.

Edits to `denoising_diffusion_pytorch.py` (compared against a pristine v2.1.1 copy, not
re-fetched from upstream):

- Imports are relative (`.attend`, `.version`, `.fid_evaluation`).
- The `model.channels != model.out_dim` assert in `GaussianDiffusion.__init__` is commented out.
- `channels` comes from `model.in_channels`; self-conditioning is on only if the model has
  `use_self_conditioning`, and the model is called as `model(x, t)` when it does not.
  This lets `LiftingDenoiser` (signature `(x, t)`) replace upstream's `Unet`.

`attend.py` and `fid_evaluation.py` are unchanged.

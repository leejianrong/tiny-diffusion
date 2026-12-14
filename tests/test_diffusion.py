import pytest

torch = pytest.importorskip("torch")

from diffusion.denoising_diffusion_pytorch import GaussianDiffusion  # noqa: E402
from models.lifting_denoiser import LiftingDenoiser  # noqa: E402


def test_gaussian_diffusion_trains_lifting_denoiser_one_step():
    model = LiftingDenoiser(hidden_channels=8, num_lifting_steps=1, latent_channels=8)
    diffusion = GaussianDiffusion(model, image_size=32, timesteps=10, sampling_timesteps=10)
    loss = diffusion(torch.rand(2, 3, 32, 32))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.lifting_steps.parameters())

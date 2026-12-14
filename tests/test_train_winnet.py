import random

import pytest

torch = pytest.importorskip("torch")

from train_winnet import DnCNN, evaluate, sample_patches  # noqa: E402


class Identity(torch.nn.Module):
    def forward(self, y, sigma=None):
        return y


def test_identity_denoiser_scores_the_noisy_psnr():
    # mid-range images so clamping does not matter: PSNR of x + N(0, 25^2) on [0, 255] is 20*log10(255/25) = 20.17 dB
    images = [100 + torch.rand(1, 128, 128) * 50 for _ in range(4)]
    assert evaluate(Identity(), images, sigma=25.0) == pytest.approx(20.17, abs=0.2)


def test_evaluation_noise_is_seeded():
    images = [torch.rand(1, 32, 32) * 255]
    assert evaluate(Identity(), images, 25.0) == evaluate(Identity(), images, 25.0)


def test_sample_patches_and_dncnn_shapes():
    images = [torch.rand(1, 60, 70) for _ in range(3)]
    batch = sample_patches(images, 5, 40, random.Random(0))
    assert batch.shape == (5, 1, 40, 40)
    assert DnCNN(layers=4, width=8)(batch).shape == batch.shape

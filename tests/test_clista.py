import pytest

torch = pytest.importorskip("torch")

from models.winnet.clista_denoise import CLISTADenoise  # noqa: E402


def _identity_dictionaries(model):
    """Set W_a = W_s = centred delta kernels (needs latent_channels == detail_channels)."""
    with torch.no_grad():
        for conv in (model.analysis_conv, model.synthesis_conv):
            conv.weight.zero_()
            idx = torch.arange(conv.weight.shape[0])
            conv.weight[
                idx, idx, conv.weight.shape[2] // 2, conv.weight.shape[3] // 2
            ] = 1.0


def test_parameters_are_shared_dictionaries_plus_per_iteration_thresholds():
    c, n, r, t = 9, 16, 3, 3
    model = CLISTADenoise(
        latent_channels=n, detail_channels=c, kernel_size=r, num_iters=t
    )
    assert sum(p.numel() for p in model.parameters()) == 2 * c * n * r * r + t * n


def test_identity_dictionaries_and_zero_noise_return_the_input():
    model = CLISTADenoise(latent_channels=9, detail_channels=9)
    _identity_dictionaries(model)
    d = torch.randn(2, 9, 8, 8)
    out = model(d, torch.zeros(2))
    # thresholds scale with the noise level, so at zero noise the iteration is exactly g_t = d
    assert torch.allclose(out, d, atol=1e-6)


def test_large_noise_level_shrinks_everything_to_zero():
    model = CLISTADenoise(latent_channels=9, detail_channels=9)
    _identity_dictionaries(model)
    out = model(torch.randn(2, 9, 8, 8), torch.full((2,), 1e6))
    assert torch.count_nonzero(out) == 0


def test_orthogonality_loss_is_zero_for_identity_dictionaries_and_positive_otherwise():
    model = CLISTADenoise(latent_channels=9, detail_channels=9)
    _identity_dictionaries(model)
    assert model.orthogonality_loss().item() == pytest.approx(0.0, abs=1e-10)
    assert CLISTADenoise(latent_channels=16, detail_channels=9).orthogonality_loss() > 0


def test_orthogonality_loss_matches_the_composite_kernel_definition():
    # compose W_a then W_s on one-hot inputs placed in a large image; compare the response
    # summed over the whole image against the loss (no truncation by the probe window)
    model = CLISTADenoise(latent_channels=5, detail_channels=3, kernel_size=3)
    c, big = 3, 15
    x = torch.zeros(c, c, big, big)
    x[torch.arange(c), torch.arange(c), big // 2, big // 2] = 1.0
    response = model.synthesis_conv(model.analysis_conv(x))
    target = x.clone()
    assert model.orthogonality_loss().item() == pytest.approx(
        ((response - target) ** 2).sum().item(), rel=1e-5
    )

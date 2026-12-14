import pytest

torch = pytest.importorskip("torch")

from models.winnet.winnet import WINNet  # noqa: E402


@pytest.mark.parametrize("scales,paper_params", [(1, 173_000), (2, 347_000)])
def test_parameter_count_matches_the_paper(scales, paper_params):
    n = sum(p.numel() for p in WINNet(scales=scales).parameters())
    assert abs(n - paper_params) / paper_params < 0.01


@pytest.mark.parametrize("scales", [1, 2])
def test_backward_pass_inverts_forward_pass_when_denoiser_is_bypassed(scales):
    model = WINNet(scales=scales, pairs=2, width=8, blocks=1, clista_channels=16)
    y, sigma = torch.rand(2, 1, 32, 32), torch.full((2,), 0.1)
    assert torch.allclose(model(y, sigma, denoise=False), y, atol=1e-5)


def test_denoising_changes_the_image_and_keeps_its_shape():
    model = WINNet(pairs=1, width=8, blocks=1, clista_channels=16)
    y, sigma = torch.rand(2, 1, 32, 32), torch.full((2,), 0.1)
    out = model(y, sigma)
    assert out.shape == y.shape and not torch.allclose(out, y)
    out.mean().backward()
    assert all(p.grad is not None for p in model.clistas.parameters())


def test_dilated_clista_orthogonality_loss_is_zero_for_identity_dictionaries():
    from models.winnet.clista_denoise import CLISTADenoise

    model = CLISTADenoise(latent_channels=9, detail_channels=9, dilation=2)
    with torch.no_grad():
        for conv in (model.analysis_conv, model.synthesis_conv):
            conv.weight.zero_()
            idx = torch.arange(9)
            conv.weight[idx, idx, 1, 1] = 1.0
    assert model.orthogonality_loss().item() == pytest.approx(0.0, abs=1e-10)

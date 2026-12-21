import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from models.winnet.winnet import PUResBlock, WINNet  # noqa: E402


def _periodic_block_matrix(block: PUResBlock, n: int) -> torch.Tensor:
    """Dense matrix of x -> x + S2(S1(x)) with periodic boundaries, thresholds ignored."""

    def sep(layer, x):
        dw = layer.depthwise
        pad = dw.dilation[0] * (dw.kernel_size[0] // 2)
        x = F.pad(x, (pad,) * 4, mode="circular")
        return layer.pointwise(
            F.conv2d(x, dw.weight, dilation=dw.dilation, groups=dw.groups)
        )

    channels = block.conv1.pointwise.weight.shape[0]
    eye = torch.eye(channels * n * n).reshape(-1, channels, n, n)
    out = eye + sep(block.conv2, sep(block.conv1, eye))
    return out.reshape(channels * n * n, -1).T


@pytest.mark.parametrize("dilation", [1, 2])
def test_spectral_norm_matches_the_dense_periodic_operator(dilation):
    torch.manual_seed(0)
    n, channels = 8, 3
    block = PUResBlock(channels, q=3, dilation=dilation)
    with torch.no_grad():
        for layer in (block.conv1, block.conv2):
            layer.depthwise.weight.mul_(3)  # make the norm clearly differ from 1
    dense = torch.linalg.matrix_norm(_periodic_block_matrix(block, n), ord=2)
    assert block.spectral_norm(n).item() == pytest.approx(dense.item(), rel=1e-4)


def test_zero_weights_give_norm_one_and_loss_is_differentiable():
    model = WINNet(pairs=1, width=8, blocks=1, clista_channels=16)
    loss = model.spectral_norm_loss(8)
    loss.backward()
    assert loss.item() > 0
    first = model.linns[0].predict[0].blocks[0]
    assert first.conv1.depthwise.weight.grad is not None
    assert first.conv2.pointwise.weight.grad is not None
    block = PUResBlock(4, q=3, dilation=1)
    with torch.no_grad():
        for layer in (block.conv1, block.conv2):
            layer.pointwise.weight.zero_()
    assert block.spectral_norm(8).item() == pytest.approx(1.0, abs=1e-5)

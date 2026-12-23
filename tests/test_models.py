import pytest

torch = pytest.importorskip("torch")

from denoising.loss import LiftingDenoiserLoss
from models.lifting_denoiser import LiftingDenoiser
from models.winnet.lifting import RevNetLiftingPair
from models.winnet.splitmerge_utils import circular_analysis, circular_synthesis  # noqa: E402
from models.winnet.splitmerge import (
    DCTSplitMerge,
    HaarSplitMerge,
    CayleySplitMerge,
    MultiScaleStationaryHaar,
    StationaryHaarSplitMerge,
)

X = torch.randn(2, 3, 32, 32)
SIGMA = torch.rand(2)

SPLIT_MERGE = [
    ("haar", {}),
    ("haar_redundant", {}),
    ("dct", {"dct_patch_size": 4}),
    ("learnable", {}),
]
LIFTING = ["revnet", "soft_threshold", "fixed"]


def _make(split_merge, kwargs, lifting):
    return LiftingDenoiser(
        split_merge_type=split_merge,
        lifting_type=lifting,
        hidden_channels=8,
        num_lifting_steps=1,
        detail_denoiser="clista",
        latent_channels=8,
        **kwargs,
    )


@pytest.mark.parametrize("lifting", LIFTING)
@pytest.mark.parametrize("split_merge,kwargs", SPLIT_MERGE)
def test_lifting_denoiser_preserves_shape(split_merge, kwargs, lifting):
    if split_merge == "dct" and lifting == "fixed":
        with pytest.raises(ValueError, match="hardwired"):
            _make(split_merge, kwargs, lifting)
        return
    assert _make(split_merge, kwargs, lifting)(X, SIGMA).shape == X.shape


def test_haar_split_merge_is_invertible():
    op = HaarSplitMerge()
    coarse, detail = op(X)
    assert torch.allclose(op.inverse(coarse, detail), X, atol=1e-5)


def test_revnet_lifting_is_invertible():
    pair = RevNetLiftingPair(coarse_ch=3, detail_ch=9, hidden_ch=8)
    coarse, detail = torch.randn(2, 3, 16, 16), torch.randn(2, 9, 16, 16)
    c2, d2 = pair.inverse(*pair(coarse, detail, SIGMA), SIGMA)
    assert torch.allclose(c2, coarse, atol=1e-4)
    assert torch.allclose(d2, detail, atol=1e-4)


def test_zero_init_revnet_lifting_starts_as_identity():
    model = LiftingDenoiser(
        hidden_channels=8, num_lifting_steps=2, lifting_type="revnet", latent_channels=9,
        zero_init_lifting=True,
    )
    coarse, detail = torch.randn(2, 3, 16, 16), torch.randn(2, 9, 16, 16)
    for step in model.lifting_steps:
        c2, d2 = step(coarse, detail, SIGMA)
        assert torch.equal(c2, coarse) and torch.equal(d2, detail)


def test_zero_init_soft_threshold_lifting_is_near_identity_and_trainable():
    model = LiftingDenoiser(
        hidden_channels=8, num_lifting_steps=1, lifting_type="soft_threshold", latent_channels=9,
        zero_init_lifting=True,
    )
    coarse, detail = torch.randn(2, 3, 16, 16), torch.randn(2, 9, 16, 16)
    step = model.lifting_steps[0]
    c2, d2 = step(coarse, detail, SIGMA)
    assert (c2 - coarse).abs().max() < 0.1 and (d2 - detail).abs().max() < 0.1
    c2.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in step.parameters())


@pytest.mark.parametrize("split_merge", ["haar", "learnable"])
def test_default_loss_runs_for_every_split_merge(split_merge):
    model = _make(split_merge, {}, "revnet")
    loss, components = LiftingDenoiserLoss()(model(X, SIGMA), X, model)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert "reconstruction_loss" in components


def _perturbed_cayley():
    op = CayleySplitMerge(
        in_channels=3, coarse_to_in_ch_ratio=1, patch_size=2, num_filters=6
    )
    with torch.no_grad():
        op.theta.normal_(
            0, 0.5
        )  # any parameters give an orthogonal matrix, hence a tight frame
    return op


@pytest.mark.parametrize(
    "op",
    [
        HaarSplitMerge(),
        StationaryHaarSplitMerge(in_channels=3),
        MultiScaleStationaryHaar(num_scales=3, coarse_to_in_ch_ratio=3, in_channels=3),
        DCTSplitMerge(in_channels=3, coarse_to_in_ch_ratio=1, patch_size=3),
        DCTSplitMerge(in_channels=3, coarse_to_in_ch_ratio=1, patch_size=4),
        DCTSplitMerge(in_channels=3, coarse_to_in_ch_ratio=2, patch_size=5),
        CayleySplitMerge(in_channels=3, coarse_to_in_ch_ratio=1, patch_size=4),
        _perturbed_cayley(),
    ],
    ids=[
        "haar",
        "stationary_haar",
        "multiscale_haar",
        "dct3",
        "dct4",
        "dct5",
        "cayley4",
        "cayley_random",
    ],
)
def test_split_merge_round_trip_is_exact(op):
    assert torch.allclose(op.inverse(*op(X)), X, atol=1e-5)


def test_circular_synthesis_is_the_adjoint_of_analysis():
    kernel = torch.randn(8, 1, 4, 4)
    x, f = torch.randn(2, 2, 16, 16), torch.randn(2, 8 * 2, 16, 16)
    lhs = (circular_analysis(x, kernel.repeat(2, 1, 1, 1), 2, dilation=2) * f).sum()
    rhs = (x * circular_synthesis(f, kernel.repeat(2, 1, 1, 1), 2, dilation=2)).sum()
    assert lhs.item() == pytest.approx(rhs.item(), rel=1e-4)


def test_unet_uses_the_vendored_attend():
    from diffusion.attend import Attend
    from models import unet_utils

    assert unet_utils.Attend is Attend

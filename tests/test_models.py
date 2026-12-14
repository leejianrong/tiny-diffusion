import pytest

torch = pytest.importorskip("torch")

from denoising.loss import LiftingDenoiserLoss
from models.lifting_denoiser import LiftingDenoiser
from models.winnet.lifting import RevNetLiftingPair
from models.winnet.splitmerge import (
    DCTSplitMerge,
    HaarSplitMerge,
    LearnableHaarSplitMerge,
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


@pytest.mark.xfail(
    strict=True,
    reason="DCT inverse(split(x)) returns p*x for odd p; see docs/splitmerge-invertibility.md",
)
def test_dct_split_merge_is_invertible():
    op = DCTSplitMerge(in_channels=3, coarse_to_in_ch_ratio=1, patch_size=3)
    coarse, detail = op(X)
    assert torch.allclose(op.inverse(coarse, detail), X, atol=1e-4)


def test_revnet_lifting_is_invertible():
    pair = RevNetLiftingPair(coarse_ch=3, detail_ch=9, hidden_ch=8)
    coarse, detail = torch.randn(2, 3, 16, 16), torch.randn(2, 9, 16, 16)
    c2, d2 = pair.inverse(*pair(coarse, detail, SIGMA), SIGMA)
    assert torch.allclose(c2, coarse, atol=1e-4)
    assert torch.allclose(d2, detail, atol=1e-4)


def test_loss_returns_scalar_and_components():
    # the default splitmerge term KeyErrors unless the split-merge is learnable, so it is
    # disabled here; the clista orthogonality term needs latent_channels == detail_channels (9 for haar)
    model = LiftingDenoiser(
        lifting_type="revnet",
        hidden_channels=8,
        num_lifting_steps=1,
        detail_denoiser="clista",
        latent_channels=9,
    )
    loss, components = LiftingDenoiserLoss(splitmerge_orthogonal_weight=None)(
        model(X, SIGMA), X, model
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert isinstance(components, dict)


@pytest.mark.xfail(
    strict=True,
    reason="2x2 filters with padding=1 give 33x33 maps that are bilinearly resized to 32x32, "
    "so the round trip is lossy; see docs/splitmerge-invertibility.md",
)
@pytest.mark.parametrize(
    "op",
    [
        StationaryHaarSplitMerge(in_channels=3),
        MultiScaleStationaryHaar(num_scales=2, coarse_to_in_ch_ratio=3, in_channels=3),
        LearnableHaarSplitMerge(in_channels=3, coarse_to_in_ch_ratio=1, num_filters=4),
    ],
    ids=["stationary_haar", "multiscale_haar", "learnable_haar"],
)
def test_redundant_haar_split_merge_is_invertible(op):
    assert torch.allclose(op.inverse(*op(X)), X, atol=1e-4)

"""WINNet (Huang and Dragotti; docs/papers/winnet.md): K scales of LINN + CLISTA denoisers.

Grayscale images, noise level `sigma` given per image (non-blind). Shapes for the default
configuration: split 1 -> 16 channels (1 coarse, 15 detail), M lifting pairs of PUNets
(1 -> 15 predict, 15 -> 1 update), CLISTA on the detail channels, exact inverse.
"""

import torch
from torch import Tensor, nn

from .clista_denoise import CLISTADenoise
from .soft_threshold import SoftThresholdActivation
from .splitmerge import DCTSplitMerge


class SepConv(nn.Module):
    """Depth-wise q x q convolution followed by a 1x1 convolution (dilation applies to the first)."""

    def __init__(self, channels: int, q: int = 5, dilation: int = 1):
        super().__init__()
        # bias-free: gives the paper's 173k (1 scale) / 347k (2 scales) parameters
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            q,
            padding=dilation * (q // 2),
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.pointwise(self.depthwise(x))

    def frequency_response(self, n: int) -> Tensor:
        """(n, n, C, C) complex matrices of the layer as a periodic convolution on an n x n grid."""
        kernel = self.depthwise.weight[:, 0]  # (C, q, q)
        q, d = kernel.shape[-1], self.depthwise.dilation[0]
        offsets = (torch.arange(q, device=kernel.device) - q // 2) * d
        freqs = 2 * torch.pi * torch.arange(n, device=kernel.device) / n
        phase = torch.exp(-1j * freqs[:, None] * offsets[None, :])  # (n, q): e^{-i w a}
        depth = torch.einsum("cab,ua,vb->uvc", kernel.to(phase.dtype), phase, phase)
        return self.pointwise.weight[:, :, 0, 0] * depth[:, :, None, :]


class PUResBlock(nn.Module):
    """x + T(SepConv(T(SepConv(x)))), T a soft-threshold scaled by the noise level (Fig. 4b)."""

    def __init__(self, channels: int, q: int, dilation: int):
        super().__init__()
        self.conv1 = SepConv(channels, q, dilation)
        self.conv2 = SepConv(channels, q, dilation)
        self.thr1 = SoftThresholdActivation(channels)
        self.thr2 = SoftThresholdActivation(channels)

    def spectral_norm(self, n: int = 16) -> Tensor:
        """Spectral norm of the block with its thresholds at zero: x + S2 S1 x, on an n x n grid.

        An estimate: the exact value for periodic boundaries, sampled at n x n frequencies.
        """
        s1, s2 = self.conv1.frequency_response(n), self.conv2.frequency_response(n)
        eye = torch.eye(s1.shape[-1], device=s1.device)
        return torch.linalg.matrix_norm(eye + s2 @ s1, ord=2).max()

    def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
        return x + self.thr2(self.conv2(self.thr1(self.conv1(x), sigma)), sigma)


class PUNet(nn.Module):
    """Predict / update network: Conv_i, J residual blocks, Conv_o (Fig. 4c)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        width: int = 32,
        blocks: int = 4,
        q: int = 5,
        dilation: int = 1,
    ):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, width, 3, padding=1)
        self.blocks = nn.ModuleList(
            PUResBlock(width, q, dilation) for _ in range(blocks)
        )
        self.conv_out = nn.Conv2d(width, out_ch, 3, padding=1)

    def forward(self, x: Tensor, sigma: Tensor) -> Tensor:
        x = self.conv_in(x)
        for block in self.blocks:
            x = block(x, sigma)
        return self.conv_out(x)


class LINN(nn.Module):
    """One scale: DCT tight-frame split, M predict/update pairs, exact inverse (eqs. 2-10)."""

    def __init__(
        self,
        patch_size: int = 4,
        pairs: int = 4,
        width: int = 32,
        blocks: int = 4,
        q: int = 5,
        dilation: int = 1,
    ):
        super().__init__()
        c = patch_size**2
        self.split_merge = DCTSplitMerge(
            in_channels=1,
            coarse_to_in_ch_ratio=1,
            patch_size=patch_size,
            dilation=dilation,
        )
        self.predict = nn.ModuleList(
            PUNet(1, c - 1, width, blocks, q, dilation) for _ in range(pairs)
        )
        self.update = nn.ModuleList(
            PUNet(c - 1, 1, width, blocks, q, dilation) for _ in range(pairs)
        )

    def forward(self, y: Tensor, sigma: Tensor) -> tuple[Tensor, Tensor]:
        coarse, detail = self.split_merge(y)
        for predict, update in zip(self.predict, self.update):
            detail = detail - predict(coarse, sigma)
            coarse = coarse + update(detail, sigma)
        return coarse, detail

    def inverse(self, coarse: Tensor, detail: Tensor, sigma: Tensor) -> Tensor:
        for predict, update in zip(reversed(self.predict), reversed(self.update)):
            coarse = coarse - update(detail, sigma)
            detail = detail + predict(coarse, sigma)
        return self.split_merge.inverse(coarse, detail)


class WINNet(nn.Module):
    """K scales; scale k works on the coarse channel of scale k-1 with dilation 2**(k-1)."""

    def __init__(
        self,
        scales: int = 1,
        patch_size: int = 4,
        pairs: int = 4,
        width: int = 32,
        blocks: int = 4,
        q: int = 5,
        clista_channels: int = 64,
        clista_iters: int = 3,
    ):
        super().__init__()
        self.linns = nn.ModuleList(
            LINN(patch_size, pairs, width, blocks, q, dilation=2**k)
            for k in range(scales)
        )
        self.clistas = nn.ModuleList(
            CLISTADenoise(
                clista_channels, patch_size**2 - 1, 3, clista_iters, dilation=2**k
            )
            for k in range(scales)
        )

    def forward(self, y: Tensor, sigma: Tensor, denoise: bool = True) -> Tensor:
        """`sigma`: (B,) noise std in the image's units. `denoise=False` bypasses CLISTA (identity)."""
        details, current = [], y
        for linn in self.linns:
            current, detail = linn(current, sigma)
            details.append(detail)
        # deepest scale first: its reconstruction becomes the coarse input of the next backward pass
        for linn, clista, detail in zip(
            reversed(self.linns), reversed(self.clistas), reversed(details)
        ):
            detail_hat = clista(detail, sigma) if denoise else detail
            current = linn.inverse(current, detail_hat, sigma)
        return current

    def orthogonality_loss(self) -> Tensor:
        return sum(c.orthogonality_loss() for c in self.clistas)

    def spectral_norm_loss(self, n: int = 16) -> Tensor:
        """Paper eq. 15: mean over scales, pairs and blocks of ||P|| + ||U||."""
        blocks = [
            b
            for linn in self.linns
            for net in (*linn.predict, *linn.update)
            for b in net.blocks
        ]
        return 2 * sum(b.spectral_norm(n) for b in blocks) / len(blocks)

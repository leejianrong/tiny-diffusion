"""CLISTA sparsity-driven denoiser from WINNet (Huang and Dragotti, docs/papers/winnet.md, eq. 14)."""

import torch
from torch import Tensor, nn

from .soft_threshold import SoftThresholdActivation


class CLISTADenoise(nn.Module):
    """Convolutional LISTA on the detail channels, T iterations with shared dictionaries.

        g_0 = W_a (x) d
        g_t = T_{lambda_t}( g_{t-1} + W_a (x) ( d - W_s (x) g_{t-1} ) )
        out = W_s (x) g_T

    `W_a` (detail -> latent) and `W_s` (latent -> detail) are plain bias-free convolutions
    shared across iterations; thresholds are per iteration and scale with the noise level.

    Parameters
    ----------
    latent_channels:
        Number of sparse-code channels N (64 in the paper).
    detail_channels:
        Channels of the detail part that the block takes as input and returns.
    kernel_size:
        Spatial support r of both dictionaries (3 in the paper).
    num_iters:
        Number of thresholding layers T (3 in the paper).
    dilation:
        A trous dilation of both dictionaries (2**(k-1) at scale k in WINNet).
    """

    def __init__(
        self,
        latent_channels: int = 64,
        detail_channels: int = 15,
        kernel_size: int = 3,
        num_iters: int = 3,
        dilation: int = 1,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_iters = num_iters
        self.kernel_size = kernel_size
        self.dilation = dilation
        pad = dilation * (kernel_size // 2)
        self.analysis_conv = nn.Conv2d(
            detail_channels,
            latent_channels,
            kernel_size,
            padding=pad,
            dilation=dilation,
            bias=False,
        )
        self.synthesis_conv = nn.Conv2d(
            latent_channels,
            detail_channels,
            kernel_size,
            padding=pad,
            dilation=dilation,
            bias=False,
        )
        self.soft_thresholds = nn.ModuleList(
            [SoftThresholdActivation(latent_channels) for _ in range(num_iters)]
        )

    def forward(self, detail: Tensor, noise_level: Tensor) -> Tensor:
        code = self.analysis_conv(detail)
        for soft_th in self.soft_thresholds:
            residual = detail - self.synthesis_conv(code)
            code = soft_th(code + self.analysis_conv(residual), noise_level)
        return self.synthesis_conv(code)

    def orthogonality_loss(self) -> Tensor:
        """|| W_s (x) W_a - delta ||_F^2 (eq. 16): the composite convolution should be the identity.

        The composite kernel is read off by pushing a centred unit impulse per detail channel
        through W_a then W_s; its support is (2r - 1) x (2r - 1).
        """
        c = self.synthesis_conv.out_channels
        size = 2 * (self.kernel_size - 1) * self.dilation + 1
        impulse = torch.zeros(
            c,
            c,
            size,
            size,
            device=self.analysis_conv.weight.device,
            dtype=self.analysis_conv.weight.dtype,
        )
        idx = torch.arange(c)
        impulse[idx, idx, size // 2, size // 2] = 1.0
        composite = self.synthesis_conv(self.analysis_conv(impulse))
        return ((composite - impulse) ** 2).sum()

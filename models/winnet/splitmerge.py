"""
Implementation of Splitting/Merging operator used at the start of 
the Lifting Invertible Neural Network (LINN). The operators take in an 
input and split it into a coarse part and a detail part.

In this file there are these options for operators:
    * DCTSplitMerge
    * CayleySplitMerge (learnable)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .haar_splitmerge import (
    HaarSplitMerge,
    MultiScaleStationaryHaar,
    StationaryHaarSplitMerge,
)
from .splitmerge_utils import circular_analysis, circular_synthesis


def _build_dct_filters(p: int, c: int, device=None, dtype=None):
    """
    Create the first `c` orthonormal 2D DCT II basis filters of size pxp.
    Returned tensor has shape (c, 1, p, p) so it can be fed to conv2d.
    """
    filters = torch.zeros((c, p, p), device=device, dtype=dtype)
    idx = 0
    for u in range(p):
        alpha_u = math.sqrt(1 / p) if u == 0 else math.sqrt(2 / p)
        for v in range(p):
            if idx >= c:
                break
            alpha_v = math.sqrt(1 / p) if v == 0 else math.sqrt(2 / p)
            for x in range(p):
                for y in range(p):
                    filters[idx, x, y] = (
                        alpha_u
                        * alpha_v
                        * math.cos(math.pi * (2 * x + 1) * u / (2 * p))
                        * math.cos(math.pi * (2 * y + 1) * v / (2 * p))
                    )
            idx += 1
            if idx >= c:
                break
    return filters.unsqueeze(1)


# Discrete Cosine Transform (DCT) ------------------------------------------------

class DCTSplitMerge(nn.Module):
    """
    Undecimated 2D DCT frame split / merge with perfect reconstruction.

    The p**2 orthonormal DCT-II filters are scaled by 1/p, which makes the frame tight with
    bound 1 under periodic boundaries; the synthesis is the exact adjoint of the analysis.
    Perfect reconstruction needs all p**2 filters, so `out_channels < p**2` gives a lossy split.

    Args
    ----
    patch_size : int
        Spatial size p of the square DCT filters.
    out_channels : int, optional
        Number of analysis channels c (default p**2, must be <= p**2).
    coarse_to_in_ch_ratio : int, optional
        Number of channels returned as the coarse part `h` (per input channel).
    in_channels : int, optional
        Number of channels in the input image (default 1).
    """

    def __init__(
        self,
        in_channels: int = 1,
        coarse_to_in_ch_ratio: int = 1,
        patch_size: int = 4,
        out_channels: int | None = None,
        dilation: int = 1,
    ):
        super().__init__()
        self.dilation = dilation
        if out_channels is None:
            out_channels = patch_size**2
        if out_channels > patch_size**2:
            raise ValueError(f"out_channels (={out_channels}) cannot exceed p^2 (= {patch_size**2}).")
        if coarse_to_in_ch_ratio > out_channels:
            raise ValueError("coarse_to_in_ch_ratio must be less than out_channels.")
        self.p = patch_size
        self.c = out_channels
        self.h = coarse_to_in_ch_ratio
        self.in_ch = in_channels

        dct_filters = _build_dct_filters(self.p, self.c) / self.p
        self.register_buffer("analysis_filters", dct_filters.repeat(in_channels, 1, 1, 1))

    def forward(self, x):
        """Returns coarse (B, h*C, H, W) and detail (B, (c-h)*C, H, W), grouped per input channel."""
        B, C, H, W = x.shape
        if C != self.in_ch:
            raise ValueError(f"Expected {self.in_ch} input channels, got {C}.")
        f = circular_analysis(x, self.analysis_filters, self.in_ch, self.dilation)
        return f[:, : self.h * C], f[:, self.h * C :]

    def inverse(self, x_coarse, x_detail):
        f_hat = torch.cat([x_coarse, x_detail], dim=1)
        return circular_synthesis(f_hat, self.analysis_filters, self.in_ch, self.dilation)


# Learnable (Cayley) ---------------------------------------------------------

class CayleySplitMerge(nn.Module):
    """
    Learnable tight-frame split / merge (WINNet eq. 6): a c x c orthogonal matrix from the Cayley
    transform of a skew-symmetric matrix, whose first p**2 columns give c filters of size p x p.

    Orthonormal columns make the frame tight with bound 1, so perfect reconstruction holds for
    every value of the parameters. The matrix is initialised at the DCT basis (p**2 filters,
    the rest zero), i.e. training starts from the undecimated DCT/Haar split.

    Parameters
    ----------
    in_channels : int
        Colour planes of the input image.
    coarse_to_in_ch_ratio : int
        Number of channels exposed as the coarse part (per input channel), in [1, c - 1].
    patch_size : int
        Spatial size p of each square kernel.
    num_filters : int, optional
        Number of filters c per input channel, at least p**2 (default p**2).
    """

    def __init__(
        self,
        in_channels: int = 1,
        coarse_to_in_ch_ratio: int = 1,
        patch_size: int = 2,
        num_filters: int | None = None,
        **kwargs,
    ):
        super().__init__()
        self.p = patch_size
        self.c = num_filters or patch_size**2
        self.h = coarse_to_in_ch_ratio
        self.C = in_channels
        if self.c < patch_size**2:
            raise ValueError("num_filters must be at least patch_size**2.")
        if not (1 <= self.h < self.c):
            raise ValueError("coarse_to_in_ch_ratio must be in [1, num_filters - 1].")

        base = torch.eye(self.c)
        base[: patch_size**2, : patch_size**2] = _build_dct_filters(patch_size, patch_size**2).flatten(1)
        self.register_buffer("base", base)  # orthogonal c x c, rows 0..p**2-1 are the DCT filters
        self.theta = nn.Parameter(torch.zeros(in_channels, self.c, self.c))

    def _kernels(self, dtype, device):
        """(C*c, 1, p, p) filters; per input channel, K = cayley(theta) @ base, first p**2 columns."""
        theta = self.theta.to(dtype=dtype, device=device)
        skew = theta - theta.transpose(1, 2)
        eye = torch.eye(self.c, dtype=dtype, device=device)
        cayley = torch.linalg.solve(eye + skew, eye - skew)  # (C, c, c), orthogonal
        k = (cayley @ self.base.to(dtype=dtype, device=device))[:, :, : self.p**2]
        return (k / self.p).reshape(self.C * self.c, 1, self.p, self.p)

    def forward(self, x):
        """Returns coarse (B, h*C, H, W) and detail (B, (c-h)*C, H, W)."""
        if x.shape[1] != self.C:
            raise ValueError(f"Expected {self.C} channels, got {x.shape[1]}.")
        coeffs = circular_analysis(x, self._kernels(x.dtype, x.device), self.C)
        return coeffs[:, : self.h * self.C], coeffs[:, self.h * self.C :]

    def inverse(self, x_coarse, x_detail):
        coeffs = torch.cat([x_coarse, x_detail], dim=1)
        return circular_synthesis(coeffs, self._kernels(coeffs.dtype, coeffs.device), self.C)
